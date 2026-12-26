//! The geometry shader that completes the console's rectangle lists (list
//! topology 17, pipeline topology type 19). A rectangle comes as three
//! vertices, three corners of a screen-aligned rectangle; the hardware
//! draws the whole rectangle and continues every vertex shader output
//! linearly into the fourth corner. The host has no such topology: the
//! draw goes out as a triangle list with this shader behind the translated
//! vertex shader, so vertex counts, vertex numbers, indices and indirect
//! arguments stay the title's, and each rectangle arrives here as one
//! triangle.
//!
//! Which vertex is the corner between the other two varies:
//! the title's full-screen rectangles come as top left, bottom left, bottom
//! right (the second), its tiled lighting as top left, bottom left, top
//! right (the first). The corner is the vertex that shares x with one of
//! the others and y with the other; the fourth vertex lies opposite it,
//! `a + b - corner` for the position and every float output. That holds
//! for three vertices with one positive w (then it is the same in clip
//! space and on the screen, whatever the interpolation mode); three that
//! differ in w, or are not such corners, stay the triangle they make.
//!
//! Flat values are the first vertex's: both triangles start with it (the
//! halves on either side of the diagonal through it, turning as the three
//! vertices do), which is the vertex the host takes a flat input from, and
//! the fourth vertex's integer outputs are the first vertex's.
//!
//! shortcut: that the console takes a rectangle's flat values from its
//! first vertex follows from the hardware's provoking-vertex setting for
//! triangles; it is not measured on a rectangle.

use crate::det::{HashMap as FxHashMap, HashSet as FxHashSet};

use super::bitcode::{Attr, Bin, Cast, Term, Ty, V, pred};
use super::container::SigElement;
use super::shader::{Geometry, Mesh, Shader, flags};
use crate::ShaderError;
use crate::dxbc::{Container, FourCC};

/// Pure-native zero-GS `TOPO(19)` (`RECTANGLES`) transformation mode.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum RectTransform {
    /// 32-thread (`1`-wave, `10` rects/group) `ms_6_6` Mesh Shader using
    /// `WaveReadLaneAt` + `SetMeshOutputCounts` NaN-tile compaction.
    MeshShader,
    /// 6-vertex `TRIANGLELIST` `vs_6_6` Vertex Shader expansion.
    ExpandTriangles,
}

/// Rectangles processed per 32-thread (`1`-wave) `rect_list_ms` group (`30` active
/// vertex lanes -> up to `40` vertices and `20` triangles).
pub const RECT_MS_GROUP_RECTS: u32 = 10;
/// Maximum `DispatchMesh` X dimension before folding overflow into Z.
pub const RECT_MS_MAX_GROUPS_X: u32 = 65_535;
/// Maximum vertex+primitive output payload bytes allowed for `rect_list_ms`.
const RECT_MS_MAX_OUTPUT_BYTES: u32 = 32_768;

/// Pixel-shader requirements relevant to zero-GS `TOPO(19)` translation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PsRectInfo {
    /// Non-system-value PS inputs declared with `nointerpolation` (`interp == 1`):
    /// `(uppercase semantic name, semantic index)`.
    pub flat_outputs: Vec<(String, u32)>,
    /// `Some(elem)` when PS declares `SV_PrimitiveID` (`kind == 10`).
    pub wants_prim_id: bool,
    /// True when PS uses `SV_Barycentrics` (`kind == 28`) or `AttributeAtVertex`
    /// (`SFI0` bit 17 = `0x2_0000`).
    pub wants_barycentrics: bool,
    /// Non-system-value PS inputs with non-zero read mask:
    /// `(uppercase semantic name, semantic index, required_mask_in_row)`.
    pub non_sv_inputs: Vec<(String, u32, u8)>,
}

impl PsRectInfo {
    pub(crate) fn is_flat(&self, elem: &SigElement) -> bool {
        if !matches!(elem.comp, 8 | 9) {
            return true;
        }
        self.flat_outputs
            .iter()
            .any(|(name, idx)| *idx == elem.index && elem.name.eq_ignore_ascii_case(name))
    }

    /// Deterministic cache-key digest of the PS properties that affect generated
    /// `rect_list_ms` / `rect_expand_vs` code.
    pub fn cache_hash(&self) -> u64 {
        let mut h = blake3::Hasher::new();
        h.update(&[u8::from(self.wants_prim_id), u8::from(self.wants_barycentrics)]);
        for (name, idx) in &self.flat_outputs {
            h.update(&(name.len() as u32).to_le_bytes());
            h.update(name.as_bytes());
            h.update(&idx.to_le_bytes());
        }
        h.update(&(self.non_sv_inputs.len() as u32).to_le_bytes());
        for (name, idx, mask) in &self.non_sv_inputs {
            h.update(&(name.len() as u32).to_le_bytes());
            h.update(name.as_bytes());
            h.update(&idx.to_le_bytes());
            h.update(&[*mask]);
        }
        let bytes = h.finalize();
        u64::from_le_bytes(bytes.as_bytes()[..8].try_into().unwrap())
    }
}

/// Inspects an optional translated pixel shader DXIL container for zero-GS
/// `TOPO(19)` compatibility (`nointerpolation` flat attributes, `SV_PrimitiveID`,
/// `SV_Barycentrics`/`AttributeAtVertex`, and required non-SV inputs).
pub fn inspect_ps_for_rect(ps_dxil: Option<&[u8]>) -> Result<PsRectInfo, ShaderError> {
    let Some(ps_bytes) = ps_dxil else {
        return Ok(PsRectInfo::default());
    };
    let ps = Container::parse(ps_bytes)?;
    let mut wanted = match ps.part(FourCC::ISG1) {
        Some(part) => super::host_signature(part.data)?,
        None => Vec::new(),
    };
    if let Some(modes) = ps
        .part(FourCC::PSV0)
        .and_then(|p| super::psv_interps(p.data, true))
    {
        for e in &mut wanted {
            if let Some(row) = e.row {
                e.interp = modes.get(&(true, row, e.col, 0)).copied().unwrap_or(0);
            }
        }
    }
    let wants_barycentrics = wanted.iter().any(|e| e.kind == 28)
        || ps.part(FourCC::SFI0).is_some_and(|p| {
            crate::dxbc::u32_at(p.data, 0).is_ok_and(|flags| flags & 0x2_0000 != 0)
        });
    let wants_prim_id = wanted.iter().any(|e| e.kind == 10);
    let mut flat_outputs: Vec<(String, u32)> = wanted
        .iter()
        .filter(|e| e.interp == 1 && e.kind == 0)
        .map(|e| (e.name.to_ascii_uppercase(), e.index))
        .collect();
    flat_outputs.sort();
    flat_outputs.dedup();
    let non_sv_inputs = wanted
        .iter()
        .filter(|e| e.kind == 0 && e.usage != 0)
        .map(|e| (e.name.to_ascii_uppercase(), e.index, e.usage << e.col))
        .collect();
    Ok(PsRectInfo {
        flat_outputs,
        wants_prim_id,
        wants_barycentrics,
        non_sv_inputs,
    })
}

/// Checks whether a translated vertex shader DXIL and optional pixel shader DXIL
/// satisfy the signature-level eligibility invariants for pure-native zero-GS
/// `TOPO(19)` (`RectTransform::MeshShader` or `RectTransform::ExpandTriangles`).
pub fn vs_dxil_zero_gs_eligible(
    vs_dxil: &[u8],
    ps_dxil: Option<&[u8]>,
    mode: RectTransform,
) -> bool {
    let Ok(vs) = Container::parse(vs_dxil) else {
        return false;
    };
    let inputs = match vs.part(FourCC::ISG1) {
        Some(part) => match super::host_signature(part.data) {
            Ok(v) => v,
            Err(_) => return false,
        },
        None => Vec::new(),
    };
    // Invariant 1: zero per-vertex IA inputs (SV_VertexID=1 / SV_InstanceID=2 only).
    if inputs.iter().any(|e| !matches!(e.kind, 1 | 2)) {
        return false;
    }
    let outputs = match vs.part(FourCC::OSG1) {
        Some(part) => match super::host_signature(part.data) {
            Ok(v) => v,
            Err(_) => return false,
        },
        None => return false,
    };
    let Ok(ps_info) = inspect_ps_for_rect(ps_dxil) else {
        return false;
    };
    check_signatures_eligible(&inputs, &outputs, &ps_info, mode).is_ok()
}

// OSG1 loses the distinction between flat uints and packed half pairs.
// Refuse an ambiguous wide signature before synthesizing the fourth vertex.
fn reject_packed_rect(outputs: &[SigElement]) -> Result<(), ShaderError> {
    let mut scalars = 0;
    let mut possible_pairs = 0;
    for e in outputs.iter().filter(|e| e.kind == 0 && e.row.is_some()) {
        scalars += usize::from(e.cols);
        if e.comp == 5 && e.col == 0 && e.cols <= 2 {
            possible_pairs += usize::from(e.cols);
        }
    }
    if possible_pairs != 0 && scalars + possible_pairs > 60 {
        return Err(ShaderError::Unsupported { offset: 0, what: "rectangle with possible packed half pairs" });
    }
    Ok(())
}

fn check_signatures_eligible(
    inputs: &[SigElement],
    outputs: &[SigElement],
    ps: &PsRectInfo,
    mode: RectTransform,
) -> Result<usize, ShaderError> {
    reject_packed_rect(outputs)?;
    let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
    // Invariant 1: zero per-vertex IA inputs.
    if inputs.iter().any(|e| !matches!(e.kind, 1 | 2)) {
        return Err(unsupported("zero-GS rect: vertex shader reads per-vertex IA inputs"));
    }
    // Invariant 3: barycentrics / AttributeAtVertex require GS vertex_order.
    if ps.wants_barycentrics {
        return Err(unsupported("zero-GS rect: pixel shader requires barycentrics or AttributeAtVertex"));
    }
    if mode == RectTransform::ExpandTriangles && ps.wants_prim_id {
        return Err(unsupported("zero-GS rect expand-vs: pixel shader requires SV_PrimitiveID"));
    }
    // Invariant 2: valid 4-component f32 SV_Position, allocated rows, per-vertex kinds only.
    if outputs.iter().any(|e| e.row.is_none()) {
        return Err(unsupported("zero-GS rect: output element without a register"));
    }
    if outputs.iter().any(|e| !matches!(e.kind, 0 | 3 | 6 | 7)) {
        return Err(unsupported("zero-GS rect: unsupported system-value output kind"));
    }
    let Some(position) = outputs
        .iter()
        .position(|e| e.kind == 3 && e.comp == 9 && e.cols == 4)
    else {
        return Err(unsupported("zero-GS rect: vertex shader lacks 4-component f32 SV_Position"));
    };
    // Full PS ISG1 non-SV input coverage.
    for (req_name, req_idx, req_mask) in &ps.non_sv_inputs {
        let covered = outputs.iter().any(|o| {
            o.kind == 0
                && o.index == *req_idx
                && o.name.eq_ignore_ascii_case(req_name)
                && ((((1u8 << o.cols) - 1) << o.col) & req_mask) == *req_mask
        });
        if !covered {
            return Err(unsupported("zero-GS rect: VS outputs do not cover PS ISG1 inputs"));
        }
    }
    if mode == RectTransform::MeshShader {
        let vert_rows = outputs
            .iter()
            .filter_map(|e| e.row.map(|r| r + 1))
            .max()
            .unwrap_or(0);
        let prim_rows = u32::from(ps.wants_prim_id);
        let max_bytes = 40u32
            .saturating_mul(vert_rows)
            .saturating_mul(16)
            .saturating_add(20u32.saturating_mul(prim_rows).saturating_mul(16));
        if max_bytes > RECT_MS_MAX_OUTPUT_BYTES {
            return Err(unsupported("zero-GS rect_list_ms: output payload exceeds 32 KiB MS limit"));
        }
    }
    Ok(position)
}

/// Vertices emitted per rectangle: a 4-vertex triangle strip by default, or
/// two separate triangles (6 vertices) when the pixel shader observes vertex order.
const STRIP_VERTICES: u32 = 4;
const TRIANGLE_VERTICES: u32 = 6;

/// The scalars a geometry shader may emit per invocation (vertices times
/// output components).
const MAX_SCALARS: u32 = 1024;

/// The geometry shader (a DXIL container) for rectangle lists drawn with
/// the translated vertex shader `vs` and, if the pipeline has one, the
/// translated pixel shader `ps` (both as [`super::HostShader::dxil`]). Its
/// inputs and outputs are the vertex shader's outputs, register for
/// register, so it links with both. A pixel shader that declares a
/// primitive id gets the rectangle's number, which the host leaves to the
/// geometry stage when there is one.
pub fn rect_list_gs(vs: &[u8], ps: Option<&[u8]>) -> Result<Vec<u8>, ShaderError> {
    let sig = |c: &Container<'_>, fourcc| -> Result<Vec<SigElement>, ShaderError> {
        match c.part(fourcc) {
            Some(part) => super::host_signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let outputs = sig(&Container::parse(vs)?, FourCC::OSG1)?;
    let (wanted, vertex_order) = match ps {
        Some(ps) => {
            let ps = Container::parse(ps)?;
            let mut wanted = sig(&ps, FourCC::ISG1)?;
            if let Some(modes) = ps
                .part(FourCC::PSV0)
                .and_then(|p| super::psv_interps(p.data, true))
            {
                for e in &mut wanted {
                    if let Some(row) = e.row {
                        e.interp = modes.get(&(true, row, e.col, 0)).copied().unwrap_or(0);
                    }
                }
            }
            // D3D_SHADER_REQUIRES_BARYCENTRICS covers AttributeAtVertex
            // even when the shader has no SV_Barycentrics input.
            let vertex_order = wanted.iter().any(|e| e.kind == 28)
                || ps.part(FourCC::SFI0).is_some_and(|p| {
                    crate::dxbc::u32_at(p.data, 0).is_ok_and(|flags| flags & 0x2_0000 != 0)
                });
            (wanted, vertex_order)
        }
        None => (Vec::new(), false),
    };
    build(outputs, &wanted, vertex_order)
}

/// [`rect_list_gs`] from the vertex shader's outputs and the pixel
/// shader's inputs.
fn build(
    mut outputs: Vec<SigElement>,
    ps_inputs: &[SigElement],
    vertex_order: bool,
) -> Result<Vec<u8>, ShaderError> {
    reject_packed_rect(&outputs)?;
    let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
    if outputs.iter().any(|e| e.row.is_none()) {
        return Err(unsupported("a rectangle list output without a register"));
    }
    let Some(position) = outputs
        .iter()
        .position(|e| e.kind == 3 && e.comp == 9 && e.cols == 4)
    else {
        return Err(unsupported(
            "a rectangle list without a four-component position",
        ));
    };
    for e in &mut outputs {
        // Interpolation as `emit_program` declares a vertex shader's
        // outputs; a geometry shader's inputs carry the same modes.
        e.interp = match (e.kind, e.comp) {
            (3, _) => 4,
            (0 | 6 | 7, 8 | 9) => 2,
            (0, _) => 1,
            _ => 0,
        };
        e.usage = (1 << e.cols) - 1;
    }
    let mut s = Shader::new(false);
    let max_vertices = if vertex_order {
        TRIANGLE_VERTICES
    } else {
        STRIP_VERTICES
    };
    s.geometry = Some(Geometry { max_vertices });
    s.inputs = outputs.clone();
    // The primitive id the pixel shader declares, as one more output.
    let wanted = ps_inputs
        .iter()
        .find(|e| e.kind == 10 && e.row.is_some())
        .filter(|_| !outputs.iter().any(|o| o.kind == 10));
    let primitive = match wanted {
        Some(e) => {
            // Alone in its columns, and in a row of constant elements.
            let clash = outputs.iter().any(|o| {
                let overlap = o.col < e.col + e.cols && e.col < o.col + o.cols;
                o.row == e.row && (o.interp != 1 || overlap)
            });
            if clash {
                return Err(unsupported(
                    "a rectangle list whose primitive id shares a register with a vertex output",
                ));
            }
            outputs.push(SigElement {
                interp: 1,
                usage: (1 << e.cols) - 1,
                ..e.clone()
            });
            Some(outputs.len() - 1)
        }
        None => None,
    };
    let scalars: u32 = outputs.iter().map(|e| u32::from(e.cols)).sum();
    if scalars * max_vertices > MAX_SCALARS {
        return Err(unsupported(
            "a rectangle list with more output components than a geometry shader emits",
        ));
    }
    s.outputs = outputs;
    let b = s.entry;

    // Every input of the three vertices: [element][column][vertex].
    let mut corners: Vec<Vec<[V; 3]>> = Vec::new();
    for id in 0..s.inputs.len() {
        let mut columns = Vec::new();
        for col in 0..s.inputs[id].cols {
            columns.push([0, 1, 2].map(|vertex| load(&mut s, id, col, vertex)));
        }
        corners.push(columns);
    }

    // One positive w, and no two vertices in one place.
    let (x, y, w) = (
        corners[position][0],
        corners[position][1],
        corners[position][3],
    );
    let zero = s.m.f32(0);
    let mut plain = s.m.cmp(b, pred::OGT, w[0], zero);
    for &other in &w[1..] {
        let one_w = same(&mut s, other, w[0]);
        plain = both(&mut s, plain, one_w);
    }
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let (same_x, same_y) = (same(&mut s, x[i], x[j]), same(&mut s, y[i], y[j]));
        let together = both(&mut s, same_x, same_y);
        let apart = not(&mut s, together);
        plain = both(&mut s, plain, apart);
    }
    // corner[i]: vertex i is the corner between the other two (the first
    // that shares x with one of them and y with the other).
    let mut corner = [s.m.bool(false); 3];
    for i in 0..3 {
        let (a, c) = ((i + 1) % 3, (i + 2) % 3);
        let (xa, yc) = (same(&mut s, x[i], x[a]), same(&mut s, y[i], y[c]));
        let (xc, ya) = (same(&mut s, x[i], x[c]), same(&mut s, y[i], y[a]));
        let (one, other) = (both(&mut s, xa, yc), both(&mut s, xc, ya));
        let shares = either(&mut s, one, other);
        let mut here = both(&mut s, shares, plain);
        for &found in &corner[..i] {
            let earlier = not(&mut s, found);
            here = both(&mut s, here, earlier);
        }
        corner[i] = here;
    }
    let first_two = either(&mut s, corner[0], corner[1]);
    let is_rect = either(&mut s, first_two, corner[2]);

    // What the emitted vertices carry: [element][column][vertex].
    let mut emitted: Vec<Vec<[V; 6]>> = Vec::new();
    for (id, columns) in corners.iter().enumerate() {
        let input = &s.inputs[id];
        let float = matches!(input.comp, 8 | 9);
        let flat = !float
            || ps_inputs.iter().any(|e| {
                e.interp == 1 && input.name.eq_ignore_ascii_case(&e.name) && input.index == e.index
            });
        let mut out = Vec::new();
        for &[p0, p1, p2] in columns {
            if !vertex_order && flat {
                out.push([p0; 6]);
                continue;
            }
            // The fourth vertex: `a + b - corner`. Integers (flat), and
            // three vertices without a corner, keep the first vertex's
            // value; the second triangle of the latter is then empty.
            let mut fourth = p0;
            if float {
                for (k, (a, c, at)) in [(p1, p2, p0), (p2, p0, p1), (p0, p1, p2)]
                    .into_iter()
                    .enumerate()
                {
                    let sum = s.m.bin(b, Bin::Add, a, c);
                    let opposite = s.m.bin(b, Bin::Sub, sum, at);
                    fourth = s.m.select(b, corner[k], opposite, fourth);
                }
            }
            if vertex_order {
                // Corner first: (v0, v1, v3), (v0, v3, v2). Second: (v0, v1,
                // v2), (v0, v2, v3). Third: (v0, v1, v2), (v0, v3, v1).
                let third = s.m.select(b, corner[0], fourth, p2);
                let fifth = s.m.select(b, corner[1], p2, fourth);
                let sixth = s.m.select(b, corner[0], p2, p1);
                let sixth = s.m.select(b, corner[1], fourth, sixth);
                out.push([p0, p1, third, p0, fifth, sixth]);
            } else {
                let [a, c, d, e] =
                    strip_vertices([p0, p1, p2, fourth], corner, first_two, |k, x, y| {
                        s.m.select(b, k, x, y)
                    });
                out.push([a, c, d, e, p0, p0]);
            }
        }
        emitted.push(out);
    }

    // The rectangle's number: the triangle's, three vertices a rectangle.
    let mut number = None;
    if let Some(id) = primitive {
        let n = s.op(b, "primitiveID.i32", Attr::ReadNone, s.t.i32, 108, &[]);
        number = Some((id, n));
    }
    let stream = s.m.i8(0);
    let mut block = b;
    for vertex in 0..max_vertices as usize {
        if !vertex_order && vertex == 3 {
            block = s.m.new_block();
        }
        for (id, columns) in emitted.iter().enumerate() {
            let comp = s.outputs[id].comp;
            let name = match comp {
                9 => "storeOutput.f32",
                8 => "storeOutput.f16",
                2 | 3 => "storeOutput.i16",
                _ => "storeOutput.i32",
            };
            for (col, values) in columns.iter().enumerate() {
                let val = if comp == 8 {
                    let f16t = s.m.half();
                    s.m.cast(block, Cast::FpTrunc, values[vertex], f16t)
                } else {
                    values[vertex]
                };
                let args = [
                    s.m.i32(id as u32),
                    s.m.i32(0),
                    s.m.i8(col as u8),
                    val,
                ];
                s.op(block, name, Attr::NoUnwind, s.t.void, 5, &args);
            }
        }
        if let Some((id, n)) = number {
            let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(0), n];
            s.op(block, "storeOutput.i32", Attr::NoUnwind, s.t.void, 5, &args);
        }
        s.op(block, "emitStream", Attr::NoUnwind, s.t.void, 97, &[stream]);
        if vertex_order && vertex == 2 {
            s.op(block, "cutStream", Attr::NoUnwind, s.t.void, 98, &[stream]);
        }
    }
    if vertex_order {
        s.m.terminate(b, Term::Ret);
    } else {
        let end = s.m.new_block();
        s.m.terminate(b, Term::CondBr(is_rect, block, end));
        s.m.terminate(block, Term::Br(end));
        s.m.terminate(end, Term::Ret);
    }
    Ok(s.finish())
}

/// D3D orders a strip as (0, 1, 2), (1, 3, 2). Keep the same
/// diagonal and oriented triangles as the cut version for each corner.
fn strip_vertices<T: Copy, C: Copy>(
    [p0, p1, p2, fourth]: [T; 4],
    [c0, c1, c2]: [C; 3],
    first_two: C,
    mut select: impl FnMut(C, T, T) -> T,
) -> [T; 4] {
    let first = select(c2, p2, p0);
    let first = select(first_two, p1, first);
    let second = select(c2, p0, p1);
    let second = select(c1, p2, second);
    let second = select(c0, fourth, second);
    let third = select(c2, p1, p2);
    let third = select(first_two, p0, third);
    [first, second, third, select(c0, p2, fourth)]
}

/// Column `col` of input `id` at vertex `vertex` of the triangle.
fn load(s: &mut Shader, id: usize, col: u8, vertex: u32) -> V {
    let comp = s.inputs[id].comp;
    let (name, ty) = match comp {
        9 => ("loadInput.f32", s.t.f32),
        8 => ("loadInput.f16", s.m.half()),
        2 | 3 => ("loadInput.i16", s.m.int(16)),
        _ => ("loadInput.i32", s.t.i32),
    };
    let args = [
        s.m.i32(id as u32),
        s.m.i32(0),
        s.m.i8(col),
        s.m.i32(vertex),
    ];
    let entry = s.entry;
    let v = s.op(entry, name, Attr::ReadNone, ty, 4, &args);
    if comp == 8 {
        s.m.cast(entry, Cast::FpExt, v, s.t.f32)
    } else {
        v
    }
}

/// Two floats are equal.
fn same(s: &mut Shader, a: V, b: V) -> V {
    let entry = s.entry;
    s.m.cmp(entry, pred::OEQ, a, b)
}

fn both(s: &mut Shader, a: V, b: V) -> V {
    let entry = s.entry;
    s.m.bin(entry, Bin::And, a, b)
}

fn either(s: &mut Shader, a: V, b: V) -> V {
    let entry = s.entry;
    s.m.bin(entry, Bin::Or, a, b)
}

fn not(s: &mut Shader, a: V) -> V {
    let (entry, on) = (s.entry, s.m.bool(true));
    s.m.bin(entry, Bin::Xor, a, on)
}


/// Detects rectangle corner orientation in block `b` from the three vertices'
/// clip-space `(x, y, w)` coordinates (exact `rect_list_gs` semantics).
/// Returns `(corner[0..3], is_rect)`.
fn detect_corners_in(
    s: &mut Shader,
    b: usize,
    x: [V; 3],
    y: [V; 3],
    w: [V; 3],
) -> ([V; 3], V) {
    let same_b = |s: &mut Shader, a: V, c: V| s.m.cmp(b, pred::OEQ, a, c);
    let both_b = |s: &mut Shader, a: V, c: V| s.m.bin(b, Bin::And, a, c);
    let either_b = |s: &mut Shader, a: V, c: V| s.m.bin(b, Bin::Or, a, c);
    let not_b = |s: &mut Shader, a: V| {
        let on = s.m.bool(true);
        s.m.bin(b, Bin::Xor, a, on)
    };
    let zero = s.m.f32(0);
    let mut plain = s.m.cmp(b, pred::OGT, w[0], zero);
    for &other in &w[1..] {
        let one_w = same_b(s, other, w[0]);
        plain = both_b(s, plain, one_w);
    }
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let (same_x, same_y) = (same_b(s, x[i], x[j]), same_b(s, y[i], y[j]));
        let together = both_b(s, same_x, same_y);
        let apart = not_b(s, together);
        plain = both_b(s, plain, apart);
    }
    let mut corner = [s.m.bool(false); 3];
    for i in 0..3 {
        let (a, c) = ((i + 1) % 3, (i + 2) % 3);
        let (xa, yc) = (same_b(s, x[i], x[a]), same_b(s, y[i], y[c]));
        let (xc, ya) = (same_b(s, x[i], x[c]), same_b(s, y[i], y[a]));
        let (one, other) = (both_b(s, xa, yc), both_b(s, xc, ya));
        let shares = either_b(s, one, other);
        let mut here = both_b(s, shares, plain);
        for &found in &corner[..i] {
            let earlier = not_b(s, found);
            here = both_b(s, here, earlier);
        }
        corner[i] = here;
    }
    let first_two = either_b(s, corner[0], corner[1]);
    let is_rect = either_b(s, first_two, corner[2]);
    (corner, is_rect)
}

/// Linearly continues float attribute `[p0, p1, p2]` into the 4th rectangle
/// corner `a + b - corner` (exact `rect_list_gs` semantics).
fn fourth_float_in(s: &mut Shader, b: usize, [p0, p1, p2]: [V; 3], corner: [V; 3]) -> V {
    let mut fourth = p0;
    for (k, (a, c, at)) in [(p1, p2, p0), (p2, p0, p1), (p0, p1, p2)]
        .into_iter()
        .enumerate()
    {
        let sum = s.m.bin(b, Bin::Add, a, c);
        let opposite = s.m.bin(b, Bin::Sub, sum, at);
        fourth = s.m.select(b, corner[k], opposite, fourth);
    }
    fourth
}

fn output_ty(s: &mut Shader, comp: u8) -> Ty {
    match comp {
        9 => s.t.f32,
        8 => s.m.half(),
        2 | 3 => s.m.int(16),
        _ => s.t.i32,
    }
}

fn typed_zero(s: &mut Shader, comp: u8) -> V {
    match comp {
        9 => s.m.f32(0),
        8 => s.m.f16(0),
        2 | 3 => s.m.i16(0),
        _ => s.m.i32(0),
    }
}

/// Canonicalized VS body ready to be wrapped as either `rect_list_ms` or
/// `rect_expand_vs`.
struct CanonicalVs {
    body_entry: usize,
    vs_done: usize,
    body_blocks: Vec<usize>,
    position: usize,
    vid_loads: Vec<V>,
    iid_loads: Vec<V>,
    /// Output SSA values at `vs_done`, indexed `[elem_id][col]`.
    outputs: Vec<Vec<V>>,
}

/// Validates and canonicalizes a lowered VS `Shader` in-place:
/// - splits entry block (`0`) out so block `0` is empty for the new prologue;
/// - redirects every reachable `Term::Ret` to a single `vs_done` block;
/// - strips `storeOutput` instructions and reconstructs exact SSA output values
///   at `vs_done` via memoized Braun-style Phi insertion;
/// - collects all `loadInput` instructions for `SV_VertexID` / `SV_InstanceID`.
fn canonicalize_vs(
    s: &mut Shader,
    ps: &PsRectInfo,
    mode: RectTransform,
) -> Result<CanonicalVs, ShaderError> {
    let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
    let position = check_signatures_eligible(&s.inputs, &s.outputs, ps, mode)?;
    if s.pixel || s.mesh.is_some() || s.geometry.is_some() || s.threads.is_some() {
        return Err(unsupported("zero-GS rect: input shader is not a vertex shader"));
    }

    if mode == RectTransform::ExpandTriangles {
        let stores = s.m.store_provenance();
        if stores.store_flags != 0 {
            return Err(unsupported("zero-GS rect expand-vs: vertex shader performs UAV/memory writes"));
        }
    }

    // Build flat output slot table: `(elem_id, col)` -> `slot`.
    let mut slot_of: FxHashMap<(usize, u8), usize> = FxHashMap::default();
    let mut slot_meta: Vec<(usize, u8, u8)> = Vec::new();
    for (id, e) in s.outputs.iter().enumerate() {
        for col in 0..e.cols {
            let slot = slot_meta.len();
            slot_of.insert((id, col), slot);
            slot_meta.push((id, col, e.comp));
        }
    }

    let body_entry = s.m.split_entry();
    let reachable = s.m.reachable_blocks(body_entry);
    let reach_set: FxHashSet<usize> = reachable.iter().copied().collect();

    let mut vid_loads: Vec<V> = Vec::new();
    let mut iid_loads: Vec<V> = Vec::new();
    let mut last_write: FxHashMap<(usize, usize), V> = FxHashMap::default();
    let mut to_remove: FxHashMap<usize, FxHashSet<u32>> = FxHashMap::default();
    let mut written_slots: Vec<bool> = vec![false; slot_meta.len()];

    for &b in &reachable {
        let body: Vec<u32> = s.m.block_body(b).to_vec();
        for id in body {
            let Some((callee, args, ret_ty)) = s.m.inst_call(id) else {
                continue;
            };
            let short = callee.strip_prefix("dx.op.").unwrap_or(callee);
            let base = short.split('.').next().unwrap_or(short);
            if matches!(
                base,
                "barrier"
                    | "waveIsFirstLane"
                    | "waveGetLaneIndex"
                    | "waveGetLaneCount"
                    | "waveAnyTrue"
                    | "waveAllTrue"
                    | "waveActiveAllEqual"
                    | "waveActiveBallot"
                    | "waveReadLaneAt"
                    | "waveActiveOp"
                    | "waveActiveBit"
                    | "wavePrefixOp"
                    | "quadReadLaneAt"
                    | "quadOp"
                    | "quadVote"
                    | "waveAllBitCount"
                    | "wavePrefixBitCount"
                    | "waveMatch"
                    | "waveMultiPrefixOp"
                    | "waveMultiPrefixBitCount"
            ) {
                return Err(unsupported("zero-GS rect: vertex shader uses wave/quad/barrier op"));
            }
            if base == "loadInput" {
                let Some(sig_id) = args.get(1).and_then(|&v| s.m.int_value(v)).map(|v| v as usize)
                else {
                    return Err(unsupported("zero-GS rect: dynamic loadInput signature id"));
                };
                let row_ok = args.get(2).and_then(|&v| s.m.int_value(v)) == Some(0);
                let col_ok = args.get(3).and_then(|&v| s.m.int_value(v)) == Some(0);
                let Some(elem) = s.inputs.get(sig_id) else {
                    return Err(unsupported("zero-GS rect: out-of-range loadInput signature id"));
                };
                if !row_ok || !col_ok || ret_ty != s.t.i32 {
                    return Err(unsupported("zero-GS rect: unsupported loadInput row/col/type"));
                }
                match elem.kind {
                    1 => vid_loads.push(V::Inst(id)),
                    2 => iid_loads.push(V::Inst(id)),
                    _ => {
                        return Err(unsupported(
                            "zero-GS rect: vertex shader loads non-system-value IA input",
                        ));
                    }
                }
                to_remove.entry(b).or_default().insert(id);
            } else if base == "storeOutput" {
                let Some(sig_id) = args.get(1).and_then(|&v| s.m.int_value(v)).map(|v| v as usize)
                else {
                    return Err(unsupported("zero-GS rect: dynamic storeOutput signature id"));
                };
                let row_ok = args.get(2).and_then(|&v| s.m.int_value(v)) == Some(0);
                let Some(col) = args.get(3).and_then(|&v| s.m.int_value(v)).map(|v| v as u8) else {
                    return Err(unsupported("zero-GS rect: dynamic storeOutput column"));
                };
                let Some(&val) = args.get(4) else {
                    return Err(unsupported("zero-GS rect: malformed storeOutput"));
                };
                if !row_ok {
                    return Err(unsupported("zero-GS rect: non-zero storeOutput row"));
                }
                let Some(&slot) = slot_of.get(&(sig_id, col)) else {
                    return Err(unsupported("zero-GS rect: out-of-range storeOutput element/col"));
                };
                let expected = output_ty(s, slot_meta[slot].2);
                if s.m.type_of(val) != expected {
                    return Err(unsupported("zero-GS rect: unexpected storeOutput value type"));
                }
                last_write.insert((b, slot), val);
                written_slots[slot] = true;
                to_remove.entry(b).or_default().insert(id);
            }
        }
    }

    // Require all 4 SV_Position components to be written somewhere.
    for col in 0..4u8 {
        let slot = slot_of[&(position, col)];
        if !written_slots[slot] {
            return Err(unsupported("zero-GS rect: SV_Position component never written"));
        }
    }

    // Remove loadInput & storeOutput instructions from VS blocks.
    for (b, ids) in &to_remove {
        s.m.remove_body_insts(*b, |id| ids.contains(&id));
    }

    // Redirect every reachable `Term::Ret` to a single unified `vs_done` block.
    let vs_done = s.m.new_block();
    let mut ret_preds: Vec<usize> = Vec::new();
    for &b in &reachable {
        if matches!(s.m.term(b), Some(Term::Ret)) {
            s.m.terminate(b, Term::Br(vs_done));
            ret_preds.push(b);
        }
    }
    if ret_preds.is_empty() {
        return Err(unsupported("zero-GS rect: vertex shader has no reachable return"));
    }

    // Build predecessor lists over `reachable` + `vs_done`.
    let mut body_blocks = reachable;
    body_blocks.push(vs_done);
    let mut preds: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    for &b in &body_blocks {
        preds.entry(b).or_default();
    }
    for &b in &body_blocks {
        if b == vs_done {
            continue;
        }
        for succ in s.m.block_succs(b) {
            if succ == vs_done || reach_set.contains(&succ) {
                preds.entry(succ).or_default().push(b);
            }
        }
    }
    // Deduplicate predecessor lists while preserving deterministic order (e.g.
    // CondBr(c, x, x) has duplicate successor `x`; LLVM Phis still expect one
    // entry per CFG edge, so keep edge multiplicity intact — DO NOT dedup!).

    // Reconstruct exact SSA output values at `vs_done` for every `(elem, col)`.
    let mut entry_memo: FxHashMap<(usize, usize), V> = FxHashMap::default();
    #[allow(clippy::too_many_arguments)]
    fn resolve_exit(
        s: &mut Shader,
        b: usize,
        slot: usize,
        comp: u8,
        is_pos: bool,
        body_entry: usize,
        last_write: &FxHashMap<(usize, usize), V>,
        preds: &FxHashMap<usize, Vec<usize>>,
        entry_memo: &mut FxHashMap<(usize, usize), V>,
    ) -> Result<V, ShaderError> {
        if let Some(&v) = last_write.get(&(b, slot)) {
            return Ok(v);
        }
        resolve_entry(
            s, b, slot, comp, is_pos, body_entry, last_write, preds, entry_memo,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_entry(
        s: &mut Shader,
        b: usize,
        slot: usize,
        comp: u8,
        is_pos: bool,
        body_entry: usize,
        last_write: &FxHashMap<(usize, usize), V>,
        preds: &FxHashMap<usize, Vec<usize>>,
        entry_memo: &mut FxHashMap<(usize, usize), V>,
    ) -> Result<V, ShaderError> {
        if let Some(&v) = entry_memo.get(&(b, slot)) {
            return Ok(v);
        }
        if b == body_entry {
            if is_pos {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "zero-GS rect: SV_Position not written on all paths",
                });
            }
            let z = typed_zero(s, comp);
            entry_memo.insert((b, slot), z);
            return Ok(z);
        }
        let ps = preds.get(&b).map(Vec::as_slice).unwrap_or(&[]);
        if ps.is_empty() {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "zero-GS rect: unreachable block during SSA output capture",
            });
        }
        if ps.len() == 1 {
            let v = resolve_exit(
                s, ps[0], slot, comp, is_pos, body_entry, last_write, preds, entry_memo,
            )?;
            entry_memo.insert((b, slot), v);
            return Ok(v);
        }
        let ty = output_ty(s, comp);
        let phi = s.m.phi(b, ty);
        entry_memo.insert((b, slot), phi);
        let mut incoming = Vec::with_capacity(ps.len());
        for &p in ps {
            let v = resolve_exit(
                s, p, slot, comp, is_pos, body_entry, last_write, preds, entry_memo,
            )?;
            incoming.push((v, p));
        }
        s.m.set_phi(phi, incoming);
        Ok(phi)
    }

    let out_specs: Vec<(u8, u8)> = s.outputs.iter().map(|e| (e.cols, e.comp)).collect();
    let mut outputs: Vec<Vec<V>> = Vec::with_capacity(out_specs.len());
    for (elem_id, (ncols, comp)) in out_specs.into_iter().enumerate() {
        let mut cols = Vec::with_capacity(usize::from(ncols));
        for col in 0..ncols {
            let slot = slot_of[&(elem_id, col)];
            let v = if written_slots[slot] {
                resolve_entry(
                    s,
                    vs_done,
                    slot,
                    comp,
                    elem_id == position,
                    body_entry,
                    &last_write,
                    &preds,
                    &mut entry_memo,
                )?
            } else {
                typed_zero(s, comp)
            };
            cols.push(v);
        }
        outputs.push(cols);
    }

    Ok(CanonicalVs {
        body_entry,
        vs_done,
        body_blocks,
        position,
        vid_loads,
        iid_loads,
        outputs,
    })
}

/// Transforms a lowered zero-IA `TOPO(19)` vertex `Shader` in-place into either
/// a pure-native `ms_6_6` (`RectTransform::MeshShader`) or `vs_6_6`
/// (`RectTransform::ExpandTriangles`) rectangle shader.
pub(crate) fn transform_vs_to_rect(
    s: &mut Shader,
    ps: &PsRectInfo,
    mode: RectTransform,
) -> Result<(), ShaderError> {
    let vs = canonicalize_vs(s, ps, mode)?;
    match mode {
        RectTransform::MeshShader => build_rect_list_ms(s, ps, vs),
        RectTransform::ExpandTriangles => build_rect_expand_vs(s, ps, vs),
    }
}

/// Option A (Primary): Pure-native `rect_list_ms` (`ms_6_6`, `[32, 1, 1]`, `10`
/// rects/group -> `<=40` verts, `<=20` tris, `WaveReadLaneAt` +
/// `SetMeshOutputCounts` pre-raster NaN/culled-tile compaction).
fn build_rect_list_ms(
    s: &mut Shader,
    ps: &PsRectInfo,
    mut vs: CanonicalVs,
) -> Result<(), ShaderError> {
    let ms_entry = s.entry; // block 0
    let vs_merge = s.m.new_block();
    let gather_blk = s.m.new_block();
    let emit_live_blk = s.m.new_block();
    let emit_rect_blk = s.m.new_block();
    let ms_ret = s.m.new_block();

    // --- Prologue (block 0): lane/group mapping + bounds check ---
    let i32t = s.t.i32;
    let f32t = s.t.f32;
    let lane = s.op(ms_entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
    let c0 = s.m.i32(0);
    let c1 = s.m.i32(1);
    let c2 = s.m.i32(2);
    let c3 = s.m.i32(3);
    let c4 = s.m.i32(4);
    let c9 = s.m.i32(9);
    let c10 = s.m.i32(10);
    let c30 = s.m.i32(30);
    let c65535 = s.m.i32(RECT_MS_MAX_GROUPS_X);
    let gx = s.op(ms_entry, "groupId.i32", Attr::ReadNone, i32t, 94, &[c0]);
    let gy = s.op(ms_entry, "groupId.i32", Attr::ReadNone, i32t, 94, &[c1]);
    let gz = s.op(ms_entry, "groupId.i32", Attr::ReadNone, i32t, 94, &[c2]);

    let rect_cb = s.rect_draw_cbv_handle();
    let draw_row = s.op(
        ms_entry,
        "cbufferLoadLegacy.i32",
        Attr::ReadOnly,
        s.t.cbuf_ret,
        59,
        &[rect_cb, c0],
    );
    let total_rects = s.m.extract(ms_entry, draw_row, 0);
    let base_rect = s.m.extract(ms_entry, draw_row, 1);
    let inst_word = s.m.extract(ms_entry, draw_row, 2);
    let total_instances = s.m.extract(ms_entry, draw_row, 3);

    // Bit 31 of word 2 selects high-instance Z-fold mode (iid = gz * 65535 + gy,
    // group_id = gx) for indirect draws with icount > 65535; normal mode uses
    // group_id = gz * 65535 + gx and iid = (word2 & 0x7fff_ffff) + gy.
    let c_sign_bit = s.m.i32(0x8000_0000);
    let c_inst_mask = s.m.i32(0x7fff_ffff);
    let inst_z_bits = s.m.bin(ms_entry, Bin::And, inst_word, c_sign_bit);
    let inst_z_mode = s.m.cmp(ms_entry, pred::NE, inst_z_bits, c0);
    let base_instance = s.m.bin(ms_entry, Bin::And, inst_word, c_inst_mask);

    let gz_mul = s.m.bin(ms_entry, Bin::Mul, gz, c65535);
    let group_id_z = s.m.bin(ms_entry, Bin::Add, gz_mul, gx);
    let group_id = s.m.select(ms_entry, inst_z_mode, gx, group_id_z);
    let group_rect_base = s.m.bin(ms_entry, Bin::Mul, group_id, c10);

    let iid_z = s.m.bin(ms_entry, Bin::Add, gz_mul, gy);
    let iid_rel = s.m.select(ms_entry, inst_z_mode, iid_z, gy);
    let iid = s.m.bin(ms_entry, Bin::Add, base_instance, iid_rel);
    let inst_lt_total = s.m.cmp(ms_entry, pred::IULT, iid, total_instances);

    let local_rect = s.m.bin(ms_entry, Bin::UDiv, lane, c3);
    let local_rect_x3 = s.m.bin(ms_entry, Bin::Mul, local_rect, c3);
    let local_vert = s.m.bin(ms_entry, Bin::Sub, lane, local_rect_x3);
    let rect_idx = s.m.bin(ms_entry, Bin::Add, group_rect_base, local_rect);
    let lane_lt_30 = s.m.cmp(ms_entry, pred::IULT, lane, c30);
    let rect_lt_total = s.m.cmp(ms_entry, pred::IULT, rect_idx, total_rects);
    let lane_rect_ok = s.m.bin(ms_entry, Bin::And, lane_lt_30, rect_lt_total);
    let in_bounds = s.m.bin(ms_entry, Bin::And, lane_rect_ok, inst_lt_total);

    let abs_rect_idx = s.m.bin(ms_entry, Bin::Add, base_rect, rect_idx);
    let rect_x3 = s.m.bin(ms_entry, Bin::Mul, abs_rect_idx, c3);
    let vid = s.m.bin(ms_entry, Bin::Add, rect_x3, local_vert);

    for &old in &vs.vid_loads {
        s.m.replace_uses(old, vid);
        for cols in &mut vs.outputs {
            for v in cols {
                if *v == old {
                    *v = vid;
                }
            }
        }
    }
    for &old in &vs.iid_loads {
        s.m.replace_uses(old, iid);
        for cols in &mut vs.outputs {
            for v in cols {
                if *v == old {
                    *v = iid;
                }
            }
        }
    }

    s.m.terminate(ms_entry, Term::CondBr(in_bounds, vs.body_entry, vs_merge));
    s.m.terminate(vs.vs_done, Term::Br(vs_merge));

    // --- vs_merge (ALL 32 lanes reconverged!): Phi outputs + position shuffle + culling ---
    let mut merged: Vec<Vec<V>> = Vec::with_capacity(s.outputs.len());
    for (elem_id, cols) in vs.outputs.iter().enumerate() {
        let comp = s.outputs[elem_id].comp;
        let ty = output_ty(s, comp);
        let z = typed_zero(s, comp);
        let mut mcols = Vec::with_capacity(cols.len());
        for &vs_val in cols {
            let phi = s.m.phi(vs_merge, ty);
            s.m.set_phi(phi, vec![(vs_val, vs.vs_done), (z, ms_entry)]);
            mcols.push(phi);
        }
        merged.push(mcols);
    }

    let lane_lt_10 = s.m.cmp(vs_merge, pred::IULT, lane, c10);
    let r_clamped = s.m.select(vs_merge, lane_lt_10, lane, c9);
    let l0 = s.m.bin(vs_merge, Bin::Mul, r_clamped, c3);
    let l1 = s.m.bin(vs_merge, Bin::Add, l0, c1);
    let l2 = s.m.bin(vs_merge, Bin::Add, l0, c2);
    let src_lanes = [l0, l1, l2];

    let out_rel_rect = s.m.bin(vs_merge, Bin::Add, group_rect_base, lane);
    let out_lt_total = s.m.cmp(vs_merge, pred::IULT, out_rel_rect, total_rects);
    let out_lane_rect = s.m.bin(vs_merge, Bin::And, lane_lt_10, out_lt_total);
    let rect_valid = s.m.bin(vs_merge, Bin::And, out_lane_rect, inst_lt_total);
    let out_rect_idx = s.m.bin(vs_merge, Bin::Add, base_rect, out_rel_rect);

    // Gather SV_Position [col][k=0..3] via WaveReadLaneAt.f32 (all 32 lanes active).
    let mut pos = [[c0; 3]; 4];
    for col in 0..4 {
        let val = merged[vs.position][col];
        for k in 0..3 {
            pos[col][k] = s.op(
                vs_merge,
                "waveReadLaneAt.f32",
                Attr::NoUnwind,
                f32t,
                117,
                &[val, src_lanes[k]],
            );
        }
    }

    // Pre-raster culling: drop any rect with NaN in SV_Position or all-3 w <= 0.
    let uno0 = s.m.cmp(vs_merge, pred::UNO, pos[0][0], pos[0][1]);
    let uno1 = s.m.cmp(vs_merge, pred::UNO, pos[0][2], pos[1][0]);
    let uno2 = s.m.cmp(vs_merge, pred::UNO, pos[1][1], pos[1][2]);
    let uno3 = s.m.cmp(vs_merge, pred::UNO, pos[2][0], pos[2][1]);
    let uno4 = s.m.cmp(vs_merge, pred::UNO, pos[2][2], pos[3][0]);
    let uno5 = s.m.cmp(vs_merge, pred::UNO, pos[3][1], pos[3][2]);
    let any_nan_a = s.m.bin(vs_merge, Bin::Or, uno0, uno1);
    let any_nan_b = s.m.bin(vs_merge, Bin::Or, uno2, uno3);
    let any_nan_c = s.m.bin(vs_merge, Bin::Or, uno4, uno5);
    let any_nan_ab = s.m.bin(vs_merge, Bin::Or, any_nan_a, any_nan_b);
    let any_nan = s.m.bin(vs_merge, Bin::Or, any_nan_ab, any_nan_c);

    let fzero = s.m.f32(0);
    let w0_le = s.m.cmp(vs_merge, pred::OLE, pos[3][0], fzero);
    let w1_le = s.m.cmp(vs_merge, pred::OLE, pos[3][1], fzero);
    let w2_le = s.m.cmp(vs_merge, pred::OLE, pos[3][2], fzero);
    let w01_le = s.m.bin(vs_merge, Bin::And, w0_le, w1_le);
    let all_w_le = s.m.bin(vs_merge, Bin::And, w01_le, w2_le);

    let culled = s.m.bin(vs_merge, Bin::Or, any_nan, all_w_le);
    let btrue = s.m.bool(true);
    let not_culled = s.m.bin(vs_merge, Bin::Xor, culled, btrue);
    let is_live = s.m.bin(vs_merge, Bin::And, rect_valid, not_culled);

    // Exact rect_list_gs corner detection.
    let (corner, raw_is_rect) = detect_corners_in(s, vs_merge, pos[0], pos[1], pos[3]);
    let is_rect = s.m.bin(vs_merge, Bin::And, is_live, raw_is_rect);
    let corner_live = [
        s.m.bin(vs_merge, Bin::And, corner[0], is_rect),
        s.m.bin(vs_merge, Bin::And, corner[1], is_rect),
        s.m.bin(vs_merge, Bin::And, corner[2], is_rect),
    ];

    // Wave compaction (0 LDS, 0 barriers) -> SetMeshOutputCounts(total_verts, total_prims).
    let v_if_live = s.m.select(vs_merge, is_rect, c4, c3);
    let v_need = s.m.select(vs_merge, is_live, v_if_live, c0);
    let p_if_live = s.m.select(vs_merge, is_rect, c2, c1);
    let p_need = s.m.select(vs_merge, is_live, p_if_live, c0);

    let op_sum = s.m.i8(0);
    let sop_unsigned = s.m.i8(1);
    let total_verts = s.op(
        vs_merge,
        "waveActiveOp.i32",
        Attr::NoUnwind,
        i32t,
        119,
        &[v_need, op_sum, sop_unsigned],
    );
    let total_prims = s.op(
        vs_merge,
        "waveActiveOp.i32",
        Attr::NoUnwind,
        i32t,
        119,
        &[p_need, op_sum, sop_unsigned],
    );
    let v_base = s.op(
        vs_merge,
        "wavePrefixOp.i32",
        Attr::NoUnwind,
        i32t,
        121,
        &[v_need, op_sum, sop_unsigned],
    );
    let p_base = s.op(
        vs_merge,
        "wavePrefixOp.i32",
        Attr::NoUnwind,
        i32t,
        121,
        &[p_need, op_sum, sop_unsigned],
    );
    let void = s.t.void;
    s.op(
        vs_merge,
        "setMeshOutputCounts",
        Attr::NoUnwind,
        void,
        168,
        &[total_verts, total_prims],
    );

    // Uniform early exit when all 10 rects in this wave were culled!
    let has_any = s.m.cmp(vs_merge, pred::NE, total_prims, c0);
    s.m.terminate(vs_merge, Term::CondBr(has_any, gather_blk, ms_ret));

    // --- gather_blk (UNIFORM — all 32 lanes active): WaveReadLaneAt non-position outputs ---
    enum GatheredAttr {
        /// Flat (integer or `nointerpolation`): only `p0` is needed (in native store type).
        Flat(V),
        /// Smooth float (`f32`, or `f16` promoted to `f32`): `[p0, p1, p2]`.
        SmoothFloat([V; 3]),
    }
    let mut gathered: Vec<Vec<GatheredAttr>> = Vec::with_capacity(s.outputs.len());
    for (elem_id, mcols) in merged.iter().enumerate() {
        if elem_id == vs.position {
            gathered.push(pos.iter().map(|&p| GatheredAttr::SmoothFloat(p)).collect());
            continue;
        }
        let elem = &s.outputs[elem_id];
        let comp = elem.comp;
        let flat = ps.is_flat(elem);
        let mut gcols = Vec::with_capacity(mcols.len());
        for &val in mcols {
            if flat {
                let p0 = match comp {
                    9 => s.op(
                        gather_blk,
                        "waveReadLaneAt.f32",
                        Attr::NoUnwind,
                        f32t,
                        117,
                        &[val, l0],
                    ),
                    8 => {
                        let i16t = s.m.int(16);
                        let f16t = s.m.half();
                        let as_i16 = s.m.cast(gather_blk, Cast::Bitcast, val, i16t);
                        let as_i32 = s.m.cast(gather_blk, Cast::ZExt, as_i16, i32t);
                        let read = s.op(
                            gather_blk,
                            "waveReadLaneAt.i32",
                            Attr::NoUnwind,
                            i32t,
                            117,
                            &[as_i32, l0],
                        );
                        let tr = s.m.cast(gather_blk, Cast::Trunc, read, i16t);
                        s.m.cast(gather_blk, Cast::Bitcast, tr, f16t)
                    }
                    2 | 3 => {
                        let i16t = s.m.int(16);
                        let as_i32 = s.m.cast(gather_blk, Cast::ZExt, val, i32t);
                        let read = s.op(
                            gather_blk,
                            "waveReadLaneAt.i32",
                            Attr::NoUnwind,
                            i32t,
                            117,
                            &[as_i32, l0],
                        );
                        s.m.cast(gather_blk, Cast::Trunc, read, i16t)
                    }
                    _ => s.op(
                        gather_blk,
                        "waveReadLaneAt.i32",
                        Attr::NoUnwind,
                        i32t,
                        117,
                        &[val, l0],
                    ),
                };
                gcols.push(GatheredAttr::Flat(p0));
            } else {
                let val_f32 = if comp == 8 {
                    s.m.cast(gather_blk, Cast::FpExt, val, f32t)
                } else {
                    val
                };
                let mut triple = [c0; 3];
                for k in 0..3 {
                    triple[k] = s.op(
                        gather_blk,
                        "waveReadLaneAt.f32",
                        Attr::NoUnwind,
                        f32t,
                        117,
                        &[val_f32, src_lanes[k]],
                    );
                }
                gcols.push(GatheredAttr::SmoothFloat(triple));
            }
        }
        gathered.push(gcols);
    }
    s.m.terminate(gather_blk, Term::CondBr(is_live, emit_live_blk, ms_ret));

    // --- emit_live_blk: emit v0..v2 + Tri 0 ---
    let v0 = v_base;
    let v1 = s.m.bin(emit_live_blk, Bin::Add, v_base, c1);
    let v2 = s.m.bin(emit_live_blk, Bin::Add, v_base, c2);
    let v3 = s.m.bin(emit_live_blk, Bin::Add, v_base, c3);
    let v_indices = [v0, v1, v2];

    let store_vert = |s: &mut Shader, blk: usize, elem_id: usize, col: u8, comp: u8, val: V, vidx: V| {
        let (name, store_val) = match comp {
            9 => ("storeVertexOutput.f32", val),
            8 => {
                let f16t = s.m.half();
                let v = if s.m.type_of(val) == s.t.f32 {
                    s.m.cast(blk, Cast::FpTrunc, val, f16t)
                } else {
                    val
                };
                ("storeVertexOutput.f16", v)
            }
            2 | 3 => ("storeVertexOutput.i16", val),
            _ => ("storeVertexOutput.i32", val),
        };
        let args = [s.m.i32(elem_id as u32), s.m.i32(0), s.m.i8(col), store_val, vidx];
        s.op(blk, name, Attr::NoUnwind, s.t.void, 171, &args);
    };

    for (elem_id, gcols) in gathered.iter().enumerate() {
        let comp = s.outputs[elem_id].comp;
        for (col, attr) in gcols.iter().enumerate() {
            let col_u8 = col as u8;
            match *attr {
                GatheredAttr::Flat(p0) => {
                    for &vidx in &v_indices {
                        store_vert(s, emit_live_blk, elem_id, col_u8, comp, p0, vidx);
                    }
                }
                GatheredAttr::SmoothFloat(triple) => {
                    for k in 0..3 {
                        store_vert(s, emit_live_blk, elem_id, col_u8, comp, triple[k], v_indices[k]);
                    }
                }
            }
        }
    }

    // Tri 0: corner[0] -> (v0, v1, v3); corner[1] / corner[2] / !is_rect -> (v0, v1, v2).
    let t0_i2 = s.m.select(emit_live_blk, corner_live[0], v3, v2);
    s.op(
        emit_live_blk,
        "emitIndices",
        Attr::NoUnwind,
        void,
        169,
        &[p_base, v0, v1, t0_i2],
    );
    if ps.wants_prim_id {
        let zero8 = s.m.i8(0);
        s.op(
            emit_live_blk,
            "storePrimitiveOutput.i32",
            Attr::NoUnwind,
            void,
            172,
            &[c0, c0, zero8, out_rect_idx, p_base],
        );
    }
    s.m.terminate(emit_live_blk, Term::CondBr(is_rect, emit_rect_blk, ms_ret));

    // --- emit_rect_blk: emit v3 + Tri 1 ---
    for (elem_id, gcols) in gathered.iter().enumerate() {
        let comp = s.outputs[elem_id].comp;
        for (col, attr) in gcols.iter().enumerate() {
            let col_u8 = col as u8;
            let val3 = match *attr {
                GatheredAttr::Flat(p0) => p0,
                GatheredAttr::SmoothFloat(triple) => {
                    fourth_float_in(s, emit_rect_blk, triple, corner_live)
                }
            };
            store_vert(s, emit_rect_blk, elem_id, col_u8, comp, val3, v3);
        }
    }
    // Tri 1: corner[0] -> (v0, v3, v2); corner[1] -> (v0, v2, v3); corner[2] -> (v0, v3, v1).
    let p1 = s.m.bin(emit_rect_blk, Bin::Add, p_base, c1);
    let t1_i1 = s.m.select(emit_rect_blk, corner_live[1], v2, v3);
    let t1_i2_02 = s.m.select(emit_rect_blk, corner_live[0], v2, v1);
    let t1_i2 = s.m.select(emit_rect_blk, corner_live[1], v3, t1_i2_02);
    s.op(
        emit_rect_blk,
        "emitIndices",
        Attr::NoUnwind,
        void,
        169,
        &[p1, v0, t1_i1, t1_i2],
    );
    if ps.wants_prim_id {
        let zero8 = s.m.i8(0);
        s.op(
            emit_rect_blk,
            "storePrimitiveOutput.i32",
            Attr::NoUnwind,
            void,
            172,
            &[c0, c0, zero8, out_rect_idx, p1],
        );
    }
    s.m.terminate(emit_rect_blk, Term::Br(ms_ret));
    s.m.terminate(ms_ret, Term::Ret);

    // --- Finalize MS signatures and metadata ---
    s.inputs.clear();
    for e in &mut s.outputs {
        e.usage = (1 << e.cols) - 1;
    }
    s.prims.clear();
    if ps.wants_prim_id {
        s.prims.push(SigElement {
            name: "SV_PrimitiveID".into(),
            index: 0,
            kind: 10,
            comp: 5,
            interp: 1,
            row: Some(0),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        });
    }
    s.threads = Some([32, 1, 1]);
    // SM 6.6 forbids `[WaveSize]` on mesh shaders; wave >= 32 is enforced by host eligibility.
    s.wave_size = None;
    s.mesh = Some(Mesh {
        max_vertices: 40,
        max_primitives: 20,
        topology: 2, // triangle
    });
    s.flags |= flags::WAVE_OPS;
    Ok(())
}

/// Option B (Companion / Fallback): Pure-native `rect_expand_vs` (`vs_6_6`,
/// `6`-vertex `TRIANGLELIST` expansion per rectangle).
fn build_rect_expand_vs(
    s: &mut Shader,
    ps: &PsRectInfo,
    mut vs: CanonicalVs,
) -> Result<(), ShaderError> {
    let vs_entry = s.entry; // block 0
    let i32t = s.t.i32;
    let f32t = s.t.f32;

    // Ensure SV_VertexID is declared in ISG1.
    let vid_sig_id = match s.inputs.iter().position(|e| e.kind == 1) {
        Some(id) => {
            s.inputs[id].usage |= 1;
            id
        }
        None => {
            let next_row = s
                .inputs
                .iter()
                .filter_map(|e| e.row.map(|r| r + 1))
                .max()
                .unwrap_or(0);
            s.inputs.push(SigElement {
                name: "SV_VertexID".into(),
                index: 0,
                kind: 1,
                comp: 5,
                interp: 0,
                row: Some(next_row),
                col: 0,
                cols: 1,
                usage: 1,
                half: false,
            });
            s.inputs.len() - 1
        }
    };
    let undef_i32 = s.m.undef(i32t);
    let vid_args = [s.m.i32(vid_sig_id as u32), s.m.i32(0), s.m.i8(0), undef_i32];
    let vid_out = s.op(
        vs_entry,
        "loadInput.i32",
        Attr::ReadNone,
        i32t,
        4,
        &vid_args,
    );

    // If the VS loaded SV_InstanceID, load it once in block 0 and share across all 3 copies.
    if !vs.iid_loads.is_empty() {
        let Some(iid_sig_id) = s.inputs.iter().position(|e| e.kind == 2) else {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "zero-GS rect expand-vs: missing SV_InstanceID input element",
            });
        };
        s.inputs[iid_sig_id].usage |= 1;
        let iid_args = [s.m.i32(iid_sig_id as u32), s.m.i32(0), s.m.i8(0), undef_i32];
        let iid = s.op(
            vs_entry,
            "loadInput.i32",
            Attr::ReadNone,
            i32t,
            4,
            &iid_args,
        );
        for &old in &vs.iid_loads {
            s.m.replace_uses(old, iid);
            for cols in &mut vs.outputs {
                for v in cols {
                    if *v == old {
                        *v = iid;
                    }
                }
            }
        }
    }

    let c1 = s.m.i32(1);
    let c2 = s.m.i32(2);
    let c3 = s.m.i32(3);
    let c4 = s.m.i32(4);
    let c5 = s.m.i32(5);
    let c6 = s.m.i32(6);
    let rect_id = s.m.bin(vs_entry, Bin::UDiv, vid_out, c6);
    let rect_x6 = s.m.bin(vs_entry, Bin::Mul, rect_id, c6);
    let slot = s.m.bin(vs_entry, Bin::Sub, vid_out, rect_x6);
    let base_vid = s.m.bin(vs_entry, Bin::Mul, rect_id, c3);
    let v0_id = base_vid;
    let v1_id = s.m.bin(vs_entry, Bin::Add, base_vid, c1);
    let v2_id = s.m.bin(vs_entry, Bin::Add, base_vid, c2);

    // Clone copies 1 and 2 BEFORE replacing vid_loads in copy 0 so `subst` sees original ids.
    let eval_done = s.m.new_block();
    let mut subst2: FxHashMap<V, V> = FxHashMap::default();
    let mut subst1: FxHashMap<V, V> = FxHashMap::default();
    for &old in &vs.vid_loads {
        subst1.insert(old, v1_id);
        subst2.insert(old, v2_id);
    }
    let (copy2_entry, map2) =
        s.m.clone_subgraph(&vs.body_blocks, vs.body_entry, vs.vs_done, eval_done, &subst2);
    let (copy1_entry, map1) =
        s.m.clone_subgraph(&vs.body_blocks, vs.body_entry, vs.vs_done, copy2_entry, &subst1);
    for &old in &vs.vid_loads {
        s.m.replace_uses(old, v0_id);
        for cols in &mut vs.outputs {
            for v in cols {
                if *v == old {
                    *v = v0_id;
                }
            }
        }
    }
    s.m.terminate(vs_entry, Term::Br(vs.body_entry));
    s.m.terminate(vs.vs_done, Term::Br(copy1_entry));

    // Resolve the 3 vertices' outputs in `eval_done`.
    let lookup = |map: &FxHashMap<V, V>, v: V| map.get(&v).copied().unwrap_or(v);
    let pos_x = [
        vs.outputs[vs.position][0],
        lookup(&map1, vs.outputs[vs.position][0]),
        lookup(&map2, vs.outputs[vs.position][0]),
    ];
    let pos_y = [
        vs.outputs[vs.position][1],
        lookup(&map1, vs.outputs[vs.position][1]),
        lookup(&map2, vs.outputs[vs.position][1]),
    ];
    let pos_w = [
        vs.outputs[vs.position][3],
        lookup(&map1, vs.outputs[vs.position][3]),
        lookup(&map2, vs.outputs[vs.position][3]),
    ];
    let (corner, is_rect) = detect_corners_in(s, eval_done, pos_x, pos_y, pos_w);

    let eq1 = s.m.cmp(eval_done, pred::EQ, slot, c1);
    let eq2 = s.m.cmp(eval_done, pred::EQ, slot, c2);
    let eq4 = s.m.cmp(eval_done, pred::EQ, slot, c4);
    let eq5 = s.m.cmp(eval_done, pred::EQ, slot, c5);

    for (elem_id, cols) in vs.outputs.iter().enumerate() {
        let elem = &s.outputs[elem_id];
        let comp = elem.comp;
        let flat = ps.is_flat(elem);
        for (col, &p0_raw) in cols.iter().enumerate() {
            let p1_raw = lookup(&map1, p0_raw);
            let p2_raw = lookup(&map2, p0_raw);
            let chosen = if flat {
                p0_raw
            } else {
                let (p0, p1, p2) = if comp == 8 {
                    (
                        s.m.cast(eval_done, Cast::FpExt, p0_raw, f32t),
                        s.m.cast(eval_done, Cast::FpExt, p1_raw, f32t),
                        s.m.cast(eval_done, Cast::FpExt, p2_raw, f32t),
                    )
                } else {
                    (p0_raw, p1_raw, p2_raw)
                };
                let fourth = fourth_float_in(s, eval_done, [p0, p1, p2], corner);
                // Tri 0: (v0, v1, third); Tri 1: (v0, fifth, sixth) when is_rect, else (v0, v0, v0).
                let third = s.m.select(eval_done, corner[0], fourth, p2);
                let fifth_rect = s.m.select(eval_done, corner[1], p2, fourth);
                let sixth_02 = s.m.select(eval_done, corner[0], p2, p1);
                let sixth_rect = s.m.select(eval_done, corner[1], fourth, sixth_02);
                let fifth = s.m.select(eval_done, is_rect, fifth_rect, p0);
                let sixth = s.m.select(eval_done, is_rect, sixth_rect, p0);
                // slot 0 and 3 both take p0!
                let v = s.m.select(eval_done, eq1, p1, p0);
                let v = s.m.select(eval_done, eq2, third, v);
                let v = s.m.select(eval_done, eq4, fifth, v);
                let v = s.m.select(eval_done, eq5, sixth, v);
                if comp == 8 {
                    let f16t = s.m.half();
                    s.m.cast(eval_done, Cast::FpTrunc, v, f16t)
                } else {
                    v
                }
            };
            let name = match comp {
                9 => "storeOutput.f32",
                8 => "storeOutput.f16",
                2 | 3 => "storeOutput.i16",
                _ => "storeOutput.i32",
            };
            let args = [s.m.i32(elem_id as u32), s.m.i32(0), s.m.i8(col as u8), chosen];
            s.op(eval_done, name, Attr::NoUnwind, s.t.void, 5, &args);
        }
    }
    s.m.terminate(eval_done, Term::Ret);

    for e in &mut s.outputs {
        e.usage = (1 << e.cols) - 1;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_keeps_the_same_faces_and_winding_for_each_corner() {
        let old = [
            [[0, 1, 3], [0, 3, 2]],
            [[0, 1, 2], [0, 2, 3]],
            [[0, 1, 2], [0, 3, 1]],
        ];
        let select = |condition, a, b| if condition { a } else { b };
        let face = |points: [[i32; 2]; 4], [i, j, k]: [usize; 3]| {
            let ([a, b], [c, d], [e, f]) = (points[i], points[j], points[k]);
            (c - a) * (f - b) - (d - b) * (e - a)
        };
        for k in 0..3 {
            let [a, b, c, d] =
                strip_vertices([0, 1, 2, 3], [k == 0, k == 1, k == 2], k != 2, select);
            let strip = [[a, b, c], [b, d, c]];
            for (strip_face, old_face) in strip.into_iter().zip(old[k]) {
                let [i, j, l] = old_face;
                assert!([[i, j, l], [j, l, i], [l, i, j]].contains(&strip_face));
            }
            for ccw in [false, true] {
                let mut points = [[0, 0]; 4];
                points[(k + 1) % 3] = [1, 0];
                points[(k + 2) % 3] = [0, 1];
                points[3] = [1, 1];
                if ccw {
                    for [_, y] in &mut points {
                        *y = -*y;
                    }
                }
                assert_eq!(
                    strip.map(|t| face(points, t)),
                    [if ccw { -1 } else { 1 }; 2]
                );
                let values = points.map(|[x, y]| 11 + 3 * x - 5 * y);
                assert_eq!(
                    strip.map(|t| t.map(|i| values[i]).iter().sum::<i32>()),
                    old[k].map(|t| t.map(|i| values[i]).iter().sum::<i32>())
                );
            }
        }
        let [a, b, c, _] = strip_vertices([0, 1, 2, 3], [false; 3], false, select);
        assert_eq!([a, b, c], [0, 1, 2]);
    }

    #[test]
    fn rectangle_geometry_declares_four_vertices_and_validates() {
        let position = SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        };
        let flat = SigElement {
            name: "COLOR".into(),
            index: 0,
            kind: 0,
            comp: 5,
            interp: 1,
            row: Some(1),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        };
        let mut validator = super::super::validator::Validator::default_path()
            .map(|path| super::super::validator::Validator::load(Some(&path)).unwrap());
        for (vertex_order, count) in [(false, 4u16), (true, 6)] {
            let mut shader =
                build(vec![position.clone(), flat.clone()], &[], vertex_order).unwrap();
            let container = Container::parse(&shader).unwrap();
            let psv = container.part(FourCC::PSV0).unwrap().data;
            assert_eq!(&psv[30..32], &count.to_le_bytes());
            if let Some(validator) = &mut validator {
                validator.validate(&mut shader).unwrap();
            }
        }
    }


    fn validate_dxil_bytes(
        validator: &mut Option<super::super::validator::Validator>,
        dxil: &mut Vec<u8>,
        label: &str,
    ) {
        if let Some(v) = validator {
            v.validate(dxil)
                .unwrap_or_else(|e| panic!("{label}: dxil.dll validation failed: {e}"));
            return;
        }
        #[cfg(unix)]
        {
            let dxv = std::path::Path::new("./fixtures/tools/dxc/bin/dxv");
            if dxv.is_file() {
                use std::sync::atomic::{AtomicU64, Ordering};
                static SEQ: AtomicU64 = AtomicU64::new(0);
                let tmp = std::env::temp_dir().join(format!(
                    "larp_rect_dxv_{}_{}.dxil",
                    std::process::id(),
                    SEQ.fetch_add(1, Ordering::Relaxed)
                ));
                std::fs::write(&tmp, &*dxil).unwrap();
                let out = std::process::Command::new(dxv)
                    .arg(&tmp)
                    .env("LD_LIBRARY_PATH", "./fixtures/tools/dxc/lib")
                    .output()
                    .unwrap();
                let _ = std::fs::remove_file(&tmp);
                assert!(
                    out.status.success(),
                    "{label}: dxv failed:\nstdout: {}\nstderr: {}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr),
                );
            }
        }
    }

    fn make_synthetic_vs(with_ia_vb: bool, with_extra_attrs: bool, multi_block: bool) -> Shader {
        let mut s = Shader::new(false);
        let vid = SigElement {
            name: "SV_VertexID".into(),
            index: 0,
            kind: 1,
            comp: 5,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        };
        let iid = SigElement {
            name: "SV_InstanceID".into(),
            index: 0,
            kind: 2,
            comp: 5,
            interp: 0,
            row: Some(1),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        };
        s.inputs = vec![vid, iid];
        if with_ia_vb {
            s.inputs.push(SigElement {
                name: "POSITION".into(),
                index: 0,
                kind: 0,
                comp: 9,
                interp: 0,
                row: Some(2),
                col: 0,
                cols: 2,
                usage: 3,
                half: false,
            });
        }
        s.outputs = vec![SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        }];
        if with_extra_attrs {
            s.outputs.push(SigElement {
                name: "TEXCOORD".into(),
                index: 0,
                kind: 0,
                comp: 9,
                interp: 2,
                row: Some(1),
                col: 0,
                cols: 2,
                usage: 3,
                half: false,
            });
            s.outputs.push(SigElement {
                name: "TEXCOORD".into(),
                index: 1,
                kind: 0,
                comp: 9,
                interp: 1,
                row: Some(2),
                col: 0,
                cols: 1,
                usage: 1,
                half: false,
            });
            s.outputs.push(SigElement {
                name: "TEXCOORD".into(),
                index: 2,
                kind: 0,
                comp: 5,
                interp: 1,
                row: Some(3),
                col: 0,
                cols: 1,
                usage: 1,
                half: false,
            });
        }
        let b0 = s.entry;
        let i32t = s.t.i32;
        let f32t = s.t.f32;
        let undef = s.m.undef(i32t);
        let a0 = [s.m.i32(0), s.m.i32(0), s.m.i8(0), undef];
        let v_id = s.op(b0, "loadInput.i32", Attr::ReadNone, i32t, 4, &a0);
        let a1 = [s.m.i32(1), s.m.i32(0), s.m.i8(0), undef];
        let i_id = s.op(b0, "loadInput.i32", Attr::ReadNone, i32t, 4, &a1);
        let c1 = s.m.i32(1);
        let c3 = s.m.i32(3);
        let lv = s.m.bin(b0, Bin::URem, v_id, c3);
        let x_i = s.m.bin(b0, Bin::And, lv, c1);
        let y_i = s.m.bin(b0, Bin::LShr, lv, c1);
        let xf = s.m.cast(b0, Cast::UiToFp, x_i, f32t);
        let yf = s.m.cast(b0, Cast::UiToFp, y_i, f32t);
        let zf = s.m.f32(0);
        let wf = s.m.f32(1.0f32.to_bits());
        let nanf = s.m.f32(0xffff_ffff);

        let emit_stores = |s: &mut Shader, blk: usize, pos_xy: [V; 2]| {
            let void = s.t.void;
            for (col, val) in [pos_xy[0], pos_xy[1], zf, wf].into_iter().enumerate() {
                let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col as u8), val];
                s.op(blk, "storeOutput.f32", Attr::NoUnwind, void, 5, &args);
            }
            if with_extra_attrs {
                for (col, val) in [pos_xy[0], pos_xy[1]].into_iter().enumerate() {
                    let args = [s.m.i32(1), s.m.i32(0), s.m.i8(col as u8), val];
                    s.op(blk, "storeOutput.f32", Attr::NoUnwind, void, 5, &args);
                }
                let flat_f = s.m.cast(blk, Cast::UiToFp, i_id, f32t);
                let args2 = [s.m.i32(2), s.m.i32(0), s.m.i8(0), flat_f];
                s.op(blk, "storeOutput.f32", Attr::NoUnwind, void, 5, &args2);
                let args3 = [s.m.i32(3), s.m.i32(0), s.m.i8(0), i_id];
                s.op(blk, "storeOutput.i32", Attr::NoUnwind, void, 5, &args3);
            }
        };

        if multi_block {
            let b_live = s.m.new_block();
            let b_cull = s.m.new_block();
            let c2 = s.m.i32(2);
            let odd = s.m.bin(b0, Bin::And, i_id, c1);
            let is_cull = s.m.cmp(b0, pred::EQ, odd, c2);
            s.m.terminate(b0, Term::CondBr(is_cull, b_cull, b_live));
            emit_stores(&mut s, b_live, [xf, yf]);
            s.m.terminate(b_live, Term::Ret);
            emit_stores(&mut s, b_cull, [nanf, nanf]);
            s.m.terminate(b_cull, Term::Ret);
        } else {
            emit_stores(&mut s, b0, [xf, yf]);
            s.m.terminate(b0, Term::Ret);
        }
        s
    }

    #[test]
    fn wide_packed_rows_never_flat_copy_the_fourth_vertex() {
        let mut outputs = make_synthetic_vs(false, true, false).outputs;
        assert!(reject_packed_rect(&outputs).is_ok());
        let mut pair = outputs.pop().unwrap();
        pair.cols = 2;
        for r in 3..19 {
            pair.row = Some(r);
            pair.index = r;
            outputs.push(pair.clone());
        }
        for mode in [RectTransform::MeshShader, RectTransform::ExpandTriangles] {
            assert!(check_signatures_eligible(&[], &outputs, &PsRectInfo::default(), mode).is_err());
        }
        assert!(build(outputs, &[], false).is_err());
    }

    #[test]
    fn rect_ms_and_expand_vs_validate_with_dxv_and_enforce_guards() {
        let mut validator = super::super::validator::Validator::default_path()
            .map(|path| super::super::validator::Validator::load(Some(&path)).unwrap());

        for multi_block in [false, true] {
            for with_extra in [false, true] {
                let ps_info = PsRectInfo {
                    flat_outputs: if with_extra {
                        vec![("TEXCOORD".into(), 1)]
                    } else {
                        Vec::new()
                    },
                    wants_prim_id: false,
                    wants_barycentrics: false,
                    non_sv_inputs: if with_extra {
                        vec![
                            ("TEXCOORD".into(), 0, 3),
                            ("TEXCOORD".into(), 1, 1),
                            ("TEXCOORD".into(), 2, 1),
                        ]
                    } else {
                        Vec::new()
                    },
                };

                // Option A: rect_list_ms (with and without SV_PrimitiveID)
                for wants_prim in [false, true] {
                    let mut ps = ps_info.clone();
                    ps.wants_prim_id = wants_prim;
                    let mut s = make_synthetic_vs(false, with_extra, multi_block);
                    transform_vs_to_rect(&mut s, &ps, RectTransform::MeshShader).unwrap();
                    let mut dxil = s.finish();
                    let c = Container::parse(&dxil).unwrap();
                    assert!(c.part(FourCC::PSG1).is_some());
                    validate_dxil_bytes(
                        &mut validator,
                        &mut dxil,
                        &format!("synth ms multi={multi_block} extra={with_extra} prim={wants_prim}"),
                    );
                }

                // Option B: rect_expand_vs
                let mut s = make_synthetic_vs(false, with_extra, multi_block);
                transform_vs_to_rect(&mut s, &ps_info, RectTransform::ExpandTriangles).unwrap();
                let mut dxil = s.finish();
                validate_dxil_bytes(
                    &mut validator,
                    &mut dxil,
                    &format!("synth vs multi={multi_block} extra={with_extra}"),
                );
            }
        }

        // Guard: IA vertex buffer input must be rejected in both modes.
        for mode in [RectTransform::MeshShader, RectTransform::ExpandTriangles] {
            let mut s = make_synthetic_vs(true, false, false);
            assert!(transform_vs_to_rect(&mut s, &PsRectInfo::default(), mode).is_err());
        }

        // Guard: barycentrics / AttributeAtVertex must be rejected in both modes.
        let ps_bary = PsRectInfo {
            wants_barycentrics: true,
            ..Default::default()
        };
        for mode in [RectTransform::MeshShader, RectTransform::ExpandTriangles] {
            let mut s = make_synthetic_vs(false, false, false);
            assert!(transform_vs_to_rect(&mut s, &ps_bary, mode).is_err());
        }

        // Guard: SV_PrimitiveID rejected by ExpandTriangles, accepted by MeshShader.
        let ps_prim = PsRectInfo {
            wants_prim_id: true,
            ..Default::default()
        };
        let mut s_vs = make_synthetic_vs(false, false, false);
        assert!(transform_vs_to_rect(&mut s_vs, &ps_prim, RectTransform::ExpandTriangles).is_err());
        let mut s_ms = make_synthetic_vs(false, false, false);
        transform_vs_to_rect(&mut s_ms, &ps_prim, RectTransform::MeshShader).unwrap();

        // Guard: missing PS ISG1 output coverage rejected in both modes.
        let ps_missing = PsRectInfo {
            non_sv_inputs: vec![("TEXCOORD".into(), 7, 1)],
            ..Default::default()
        };
        for mode in [RectTransform::MeshShader, RectTransform::ExpandTriangles] {
            let mut s = make_synthetic_vs(false, false, false);
            assert!(transform_vs_to_rect(&mut s, &ps_missing, mode).is_err());
        }
    }

    #[test]
    fn rect_ms_winding_and_provoking_vertex_match_gs_all_corners() {
        let face = |points: [[i32; 2]; 4], [i, j, k]: [usize; 3]| {
            let ([a, b], [c, d], [e, f]) = (points[i], points[j], points[k]);
            (c - a) * (f - b) - (d - b) * (e - a)
        };
        for k in 0..3 {
            let c = [k == 0, k == 1, k == 2];
            let t0 = [0, 1, if c[0] { 3 } else { 2 }];
            let t1 = [
                0,
                if c[1] { 2 } else { 3 },
                if c[1] { 3 } else if c[0] { 2 } else { 1 },
            ];
            // Provoking vertex v0 on BOTH triangles!
            assert_eq!(t0[0], 0);
            assert_eq!(t1[0], 0);
            for ccw in [false, true] {
                let mut points = [[0, 0]; 4];
                points[(k + 1) % 3] = [1, 0];
                points[(k + 2) % 3] = [0, 1];
                points[3] = [1, 1];
                if ccw {
                    for [_, y] in &mut points {
                        *y = -*y;
                    }
                }
                let expected = if ccw { -1 } else { 1 };
                assert_eq!(face(points, t0), expected, "corner {k} ccw={ccw} tri0");
                assert_eq!(face(points, t1), expected, "corner {k} ccw={ccw} tri1");
            }
        }
    }

    #[test]
    fn real_topo19_catalog_shaders_translate_and_validate() {
        let cat = std::path::Path::new("./fixtures/shader-night-track-a/catalog");
        if !cat.is_dir() {
            return;
        }
        let mut validator = super::super::validator::Validator::default_path()
            .map(|path| super::super::validator::Validator::load(Some(&path)).unwrap());
        let eligible = [
            "25ebc92075b62822",
            "1d7b30217b395cd8",
            "72c739b61097456d",
            "23f70fe3863757dc",
            "58c9487ae46facf1",
            "c5310733d58458c8",
            "2fa687db9a9f04fd",
            "bb17060a3ca7b24d",
        ];
        let mut checked = 0usize;
        for hash in eligible {
            let path = cat.join(format!("{hash}.dxbc"));
            if !path.is_file() {
                continue;
            }
            let bytes = std::fs::read(&path).unwrap();
            for mode in [RectTransform::MeshShader, RectTransform::ExpandTriangles] {
                let mut host = super::super::translate_rect_list(&bytes, None, mode)
                    .unwrap_or_else(|e| panic!("{hash} {mode:?} failed: {e}"));
                let expected_stage = match mode {
                    RectTransform::MeshShader => crate::native::HwStage::Ms,
                    RectTransform::ExpandTriangles => crate::native::HwStage::Vs,
                };
                assert_eq!(host.stage, expected_stage, "{hash} stage");
                validate_dxil_bytes(
                    &mut validator,
                    &mut host.dxil,
                    &format!("real {hash} {mode:?}"),
                );
            }
            checked += 1;
        }
        assert!(checked >= 4, "expected real catalog TOPO(19) shaders");

        // IA-VB TOPO(19) shaders must be cleanly rejected (fallback to GeometryShader).
        for ia_hash in ["7affbd5bbaa830f3", "e732a8b4bea4c0dd"] {
            let path = cat.join(format!("{ia_hash}.dxbc"));
            if !path.is_file() {
                continue;
            }
            let bytes = std::fs::read(&path).unwrap();
            for mode in [RectTransform::MeshShader, RectTransform::ExpandTriangles] {
                assert!(
                    super::super::translate_rect_list(&bytes, None, mode).is_err(),
                    "IA-VB shader {ia_hash} must reject {mode:?}"
                );
            }
        }
    }

    /// Builds a `ByteAddressBuffer` (`t0 space1`) driven synthetic `vs_6_6`
    /// where each vertex record is 32 bytes `[pos.xyzw, uv.xy, flat_f, flat_u]`
    /// indexed by `((iid * 128) + vid) * 32`.
    fn build_hw_synth_vs() -> Shader {
        let mut s = Shader::new(false);
        let b = s.entry;
        let i32t = s.t.i32;
        let undef = s.m.undef(i32t);

        s.inputs.push(SigElement {
            name: "SV_VertexID".into(),
            index: 0,
            kind: 1,
            comp: 5,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        });
        s.inputs.push(SigElement {
            name: "SV_InstanceID".into(),
            index: 0,
            kind: 2,
            comp: 5,
            interp: 0,
            row: Some(1),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        });
        s.outputs.push(SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        });
        s.outputs.push(SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(1),
            col: 0,
            cols: 2,
            usage: 3,
            half: false,
        });
        s.outputs.push(SigElement {
            name: "TEXCOORD".into(),
            index: 1,
            kind: 0,
            comp: 9,
            interp: 1,
            row: Some(2),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        });
        s.outputs.push(SigElement {
            name: "TEXCOORD".into(),
            index: 2,
            kind: 0,
            comp: 5,
            interp: 1,
            row: Some(3),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        });

        let c0 = s.m.i32(0);
        let c1 = s.m.i32(1);
        let c2 = s.m.i32(2);
        let c3 = s.m.i32(3);
        let c4 = s.m.i32(4);
        let c16 = s.m.i32(16);
        let c32 = s.m.i32(32);
        let c128 = s.m.i32(128);
        let z8 = s.m.i8(0);
        let m15 = s.m.i8(15);

        let vid = s.op(b, "loadInput.i32", Attr::ReadNone, i32t, 4, &[c0, c0, z8, undef]);
        let iid = s.op(b, "loadInput.i32", Attr::ReadNone, i32t, 4, &[c1, c0, z8, undef]);
        let inst_base = s.m.bin(b, Bin::Mul, iid, c128);
        let idx = s.m.bin(b, Bin::Add, inst_base, vid);
        let off0 = s.m.bin(b, Bin::Mul, idx, c32);
        let off1 = s.m.bin(b, Bin::Add, off0, c16);

        let h = s.root_srv_handle(0);
        let ret_f32 = s.t.res_ret;
        let r0 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, ret_f32, 139, &[h, off0, undef, m15, c4]);
        let r1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, ret_f32, 139, &[h, off1, undef, m15, c4]);

        let void = s.t.void;
        for col in 0..4u8 {
            let v = s.m.extract(b, r0, u32::from(col));
            let col8 = s.m.i8(col);
            s.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &[c0, c0, col8, v]);
        }
        for col in 0..2u8 {
            let v = s.m.extract(b, r1, u32::from(col));
            let col8 = s.m.i8(col);
            s.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &[c1, c0, col8, v]);
        }
        let flat_f = s.m.extract(b, r1, 2);
        s.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &[c2, c0, z8, flat_f]);
        let flat_u_f = s.m.extract(b, r1, 3);
        let flat_u = s.m.cast(b, Cast::Bitcast, flat_u_f, i32t);
        s.op(b, "storeOutput.i32", Attr::NoUnwind, void, 5, &[c3, c0, z8, flat_u]);
        s.m.terminate(b, Term::Ret);
        s
    }

    /// Builds a matching `ps_6_6` reading `TEXCOORD0/1/2` (and optionally `SV_PrimitiveID`)
    /// and writing `float4(uv.x, uv.y, flat_f, float(flat_u) [+ float(prim_id) * 1024.0])`.
    fn build_hw_synth_ps(want_prim_id: bool) -> Vec<u8> {
        let mut s = Shader::new(true);
        let b = s.entry;
        let i32t = s.t.i32;
        let f32t = s.t.f32;
        let void = s.t.void;
        let undef = s.m.undef(i32t);

        s.inputs.push(SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        });
        s.inputs.push(SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(1),
            col: 0,
            cols: 2,
            usage: 3,
            half: false,
        });
        s.inputs.push(SigElement {
            name: "TEXCOORD".into(),
            index: 1,
            kind: 0,
            comp: 9,
            interp: 1,
            row: Some(2),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        });
        s.inputs.push(SigElement {
            name: "TEXCOORD".into(),
            index: 2,
            kind: 0,
            comp: 5,
            interp: 1,
            row: Some(3),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        });
        if want_prim_id {
            s.inputs.push(SigElement {
                name: "SV_PrimitiveID".into(),
                index: 0,
                kind: 10,
                comp: 5,
                interp: 1,
                row: Some(4),
                col: 0,
                cols: 1,
                usage: 1,
                half: false,
            });
        }
        s.outputs.push(SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        });

        let c0 = s.m.i32(0);
        let c1 = s.m.i32(1);
        let c2 = s.m.i32(2);
        let c3 = s.m.i32(3);
        let c4 = s.m.i32(4);
        let z8 = s.m.i8(0);
        let o8 = s.m.i8(1);
        let t8 = s.m.i8(2);
        let r8 = s.m.i8(3);

        let uv_x = s.op(b, "loadInput.f32", Attr::ReadNone, f32t, 4, &[c1, c0, z8, undef]);
        let uv_y = s.op(b, "loadInput.f32", Attr::ReadNone, f32t, 4, &[c1, c0, o8, undef]);
        let flat_f = s.op(b, "loadInput.f32", Attr::ReadNone, f32t, 4, &[c2, c0, z8, undef]);
        let flat_u = s.op(b, "loadInput.i32", Attr::ReadNone, i32t, 4, &[c3, c0, z8, undef]);
        let mut alpha = s.m.cast(b, Cast::UiToFp, flat_u, f32t);
        if want_prim_id {
            let pid = s.op(b, "loadInput.i32", Attr::ReadNone, i32t, 4, &[c4, c0, z8, undef]);
            let pid_f = s.m.cast(b, Cast::UiToFp, pid, f32t);
            let k1024 = s.m.f32(1024.0f32.to_bits());
            let scaled = s.m.bin(b, Bin::Mul, pid_f, k1024);
            alpha = s.m.bin(b, Bin::Add, alpha, scaled);
        }
        s.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &[c0, c0, z8, uv_x]);
        s.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &[c0, c0, o8, uv_y]);
        s.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &[c0, c0, t8, flat_f]);
        s.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &[c0, c0, r8, alpha]);
        s.m.terminate(b, Term::Ret);
        s.finish()
    }

    #[test]
    fn hw_synth_rect_fixtures_validate_and_optionally_dump() {
        let mut v = super::super::validator::Validator::default_path()
            .and_then(|p| super::super::validator::Validator::load(Some(&p)).ok());
        let mut ps_basic = build_hw_synth_ps(false);
        validate_dxil_bytes(&mut v, &mut ps_basic, "synth ps_basic");
        let mut ps_primid = build_hw_synth_ps(true);
        validate_dxil_bytes(&mut v, &mut ps_primid, "synth ps_primid");

        let mut vs_dxil = build_hw_synth_vs().finish();
        validate_dxil_bytes(&mut v, &mut vs_dxil, "synth vs");

        let mut gs_basic = rect_list_gs(&vs_dxil, Some(&ps_basic)).expect("synth gs_basic");
        validate_dxil_bytes(&mut v, &mut gs_basic, "synth gs_basic");
        let mut gs_primid = rect_list_gs(&vs_dxil, Some(&ps_primid)).expect("synth gs_primid");
        validate_dxil_bytes(&mut v, &mut gs_primid, "synth gs_primid");

        let info_basic = inspect_ps_for_rect(Some(&ps_basic)).expect("info_basic");
        let info_primid = inspect_ps_for_rect(Some(&ps_primid)).expect("info_primid");
        assert!(info_primid.wants_prim_id);
        assert_eq!(info_basic.flat_outputs.len(), 2);

        let mut ms_basic_s = build_hw_synth_vs();
        transform_vs_to_rect(&mut ms_basic_s, &info_basic, RectTransform::MeshShader)
            .expect("synth ms_basic");
        let mut ms_basic = ms_basic_s.finish();
        validate_dxil_bytes(&mut v, &mut ms_basic, "synth ms_basic");

        let mut expand_basic_s = build_hw_synth_vs();
        transform_vs_to_rect(&mut expand_basic_s, &info_basic, RectTransform::ExpandTriangles)
            .expect("synth expand_basic");
        let mut expand_basic = expand_basic_s.finish();
        validate_dxil_bytes(&mut v, &mut expand_basic, "synth expand_basic");

        let mut ms_primid_s = build_hw_synth_vs();
        transform_vs_to_rect(&mut ms_primid_s, &info_primid, RectTransform::MeshShader)
            .expect("synth ms_primid");
        let mut ms_primid = ms_primid_s.finish();
        validate_dxil_bytes(&mut v, &mut ms_primid, "synth ms_primid");

        let Ok(out_dir) = std::env::var("LARP_DUMP_RECT_FIXTURES") else {
            return;
        };
        let out = std::path::PathBuf::from(out_dir);
        std::fs::create_dir_all(&out).expect("create fixture dir");
        std::fs::write(out.join("synth.vs.dxil"), &vs_dxil).unwrap();
        std::fs::write(out.join("synth.ps.dxil"), &ps_basic).unwrap();
        std::fs::write(out.join("synth.gs.dxil"), &gs_basic).unwrap();
        std::fs::write(out.join("synth.ms.dxil"), &ms_basic).unwrap();
        std::fs::write(out.join("synth.expand.dxil"), &expand_basic).unwrap();
        std::fs::write(out.join("synth_primid.ps.dxil"), &ps_primid).unwrap();
        std::fs::write(out.join("synth_primid.gs.dxil"), &gs_primid).unwrap();
        std::fs::write(out.join("synth_primid.ms.dxil"), &ms_primid).unwrap();

        let catalog = std::path::Path::new("./fixtures/shader-night-track-a/catalog");
        if catalog.exists() {
            for prefix in ["25ebc920", "1d7b3021", "72c739b6", "23f70fe3"] {
                if let Some(entry) = std::fs::read_dir(catalog)
                    .ok()
                    .and_then(|rd| {
                        rd.filter_map(Result::ok).find(|e| {
                            let n = e.file_name().to_string_lossy().into_owned();
                            n.starts_with(prefix) && n.ends_with(".dxbc")
                        })
                    })
                {
                    let bytes = std::fs::read(entry.path()).unwrap();
                    let mut orig = super::super::translate(&bytes).expect("translate catalog");
                    let mut ms = super::super::translate_rect_list(
                        &bytes,
                        None,
                        RectTransform::MeshShader,
                    )
                    .expect("translate catalog ms");
                    let mut expand = super::super::translate_rect_list(
                        &bytes,
                        None,
                        RectTransform::ExpandTriangles,
                    )
                    .expect("translate catalog expand");
                    let mut gs = rect_list_gs(&orig.dxil, None).expect("catalog gs");
                    validate_dxil_bytes(&mut v, &mut orig.dxil, &format!("{prefix} base"));
                    validate_dxil_bytes(&mut v, &mut ms.dxil, &format!("{prefix} ms"));
                    validate_dxil_bytes(&mut v, &mut expand.dxil, &format!("{prefix} expand"));
                    validate_dxil_bytes(&mut v, &mut gs, &format!("{prefix} gs"));
                    std::fs::write(out.join(format!("{prefix}.base.dxil")), &orig.dxil).unwrap();
                    std::fs::write(out.join(format!("{prefix}.ms.dxil")), &ms.dxil).unwrap();
                    std::fs::write(out.join(format!("{prefix}.expand.dxil")), &expand.dxil).unwrap();
                    std::fs::write(out.join(format!("{prefix}.gs.dxil")), &gs).unwrap();
                }
            }
        }
    }
}
