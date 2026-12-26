//! Console primitive types the host lacks. A rectangle list gives three
//! corners per rectangle, the second the one between the other two, and
//! the hardware adds the fourth at `v0 + v2 - v1` (the title's
//! full-screen rectangles come as top left, bottom left, bottom right); on
//! the host each rectangle becomes two triangles, with the fourth vertex
//! made from the other three on the CPU.
//!
//! shortcut: the fourth vertex is computed from vertex inputs, not from
//! vertex shader outputs as the hardware does; that is the same for vertex
//! shaders linear in their inputs (blits, 2D quads). Inputs in formats
//! [`components`] does not know keep the first vertex's value, and so do
//! components past the end of the vertex (an element that reaches into the
//! next one, which the layout allows).
//!
//! A pipeline the title makes for rectangles completes them on the GPU
//! instead, in a geometry stage (`larp_shader::emit::rect_list_gs`):
//! from the vertex shader's outputs, whichever vertex the corner is, for
//! direct, indexed and indirect draws alike. This expansion is what is
//! left for a pipeline that could not get that stage.

/// Expands `rects` rectangles of `stride`-byte vertices from `src` into six
/// vertices each in `dst`: `(v0, v1, v2)` and `(v0, v2, v3)`, so both
/// triangles turn the same way. `elements` are (byte offset, format).
///
/// Used by the default-OFF (`RectMode::None`) CPU fallback with zero behavior
/// change from the legacy fixed-corner (`v1`) expansion.
pub(crate) fn expand_rects(src: &[u8], dst: &mut [u8], stride: usize, elements: &[(u32, u32)]) {
    for (rect, out) in src
        .chunks_exact(3 * stride)
        .zip(dst.chunks_exact_mut(6 * stride))
    {
        let v = |i: usize| &rect[i * stride..(i + 1) * stride];
        for (slot, i) in [0, 1, 2, 0, 2].into_iter().enumerate() {
            out[slot * stride..(slot + 1) * stride].copy_from_slice(v(i));
        }
        let fourth = &mut out[5 * stride..];
        fourth.copy_from_slice(v(0));
        for &(offset, format) in elements {
            let at = offset as usize;
            let Some((n, kind)) = components(format) else {
                continue;
            };
            // Only the components inside the vertex: the rest belong to the
            // next one.
            let inside = stride.saturating_sub(at) / kind.bytes();
            for c in 0..n.min(inside) {
                let get = |i: usize| kind.read(&v(i)[at..], c);
                let value = get(0) + get(2) - get(1);
                kind.write(&mut fourth[at..], c, value);
            }
        }
    }
}

fn find_rect_position_element(stride: usize, elements: &[(u32, u32)]) -> Option<(usize, Kind)> {
    elements.iter().copied().find_map(|(offset, format)| {
        let (n, kind) = components(format)?;
        if matches!(kind, Kind::F32 | Kind::F16) && n >= 2 {
            let at = offset as usize;
            let inside = stride.saturating_sub(at) / kind.bytes();
            if inside >= 2 {
                return Some((at, kind));
            }
        }
        None
    })
}

/// Whether `elements` in a `stride`-byte vertex stream contain a 2+ component
/// `F32`/`F16` position attribute suitable for corner detection.
pub(crate) fn has_rect_position_element(stride: usize, elements: &[(u32, u32)]) -> bool {
    find_rect_position_element(stride, elements).is_some()
}

/// Detects the right-angle corner index (`0`, `1`, or `2`; default `1`) for
/// each 3-vertex rectangle in `src` from its position stream and writes them
/// into `out`. Computed once from the position VB slot so multi-slot
/// `RectMode::ExpandVertexBuffer` draws apply one consistent vertex order
/// across every VB stream.
pub(crate) fn detect_rect_corners(
    src: &[u8],
    stride: usize,
    elements: &[(u32, u32)],
    out: &mut Vec<u8>,
) -> bool {
    out.clear();
    let Some((at, kind)) = find_rect_position_element(stride, elements) else {
        return false;
    };
    let rects = src.len() / (3 * stride);
    out.reserve(rects);
    for rect in src.chunks_exact(3 * stride) {
        let v = |i: usize| &rect[i * stride..(i + 1) * stride];
        let x = [0, 1, 2].map(|i| kind.read(&v(i)[at..], 0));
        let y = [0, 1, 2].map(|i| kind.read(&v(i)[at..], 1));
        let distinct = [(0, 1), (0, 2), (1, 2)]
            .into_iter()
            .all(|(i, j)| !(x[i] == x[j] && y[i] == y[j]));
        let corner = if distinct {
            (0..3)
                .find(|&i| {
                    let (a, c) = ((i + 1) % 3, (i + 2) % 3);
                    (x[i] == x[a] && y[i] == y[c]) || (x[i] == x[c] && y[i] == y[a])
                })
                .unwrap_or(1)
        } else {
            1
        };
        out.push(corner as u8);
    }
    true
}

/// Corner-aware rectangle expansion for opt-in `RectMode::ExpandVertexBuffer`,
/// applying precomputed per-rectangle right-angle `corners` (`0`, `1`, or `2`,
/// defaulting to `1`) identically across all VB slots.
pub(crate) fn expand_rects_with_corners(
    src: &[u8],
    dst: &mut [u8],
    stride: usize,
    elements: &[(u32, u32)],
    corners: &[u8],
) {
    let mut fourth_buf = vec![0u8; stride];
    for (rect_idx, (rect, out)) in src
        .chunks_exact(3 * stride)
        .zip(dst.chunks_exact_mut(6 * stride))
        .enumerate()
    {
        let v = |i: usize| &rect[i * stride..(i + 1) * stride];
        let corner = usize::from(corners.get(rect_idx).copied().unwrap_or(1));

        // Synthesize the opposite corner `a + c - corner` for every float/unorm element;
        // integer / non-interpolated bytes keep vertex 0's values.
        fourth_buf.copy_from_slice(v(0));
        let (a_idx, c_idx) = ((corner + 1) % 3, (corner + 2) % 3);
        for &(offset, format) in elements {
            let at = offset as usize;
            let Some((n, kind)) = components(format) else {
                continue;
            };
            let inside = stride.saturating_sub(at) / kind.bytes();
            for c in 0..n.min(inside) {
                let get = |i: usize| kind.read(&v(i)[at..], c);
                let value = get(a_idx) + get(c_idx) - get(corner);
                kind.write(&mut fourth_buf[at..], c, value);
            }
        }

        // Exact `emit/rect.rs` 6-vertex triangle list preserving winding and
        // provoking vertex `v0` for both triangles:
        // - corner 0: (v0, v1, v3), (v0, v3, v2)
        // - corner 1: (v0, v1, v2), (v0, v2, v3)
        // - corner 2: (v0, v1, v2), (v0, v3, v1)
        let order: [usize; 6] = match corner {
            0 => [0, 1, 3, 0, 3, 2],
            2 => [0, 1, 2, 0, 3, 1],
            _ => [0, 1, 2, 0, 2, 3],
        };
        for (slot, idx) in order.into_iter().enumerate() {
            let src_slice = if idx == 3 { &fourth_buf[..] } else { v(idx) };
            out[slot * stride..(slot + 1) * stride].copy_from_slice(src_slice);
        }
    }
}

#[derive(Clone, Copy)]
enum Kind {
    F32,
    F16,
    Unorm8,
    Unorm16,
}

/// Component count and kind of the vertex formats rectangles use.
fn components(format: u32) -> Option<(usize, Kind)> {
    Some(match format {
        2 => (4, Kind::F32),
        6 => (3, Kind::F32),
        16 => (2, Kind::F32),
        41 => (1, Kind::F32),
        10 => (4, Kind::F16),
        34 => (2, Kind::F16),
        54 => (1, Kind::F16),
        11 => (4, Kind::Unorm16),
        35 => (2, Kind::Unorm16),
        28 | 29 | 87 | 91 => (4, Kind::Unorm8),
        _ => return None,
    })
}

impl Kind {
    fn bytes(self) -> usize {
        match self {
            Kind::F32 => 4,
            Kind::F16 | Kind::Unorm16 => 2,
            Kind::Unorm8 => 1,
        }
    }

    fn read(self, at: &[u8], c: usize) -> f32 {
        let b = &at[c * self.bytes()..];
        match self {
            Kind::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            Kind::F16 => half_to_f32(u16::from_le_bytes([b[0], b[1]])),
            Kind::Unorm16 => f32::from(u16::from_le_bytes([b[0], b[1]])) / 65535.0,
            Kind::Unorm8 => f32::from(b[0]) / 255.0,
        }
    }

    fn write(self, at: &mut [u8], c: usize, v: f32) {
        let n = self.bytes();
        let b = &mut at[c * n..(c + 1) * n];
        match self {
            Kind::F32 => b.copy_from_slice(&v.to_le_bytes()),
            Kind::F16 => b.copy_from_slice(&f32_to_half(v).to_le_bytes()),
            Kind::Unorm16 => {
                b.copy_from_slice(&((v.clamp(0.0, 1.0) * 65535.0).round() as u16).to_le_bytes())
            }
            Kind::Unorm8 => b[0] = (v.clamp(0.0, 1.0) * 255.0).round() as u8,
        }
    }
}

fn half_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let man = u32::from(h & 0x3ff);
    let bits = match (exp, man) {
        (0, 0) => sign,
        // Subnormal: scale the mantissa.
        (0, m) => {
            let v = m as f32 * 2f32.powi(-24);
            return if sign != 0 { -v } else { v };
        }
        (31, m) => sign | 0x7f80_0000 | m << 13,
        (e, m) => sign | (e + 112) << 23 | m << 13,
    };
    f32::from_bits(bits)
}

fn f32_to_half(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let man = bits & 0x7f_ffff;
    if exp >= 31 {
        return sign | 0x7c00; // too large: infinity
    }
    if exp <= 0 {
        if exp < -10 {
            return sign; // below half the smallest subnormal: zero
        }
        // Half subnormals are `m * 2^-24`. An f32 in this range is still
        // normal (exponent field >= 1), so its significand has the implicit
        // leading 1; shift it into the half mantissa, rounding to even.
        let sig = (1u32 << 23) | man;
        let shift = (14 - exp) as u32;
        let halfway = 1u32 << (shift - 1);
        let q = sig >> shift;
        let r = sig & ((1u32 << shift) - 1);
        let m = q + u32::from(r > halfway || (r == halfway && (q & 1) != 0));
        return sign | m as u16;
    }
    // Rounded to nearest: a carry out of the mantissa is added into the
    // exponent (`2 - 2^-12` is 2.0); at most it reaches infinity, 0x7c00.
    let half = (exp as u32) << 10;
    sign | (half + ((man + 0x1000) >> 13)) as u16
}

#[cfg(test)]
mod rect_expand_tests {
    use super::*;

    fn pack_f32x2(verts: &[[f32; 2]]) -> Vec<u8> {
        let mut src = Vec::with_capacity(verts.len() * 8);
        for &[x, y] in verts {
            src.extend_from_slice(&x.to_le_bytes());
            src.extend_from_slice(&y.to_le_bytes());
        }
        src
    }

    fn unpack_f32x2<const N: usize>(bytes: &[u8]) -> [[f32; 2]; N] {
        std::array::from_fn(|i| {
            let b = &bytes[i * 8..];
            [
                f32::from_le_bytes(b[0..4].try_into().unwrap()),
                f32::from_le_bytes(b[4..8].try_into().unwrap()),
            ]
        })
    }

    #[test]
    fn default_expand_rects_preserves_legacy_corner1_behavior() {
        // Default-OFF (`RectMode::None`) CPU fallback must stay identical to
        // legacy fixed-corner (`v1`) expansion `[0, 1, 2, 0, 2, v0+v2-v1]`
        // even when the right angle is at `v0`.
        let verts = [[-0.5f32, -0.5], [-0.5, 0.5], [0.5, -0.5]];
        let src = pack_f32x2(&verts);
        let mut dst = vec![0u8; 6 * 8];
        expand_rects(&src, &mut dst, 8, &[(0, 16)]);
        let out = unpack_f32x2::<6>(&dst);
        assert_eq!(
            out,
            [
                verts[0],
                verts[1],
                verts[2],
                verts[0],
                verts[2],
                [verts[0][0] + verts[2][0] - verts[1][0], verts[0][1] + verts[2][1] - verts[1][1]],
            ]
        );
    }

    #[test]
    fn expand_rects_with_corners_matches_rect_gs_for_all_three_corners() {
        let cases: &[([[f32; 2]; 3], u8, [f32; 2])] = &[
            // corner = v0 (tiled-lighting / DoF convention: TL, BL, TR -> BR)
            ([[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5]], 0, [0.5, 0.5]),
            // corner = v1 (fullscreen convention: TL, BL, BR -> TR)
            ([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0]], 1, [1.0, 0.0]),
            // corner = v2
            ([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]], 2, [1.0, 0.0]),
        ];
        let area = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| {
            (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        };
        for &(verts, expected_corner, expected_fourth) in cases {
            let src = pack_f32x2(&verts);
            let mut corners = Vec::new();
            assert!(detect_rect_corners(&src, 8, &[(0, 16)], &mut corners));
            assert_eq!(corners, vec![expected_corner]);
            let mut dst = vec![0u8; 6 * 8];
            expand_rects_with_corners(&src, &mut dst, 8, &[(0, 16)], &corners);
            let out = unpack_f32x2::<6>(&dst);
            let orig_area = area(verts[0], verts[1], verts[2]);
            let a0 = area(out[0], out[1], out[2]);
            let a1 = area(out[3], out[4], out[5]);
            assert_eq!(a0.signum(), orig_area.signum(), "tri 0 winding mismatch");
            assert_eq!(a1.signum(), orig_area.signum(), "tri 1 winding mismatch");
            assert!((a0.abs() + a1.abs() - 2.0 * orig_area.abs()).abs() < 1e-6);
            assert!(out.contains(&expected_fourth), "missing expected 4th corner {expected_fourth:?} in {out:?}");
            // Both triangles start with v0 (provoking vertex for flat attributes).
            assert_eq!(out[0], verts[0]);
            assert_eq!(out[3], verts[0]);
        }
    }

    #[test]
    fn multi_slot_expand_applies_position_corner_consistently_across_streams() {
        // Slot 0 (position) has right angle at v0 (TL, BL, TR -> BR).
        let pos = [[-0.5f32, -0.5], [-0.5, 0.5], [0.5, -0.5]];
        // Slot 1 (rotated/skewed UV stream) is NOT axis-aligned on its own:
        // independent per-slot detection would fall back to corner=1 and corrupt
        // vertex order + 4th UV relative to slot 0.
        let uv = [[0.1f32, 0.2], [0.4, 0.7], [0.6, 0.3]];
        let pos_src = pack_f32x2(&pos);
        let uv_src = pack_f32x2(&uv);

        let mut corners = Vec::new();
        assert!(detect_rect_corners(&pos_src, 8, &[(0, 16)], &mut corners));
        assert_eq!(corners, vec![0]);

        let mut pos_dst = vec![0u8; 6 * 8];
        let mut uv_dst = vec![0u8; 6 * 8];
        expand_rects_with_corners(&pos_src, &mut pos_dst, 8, &[(0, 16)], &corners);
        expand_rects_with_corners(&uv_src, &mut uv_dst, 8, &[(0, 16)], &corners);

        let pos_out = unpack_f32x2::<6>(&pos_dst);
        let uv_out = unpack_f32x2::<6>(&uv_dst);
        // Corner 0 order is [0, 1, 3, 0, 3, 2] with fourth = v1 + v2 - v0.
        let expected_uv3 = [uv[1][0] + uv[2][0] - uv[0][0], uv[1][1] + uv[2][1] - uv[0][1]];
        assert_eq!(pos_out, [pos[0], pos[1], [0.5, 0.5], pos[0], [0.5, 0.5], pos[2]]);
        assert_eq!(uv_out, [uv[0], uv[1], expected_uv3, uv[0], expected_uv3, uv[2]]);
    }
}
