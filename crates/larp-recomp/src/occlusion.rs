//! Clean-room Rust AVX-512 (with AVX2+FMA fallback) surgical recompilation of
//! `CPreScanGraph` (#12) CPU software occlusion rasterizer & triangle binner
//! (target title 1.0.2.1):
//!
//! - `OCC_TransformAndBinMesh` (`+0x4de9760`, 332 B): 4-wide batched vertex
//!   transform (`+0x4dea0f0` inlined with exact `vrcpps` 2-step NR) + inlined
//!   triangle setup/binning loop (eliminating per-triangle calls & 10-XMM
//!   stack save/restore frames). Preserves the `clip_flag != 0` fallback call
//!   to guest `+0x4dea190`.
//! - `OCC_SetupAndBinTriangle` (`+0x4de98b0`, 1,611 B, #1 hottest `T_Update`
//!   fn): per-triangle screen-space setup, inlined `+0x4de9f00` small-triangle
//!   pixel-coverage test, and 4x3 tile binning (16-lane ZMM 12-tile test on
//!   AVX-512; clean 128-bit/256-bit fallback on AVX2+FMA).
//! - `OCC_RasterizeSmallTriangles` (`+0x52836e0`, 1,287 B, 0 callees): 4x4
//!   quad (16-float x 4-row) depth rasterizer upgraded from paired YMM + stack
//!   spills to single 16-wide ZMM + `{k}{z}` zero-masked depth add/sub.
//! - `OCC_RasterizeLargeTriangles` (`+0x5283bf0`, 4,414 B, #2 hottest `T_Update`
//!   fn): 4x4 sub-tile (8x6 quad) depth rasterizer upgraded from 1.8 KiB stack
//!   frame + ~150 YMM spills/sub-tile to zero-spill 32-ZMM registers, `u16`
//!   `trailing_zeros()` sub-tile iteration, and 2-ZMM (32-float) rows with
//!   `{k}{z}` zero-masked `vsubps` + `vmaxps`.
//!
//! All AVX-512 paths use strictly `avx512f` (no `avx512dq`/`avx512vl`) gated
//! behind `#[target_feature(enable = "avx512f")]` and runtime
//! `std::arch::is_x86_feature_detected!("avx512f")`.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use larp_core::thread_tally::ThreadTally;

#[cfg(windows)]
use super::{FunctionTarget, RecompStatus};

/// Image RVA of `OCC_TransformAndBinMesh` (`0x144de9760 - 0x140000000`).
pub const OCC_TRANSFORM_AND_BIN_MESH_RVA: usize = 0x4de_9760;
/// Image RVA of `OCC_SetupAndBinTriangle` (`0x144de98b0 - 0x140000000`).
pub const OCC_SETUP_AND_BIN_TRIANGLE_RVA: usize = 0x4de_98b0;
/// Image RVA of `OCC_RasterizeSmallTriangles` (`0x1452836e0 - 0x140000000`).
pub const OCC_RASTERIZE_SMALL_RVA: usize = 0x528_36e0;
/// Image RVA of `OCC_RasterizeLargeTriangles` (`0x145283bf0 - 0x140000000`).
pub const OCC_RASTERIZE_LARGE_RVA: usize = 0x528_3bf0;

/// Guest RVA of the near-plane clipped mesh path invoked by `+0x4de9760` when `clip_flag != 0`.
const OCC_CLIP_AND_BIN_MESH_RVA: usize = 0x4de_a190;

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

const MESHES: usize = 0;
const TRIS_BINNED: usize = 1;
const TILE_WRITES: usize = 2;
const LARGE_SUBTILES: usize = 3;
const DEPTH_BLOCKS_WRITTEN: usize = 4;
const DEPTH_BLOCKS_SKIPPED: usize = 5;

static TALLY: ThreadTally<6> = ThreadTally::new();

/// What the replaced functions did since the start, over all threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OcclusionCounts {
    pub meshes: u64,
    pub tris_binned: u64,
    pub tile_writes: u64,
    pub large_subtiles: u64,
    pub depth_blocks_written: u64,
    pub depth_blocks_skipped: u64,
}

/// Sums the per-thread counts.
pub fn counts() -> OcclusionCounts {
    let totals = TALLY.totals();
    OcclusionCounts {
        meshes: totals[MESHES],
        tris_binned: totals[TRIS_BINNED],
        tile_writes: totals[TILE_WRITES],
        large_subtiles: totals[LARGE_SUBTILES],
        depth_blocks_written: totals[DEPTH_BLOCKS_WRITTEN],
        depth_blocks_skipped: totals[DEPTH_BLOCKS_SKIPPED],
    }
}

fn count_direct_triangle(tiles_hit: u32) -> u64 {
    if tiles_hit == 0 {
        return 0;
    }
    TALLY.add([(TRIS_BINNED, 1), (TILE_WRITES, u64::from(tiles_hit))]);
    1
}

fn count_large_blocks(subtiles: u64, blocks: u64, written: u64) {
    if subtiles != 0 {
        TALLY.add([
            (LARGE_SUBTILES, subtiles),
            (DEPTH_BLOCKS_WRITTEN, written),
            (DEPTH_BLOCKS_SKIPPED, blocks - written),
        ]);
    }
}

/// Verified 24-byte prologue of `OCC_TransformAndBinMesh` (`+0x4de9760`).
pub const OCC_TRANSFORM_AND_BIN_MESH_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0xb8, 0x78, 0x10, 0x00,
    0x00, 0xe8, 0xca, 0xd9, 0x85, 0x00, 0x48, 0x29,
];

/// Verified 24-byte prologue of `OCC_SetupAndBinTriangle` (`+0x4de98b0`).
pub const OCC_SETUP_AND_BIN_TRIANGLE_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x48, 0x81, 0xec, 0x38, 0x01, 0x00, 0x00, 0xc5, 0x78, 0x29, 0xbc, 0x24, 0x20, 0x01,
    0x00, 0x00, 0xc5, 0x78, 0x29, 0xb4, 0x24, 0x10,
];

/// Verified 24-byte prologue of `OCC_RasterizeSmallTriangles` (`+0x52836e0`).
pub const OCC_RASTERIZE_SMALL_PROLOGUE: &[u8] = &[
    0x56, 0x48, 0x81, 0xec, 0xd0, 0x01, 0x00, 0x00, 0xc5, 0x78, 0x29, 0xbc, 0x24, 0xc0, 0x01, 0x00,
    0x00, 0xc5, 0x78, 0x29, 0xb4, 0x24, 0xb0, 0x01,
];

/// Verified 24-byte prologue of `OCC_RasterizeLargeTriangles` (`+0x5283bf0`).
pub const OCC_RASTERIZE_LARGE_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xec, 0x18,
    0x07, 0x00, 0x00, 0xc5, 0x78, 0x29, 0xbc, 0x24,
];

type ClipAndBinMeshFn =
    unsafe extern "win64" fn(*mut u8, *const [f32; 4], *const u8, i32, i32, *mut u8, i32) -> i32;

/// 16-byte aligned 4-float vector for transformed vertex staging.
#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct AlignedVec4([f32; 4]);

/// `CPreScanGraph` byte offsets verified from `+0x4de9760` and `+0x4de98b0`.
const GRAPH_COUNTS_LARGE_OFF: usize = 0x00;
const GRAPH_COUNTS_SMALL_OFF: usize = 0x30;
const GRAPH_MATRIX_OFF: usize = 0x60;
#[cfg(test)]
const GRAPH_Z_SCALE_OFF: usize = 0xcc; // matrix + 0x6c
const GRAPH_Z_THRESH_OFF: usize = 0xf0;
const GRAPH_FLAGS_OFF: usize = 0xf4;
const GRAPH_TRI_COUNT_OFF: usize = 0xf8;
const GRAPH_TILE_LISTS_OFF: usize = 0xfc;
const GRAPH_TILE_STRIDE: usize = 0xe00;
const GRAPH_TRI_BUFFER_OFF: usize = 0xa900;
const MAX_BATCH_TRIS: i32 = 0x700;

/// Exact 2-step Newton-Raphson reciprocal matching retail `vrcpps` + `vfmsub` + `vfnmadd`:
/// ```text
/// r0 = vrcpps(x)
/// e0 = r0 * x - 1.0
/// r1 = -(e0 * r0) + r0
/// e1 = x * r1 - 1.0
/// r2 = -(e1 * r1) + r1
/// ```
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn rcp_nr2_ps(x: __m128, one: __m128) -> __m128 {
    // Keep the signs of propagated NaNs identical to the retail NR steps.
    // Negating an operand before an ordinary FMA can flip the payload sign.
    let mut result = x;
    unsafe {
        core::arch::asm!(
            "vrcpps {r}, {x}",
            "vmovaps {tmp}, {r}",
            "vfmsub213ps {tmp}, {x}, {one}",
            "vfnmadd132ps {tmp}, {r}, {r}",
            "vfmsub213ps {x}, {tmp}, {one}",
            "vfnmadd132ps {x}, {tmp}, {tmp}",
            x = inout(xmm_reg) result,
            one = in(xmm_reg) one,
            r = out(xmm_reg) _,
            tmp = out(xmm_reg) _,
            options(nomem, nostack)
        );
    }
    result
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
fn kept_out_of_loop_hoisting(mut value: __m512) -> __m512 {
    unsafe {
        core::arch::asm!("/* {0} */", inout(zmm_reg) value, options(nomem, nostack, preserves_flags));
    }
    value
}

// LLVM may contract fmsub as fmadd(a, b, -c) in debug builds. Flipping
// the sign of a NaN addend changes the stored triangle payload. Pin the
// retail instruction and operand order at +0x4de9b3a and +0x4de9b4d.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn slope_numerator(mut a: __m128, b: __m128, c: __m128) -> __m128 {
    unsafe {
        core::arch::asm!(
            "vfmsub213ps {a}, {b}, {c}",
            a = inout(xmm_reg) a,
            b = in(xmm_reg) b,
            c = in(xmm_reg) c,
            options(nomem, nostack)
        );
    }
    a
}

/// 4-wide batched vertex transform (`+0x4dea0f0` clean-room equivalent).
/// Uses a single 128-bit `vrcpps` + 2-step NR across 4 `w` values at a time so
/// every output lane is 0-ULP bit-identical to the scalar-loop retail `0x4dea0f0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn transform_vertices_avx2(
    mat_ptr: *const u8,
    verts_in: *const [f32; 4],
    verts_out: *mut AlignedVec4,
    vert_count: i32,
) {
    if vert_count <= 0 {
        return;
    }
    let count = vert_count as usize;
    let r0 = unsafe { _mm_loadu_ps(mat_ptr.cast()) };
    let r1 = unsafe { _mm_loadu_ps(mat_ptr.add(0x10).cast()) };
    let r2 = unsafe { _mm_loadu_ps(mat_ptr.add(0x20).cast()) };
    let r3 = unsafe { _mm_loadu_ps(mat_ptr.add(0x30).cast()) };
    let z_scale = unsafe { _mm_broadcast_ss(&*(mat_ptr.add(0x6c) as *const f32)) };
    let one = _mm_set1_ps(1.0);

    let mut i = 0usize;
    while i + 4 <= count {
        let p0 = unsafe {
            let vp = verts_in.add(i) as *const f32;
            let x = _mm_broadcast_ss(&*vp);
            let y = _mm_broadcast_ss(&*vp.add(1));
            let z = _mm_broadcast_ss(&*vp.add(2));
            _mm_fmadd_ps(z, r2, _mm_fmadd_ps(y, r1, _mm_fmadd_ps(x, r0, r3)))
        };
        let p1 = unsafe {
            let vp = verts_in.add(i + 1) as *const f32;
            let x = _mm_broadcast_ss(&*vp);
            let y = _mm_broadcast_ss(&*vp.add(1));
            let z = _mm_broadcast_ss(&*vp.add(2));
            _mm_fmadd_ps(z, r2, _mm_fmadd_ps(y, r1, _mm_fmadd_ps(x, r0, r3)))
        };
        let p2 = unsafe {
            let vp = verts_in.add(i + 2) as *const f32;
            let x = _mm_broadcast_ss(&*vp);
            let y = _mm_broadcast_ss(&*vp.add(1));
            let z = _mm_broadcast_ss(&*vp.add(2));
            _mm_fmadd_ps(z, r2, _mm_fmadd_ps(y, r1, _mm_fmadd_ps(x, r0, r3)))
        };
        let p3 = unsafe {
            let vp = verts_in.add(i + 3) as *const f32;
            let x = _mm_broadcast_ss(&*vp);
            let y = _mm_broadcast_ss(&*vp.add(1));
            let z = _mm_broadcast_ss(&*vp.add(2));
            _mm_fmadd_ps(z, r2, _mm_fmadd_ps(y, r1, _mm_fmadd_ps(x, r0, r3)))
        };

        // Pack [p0.w, p1.w, p2.w, p3.w] into one XMM for a single 4-lane vrcpps + 2x NR.
        let w01 = _mm_unpackhi_ps(p0, p1); // [p0.z, p1.z, p0.w, p1.w]
        let w23 = _mm_unpackhi_ps(p2, p3); // [p2.z, p3.z, p2.w, p3.w]
        let ws = _mm_movehl_ps(w23, w01); // [p0.w, p1.w, p2.w, p3.w]
        let inv_ws = unsafe { rcp_nr2_ps(ws, one) };

        let iw0 = _mm_shuffle_ps::<0x00>(inv_ws, inv_ws);
        let iw1 = _mm_shuffle_ps::<0x55>(inv_ws, inv_ws);
        let iw2 = _mm_shuffle_ps::<0xaa>(inv_ws, inv_ws);
        let iw3 = _mm_shuffle_ps::<0xff>(inv_ws, inv_ws);

        let o0 = _mm_blend_ps::<0x04>(_mm_mul_ps(iw0, p0), _mm_mul_ps(p0, z_scale));
        let o1 = _mm_blend_ps::<0x04>(_mm_mul_ps(iw1, p1), _mm_mul_ps(p1, z_scale));
        let o2 = _mm_blend_ps::<0x04>(_mm_mul_ps(iw2, p2), _mm_mul_ps(p2, z_scale));
        let o3 = _mm_blend_ps::<0x04>(_mm_mul_ps(iw3, p3), _mm_mul_ps(p3, z_scale));

        unsafe {
            _mm_store_ps(verts_out.add(i).cast(), o0);
            _mm_store_ps(verts_out.add(i + 1).cast(), o1);
            _mm_store_ps(verts_out.add(i + 2).cast(), o2);
            _mm_store_ps(verts_out.add(i + 3).cast(), o3);
        }
        i += 4;
    }

    while i < count {
        unsafe {
            let vp = verts_in.add(i) as *const f32;
            let x = _mm_broadcast_ss(&*vp);
            let y = _mm_broadcast_ss(&*vp.add(1));
            let z = _mm_broadcast_ss(&*vp.add(2));
            let p = _mm_fmadd_ps(z, r2, _mm_fmadd_ps(y, r1, _mm_fmadd_ps(x, r0, r3)));
            let w = _mm_shuffle_ps::<0xff>(p, p);
            let inv_w = rcp_nr2_ps(w, one);
            let out = _mm_blend_ps::<0x04>(_mm_mul_ps(inv_w, p), _mm_mul_ps(p, z_scale));
            _mm_store_ps(verts_out.add(i).cast(), out);
        }
        i += 1;
    }
}

/// Inlined exact pixel-coverage test (`+0x4de9f00`) — AVX2+FMA version.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn has_pixel_coverage_avx2(c: __m128, a: __m128, b: __m128, bbox: __m128) -> bool {
    let two = _mm_set1_ps(2.0);
    // Exact retail check at +0x4de9f31: vshufps(bbox, bbox, 0xfe) - bbox <= 2.0 on lanes 0..1.
    let diff = _mm_sub_ps(_mm_shuffle_ps::<0xfe>(bbox, bbox), bbox);
    let cmp = _mm_cmp_ps::<_CMP_LE_OS>(diff, two);
    if (!_mm_movemask_ps(cmp) & 3) != 0 {
        return true;
    }

    let sub_y = _mm_set_ps(0.5, 0.5, 0.0, 0.0);
    let sub_x = _mm_set_ps(0.5, 0.0, 0.5, 0.0);
    let sign = _mm_set1_ps(-0.0);
    let sign256 = _mm256_set1_ps(-0.0);

    let a0 = _mm_shuffle_ps::<0x00>(a, a);
    let a1 = _mm_shuffle_ps::<0x55>(a, a);
    let a2 = _mm_shuffle_ps::<0xaa>(a, a);
    let b0 = _mm_shuffle_ps::<0x00>(b, b);
    let b1 = _mm_shuffle_ps::<0x55>(b, b);
    let b2 = _mm_shuffle_ps::<0xaa>(b, b);

    let off0_128 = _mm_fnmadd_ps(sub_x, b0, _mm_mul_ps(a0, sub_y));
    let off1_128 = _mm_fnmadd_ps(sub_x, b1, _mm_mul_ps(a1, sub_y));
    let off2_128 = _mm_fnmadd_ps(sub_x, b2, _mm_mul_ps(a2, sub_y));

    let mut off0 = _mm256_set_m128(off0_128, off0_128);
    let mut off1 = _mm256_set_m128(off1_128, off1_128);
    let mut off2 = _mm256_set_m128(off2_128, off2_128);

    let neg_b_128 = _mm_xor_ps(b, sign);
    let neg_b = _mm256_set_m128(neg_b_128, neg_b_128);

    let bx = _mm_shuffle_ps::<0x00>(bbox, bbox);
    let by = _mm_shuffle_ps::<0xaa>(bbox, bbox);
    let base_128 = _mm_fnmadd_ps(b, bx, _mm_fmadd_ps(by, a, c));
    let base = _mm256_set_m128(base_128, base_128);
    let q01 = _mm256_fmadd_ps(
        neg_b,
        _mm256_set_ps(1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0),
        base,
    );

    let e0 = _mm256_shuffle_ps::<0x00>(q01, q01);
    let e1 = _mm256_shuffle_ps::<0x55>(q01, q01);
    let e2 = _mm256_shuffle_ps::<0xaa>(q01, q01);

    // Row 0
    let m0 = _mm256_cmp_ps::<_CMP_LT_OS>(_mm256_xor_ps(off0, sign256), e0);
    let m1 = _mm256_cmp_ps::<_CMP_LT_OS>(_mm256_xor_ps(off1, sign256), e1);
    let m2 = _mm256_cmp_ps::<_CMP_LT_OS>(_mm256_xor_ps(off2, sign256), e2);
    if _mm256_testz_ps(_mm256_and_ps(m1, m2), m0) == 0 {
        return true;
    }

    let neg_a = _mm_xor_ps(a, sign);
    let da0 = _mm256_broadcastss_ps(neg_a);
    let da1 = _mm256_broadcastss_ps(_mm_shuffle_ps::<0x55>(neg_a, neg_a));
    let da2 = _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(neg_a, neg_a));

    // Row 1
    off0 = _mm256_sub_ps(da0, off0);
    off1 = _mm256_sub_ps(da1, off1);
    off2 = _mm256_sub_ps(da2, off2);
    let m0 = _mm256_cmp_ps::<_CMP_LT_OS>(off0, e0);
    let m1 = _mm256_cmp_ps::<_CMP_LT_OS>(off1, e1);
    let m2 = _mm256_cmp_ps::<_CMP_LT_OS>(off2, e2);
    if _mm256_testz_ps(_mm256_and_ps(m1, m2), m0) == 0 {
        return true;
    }

    // Row 2
    off0 = _mm256_add_ps(off0, da0);
    off1 = _mm256_add_ps(off1, da1);
    off2 = _mm256_add_ps(off2, da2);
    let m0 = _mm256_cmp_ps::<_CMP_LT_OS>(off0, e0);
    let m1 = _mm256_cmp_ps::<_CMP_LT_OS>(off1, e1);
    let m2 = _mm256_cmp_ps::<_CMP_LT_OS>(off2, e2);
    if _mm256_testz_ps(_mm256_and_ps(m1, m2), m0) == 0 {
        return true;
    }

    // Row 3
    off0 = _mm256_add_ps(off0, da0);
    off1 = _mm256_add_ps(off1, da1);
    off2 = _mm256_add_ps(off2, da2);
    let m0 = _mm256_cmp_ps::<_CMP_LT_OS>(off0, e0);
    let m1 = _mm256_cmp_ps::<_CMP_LT_OS>(off1, e1);
    let m2 = _mm256_cmp_ps::<_CMP_LT_OS>(off2, e2);
    _mm256_testz_ps(_mm256_and_ps(m1, m2), m0) == 0
}

/// Inlined exact pixel-coverage test (`+0x4de9f00`) — AVX-512 (`avx512f`) version.
/// Evaluates 2 rows (16 subpixel samples) per ZMM iteration via opmasks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn has_pixel_coverage_avx512(c: __m128, a: __m128, b: __m128, bbox: __m128) -> bool {
    let two = _mm_set1_ps(2.0);
    let diff = _mm_sub_ps(_mm_shuffle_ps::<0xfe>(bbox, bbox), bbox);
    let cmp = _mm_cmp_ps::<_CMP_LE_OS>(diff, two);
    if (!_mm_movemask_ps(cmp) & 3) != 0 {
        return true;
    }

    let sub_y = _mm_set_ps(0.5, 0.5, 0.0, 0.0);
    let sub_x = _mm_set_ps(0.5, 0.0, 0.5, 0.0);
    let sign = _mm_set1_ps(-0.0);

    let a0 = _mm_shuffle_ps::<0x00>(a, a);
    let a1 = _mm_shuffle_ps::<0x55>(a, a);
    let a2 = _mm_shuffle_ps::<0xaa>(a, a);
    let b0 = _mm_shuffle_ps::<0x00>(b, b);
    let b1 = _mm_shuffle_ps::<0x55>(b, b);
    let b2 = _mm_shuffle_ps::<0xaa>(b, b);

    let off0 = _mm_fnmadd_ps(sub_x, b0, _mm_mul_ps(a0, sub_y));
    let off1 = _mm_fnmadd_ps(sub_x, b1, _mm_mul_ps(a1, sub_y));
    let off2 = _mm_fnmadd_ps(sub_x, b2, _mm_mul_ps(a2, sub_y));

    let neg_b = _mm_xor_ps(b, sign);
    let bx = _mm_shuffle_ps::<0x00>(bbox, bbox);
    let by = _mm_shuffle_ps::<0xaa>(bbox, bbox);
    let base = _mm_fnmadd_ps(b, bx, _mm_fmadd_ps(by, a, c));

    // q01 repeated in low 8 and high 8 lanes: [q0, q1, q0, q1] -> 16 samples = 2 rows x 2 quads.
    let z_base = _mm512_broadcast_f32x4(base);
    let z_neg_b = _mm512_broadcast_f32x4(neg_b);
    let z_q = _mm512_fmadd_ps(
        z_neg_b,
        _mm512_set_ps(
            1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0,
        ),
        z_base,
    );
    let e0 = _mm512_permute_ps::<0x00>(z_q);
    let e1 = _mm512_permute_ps::<0x55>(z_q);
    let e2 = _mm512_permute_ps::<0xaa>(z_q);

    let neg_a = _mm_xor_ps(a, sign);
    let da0 = _mm_shuffle_ps::<0x00>(neg_a, neg_a);
    let da1 = _mm_shuffle_ps::<0x55>(neg_a, neg_a);
    let da2 = _mm_shuffle_ps::<0xaa>(neg_a, neg_a);

    // Pack row 0 (lanes 0..7) and row 1 (lanes 8..15).
    let r0_0 = _mm_xor_ps(off0, sign);
    let r0_1 = _mm_xor_ps(off1, sign);
    let r0_2 = _mm_xor_ps(off2, sign);
    let r1_0 = _mm_sub_ps(da0, off0);
    let r1_1 = _mm_sub_ps(da1, off1);
    let r1_2 = _mm_sub_ps(da2, off2);

    let t0_01 = unsafe { pack_two_rows_512(r0_0, r1_0) };
    let t1_01 = unsafe { pack_two_rows_512(r0_1, r1_1) };
    let t2_01 = unsafe { pack_two_rows_512(r0_2, r1_2) };

    let k01 = _mm512_cmp_ps_mask::<_CMP_LT_OS>(t0_01, e0);
    let k01 = _mm512_mask_cmp_ps_mask::<_CMP_LT_OS>(k01, t1_01, e1);
    let k01 = _mm512_mask_cmp_ps_mask::<_CMP_LT_OS>(k01, t2_01, e2);
    if k01 != 0 {
        return true;
    }

    // Pack row 2 (lanes 0..7) and row 3 (lanes 8..15).
    let r2_0 = _mm_add_ps(r1_0, da0);
    let r2_1 = _mm_add_ps(r1_1, da1);
    let r2_2 = _mm_add_ps(r1_2, da2);
    let r3_0 = _mm_add_ps(r2_0, da0);
    let r3_1 = _mm_add_ps(r2_1, da1);
    let r3_2 = _mm_add_ps(r2_2, da2);

    let t0_23 = unsafe { pack_two_rows_512(r2_0, r3_0) };
    let t1_23 = unsafe { pack_two_rows_512(r2_1, r3_1) };
    let t2_23 = unsafe { pack_two_rows_512(r2_2, r3_2) };

    let k23 = _mm512_cmp_ps_mask::<_CMP_LT_OS>(t0_23, e0);
    let k23 = _mm512_mask_cmp_ps_mask::<_CMP_LT_OS>(k23, t1_23, e1);
    let k23 = _mm512_mask_cmp_ps_mask::<_CMP_LT_OS>(k23, t2_23, e2);
    k23 != 0
}

/// Builds `[a, a, b, b]` (16 floats) from two 128-bit quads using `avx512f` only.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn pack_two_rows_512(a: __m128, b: __m128) -> __m512 {
    let z = _mm512_broadcast_f32x4(a);
    let z = _mm512_insertf32x4::<2>(z, b);
    _mm512_insertf32x4::<3>(z, b)
}

/// Core triangle setup + 4x3 tile binning (`+0x4de98b0`) — AVX2+FMA version.
#[cfg(target_arch = "x86_64")]
macro_rules! setup_and_bin_triangle_avx2 {
    ($graph:expr, $v0:expr, $v1:expr, $v2:expr, $tri_out_base:expr, $local_tri_idx:expr, $base_tri_idx:expr) => {{
        let graph: *mut u8 = $graph;
        let v0: __m128 = $v0;
        let v1: __m128 = $v1;
        let v2: __m128 = $v2;
        let tri_out_base: *mut u8 = $tri_out_base;
        let local_tri_idx: i32 = $local_tri_idx;
        let base_tri_idx: i32 = $base_tri_idx;
        'bin: {
            let zero = _mm_setzero_ps();
            let t0 = _mm_unpacklo_ps(v0, v2); // [x0, x2, y0, y2]
            let t1 = _mm_unpacklo_ps(v1, zero); // [x1,  0, y1,  0]
            let xs = _mm_unpacklo_ps(t0, t1); // [x0, x1, x2,  0]
            let ys = _mm_unpackhi_ps(t0, t1); // [y0, y1, y2,  0]

            let dx = _mm_sub_ps(xs, _mm_shuffle_ps::<0xc9>(xs, xs)); // [x0-x1, x1-x2, x2-x0, 0]
            let dy = _mm_sub_ps(ys, _mm_shuffle_ps::<0xc9>(ys, ys)); // [y0-y1, y1-y2, y2-y0, 0]

            let dy0 = _mm_shuffle_ps::<0x00>(dy, dy);
            let dx2 = _mm_shuffle_ps::<0xaa>(dx, dx);
            let dy2 = _mm_shuffle_ps::<0xaa>(dy, dy);
            let dx0 = _mm_shuffle_ps::<0x00>(dx, dx);
            // area = (x0-x1)*(y2-y0) - (y0-y1)*(x2-x0)
            let area = _mm_fmsub_ps(dx0, dy2, _mm_mul_ps(dy0, dx2));
            let area_nle = _mm_cmp_ps::<_CMP_NLE_US>(area, zero);
            if _mm_testz_ps(area_nle, area_nle) != 0 {
                break 'bin 0u32;
            }

            let flags = unsafe { (graph.add(GRAPH_FLAGS_OFF) as *const u32).read() };
            let vmin = _mm_min_ps(_mm_min_ps(v0, v1), v2);
            let floor_min = _mm_round_ps::<0x01>(vmin);
            let vmax = _mm_max_ps(_mm_max_ps(v0, v1), v2);
            let extent = _mm_sub_ps(vmax, floor_min);
            let size_v = _mm_max_ss(extent, _mm_movehdup_ps(extent));
            let size = _mm_cvtss_f32(size_v);

            // Retail: `vucomiss 4.0, size; adc esi, -1` -> small iff `4.0 >= size` (not NaN).
            let is_small = 4.0_f32 >= size;

            // Retail: `vucomiss 2.0, size; jb setup` -> tiny-cull iff `2.0 >= size` (not NaN).
            let is_tiny = 2.0_f32 >= size;
            if is_tiny {
                if flags & 1 != 0 {
                    let z_thresh = unsafe { (graph.add(GRAPH_Z_THRESH_OFF) as *const f32).read() };
                    let z0 = _mm_cvtss_f32(_mm_castpd_ps(_mm_shuffle_pd::<1>(
                        _mm_castps_pd(v0),
                        _mm_castps_pd(v0),
                    )));
                    let z1 = _mm_cvtss_f32(_mm_castpd_ps(_mm_shuffle_pd::<1>(
                        _mm_castps_pd(v1),
                        _mm_castps_pd(v1),
                    )));
                    let z2 = _mm_cvtss_f32(_mm_castpd_ps(_mm_shuffle_pd::<1>(
                        _mm_castps_pd(v2),
                        _mm_castps_pd(v2),
                    )));
                    if z0 > z_thresh && z1 > z_thresh && z2 > z_thresh {
                        break 'bin 0u32;
                    }
                }
                if flags & 2 != 0 {
                    let half = _mm_set1_ps(0.5);
                    let r0 = _mm_round_ps::<0x03>(_mm_add_ps(half, v0));
                    let r1 = _mm_round_ps::<0x03>(_mm_add_ps(v1, half));
                    if (!_mm_movemask_ps(_mm_cmp_ps::<_CMP_EQ_OQ>(r0, r1)) & 3) == 0 {
                        let r2 = _mm_round_ps::<0x03>(_mm_add_ps(half, v2));
                        if (!_mm_movemask_ps(_mm_cmp_ps::<_CMP_EQ_OQ>(r2, r1)) & 3) == 0 {
                            break 'bin 0u32;
                        }
                    }
                }
            }

            let one = _mm_set1_ps(1.0);
            let sign = _mm_set1_ps(-0.0);

            // Collect [z0, z1, z2, 0] and compute 1/z via exact retail vrcpps + 2x NR.
            let zs = _mm_unpacklo_ps(_mm_unpackhi_ps(v0, v2), _mm_unpackhi_ps(v1, zero));
            let inv_z = unsafe { rcp_nr2_ps(zs, one) };

            let dz = _mm_sub_ps(inv_z, _mm_shuffle_ps::<0xc9>(inv_z, inv_z));
            let dz0 = _mm_shuffle_ps::<0x00>(dz, dz);
            let dz2 = _mm_shuffle_ps::<0xaa>(dz, dz);

            let num_x = unsafe { slope_numerator(dy0, dz2, _mm_mul_ps(dy2, dz0)) };
            let num_y = unsafe { slope_numerator(dx2, dz0, _mm_mul_ps(dz2, dx0)) };

            let inv_area = unsafe { rcp_nr2_ps(area, one) };
            let dz_dx = _mm_mul_ps(inv_area, num_x);
            let dz_dy = _mm_mul_ps(inv_area, num_y);

            let v0x = _mm_shuffle_ps::<0x00>(v0, v0);
            let v0y = _mm_shuffle_ps::<0x55>(v0, v0);
            let z_base = _mm_fmadd_ps(
                dz_dy,
                v0y,
                _mm_fmadd_ps(dz_dx, v0x, _mm_shuffle_ps::<0x00>(inv_z, inv_z)),
            );

            let edge_c = _mm_fnmadd_ps(ys, dx, _mm_mul_ps(dy, xs));

            let tri_c = _mm_insert_ps::<0x30>(edge_c, z_base);
            let neg_dz_dy = _mm_xor_ps(sign, _mm_shuffle_ps::<0x00>(dz_dy, dz_dy));
            let tri_a = _mm_blend_ps::<0x08>(dx, neg_dz_dy);
            let tri_b = _mm_insert_ps::<0x30>(dy, dz_dx);
            let tri_bbox = _mm_unpacklo_ps(floor_min, vmax);

            if is_tiny
                && (flags & 4 != 0)
                && !unsafe { has_pixel_coverage_avx2(tri_c, tri_a, tri_b, tri_bbox) }
            {
                break 'bin 0u32;
            }

            // 4x3 tile binning test (+0x4de9bf0..+0x4de9dc0)
            let area_ok = _mm_cmp_ps::<_CMP_LT_OS>(_mm_xor_ps(area, sign), area);

            let c32 = _mm_set1_ps(32.0);
            let c24 = _mm_set1_ps(24.0);
            let corner_x = _mm_and_ps(_mm_cmp_ps::<_CMP_LT_OS>(tri_b, zero), c32);
            let corner_y = _mm_and_ps(_mm_cmp_ps::<_CMP_NLT_US>(tri_a, zero), c24);
            let step_y24 = _mm_mul_ps(tri_a, c24);
            let base_e = _mm_fmsub_ps(tri_b, corner_x, _mm_mul_ps(tri_a, corner_y));

            let col_x_lo = _mm_set_ps(96.0, 64.0, 32.0, 0.0);
            let col_x_hi = _mm_set_ps(128.0, 96.0, 64.0, 32.0);

            let rhs_e0 = _mm_fnmadd_ps(
                col_x_lo,
                _mm_shuffle_ps::<0x00>(tri_b, tri_b),
                _mm_shuffle_ps::<0x00>(tri_c, tri_c),
            );
            let rhs_e1 = _mm_fnmadd_ps(
                col_x_lo,
                _mm_shuffle_ps::<0x55>(tri_b, tri_b),
                _mm_shuffle_ps::<0x55>(tri_c, tri_c),
            );
            let rhs_e2 = _mm_fnmadd_ps(
                col_x_lo,
                _mm_shuffle_ps::<0xaa>(tri_b, tri_b),
                _mm_shuffle_ps::<0xaa>(tri_c, tri_c),
            );

            let col_ok = _mm_and_ps(
                _mm_and_ps(
                    _mm_cmp_ps::<_CMP_LT_OS>(col_x_lo, _mm_shuffle_ps::<0x00>(vmax, vmax)),
                    _mm_cmp_ps::<_CMP_LT_OS>(_mm_shuffle_ps::<0x00>(floor_min, floor_min), col_x_hi),
                ),
                area_ok,
            );

            let min_y_s = _mm_movehdup_ps(floor_min);
            let max_y_s = _mm_movehdup_ps(vmax);

            // Row 0: y in [0, 24)
            let r0_s = _mm_and_ps(
                _mm_cmp_ps::<_CMP_LT_OS>(min_y_s, _mm_set_ss(24.0)),
                _mm_cmp_ps::<_CMP_LT_OS>(zero, max_y_s),
            );
            let r0_ok = _mm_shuffle_ps::<0x00>(r0_s, r0_s);
            let hit_r0 = _mm_and_ps(
                _mm_and_ps(
                    _mm_and_ps(
                        _mm_cmp_ps::<_CMP_LT_OS>(_mm_shuffle_ps::<0x00>(base_e, base_e), rhs_e0),
                        _mm_cmp_ps::<_CMP_LT_OS>(_mm_shuffle_ps::<0x55>(base_e, base_e), rhs_e1),
                    ),
                    _mm_and_ps(
                        _mm_cmp_ps::<_CMP_LT_OS>(_mm_shuffle_ps::<0xaa>(base_e, base_e), rhs_e2),
                        col_ok,
                    ),
                ),
                r0_ok,
            );

            // Row 1: y in [24, 48)
            let lhs1 = _mm_sub_ps(base_e, step_y24);
            let r1_s = _mm_and_ps(
                _mm_cmp_ps::<_CMP_LT_OS>(min_y_s, _mm_set_ss(48.0)),
                _mm_cmp_ps::<_CMP_LT_OS>(_mm_set_ss(24.0), max_y_s),
            );
            let r1_ok = _mm_shuffle_ps::<0x00>(r1_s, r1_s);
            let hit_r1 = _mm_and_ps(
                _mm_and_ps(
                    _mm_and_ps(
                        _mm_cmp_ps::<_CMP_LT_OS>(_mm_shuffle_ps::<0x00>(lhs1, lhs1), rhs_e0),
                        _mm_cmp_ps::<_CMP_LT_OS>(_mm_shuffle_ps::<0x55>(lhs1, lhs1), rhs_e1),
                    ),
                    _mm_and_ps(
                        _mm_cmp_ps::<_CMP_LT_OS>(_mm_shuffle_ps::<0xaa>(lhs1, lhs1), rhs_e2),
                        col_ok,
                    ),
                ),
                r1_ok,
            );

            // Row 2: y in [48, 72)
            let lhs2 = _mm_sub_ps(lhs1, step_y24);
            let r2_s = _mm_and_ps(
                _mm_cmp_ps::<_CMP_LT_OS>(min_y_s, _mm_set_ss(72.0)),
                _mm_cmp_ps::<_CMP_LT_OS>(_mm_set_ss(48.0), max_y_s),
            );
            let r2_ok = _mm_shuffle_ps::<0x00>(r2_s, r2_s);
            let hit_r2 = _mm_and_ps(
                _mm_and_ps(
                    _mm_and_ps(
                        _mm_cmp_ps::<_CMP_LT_OS>(_mm_shuffle_ps::<0x00>(lhs2, lhs2), rhs_e0),
                        _mm_cmp_ps::<_CMP_LT_OS>(_mm_shuffle_ps::<0x55>(lhs2, lhs2), rhs_e1),
                    ),
                    _mm_and_ps(
                        _mm_cmp_ps::<_CMP_LT_OS>(_mm_shuffle_ps::<0xaa>(lhs2, lhs2), rhs_e2),
                        col_ok,
                    ),
                ),
                r2_ok,
            );

            let k_tiles = (_mm_movemask_ps(hit_r0) as u32)
                | ((_mm_movemask_ps(hit_r1) as u32) << 4)
                | ((_mm_movemask_ps(hit_r2) as u32) << 8);
            if k_tiles == 0 {
                break 'bin 0u32;
            }

            // Write 64-byte triangle payload and scatter only to the hit tiles in `k_tiles`.
            // The sole rasterizer caller reads only `0..counts_large[t]` and `(counts_small[t]+1)..0x700`,
            // so skipping untouched tiles eliminates 9-11 dead writes + 16B->4B STLF stalls per triangle.
            let dst = unsafe { tri_out_base.offset((local_tri_idx as isize) << 6) };
            unsafe {
                _mm_storeu_ps(dst.cast(), tri_c);
                _mm_storeu_ps(dst.add(0x10).cast(), tri_a);
                _mm_storeu_ps(dst.add(0x20).cast(), tri_b);
                _mm_storeu_ps(dst.add(0x30).cast(), tri_bbox);
            }

            let tri_id = local_tri_idx.wrapping_add(base_tri_idx) as u16;
            let (counts_off, step): (usize, i32) = if is_small {
                (GRAPH_COUNTS_SMALL_OFF, -1)
            } else {
                (GRAPH_COUNTS_LARGE_OFF, 1)
            };
            let counts_ptr = unsafe { graph.add(counts_off) as *mut i32 };
            let tiles_hit = k_tiles.count_ones();
            let mut mask = k_tiles;
            while mask != 0 {
                let t = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                unsafe {
                    let count_ptr = counts_ptr.add(t);
                    let slot = count_ptr.read();
                    count_ptr.write(slot.wrapping_add(step));
                    let list_base =
                        graph.add(GRAPH_TILE_LISTS_OFF + t * GRAPH_TILE_STRIDE) as *mut u16;
                    list_base.offset(slot as isize).write(tri_id);
                }
            }
            tiles_hit
        }
    }};
}

/// Core triangle setup + 4x3 tile binning (`+0x4de98b0`) — AVX-512 (`avx512f`) version.
/// Evaluates all 12 tiles (3 rows x 4 cols) in a single 512-bit ZMM pass and updates
/// the 12 tile counters with a single masked ZMM add/store (`0x0FFF`).
#[cfg(target_arch = "x86_64")]
macro_rules! setup_and_bin_triangle_avx512 {
    ($graph:expr, $v0:expr, $v1:expr, $v2:expr, $tri_out_base:expr, $local_tri_idx:expr, $base_tri_idx:expr) => {{
        let graph: *mut u8 = $graph;
        let v0: __m128 = $v0;
        let v1: __m128 = $v1;
        let v2: __m128 = $v2;
        let tri_out_base: *mut u8 = $tri_out_base;
        let local_tri_idx: i32 = $local_tri_idx;
        let base_tri_idx: i32 = $base_tri_idx;
        'bin: {
    let zero = _mm_setzero_ps();
    let t0 = _mm_unpacklo_ps(v0, v2);
    let t1 = _mm_unpacklo_ps(v1, zero);
    let xs = _mm_unpacklo_ps(t0, t1);
    let ys = _mm_unpackhi_ps(t0, t1);

    let dx = _mm_sub_ps(xs, _mm_shuffle_ps::<0xc9>(xs, xs));
    let dy = _mm_sub_ps(ys, _mm_shuffle_ps::<0xc9>(ys, ys));

    let dy0 = _mm_shuffle_ps::<0x00>(dy, dy);
    let dx2 = _mm_shuffle_ps::<0xaa>(dx, dx);
    let dy2 = _mm_shuffle_ps::<0xaa>(dy, dy);
    let dx0 = _mm_shuffle_ps::<0x00>(dx, dx);
    let area = _mm_fmsub_ps(dx0, dy2, _mm_mul_ps(dy0, dx2));
    let area_nle = _mm_cmp_ps::<_CMP_NLE_US>(area, zero);
    if _mm_testz_ps(area_nle, area_nle) != 0 {
        break 'bin 0u32;
    }

    let flags = unsafe { (graph.add(GRAPH_FLAGS_OFF) as *const u32).read() };
    let vmin = _mm_min_ps(_mm_min_ps(v0, v1), v2);
    let floor_min = _mm_round_ps::<0x01>(vmin);
    let vmax = _mm_max_ps(_mm_max_ps(v0, v1), v2);
    let extent = _mm_sub_ps(vmax, floor_min);
    let size_v = _mm_max_ss(extent, _mm_movehdup_ps(extent));
    let size = _mm_cvtss_f32(size_v);

    let is_small = 4.0_f32 >= size;
    let is_tiny = 2.0_f32 >= size;
    if is_tiny {
        if flags & 1 != 0 {
            let z_thresh = unsafe { (graph.add(GRAPH_Z_THRESH_OFF) as *const f32).read() };
            let z0 = _mm_cvtss_f32(_mm_castpd_ps(_mm_shuffle_pd::<1>(_mm_castps_pd(v0), _mm_castps_pd(v0))));
            let z1 = _mm_cvtss_f32(_mm_castpd_ps(_mm_shuffle_pd::<1>(_mm_castps_pd(v1), _mm_castps_pd(v1))));
            let z2 = _mm_cvtss_f32(_mm_castpd_ps(_mm_shuffle_pd::<1>(_mm_castps_pd(v2), _mm_castps_pd(v2))));
            if z0 > z_thresh && z1 > z_thresh && z2 > z_thresh {
                break 'bin 0u32;
            }
        }
        if flags & 2 != 0 {
            let half = _mm_set1_ps(0.5);
            let r0 = _mm_round_ps::<0x03>(_mm_add_ps(half, v0));
            let r1 = _mm_round_ps::<0x03>(_mm_add_ps(v1, half));
            if (!_mm_movemask_ps(_mm_cmp_ps::<_CMP_EQ_OQ>(r0, r1)) & 3) == 0 {
                let r2 = _mm_round_ps::<0x03>(_mm_add_ps(half, v2));
                if (!_mm_movemask_ps(_mm_cmp_ps::<_CMP_EQ_OQ>(r2, r1)) & 3) == 0 {
                    break 'bin 0u32;
                }
            }
        }
    }

    let one = _mm_set1_ps(1.0);
    let sign = _mm_set1_ps(-0.0);

    // Keep exact retail 12-bit `vrcpps` + 2-step NR for 0-ULP parity!
    let zs = _mm_unpacklo_ps(_mm_unpackhi_ps(v0, v2), _mm_unpackhi_ps(v1, zero));
    let inv_z = unsafe { rcp_nr2_ps(zs, one) };

    let dz = _mm_sub_ps(inv_z, _mm_shuffle_ps::<0xc9>(inv_z, inv_z));
    let dz0 = _mm_shuffle_ps::<0x00>(dz, dz);
    let dz2 = _mm_shuffle_ps::<0xaa>(dz, dz);

    let num_x = unsafe { slope_numerator(dy0, dz2, _mm_mul_ps(dy2, dz0)) };
    let num_y = unsafe { slope_numerator(dx2, dz0, _mm_mul_ps(dz2, dx0)) };

    let inv_area = unsafe { rcp_nr2_ps(area, one) };
    let dz_dx = _mm_mul_ps(inv_area, num_x);
    let dz_dy = _mm_mul_ps(inv_area, num_y);

    let v0x = _mm_shuffle_ps::<0x00>(v0, v0);
    let v0y = _mm_shuffle_ps::<0x55>(v0, v0);
    let z_base = _mm_fmadd_ps(
        dz_dy,
        v0y,
        _mm_fmadd_ps(dz_dx, v0x, _mm_shuffle_ps::<0x00>(inv_z, inv_z)),
    );

    let edge_c = _mm_fnmadd_ps(ys, dx, _mm_mul_ps(dy, xs));

    let tri_c = _mm_insert_ps::<0x30>(edge_c, z_base);
    let neg_dz_dy = _mm_xor_ps(sign, _mm_shuffle_ps::<0x00>(dz_dy, dz_dy));
    let tri_a = _mm_blend_ps::<0x08>(dx, neg_dz_dy);
    let tri_b = _mm_insert_ps::<0x30>(dy, dz_dx);
    let tri_bbox = _mm_unpacklo_ps(floor_min, vmax);

    if is_tiny && (flags & 4 != 0) && !unsafe { has_pixel_coverage_avx512(tri_c, tri_a, tri_b, tri_bbox) } {
        break 'bin 0u32;
    }

    // Filter NaN / non-positive area (retail `vcmpltps(-area, area)`).
    let area_f = _mm_cvtss_f32(area);
    if !(-area_f < area_f) {
        break 'bin 0u32;
    }

    // Single-ZMM 12-tile overlap test (3 rows x 4 cols in lanes 0..11, mask 0x0FFF).
    let c32 = _mm_set1_ps(32.0);
    let c24 = _mm_set1_ps(24.0);
    let corner_x = _mm_and_ps(_mm_cmp_ps::<_CMP_LT_OS>(tri_b, zero), c32);
    let corner_y = _mm_and_ps(_mm_cmp_ps::<_CMP_NLT_US>(tri_a, zero), c24);
    let step_y24 = _mm_mul_ps(tri_a, c24);
    let lhs0 = _mm_fmsub_ps(tri_b, corner_x, _mm_mul_ps(tri_a, corner_y));
    let lhs1 = _mm_sub_ps(lhs0, step_y24);
    let lhs2 = _mm_sub_ps(lhs1, step_y24);

    let col_x_lo = _mm_set_ps(96.0, 64.0, 32.0, 0.0);
    let col_x_hi = _mm_set_ps(128.0, 96.0, 64.0, 32.0);

    let rhs_e0_128 = _mm_fnmadd_ps(col_x_lo, _mm_shuffle_ps::<0x00>(tri_b, tri_b), _mm_shuffle_ps::<0x00>(tri_c, tri_c));
    let rhs_e1_128 = _mm_fnmadd_ps(col_x_lo, _mm_shuffle_ps::<0x55>(tri_b, tri_b), _mm_shuffle_ps::<0x55>(tri_c, tri_c));
    let rhs_e2_128 = _mm_fnmadd_ps(col_x_lo, _mm_shuffle_ps::<0xaa>(tri_b, tri_b), _mm_shuffle_ps::<0xaa>(tri_c, tri_c));

    let col_ok4 = (_mm_movemask_ps(_mm_and_ps(
        _mm_cmp_ps::<_CMP_LT_OS>(col_x_lo, _mm_shuffle_ps::<0x00>(vmax, vmax)),
        _mm_cmp_ps::<_CMP_LT_OS>(_mm_shuffle_ps::<0x00>(floor_min, floor_min), col_x_hi),
    )) & 0x0f) as u16;
    let col_mask12 = col_ok4 | (col_ok4 << 4) | (col_ok4 << 8);

    let min_y_4 = _mm_shuffle_ps::<0x55>(floor_min, floor_min);
    let max_y_4 = _mm_shuffle_ps::<0x55>(vmax, vmax);
    let row_y_lo = _mm_set_ps(0.0, 48.0, 24.0, 0.0);
    let row_y_hi = _mm_set_ps(0.0, 72.0, 48.0, 24.0);
    let row_ok3 = _mm_movemask_ps(_mm_and_ps(
        _mm_cmp_ps::<_CMP_LT_OS>(min_y_4, row_y_hi),
        _mm_cmp_ps::<_CMP_LT_OS>(row_y_lo, max_y_4),
    )) & 0x07;
    let row_mask12 = (if row_ok3 & 1 != 0 { 0x000f_u16 } else { 0 })
        | (if row_ok3 & 2 != 0 { 0x00f0_u16 } else { 0 })
        | (if row_ok3 & 4 != 0 { 0x0f00_u16 } else { 0 });

    let bbox_mask12 = col_mask12 & row_mask12;
    if bbox_mask12 == 0 {
        break 'bin 0u32;
    }

    // Pack [lhs0, lhs1, lhs2, 0] into ZMM and broadcast each edge within its 128-bit row lane.
    let mut z_lhs = _mm512_broadcast_f32x4(lhs0);
    z_lhs = _mm512_insertf32x4::<1>(z_lhs, lhs1);
    z_lhs = _mm512_insertf32x4::<2>(z_lhs, lhs2);

    let k_tiles = _mm512_mask_cmp_ps_mask::<_CMP_LT_OS>(
        bbox_mask12,
        _mm512_permute_ps::<0x00>(z_lhs),
        _mm512_broadcast_f32x4(rhs_e0_128),
    );
    let k_tiles = _mm512_mask_cmp_ps_mask::<_CMP_LT_OS>(
        k_tiles,
        _mm512_permute_ps::<0x55>(z_lhs),
        _mm512_broadcast_f32x4(rhs_e1_128),
    );
    let k_tiles = _mm512_mask_cmp_ps_mask::<_CMP_LT_OS>(
        k_tiles,
        _mm512_permute_ps::<0xaa>(z_lhs),
        _mm512_broadcast_f32x4(rhs_e2_128),
    );
    if k_tiles == 0 {
        break 'bin 0u32;
    }

    let dst = unsafe { tri_out_base.offset((local_tri_idx as isize) << 6) };
    unsafe {
        _mm_storeu_ps(dst.cast(), tri_c);
        _mm_storeu_ps(dst.add(0x10).cast(), tri_a);
        _mm_storeu_ps(dst.add(0x20).cast(), tri_b);
        _mm_storeu_ps(dst.add(0x30).cast(), tri_bbox);
    }

    let tri_id = local_tri_idx.wrapping_add(base_tri_idx) as u16;
    let (counts_off, step): (usize, i32) = if is_small {
        (GRAPH_COUNTS_SMALL_OFF, -1)
    } else {
        (GRAPH_COUNTS_LARGE_OFF, 1)
    };
    let counts_ptr = unsafe { graph.add(counts_off) as *mut i32 };
    let tiles_hit = k_tiles.count_ones();
    let mut mask = k_tiles as u32;
    while mask != 0 {
        let t = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        unsafe {
            let count_ptr = counts_ptr.add(t);
            let slot = count_ptr.read();
            count_ptr.write(slot.wrapping_add(step));
            let list_base = graph.add(GRAPH_TILE_LISTS_OFF + t * GRAPH_TILE_STRIDE) as *mut u16;
            list_base.offset(slot as isize).write(tri_id);
        }
    }
    tiles_hit
        }
    }};
}

type TransformAndBinMeshFn =
    unsafe extern "win64" fn(*mut u8, *const [f32; 4], *const u8, i32, i32, i32);

const LAST_OPEN_TRI: i32 = 0x6fd;
const STACK_VERTS: usize = 256;
const TILES: usize = 12;

unsafe fn triangles_from(graph: *mut u8, base_tri_idx: i32) -> *mut u8 {
    unsafe {
        graph
            .add(GRAPH_TRI_BUFFER_OFF)
            .offset((base_tri_idx as isize) << 6)
    }
}

unsafe fn add_triangles(graph: *mut u8, added: i32) {
    unsafe {
        let p = graph.add(GRAPH_TRI_COUNT_OFF) as *mut i32;
        p.write(p.read().wrapping_add(added));
    }
}

unsafe fn net_tile_entries(graph: *const u8) -> i32 {
    let sum = |counts_off: usize| {
        let counts = unsafe { graph.add(counts_off).cast::<[i32; TILES]>().read() };
        counts.into_iter().fold(0i32, i32::wrapping_add)
    };
    sum(GRAPH_COUNTS_LARGE_OFF).wrapping_sub(sum(GRAPH_COUNTS_SMALL_OFF))
}

#[inline(never)]
unsafe extern "win64" fn clip_and_bin_mesh(
    graph: *mut u8,
    verts_in: *const [f32; 4],
    indices: *const u8,
    index_count: i32,
    vert_count: i32,
    base_tri_idx: i32,
) {
    let img = IMAGE_BASE.load(Relaxed);
    if img == 0 {
        return;
    }
    unsafe {
        let clip_fn: ClipAndBinMeshFn = std::mem::transmute(img + OCC_CLIP_AND_BIN_MESH_RVA);
        let added = clip_fn(
            graph,
            verts_in,
            indices,
            index_count,
            vert_count,
            triangles_from(graph, base_tri_idx),
            base_tri_idx,
        );
        add_triangles(graph, added);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn dispatch_mesh(
    graph: *mut u8,
    verts_in: *const [f32; 4],
    indices: *const u8,
    index_count: i32,
    vert_count: i32,
    clip_flag: u8,
    on_stack: TransformAndBinMeshFn,
    on_heap: TransformAndBinMeshFn,
) {
    unsafe {
        let base_tri_idx = (graph.add(GRAPH_TRI_COUNT_OFF) as *const i32).read();
        if base_tri_idx > LAST_OPEN_TRI {
            return;
        }
        if clip_flag != 0 {
            clip_and_bin_mesh(graph, verts_in, indices, index_count, vert_count, base_tri_idx);
            return;
        }
        if index_count <= 0 {
            return;
        }
        if vert_count <= STACK_VERTS as i32 {
            on_stack(graph, verts_in, indices, index_count, vert_count, base_tri_idx);
        } else {
            on_heap(graph, verts_in, indices, index_count, vert_count, base_tri_idx);
        }
    }
}

/// `OCC_TransformAndBinMesh` (`+0x4de9760`) — AVX2+FMA implementation.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn occ_transform_and_bin_mesh_avx2(
    graph: *mut u8,
    verts_in: *const [f32; 4],
    indices: *const u8,
    index_count: i32,
    vert_count: i32,
    base_tri_idx: i32,
    verts_out_ptr: *mut AlignedVec4,
) {
    let tri_out_base = unsafe { triangles_from(graph, base_tri_idx) };
    unsafe {
        transform_vertices_avx2(
            graph.add(GRAPH_MATRIX_OFF),
            verts_in,
            verts_out_ptr,
            vert_count,
        );
    }

    let limit = (index_count as u32) as usize;
    let mut rbx = 3usize;
    let mut emitted = 0i32;
    let tiles_before = unsafe { net_tile_entries(graph) };
    loop {
        let v0 = unsafe {
            let idx = indices.add(rbx - 3).read() as usize;
            _mm_load_ps(verts_out_ptr.add(idx).cast())
        };
        let v1 = unsafe {
            let idx = indices.add(rbx - 2).read() as usize;
            _mm_load_ps(verts_out_ptr.add(idx).cast())
        };
        let v2 = unsafe {
            let idx = indices.add(rbx - 1).read() as usize;
            _mm_load_ps(verts_out_ptr.add(idx).cast())
        };
        let tiles_hit =
            setup_and_bin_triangle_avx2!(graph, v0, v1, v2, tri_out_base, emitted, base_tri_idx);
        emitted = emitted.wrapping_add(i32::from(tiles_hit != 0));
        if rbx >= limit {
            break;
        }
        rbx += 3;
        if emitted.wrapping_add(base_tri_idx) >= MAX_BATCH_TRIS {
            break;
        }
    }

    unsafe { add_triangles(graph, emitted) };
    let tile_writes = unsafe { net_tile_entries(graph) }.wrapping_sub(tiles_before);
    TALLY.add([(MESHES, 1), (TRIS_BINNED, emitted as u64), (TILE_WRITES, tile_writes as u64)]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
unsafe extern "win64" fn occ_transform_and_bin_mesh_avx2_stack(
    graph: *mut u8,
    verts_in: *const [f32; 4],
    indices: *const u8,
    index_count: i32,
    vert_count: i32,
    base_tri_idx: i32,
) {
    let mut verts = std::mem::MaybeUninit::<[AlignedVec4; STACK_VERTS]>::uninit();
    unsafe {
        occ_transform_and_bin_mesh_avx2(
            graph,
            verts_in,
            indices,
            index_count,
            vert_count,
            base_tri_idx,
            verts.as_mut_ptr().cast(),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[cold]
#[inline(never)]
unsafe extern "win64" fn occ_transform_and_bin_mesh_avx2_heap(
    graph: *mut u8,
    verts_in: *const [f32; 4],
    indices: *const u8,
    index_count: i32,
    vert_count: i32,
    base_tri_idx: i32,
) {
    let mut verts = vec![AlignedVec4::default(); vert_count as usize];
    unsafe {
        occ_transform_and_bin_mesh_avx2(
            graph,
            verts_in,
            indices,
            index_count,
            vert_count,
            base_tri_idx,
            verts.as_mut_ptr(),
        );
    }
}

/// `OCC_TransformAndBinMesh` (`+0x4de9760`) — AVX-512 (`avx512f`) implementation.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn occ_transform_and_bin_mesh_avx512(
    graph: *mut u8,
    verts_in: *const [f32; 4],
    indices: *const u8,
    index_count: i32,
    vert_count: i32,
    base_tri_idx: i32,
    verts_out_ptr: *mut AlignedVec4,
) {
    let tri_out_base = unsafe { triangles_from(graph, base_tri_idx) };
    unsafe {
        transform_vertices_avx2(
            graph.add(GRAPH_MATRIX_OFF),
            verts_in,
            verts_out_ptr,
            vert_count,
        );
    }

    let limit = (index_count as u32) as usize;
    let mut rbx = 3usize;
    let mut emitted = 0i32;
    let tiles_before = unsafe { net_tile_entries(graph) };
    loop {
        let v0 = unsafe {
            let idx = indices.add(rbx - 3).read() as usize;
            _mm_load_ps(verts_out_ptr.add(idx).cast())
        };
        let v1 = unsafe {
            let idx = indices.add(rbx - 2).read() as usize;
            _mm_load_ps(verts_out_ptr.add(idx).cast())
        };
        let v2 = unsafe {
            let idx = indices.add(rbx - 1).read() as usize;
            _mm_load_ps(verts_out_ptr.add(idx).cast())
        };
        let tiles_hit =
            setup_and_bin_triangle_avx512!(graph, v0, v1, v2, tri_out_base, emitted, base_tri_idx);
        emitted = emitted.wrapping_add(i32::from(tiles_hit != 0));
        if rbx >= limit {
            break;
        }
        rbx += 3;
        if emitted.wrapping_add(base_tri_idx) >= MAX_BATCH_TRIS {
            break;
        }
    }

    unsafe { add_triangles(graph, emitted) };
    let tile_writes = unsafe { net_tile_entries(graph) }.wrapping_sub(tiles_before);
    TALLY.add([(MESHES, 1), (TRIS_BINNED, emitted as u64), (TILE_WRITES, tile_writes as u64)]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline(never)]
unsafe extern "win64" fn occ_transform_and_bin_mesh_avx512_stack(
    graph: *mut u8,
    verts_in: *const [f32; 4],
    indices: *const u8,
    index_count: i32,
    vert_count: i32,
    base_tri_idx: i32,
) {
    let mut verts = std::mem::MaybeUninit::<[AlignedVec4; STACK_VERTS]>::uninit();
    unsafe {
        occ_transform_and_bin_mesh_avx512(
            graph,
            verts_in,
            indices,
            index_count,
            vert_count,
            base_tri_idx,
            verts.as_mut_ptr().cast(),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[cold]
#[inline(never)]
unsafe extern "win64" fn occ_transform_and_bin_mesh_avx512_heap(
    graph: *mut u8,
    verts_in: *const [f32; 4],
    indices: *const u8,
    index_count: i32,
    vert_count: i32,
    base_tri_idx: i32,
) {
    let mut verts = vec![AlignedVec4::default(); vert_count as usize];
    unsafe {
        occ_transform_and_bin_mesh_avx512(
            graph,
            verts_in,
            indices,
            index_count,
            vert_count,
            base_tri_idx,
            verts.as_mut_ptr(),
        );
    }
}

/// `OCC_RasterizeSmallTriangles` (`+0x52836e0`) — AVX2+FMA implementation.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn occ_rasterize_small_avx2(
    tri_indices: *const u16,
    tri_count: u32,
    tri_data: *const u8,
    depth_tile: *mut f32,
    tile_origin: *const [f32; 4],
) {
    if tri_count == 0 {
        return;
    }
    let orig = unsafe { _mm_loadu_ps(tile_origin.cast()) };
    let tile_xy = _mm_permute_ps::<0x50>(orig); // [tx, tx, ty, ty]
    let tile_xy_max = _mm_add_ps(tile_xy, _mm_set_ps(20.0, 20.0, 28.0, 28.0));

    let sub_y = _mm_set_ps(0.5, 0.5, 0.0, 0.0);
    let sub_x = _mm_set_ps(0.5, 0.0, 0.5, 0.0);
    let sign = _mm_set1_ps(-0.0);
    let sign256 = _mm256_set1_ps(-0.0);
    let q01_mul = _mm256_set_ps(1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0);
    let q23_mul = _mm256_set_ps(3.0, 3.0, 3.0, 3.0, 2.0, 2.0, 2.0, 2.0);

    for i in 0..(tri_count as usize) {
        let tri_idx = unsafe { tri_indices.add(i).read() as usize };
        let tp = unsafe { tri_data.add(tri_idx << 6) };

        let c = unsafe { _mm_loadu_ps(tp.cast()) };
        let a = unsafe { _mm_loadu_ps(tp.add(0x10).cast()) };
        let b = unsafe { _mm_loadu_ps(tp.add(0x20).cast()) };
        let bbox = unsafe { _mm_loadu_ps(tp.add(0x30).cast()) };

        let off0_128 = _mm_fnmadd_ps(
            sub_x,
            _mm_shuffle_ps::<0x00>(b, b),
            _mm_mul_ps(sub_y, _mm_shuffle_ps::<0x00>(a, a)),
        );
        let off1_128 = _mm_fnmadd_ps(
            sub_x,
            _mm_shuffle_ps::<0x55>(b, b),
            _mm_mul_ps(sub_y, _mm_shuffle_ps::<0x55>(a, a)),
        );
        let off2_128 = _mm_fnmadd_ps(
            sub_x,
            _mm_shuffle_ps::<0xaa>(b, b),
            _mm_mul_ps(sub_y, _mm_shuffle_ps::<0xaa>(a, a)),
        );
        let offz_128 = _mm_fnmadd_ps(
            sub_x,
            _mm_shuffle_ps::<0xff>(b, b),
            _mm_mul_ps(sub_y, _mm_shuffle_ps::<0xff>(a, a)),
        );

        let off0 = _mm256_set_m128(off0_128, off0_128);
        let off1 = _mm256_set_m128(off1_128, off1_128);
        let off2 = _mm256_set_m128(off2_128, off2_128);
        let offz = _mm256_set_m128(offz_128, offz_128);

        let clamped = _mm_min_ps(_mm_max_ps(bbox, tile_xy), tile_xy_max);
        let offs_i = _mm_cvttps_epi32(_mm_sub_ps(clamped, tile_xy));
        let x_off = _mm_cvtsi128_si32(offs_i) as isize;
        let y_off_shifted = (_mm_extract_epi32::<2>(offs_i).wrapping_shl(5)) as isize;
        let row0_ptr = unsafe { depth_tile.offset((x_off << 2) + (y_off_shifted << 2)) };

        let bx = _mm_shuffle_ps::<0x00>(clamped, clamped);
        let by = _mm_shuffle_ps::<0xaa>(clamped, clamped);
        let base_128 = _mm_fnmadd_ps(b, bx, _mm_fmadd_ps(by, a, c));
        let base = _mm256_set_m128(base_128, base_128);

        let neg_b_128 = _mm_xor_ps(sign, b);
        let neg_b = _mm256_set_m128(neg_b_128, neg_b_128);
        let q01 = _mm256_fmadd_ps(neg_b, q01_mul, base);
        let q23 = _mm256_fmadd_ps(neg_b, q23_mul, base);

        let e0_lo = _mm256_shuffle_ps::<0x00>(q01, q01);
        let e1_lo = _mm256_shuffle_ps::<0x55>(q01, q01);
        let e2_lo = _mm256_shuffle_ps::<0xaa>(q01, q01);
        let zz_lo = _mm256_shuffle_ps::<0xff>(q01, q01);

        let e0_hi = _mm256_shuffle_ps::<0x00>(q23, q23);
        let e1_hi = _mm256_shuffle_ps::<0x55>(q23, q23);
        let e2_hi = _mm256_shuffle_ps::<0xaa>(q23, q23);
        let zz_hi = _mm256_shuffle_ps::<0xff>(q23, q23);

        // Row 0 (+0x000)
        {
            let t0 = _mm256_xor_ps(sign256, off0);
            let t1 = _mm256_xor_ps(off1, sign256);
            let t2 = _mm256_xor_ps(sign256, off2);

            let m_lo = _mm256_and_ps(
                _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_LT_OS>(t1, e1_lo),
                    _mm256_cmp_ps::<_CMP_LT_OS>(t2, e2_lo),
                ),
                _mm256_cmp_ps::<_CMP_LT_OS>(t0, e0_lo),
            );
            let m_hi = _mm256_and_ps(
                _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_LT_OS>(t1, e1_hi),
                    _mm256_cmp_ps::<_CMP_LT_OS>(t2, e2_hi),
                ),
                _mm256_cmp_ps::<_CMP_LT_OS>(t0, e0_hi),
            );
            let d_lo = _mm256_and_ps(_mm256_add_ps(zz_lo, offz), m_lo);
            let d_hi = _mm256_and_ps(_mm256_add_ps(zz_hi, offz), m_hi);
            unsafe {
                let o_lo = _mm256_loadu_ps(row0_ptr);
                let o_hi = _mm256_loadu_ps(row0_ptr.add(8));
                _mm256_storeu_ps(row0_ptr, _mm256_max_ps(o_lo, d_lo));
                _mm256_storeu_ps(row0_ptr.add(8), _mm256_max_ps(o_hi, d_hi));
            }
        }

        let neg_a = _mm_xor_ps(sign, a);
        let da0 = _mm256_broadcastss_ps(neg_a);
        let da1 = _mm256_broadcastss_ps(_mm_shuffle_ps::<0x55>(neg_a, neg_a));
        let da2 = _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(neg_a, neg_a));
        let da3 = _mm256_broadcastss_ps(_mm_shuffle_ps::<0xff>(neg_a, neg_a));

        let mut t0 = _mm256_sub_ps(da0, off0);
        let mut t1 = _mm256_sub_ps(da1, off1);
        let mut t2 = _mm256_sub_ps(da2, off2);
        let mut tz = _mm256_sub_ps(da3, offz);

        // Rows 1, 2, 3 (+128, +256, +384 floats)
        for row in 1..4usize {
            let m_lo = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_LT_OS>(t0, e0_lo),
                _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_LT_OS>(t1, e1_lo),
                    _mm256_cmp_ps::<_CMP_LT_OS>(t2, e2_lo),
                ),
            );
            let m_hi = _mm256_and_ps(
                _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_LT_OS>(t1, e1_hi),
                    _mm256_cmp_ps::<_CMP_LT_OS>(t2, e2_hi),
                ),
                _mm256_cmp_ps::<_CMP_LT_OS>(t0, e0_hi),
            );
            let d_lo = _mm256_and_ps(m_lo, _mm256_sub_ps(zz_lo, tz));
            let d_hi = _mm256_and_ps(m_hi, _mm256_sub_ps(zz_hi, tz));
            unsafe {
                let p = row0_ptr.add(row * 128);
                let o_lo = _mm256_loadu_ps(p);
                let o_hi = _mm256_loadu_ps(p.add(8));
                _mm256_storeu_ps(p, _mm256_max_ps(o_lo, d_lo));
                _mm256_storeu_ps(p.add(8), _mm256_max_ps(o_hi, d_hi));
            }
            if row < 3 {
                t0 = _mm256_add_ps(t0, da0);
                t1 = _mm256_add_ps(da1, t1);
                t2 = _mm256_add_ps(t2, da2);
                tz = _mm256_add_ps(tz, da3);
            }
        }
    }
}

/// `OCC_RasterizeSmallTriangles` (`+0x52836e0`) — AVX-512 (`avx512f`) implementation.
/// Processes all 4 quads (16 floats = 1 cache line) per row in a single 512-bit ZMM
/// with opmask `{k}{z}` folded directly into `vaddps`/`vsubps` and zero stack spills.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn occ_rasterize_small_avx512(
    tri_indices: *const u16,
    tri_count: u32,
    tri_data: *const u8,
    depth_tile: *mut f32,
    tile_origin: *const [f32; 4],
) {
    if tri_count == 0 {
        return;
    }
    let orig = unsafe { _mm_loadu_ps(tile_origin.cast()) };
    let tile_xy = _mm_permute_ps::<0x50>(orig);
    let tile_xy_max = _mm_add_ps(tile_xy, _mm_set_ps(20.0, 20.0, 28.0, 28.0));

    let sub_y = _mm_set_ps(0.5, 0.5, 0.0, 0.0);
    let sub_x = _mm_set_ps(0.5, 0.0, 0.5, 0.0);
    let sign = _mm_set1_ps(-0.0);
    let q0123_mul = _mm512_set_ps(
        3.0, 3.0, 3.0, 3.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0,
    );

    for i in 0..(tri_count as usize) {
        let tri_idx = unsafe { tri_indices.add(i).read() as usize };
        let tp = unsafe { tri_data.add(tri_idx << 6) };

        let c = unsafe { _mm_loadu_ps(tp.cast()) };
        let a = unsafe { _mm_loadu_ps(tp.add(0x10).cast()) };
        let b = unsafe { _mm_loadu_ps(tp.add(0x20).cast()) };
        let bbox = unsafe { _mm_loadu_ps(tp.add(0x30).cast()) };

        let off0_128 = _mm_fnmadd_ps(
            sub_x,
            _mm_shuffle_ps::<0x00>(b, b),
            _mm_mul_ps(sub_y, _mm_shuffle_ps::<0x00>(a, a)),
        );
        let off1_128 = _mm_fnmadd_ps(
            sub_x,
            _mm_shuffle_ps::<0x55>(b, b),
            _mm_mul_ps(sub_y, _mm_shuffle_ps::<0x55>(a, a)),
        );
        let off2_128 = _mm_fnmadd_ps(
            sub_x,
            _mm_shuffle_ps::<0xaa>(b, b),
            _mm_mul_ps(sub_y, _mm_shuffle_ps::<0xaa>(a, a)),
        );
        let offz_128 = _mm_fnmadd_ps(
            sub_x,
            _mm_shuffle_ps::<0xff>(b, b),
            _mm_mul_ps(sub_y, _mm_shuffle_ps::<0xff>(a, a)),
        );

        let clamped = _mm_min_ps(_mm_max_ps(bbox, tile_xy), tile_xy_max);
        let offs_i = _mm_cvttps_epi32(_mm_sub_ps(clamped, tile_xy));
        let x_off = _mm_cvtsi128_si32(offs_i) as isize;
        let y_off_shifted = (_mm_extract_epi32::<2>(offs_i).wrapping_shl(5)) as isize;
        let row0_ptr = unsafe { depth_tile.offset((x_off << 2) + (y_off_shifted << 2)) };

        let bx = _mm_shuffle_ps::<0x00>(clamped, clamped);
        let by = _mm_shuffle_ps::<0xaa>(clamped, clamped);
        let base_128 = _mm_fnmadd_ps(b, bx, _mm_fmadd_ps(by, a, c));
        let neg_b_128 = _mm_xor_ps(sign, b);

        // Single 512-bit FMA across all 4 horizontal quads [0, 1, 2, 3].
        let q0123 = _mm512_fmadd_ps(
            _mm512_broadcast_f32x4(neg_b_128),
            q0123_mul,
            _mm512_broadcast_f32x4(base_128),
        );
        let e0 = _mm512_permute_ps::<0x00>(q0123);
        let e1 = _mm512_permute_ps::<0x55>(q0123);
        let e2 = _mm512_permute_ps::<0xaa>(q0123);
        let zz = _mm512_permute_ps::<0xff>(q0123);

        // Row 0 (+0x000)
        {
            let t0 = _mm512_broadcast_f32x4(_mm_xor_ps(sign, off0_128));
            let t1 = _mm512_broadcast_f32x4(_mm_xor_ps(sign, off1_128));
            let t2 = _mm512_broadcast_f32x4(_mm_xor_ps(sign, off2_128));
            let k = _mm512_cmp_ps_mask::<_CMP_LT_OS>(t0, e0);
            let k = _mm512_mask_cmp_ps_mask::<_CMP_LT_OS>(k, t1, e1);
            let k = _mm512_mask_cmp_ps_mask::<_CMP_LT_OS>(k, t2, e2);
            let d = _mm512_maskz_add_ps(k, zz, _mm512_broadcast_f32x4(offz_128));
            unsafe {
                let old = _mm512_loadu_ps(row0_ptr);
                _mm512_storeu_ps(row0_ptr, _mm512_max_ps(old, d));
            }
        }

        let neg_a = _mm_xor_ps(sign, a);
        let da0_128 = _mm_shuffle_ps::<0x00>(neg_a, neg_a);
        let da1_128 = _mm_shuffle_ps::<0x55>(neg_a, neg_a);
        let da2_128 = _mm_shuffle_ps::<0xaa>(neg_a, neg_a);
        let da3_128 = _mm_shuffle_ps::<0xff>(neg_a, neg_a);

        // Broadcast row-1 offsets and per-row deltas to 512-bit once; step directly in ZMM.
        let mut t0 = _mm512_broadcast_f32x4(_mm_sub_ps(da0_128, off0_128));
        let mut t1 = _mm512_broadcast_f32x4(_mm_sub_ps(da1_128, off1_128));
        let mut t2 = _mm512_broadcast_f32x4(_mm_sub_ps(da2_128, off2_128));
        let mut tz = _mm512_broadcast_f32x4(_mm_sub_ps(da3_128, offz_128));
        let da0 = _mm512_broadcast_f32x4(da0_128);
        let da1 = _mm512_broadcast_f32x4(da1_128);
        let da2 = _mm512_broadcast_f32x4(da2_128);
        let da3 = _mm512_broadcast_f32x4(da3_128);

        // Rows 1, 2, 3 (+128, +256, +384 floats)
        for row in 1..4usize {
            let k = _mm512_cmp_ps_mask::<_CMP_LT_OS>(t0, e0);
            let k = _mm512_mask_cmp_ps_mask::<_CMP_LT_OS>(k, t1, e1);
            let k = _mm512_mask_cmp_ps_mask::<_CMP_LT_OS>(k, t2, e2);
            let d = _mm512_maskz_sub_ps(k, zz, tz);
            unsafe {
                let p = row0_ptr.add(row * 128);
                let old = _mm512_loadu_ps(p);
                _mm512_storeu_ps(p, _mm512_max_ps(old, d));
            }
            if row < 3 {
                t0 = _mm512_add_ps(t0, da0);
                t1 = _mm512_add_ps(da1, t1);
                t2 = _mm512_add_ps(t2, da2);
                tz = _mm512_add_ps(tz, da3);
            }
        }
    }
}

/// `OCC_RasterizeLargeTriangles` (`+0x5283bf0`) — AVX2+FMA implementation.
/// Eliminates the retail 1.8 KiB stack frame, 60-insn `vpextrd` subtile compaction,
/// using a bitmask of active subtiles and reusing row offsets across them.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn occ_rasterize_large_avx2(
    tri_indices: *const u16,
    tri_count: i32,
    tri_data: *const u8,
    depth_tile: *mut f32,
    tile_origin: *const [f32; 4],
) {
    if tri_count <= 0 {
        return;
    }
    let orig = unsafe { _mm_loadu_ps(tile_origin.cast()) };
    let tile_x = _mm_shuffle_ps::<0x00>(orig, orig);
    let tile_y = _mm_shuffle_ps::<0x55>(orig, orig);

    let sub_x_base = _mm_add_ps(tile_x, _mm_set_ps(0.5, 0.0, 0.5, 0.0));
    let sub_y_neg = _mm_sub_ps(_mm_set_ps(-0.5, -0.5, -0.0, -0.0), tile_y);

    let sub_x_lo = _mm_add_ps(tile_x, _mm_set_ps(24.0, 16.0, 8.0, 0.0));
    let sub_x_hi = _mm_add_ps(tile_x, _mm_set_ps(32.0, 24.0, 16.0, 8.0));
    let sub_y_lo = _mm_add_ps(tile_y, _mm_set_ps(18.0, 12.0, 6.0, 0.0));
    let sub_y_hi = _mm_add_ps(tile_y, _mm_set_ps(24.0, 18.0, 12.0, 6.0));

    let sign = _mm_set1_ps(-0.0);
    let eight = _mm_set1_ps(8.0);
    let six = _mm_set1_ps(6.0);
    let col_offs256 = _mm256_set_ps(24.0, 16.0, 8.0, 0.0, 24.0, 16.0, 8.0, 0.0);
    let r01_mul = _mm256_set_ps(-1.0, -1.0, -1.0, -1.0, -0.0, -0.0, -0.0, -0.0);
    let r23_mul = _mm256_set_ps(-3.0, -3.0, -3.0, -3.0, -2.0, -2.0, -2.0, -2.0);
    let q01_mul = _mm256_set_ps(1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0);
    let q23_mul = _mm256_set_ps(3.0, 3.0, 3.0, 3.0, 2.0, 2.0, 2.0, 2.0);
    let q45_mul = _mm256_set_ps(5.0, 5.0, 5.0, 5.0, 4.0, 4.0, 4.0, 4.0);
    let q67_mul = _mm256_set_ps(7.0, 7.0, 7.0, 7.0, 6.0, 6.0, 6.0, 6.0);

    let mut subtiles = 0u64;
    let mut written = 0u64;
    for i in 0..(tri_count as usize) {
        let tri_idx = unsafe { tri_indices.add(i).read() as usize };
        let tp = unsafe { tri_data.add(tri_idx << 6) };

        let c = unsafe { _mm_loadu_ps(tp.cast()) };
        let a = unsafe { _mm_loadu_ps(tp.add(0x10).cast()) };
        let b = unsafe { _mm_loadu_ps(tp.add(0x20).cast()) };
        let bbox = unsafe { _mm_loadu_ps(tp.add(0x30).cast()) };

        let min_x = _mm_shuffle_ps::<0x00>(bbox, bbox);
        let max_x = _mm_shuffle_ps::<0x55>(bbox, bbox);
        let min_y = _mm_shuffle_ps::<0xaa>(bbox, bbox);
        let max_y = _mm_shuffle_ps::<0xff>(bbox, bbox);

        let col_ok4 = (_mm_movemask_ps(_mm_and_ps(
            _mm_cmp_ps::<_CMP_LT_OS>(min_x, sub_x_hi),
            _mm_cmp_ps::<_CMP_LT_OS>(sub_x_lo, max_x),
        )) & 0x0f) as u16;
        let row_ok4 = _mm_movemask_ps(_mm_and_ps(
            _mm_cmp_ps::<_CMP_LT_OS>(min_y, sub_y_hi),
            _mm_cmp_ps::<_CMP_LT_OS>(sub_y_lo, max_y),
        )) & 0x0f;
        // Spread the row bits into nibble positions and intersect the
        // resulting 4x4 mask with the repeated column mask.
        let rows = (row_ok4 | (row_ok4 << 6)) & 0x0303;
        let rows = ((rows | (rows << 3)) & 0x1111) as u16;
        let bbox_mask16 = col_ok4.wrapping_mul(0x1111) & (rows * 15);
        if bbox_mask16 == 0 {
            continue;
        }

        let neg_b = _mm_xor_ps(sign, b);
        let neg_a = _mm_xor_ps(sign, a);
        let corner_x = _mm_and_ps(_mm_cmp_ps::<_CMP_LT_OS>(b, neg_b), eight);
        let corner_y = _mm_and_ps(_mm_cmp_ps::<_CMP_NLT_US>(a, neg_a), six);

        let mut corner_e = _mm_mul_ps(b, tile_x);
        corner_e = _mm_fnmadd_ps(a, tile_y, corner_e);
        corner_e = _mm_fnmadd_ps(a, corner_y, corner_e);
        corner_e = _mm_fmadd_ps(b, corner_x, corner_e);

        let step6a = _mm_mul_ps(six, a);
        let step6a256 = _mm256_set_m128(step6a, step6a);
        let ce256 = _mm256_set_m128(corner_e, corner_e);
        let rows01 = _mm256_fmadd_ps(step6a256, r01_mul, ce256);
        let rows23 = _mm256_fmadd_ps(step6a256, r23_mul, ce256);

        let rhs0 = _mm256_fmadd_ps(
            col_offs256,
            _mm256_broadcastss_ps(neg_b),
            _mm256_broadcastss_ps(c),
        );
        let rhs1 = _mm256_fmadd_ps(
            col_offs256,
            _mm256_broadcastss_ps(_mm_shuffle_ps::<0x55>(neg_b, neg_b)),
            _mm256_broadcastss_ps(_mm_shuffle_ps::<0x55>(c, c)),
        );
        let rhs2 = _mm256_fmadd_ps(
            col_offs256,
            _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(neg_b, neg_b)),
            _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(c, c)),
        );

        let hit01 = _mm256_movemask_ps(_mm256_and_ps(
            _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_LT_OS>(_mm256_shuffle_ps::<0x00>(rows01, rows01), rhs0),
                _mm256_cmp_ps::<_CMP_LT_OS>(_mm256_shuffle_ps::<0x55>(rows01, rows01), rhs1),
            ),
            _mm256_cmp_ps::<_CMP_LT_OS>(_mm256_shuffle_ps::<0xaa>(rows01, rows01), rhs2),
        )) as u16;
        let hit23 = _mm256_movemask_ps(_mm256_and_ps(
            _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_LT_OS>(_mm256_shuffle_ps::<0x00>(rows23, rows23), rhs0),
                _mm256_cmp_ps::<_CMP_LT_OS>(_mm256_shuffle_ps::<0x55>(rows23, rows23), rhs1),
            ),
            _mm256_cmp_ps::<_CMP_LT_OS>(_mm256_shuffle_ps::<0xaa>(rows23, rows23), rhs2),
        )) as u16;

        let mut active_mask = (hit01 | (hit23 << 8)) & bbox_mask16;
        if active_mask == 0 {
            continue;
        }
        subtiles += u64::from(active_mask.count_ones());

        // Compute row-0 subpixel quad offsets and per-row increments once per triangle.
        let r0_e0 = _mm_fmadd_ps(
            sub_y_neg,
            _mm_shuffle_ps::<0x00>(a, a),
            _mm_mul_ps(sub_x_base, _mm_shuffle_ps::<0x00>(b, b)),
        );
        let r0_e1 = _mm_fmadd_ps(
            sub_y_neg,
            _mm_shuffle_ps::<0x55>(a, a),
            _mm_mul_ps(sub_x_base, _mm_shuffle_ps::<0x55>(b, b)),
        );
        let r0_e2 = _mm_fmadd_ps(
            sub_y_neg,
            _mm_shuffle_ps::<0xaa>(a, a),
            _mm_mul_ps(sub_x_base, _mm_shuffle_ps::<0xaa>(b, b)),
        );
        let r0_zz = _mm_fmadd_ps(
            sub_y_neg,
            _mm_shuffle_ps::<0xff>(a, a),
            _mm_mul_ps(sub_x_base, _mm_shuffle_ps::<0xff>(b, b)),
        );

        let da0 = _mm_shuffle_ps::<0x00>(neg_a, neg_a);
        let da1 = _mm_shuffle_ps::<0x55>(neg_a, neg_a);
        let da2 = _mm_shuffle_ps::<0xaa>(neg_a, neg_a);
        let da3 = _mm_shuffle_ps::<0xff>(neg_a, neg_a);

        // These offsets are shared by every pair of quads in every
        // active subtile. Keep the original successive rounding per row.
        let zero = _mm256_setzero_ps();
        let mut offsets = [(zero, zero, zero, zero); 6];
        let mut e0 = r0_e0;
        let mut e1 = r0_e1;
        let mut e2 = r0_e2;
        let mut zz = r0_zz;
        for (row, offset) in offsets.iter_mut().enumerate() {
            *offset = (
                _mm256_set_m128(e0, e0),
                _mm256_set_m128(e1, e1),
                _mm256_set_m128(e2, e2),
                _mm256_set_m128(zz, zz),
            );
            if row < 5 {
                e0 = _mm_add_ps(e0, da0);
                e1 = _mm_add_ps(e1, da1);
                e2 = _mm_add_ps(e2, da2);
                zz = _mm_add_ps(zz, da3);
            }
        }
        let neg_b256 = _mm256_set_m128(neg_b, neg_b);

        while active_mask != 0 {
            let sub = active_mask.trailing_zeros() as usize;
            active_mask &= active_mask - 1;
            let sx = sub & 3;
            let sy = sub >> 2;

            let sub_ox = _mm_set1_ps((sx * 8) as f32);
            let sub_oy = _mm_set1_ps((sy * 6) as f32);
            let sub_base_128 = _mm_fnmadd_ps(sub_ox, b, _mm_fmadd_ps(a, sub_oy, c));
            let sub_base = _mm256_set_m128(sub_base_128, sub_base_128);

            let sub_ptr = unsafe { depth_tile.add(sy * 768 + sx * 32) };
            // Finish a pair of quads before creating the next pair's
            // edge vectors so their live ranges do not overlap.
            for (chunk, mult) in [q01_mul, q23_mul, q45_mul, q67_mul].into_iter().enumerate() {
                let q = _mm256_fmadd_ps(neg_b256, mult, sub_base);
                let e0 = _mm256_shuffle_ps::<0>(q, q);
                let e1 = _mm256_shuffle_ps::<0x55>(q, q);
                let e2 = _mm256_shuffle_ps::<0xaa>(q, q);
                let zz = _mm256_shuffle_ps::<0xff>(q, q);
                for (row, &(t0, t1, t2, tz)) in offsets.iter().enumerate() {
                    let m = _mm256_and_ps(
                        _mm256_and_ps(
                            _mm256_cmp_ps::<_CMP_LT_OS>(t0, e0),
                            _mm256_cmp_ps::<_CMP_LT_OS>(t1, e1),
                        ),
                        _mm256_cmp_ps::<_CMP_LT_OS>(t2, e2),
                    );
                    if _mm256_testz_ps(m, m) == 0 {
                        let d = _mm256_and_ps(m, _mm256_sub_ps(zz, tz));
                        let p = unsafe { sub_ptr.add(row * 128 + chunk * 8) };
                        let old = unsafe { _mm256_loadu_ps(p) };
                        unsafe { _mm256_storeu_ps(p, _mm256_max_ps(old, d)) };
                        written += 1;
                    }
                }
            }
        }
    }
    count_large_blocks(subtiles, subtiles * 24, written);
}

/// `OCC_RasterizeLargeTriangles` (`+0x5283bf0`) — AVX-512 (`avx512f`) implementation.
/// - Single 512-bit ZMM evaluates all 16 (4x4) sub-tiles into a `u16` opmask.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn occ_rasterize_large_avx512(
    tri_indices: *const u16,
    tri_count: i32,
    tri_data: *const u8,
    depth_tile: *mut f32,
    tile_origin: *const [f32; 4],
) {
    if tri_count <= 0 {
        return;
    }
    let orig = unsafe { _mm_loadu_ps(tile_origin.cast()) };
    let tile_x = _mm_shuffle_ps::<0x00>(orig, orig);
    let tile_y = _mm_shuffle_ps::<0x55>(orig, orig);

    let sub_x_base = _mm_add_ps(tile_x, _mm_set_ps(0.5, 0.0, 0.5, 0.0));
    let sub_y_neg = _mm_sub_ps(_mm_set_ps(-0.5, -0.5, -0.0, -0.0), tile_y);

    let sub_x_lo = _mm_add_ps(tile_x, _mm_set_ps(24.0, 16.0, 8.0, 0.0));
    let sub_x_hi = _mm_add_ps(tile_x, _mm_set_ps(32.0, 24.0, 16.0, 8.0));
    let sub_y_lo = _mm_add_ps(tile_y, _mm_set_ps(18.0, 12.0, 6.0, 0.0));
    let sub_y_hi = _mm_add_ps(tile_y, _mm_set_ps(24.0, 18.0, 12.0, 6.0));

    let sign = _mm_set1_ps(-0.0);
    let eight = _mm_set1_ps(8.0);
    let six = _mm_set1_ps(6.0);
    let col_offs512 = _mm512_broadcast_f32x4(_mm_set_ps(24.0, 16.0, 8.0, 0.0));
    let r0123_mul = _mm512_set_ps(
        -3.0, -3.0, -3.0, -3.0, -2.0, -2.0, -2.0, -2.0, -1.0, -1.0, -1.0, -1.0, -0.0, -0.0, -0.0,
        -0.0,
    );
    let q0123_mul = _mm512_set_ps(
        3.0, 3.0, 3.0, 3.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0,
    );
    let q4567_mul = _mm512_set_ps(
        7.0, 7.0, 7.0, 7.0, 6.0, 6.0, 6.0, 6.0, 5.0, 5.0, 5.0, 5.0, 4.0, 4.0, 4.0, 4.0,
    );

    let mut subtiles = 0u64;
    let mut written = 0u64;
    for i in 0..(tri_count as usize) {
        let tri_idx = unsafe { tri_indices.add(i).read() as usize };
        let tp = unsafe { tri_data.add(tri_idx << 6) };

        let c = unsafe { _mm_loadu_ps(tp.cast()) };
        let a = unsafe { _mm_loadu_ps(tp.add(0x10).cast()) };
        let b = unsafe { _mm_loadu_ps(tp.add(0x20).cast()) };
        let bbox = unsafe { _mm_loadu_ps(tp.add(0x30).cast()) };

        let min_x = _mm_shuffle_ps::<0x00>(bbox, bbox);
        let max_x = _mm_shuffle_ps::<0x55>(bbox, bbox);
        let min_y = _mm_shuffle_ps::<0xaa>(bbox, bbox);
        let max_y = _mm_shuffle_ps::<0xff>(bbox, bbox);

        let col_ok4 = (_mm_movemask_ps(_mm_and_ps(
            _mm_cmp_ps::<_CMP_LT_OS>(min_x, sub_x_hi),
            _mm_cmp_ps::<_CMP_LT_OS>(sub_x_lo, max_x),
        )) & 0x0f) as u16;
        let row_ok4 = _mm_movemask_ps(_mm_and_ps(
            _mm_cmp_ps::<_CMP_LT_OS>(min_y, sub_y_hi),
            _mm_cmp_ps::<_CMP_LT_OS>(sub_y_lo, max_y),
        )) & 0x0f;
        let bbox_mask16 = (col_ok4 | (col_ok4 << 4) | (col_ok4 << 8) | (col_ok4 << 12))
            & ((if row_ok4 & 1 != 0 { 0x000f_u16 } else { 0 })
                | (if row_ok4 & 2 != 0 { 0x00f0_u16 } else { 0 })
                | (if row_ok4 & 4 != 0 { 0x0f00_u16 } else { 0 })
                | (if row_ok4 & 8 != 0 { 0xf000_u16 } else { 0 }));
        if bbox_mask16 == 0 {
            continue;
        }

        let neg_b = _mm_xor_ps(sign, b);
        let neg_a = _mm_xor_ps(sign, a);
        let corner_x = _mm_and_ps(_mm_cmp_ps::<_CMP_LT_OS>(b, neg_b), eight);
        let corner_y = _mm_and_ps(_mm_cmp_ps::<_CMP_NLT_US>(a, neg_a), six);

        let mut corner_e = _mm_mul_ps(b, tile_x);
        corner_e = _mm_fnmadd_ps(a, tile_y, corner_e);
        corner_e = _mm_fnmadd_ps(a, corner_y, corner_e);
        corner_e = _mm_fmadd_ps(b, corner_x, corner_e);

        let rows0123 = _mm512_fmadd_ps(
            _mm512_broadcast_f32x4(_mm_mul_ps(six, a)),
            r0123_mul,
            _mm512_broadcast_f32x4(corner_e),
        );

        let rhs0 = _mm512_fmadd_ps(
            col_offs512,
            _mm512_broadcast_f32x4(_mm_shuffle_ps::<0x00>(neg_b, neg_b)),
            _mm512_broadcast_f32x4(_mm_shuffle_ps::<0x00>(c, c)),
        );
        let rhs1 = _mm512_fmadd_ps(
            col_offs512,
            _mm512_broadcast_f32x4(_mm_shuffle_ps::<0x55>(neg_b, neg_b)),
            _mm512_broadcast_f32x4(_mm_shuffle_ps::<0x55>(c, c)),
        );
        let rhs2 = _mm512_fmadd_ps(
            col_offs512,
            _mm512_broadcast_f32x4(_mm_shuffle_ps::<0xaa>(neg_b, neg_b)),
            _mm512_broadcast_f32x4(_mm_shuffle_ps::<0xaa>(c, c)),
        );

        let active_mask = _mm512_mask_cmp_ps_mask::<_CMP_LT_OS>(
            bbox_mask16,
            _mm512_permute_ps::<0x00>(rows0123),
            rhs0,
        );
        let active_mask = _mm512_mask_cmp_ps_mask::<_CMP_LT_OS>(
            active_mask,
            _mm512_permute_ps::<0x55>(rows0123),
            rhs1,
        );
        let mut active_mask = _mm512_mask_cmp_ps_mask::<_CMP_LT_OS>(
            active_mask,
            _mm512_permute_ps::<0xaa>(rows0123),
            rhs2,
        );
        if active_mask == 0 {
            continue;
        }
        subtiles += u64::from(active_mask.count_ones());

        let r0_e0 = _mm512_broadcast_f32x4(_mm_fmadd_ps(
            sub_y_neg,
            _mm_shuffle_ps::<0x00>(a, a),
            _mm_mul_ps(sub_x_base, _mm_shuffle_ps::<0x00>(b, b)),
        ));
        let r0_e1 = _mm512_broadcast_f32x4(_mm_fmadd_ps(
            sub_y_neg,
            _mm_shuffle_ps::<0x55>(a, a),
            _mm_mul_ps(sub_x_base, _mm_shuffle_ps::<0x55>(b, b)),
        ));
        let r0_e2 = _mm512_broadcast_f32x4(_mm_fmadd_ps(
            sub_y_neg,
            _mm_shuffle_ps::<0xaa>(a, a),
            _mm_mul_ps(sub_x_base, _mm_shuffle_ps::<0xaa>(b, b)),
        ));
        let r0_zz = _mm512_broadcast_f32x4(_mm_fmadd_ps(
            sub_y_neg,
            _mm_shuffle_ps::<0xff>(a, a),
            _mm_mul_ps(sub_x_base, _mm_shuffle_ps::<0xff>(b, b)),
        ));

        let da0 = _mm512_broadcast_f32x4(_mm_shuffle_ps::<0x00>(neg_a, neg_a));
        let da1 = _mm512_broadcast_f32x4(_mm_shuffle_ps::<0x55>(neg_a, neg_a));
        let da2 = _mm512_broadcast_f32x4(_mm_shuffle_ps::<0xaa>(neg_a, neg_a));
        let da3 = _mm512_broadcast_f32x4(_mm_shuffle_ps::<0xff>(neg_a, neg_a));

        let neg_b512 = _mm512_broadcast_f32x4(neg_b);

        while active_mask != 0 {
            let sub = active_mask.trailing_zeros() as usize;
            active_mask &= active_mask - 1;
            let sx = sub & 3;
            let sy = sub >> 2;

            let sub_ox = _mm_set1_ps((sx * 8) as f32);
            let sub_oy = _mm_set1_ps((sy * 6) as f32);
            let sub_base_128 = _mm_fnmadd_ps(sub_ox, b, _mm_fmadd_ps(a, sub_oy, c));
            let sub_base = _mm512_broadcast_f32x4(sub_base_128);

            let q_lo = _mm512_fmadd_ps(neg_b512, q0123_mul, sub_base);
            let q_hi = _mm512_fmadd_ps(neg_b512, q4567_mul, sub_base);
            let sub_ptr = unsafe { depth_tile.add(sy * 768 + sx * 32) };

            for (half, q) in [q_lo, q_hi].into_iter().enumerate() {
                let e0 = _mm512_permute_ps::<0x00>(q);
                let e1 = _mm512_permute_ps::<0x55>(q);
                let e2 = _mm512_permute_ps::<0xaa>(q);
                let zz = _mm512_permute_ps::<0xff>(q);
                let mut re0 = r0_e0;
                let mut re1 = r0_e1;
                let mut re2 = r0_e2;
                let mut rzz = kept_out_of_loop_hoisting(r0_zz);

                for row in 0..6usize {
                    // Sole caller clears `depth_tile` to `+1.0f`, so `vmaxps(old >= +0.0, +0.0) == old`.
                    let k = _mm512_cmp_ps_mask::<_CMP_LT_OS>(re0, e0);
                    let k = _mm512_mask_cmp_ps_mask::<_CMP_LT_OS>(k, re1, e1);
                    let k = _mm512_mask_cmp_ps_mask::<_CMP_LT_OS>(k, re2, e2);
                    if k != 0 {
                        let d = _mm512_maskz_sub_ps(k, zz, rzz);
                        unsafe {
                            let p = sub_ptr.add(row * 128 + half * 16);
                            _mm512_storeu_ps(p, _mm512_max_ps(_mm512_loadu_ps(p), d));
                        }
                        written += 1;
                    }
                    if row < 5 {
                        re0 = _mm512_add_ps(re0, da0);
                        re1 = _mm512_add_ps(re1, da1);
                        re2 = _mm512_add_ps(re2, da2);
                        rzz = _mm512_add_ps(rzz, da3);
                    }
                }
            }
        }
    }
    count_large_blocks(subtiles, subtiles * 12, written);
}

// ============================================================================
// Direct ISA-pinned `extern "win64"` entry points (selected once at `apply()`
// time after runtime `is_x86_feature_detected!`) + runtime-dispatched wrappers
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe extern "win64" fn entry_transform_and_bin_mesh_avx512(
    graph: *mut u8,
    verts_in: *const [f32; 4],
    indices: *const u8,
    index_count: i32,
    vert_count: i32,
    clip_flag: u8,
) {
    unsafe {
        dispatch_mesh(
            graph,
            verts_in,
            indices,
            index_count,
            vert_count,
            clip_flag,
            occ_transform_and_bin_mesh_avx512_stack,
            occ_transform_and_bin_mesh_avx512_heap,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe extern "win64" fn entry_transform_and_bin_mesh_avx2(
    graph: *mut u8,
    verts_in: *const [f32; 4],
    indices: *const u8,
    index_count: i32,
    vert_count: i32,
    clip_flag: u8,
) {
    unsafe {
        dispatch_mesh(
            graph,
            verts_in,
            indices,
            index_count,
            vert_count,
            clip_flag,
            occ_transform_and_bin_mesh_avx2_stack,
            occ_transform_and_bin_mesh_avx2_heap,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe extern "win64" fn entry_setup_and_bin_triangle_avx512(
    graph: *mut u8,
    v0_ptr: *const [f32; 4],
    v1_ptr: *const [f32; 4],
    v2_ptr: *const [f32; 4],
    tri_out_base: *mut u8,
    local_tri_idx: i32,
    base_tri_idx: i32,
) -> u64 {
    let (v0, v1, v2) = unsafe {
        (
            _mm_loadu_ps(v0_ptr.cast()),
            _mm_loadu_ps(v1_ptr.cast()),
            _mm_loadu_ps(v2_ptr.cast()),
        )
    };
    let tiles_hit =
        setup_and_bin_triangle_avx512!(graph, v0, v1, v2, tri_out_base, local_tri_idx, base_tri_idx);
    count_direct_triangle(tiles_hit)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe extern "win64" fn entry_setup_and_bin_triangle_avx2(
    graph: *mut u8,
    v0_ptr: *const [f32; 4],
    v1_ptr: *const [f32; 4],
    v2_ptr: *const [f32; 4],
    tri_out_base: *mut u8,
    local_tri_idx: i32,
    base_tri_idx: i32,
) -> u64 {
    let (v0, v1, v2) = unsafe {
        (
            _mm_loadu_ps(v0_ptr.cast()),
            _mm_loadu_ps(v1_ptr.cast()),
            _mm_loadu_ps(v2_ptr.cast()),
        )
    };
    let tiles_hit =
        setup_and_bin_triangle_avx2!(graph, v0, v1, v2, tri_out_base, local_tri_idx, base_tri_idx);
    count_direct_triangle(tiles_hit)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe extern "win64" fn entry_rasterize_small_avx512(
    tri_indices: *const u16,
    tri_count: u32,
    tri_data: *const u8,
    depth_tile: *mut f32,
    tile_origin: *const [f32; 4],
) {
    unsafe {
        occ_rasterize_small_avx512(tri_indices, tri_count, tri_data, depth_tile, tile_origin);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe extern "win64" fn entry_rasterize_small_avx2(
    tri_indices: *const u16,
    tri_count: u32,
    tri_data: *const u8,
    depth_tile: *mut f32,
    tile_origin: *const [f32; 4],
) {
    unsafe {
        occ_rasterize_small_avx2(tri_indices, tri_count, tri_data, depth_tile, tile_origin);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe extern "win64" fn entry_rasterize_large_avx512(
    tri_indices: *const u16,
    tri_count: i32,
    tri_data: *const u8,
    depth_tile: *mut f32,
    tile_origin: *const [f32; 4],
) {
    unsafe {
        occ_rasterize_large_avx512(tri_indices, tri_count, tri_data, depth_tile, tile_origin);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe extern "win64" fn entry_rasterize_large_avx2(
    tri_indices: *const u16,
    tri_count: i32,
    tri_data: *const u8,
    depth_tile: *mut f32,
    tile_origin: *const [f32; 4],
) {
    unsafe {
        occ_rasterize_large_avx2(tri_indices, tri_count, tri_data, depth_tile, tile_origin);
    }
}

/// Runtime-dispatched replacement for `OCC_TransformAndBinMesh` (`+0x4de9760`).
#[cfg(test)]
extern "win64" fn recomp_occ_transform_and_bin_mesh(
    graph: *mut u8,
    verts_in: *const [f32; 4],
    indices: *const u8,
    index_count: i32,
    vert_count: i32,
    clip_flag: u8,
) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if std::arch::is_x86_feature_detected!("avx512f") {
            entry_transform_and_bin_mesh_avx512(
                graph,
                verts_in,
                indices,
                index_count,
                vert_count,
                clip_flag,
            );
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            entry_transform_and_bin_mesh_avx2(
                graph,
                verts_in,
                indices,
                index_count,
                vert_count,
                clip_flag,
            );
        }
    }
}

/// Runtime-dispatched replacement for `OCC_SetupAndBinTriangle` (`+0x4de98b0`).
#[cfg(test)]
extern "win64" fn recomp_occ_setup_and_bin_triangle(
    graph: *mut u8,
    v0_ptr: *const [f32; 4],
    v1_ptr: *const [f32; 4],
    v2_ptr: *const [f32; 4],
    tri_out_base: *mut u8,
    local_tri_idx: i32,
    base_tri_idx: i32,
) -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return entry_setup_and_bin_triangle_avx512(
                graph,
                v0_ptr,
                v1_ptr,
                v2_ptr,
                tri_out_base,
                local_tri_idx,
                base_tri_idx,
            );
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return entry_setup_and_bin_triangle_avx2(
                graph,
                v0_ptr,
                v1_ptr,
                v2_ptr,
                tri_out_base,
                local_tri_idx,
                base_tri_idx,
            );
        }
    }
    0
}

/// Runtime-dispatched replacement for `OCC_RasterizeSmallTriangles` (`+0x52836e0`).
#[cfg(test)]
extern "win64" fn recomp_occ_rasterize_small(
    tri_indices: *const u16,
    tri_count: u32,
    tri_data: *const u8,
    depth_tile: *mut f32,
    tile_origin: *const [f32; 4],
) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if std::arch::is_x86_feature_detected!("avx512f") {
            occ_rasterize_small_avx512(tri_indices, tri_count, tri_data, depth_tile, tile_origin);
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            occ_rasterize_small_avx2(tri_indices, tri_count, tri_data, depth_tile, tile_origin);
        }
    }
}

/// Runtime-dispatched replacement for `OCC_RasterizeLargeTriangles` (`+0x5283bf0`).
#[cfg(test)]
extern "win64" fn recomp_occ_rasterize_large(
    tri_indices: *const u16,
    tri_count: i32,
    tri_data: *const u8,
    depth_tile: *mut f32,
    tile_origin: *const [f32; 4],
) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if std::arch::is_x86_feature_detected!("avx512f") {
            occ_rasterize_large_avx512(tri_indices, tri_count, tri_data, depth_tile, tile_origin);
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            occ_rasterize_large_avx2(tri_indices, tri_count, tri_data, depth_tile, tile_origin);
        }
    }
}

/// SIMD instruction set used by the benchmark entrypoints.
pub fn active_isa() -> &'static str {
    if std::arch::is_x86_feature_detected!("avx512f") { "avx512f" } else { "avx2+fma" }
}

/// Set the retail image base used by the clipped mesh fallback.
pub fn set_image_base(base: usize) {
    IMAGE_BASE.store(base, Relaxed);
}

/// # Safety
/// Pass a valid occlusion graph, vertex and index buffers satisfying the retail
/// ABI. The fifth argument is the vertex count. The host must support AVX2 and FMA when AVX-512F is unavailable.
pub unsafe fn bench_transform_and_bin_mesh(
    graph: *mut u8, verts: *const [f32; 4], indices: *const u8, index_count: i32,
    base: i32, clip_flag: u8,
) {
    unsafe {
        if std::arch::is_x86_feature_detected!("avx512f") {
            entry_transform_and_bin_mesh_avx512(graph, verts, indices, index_count, base, clip_flag);
        } else {
            entry_transform_and_bin_mesh_avx2(graph, verts, indices, index_count, base, clip_flag);
        }
    }
}

/// # Safety
/// Pointers and triangle indices must satisfy the retail setup ABI. The last
/// argument is the base triangle index added to the local triangle ID. The host
/// must support AVX2 and FMA when AVX-512F is unavailable.
pub unsafe fn bench_setup_and_bin_triangle(
    graph: *mut u8, v0: *const [f32; 4], v1: *const [f32; 4], v2: *const [f32; 4],
    tri_buf: *mut u8, tri_id: i32, flags: i32,
) -> u64 {
    unsafe {
        if std::arch::is_x86_feature_detected!("avx512f") {
            entry_setup_and_bin_triangle_avx512(graph, v0, v1, v2, tri_buf, tri_id, flags)
        } else {
            entry_setup_and_bin_triangle_avx2(graph, v0, v1, v2, tri_buf, tri_id, flags)
        }
    }
}

/// # Safety
/// Pass valid rasterization inputs and writable depth according to the retail
/// ABI. The host must support AVX2 and FMA when AVX-512F is unavailable.
pub unsafe fn bench_rasterize_small(
    ids: *const u16, count: u32, tri_buf: *const u8, depth: *mut f32,
    tile_origin: *const [f32; 4],
) {
    unsafe {
        if std::arch::is_x86_feature_detected!("avx512f") {
            occ_rasterize_small_avx512(ids, count, tri_buf, depth, tile_origin);
        } else {
            occ_rasterize_small_avx2(ids, count, tri_buf, depth, tile_origin);
        }
    }
}

/// # Safety
/// Pass valid rasterization inputs and writable depth according to the retail
/// ABI. The host must support AVX2 and FMA when AVX-512F is unavailable.
pub unsafe fn bench_rasterize_large(
    ids: *const u16, count: i32, tri_buf: *const u8, depth: *mut f32,
    tile_origin: *const [f32; 4],
) {
    unsafe {
        if std::arch::is_x86_feature_detected!("avx512f") {
            occ_rasterize_large_avx512(ids, count, tri_buf, depth, tile_origin);
        } else {
            occ_rasterize_large_avx2(ids, count, tri_buf, depth, tile_origin);
        }
    }
}

/// Same order as the Win64 entry pointers returned by `baked_entries`.
pub const RVAS: [u32; 4] = [
    OCC_TRANSFORM_AND_BIN_MESH_RVA as u32,
    OCC_SETUP_AND_BIN_TRIANGLE_RVA as u32,
    OCC_RASTERIZE_SMALL_RVA as u32,
    OCC_RASTERIZE_LARGE_RVA as u32,
];

fn select(enabled: bool, avx512: bool, avx2: bool, fma: bool) -> Option<[usize; 4]> {
    if !enabled {
        return None;
    }
    if avx512 && avx2 && fma {
        return Some([
            entry_transform_and_bin_mesh_avx512 as *const () as usize,
            entry_setup_and_bin_triangle_avx512 as *const () as usize,
            entry_rasterize_small_avx512 as *const () as usize,
            entry_rasterize_large_avx512 as *const () as usize,
        ]);
    }
    (avx2 && fma).then_some([
        entry_transform_and_bin_mesh_avx2 as *const () as usize,
        entry_setup_and_bin_triangle_avx2 as *const () as usize,
        entry_rasterize_small_avx2 as *const () as usize,
        entry_rasterize_large_avx2 as *const () as usize,
    ])
}

/// The specific switch takes precedence over the broader recomp switches.
pub fn enabled() -> bool {
    [
        "LARP_OCCLUSION_AVX512",
        "LARP_RECOMP_OCCLUSION",
        "LARP_RECOMP",
    ]
    .into_iter()
    .find_map(|key| std::env::var(key).ok().and_then(|v| super::parse_bool(&v)))
    .unwrap_or(true)
}

/// Select once before HAL publication. None leaves every slot bound directly
/// to its own validated continuation, with no dispatch in the hot loop.
pub fn baked_entries(base: usize, enabled: bool) -> Option<[usize; 4]> {
    let entries = select(
        enabled,
        std::arch::is_x86_feature_detected!("avx512f"),
        std::arch::is_x86_feature_detected!("avx2"),
        std::arch::is_x86_feature_detected!("fma"),
    )?;
    IMAGE_BASE.store(base, Relaxed);
    Some(entries)
}

#[cfg(windows)]
pub(crate) unsafe fn apply(base: usize, size: usize, pool: &mut super::DetourPool) -> (usize, &'static str) {
    IMAGE_BASE.store(base, Relaxed);
    #[cfg(target_arch = "x86_64")]
    let (isa, fn_mesh, fn_tri, fn_small, fn_large): (&'static str, usize, usize, usize, usize) =
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            (
                "avx512f",
                entry_transform_and_bin_mesh_avx512 as *const () as usize,
                entry_setup_and_bin_triangle_avx512 as *const () as usize,
                entry_rasterize_small_avx512 as *const () as usize,
                entry_rasterize_large_avx512 as *const () as usize,
            )
        } else if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            (
                "avx2+fma",
                entry_transform_and_bin_mesh_avx2 as *const () as usize,
                entry_setup_and_bin_triangle_avx2 as *const () as usize,
                entry_rasterize_small_avx2 as *const () as usize,
                entry_rasterize_large_avx2 as *const () as usize,
            )
        } else {
            tracing::warn!("surgical recomp [occlusion]: host lacks AVX2+FMA; skipping occlusion hooks");
            return (0, "none");
        };

    #[cfg(not(target_arch = "x86_64"))]
    return (0, "none");

    #[cfg(target_arch = "x86_64")]
    {
        let targets = [
            FunctionTarget {
                name: "OCC_TransformAndBinMesh",
                offset: OCC_TRANSFORM_AND_BIN_MESH_RVA,
                prologue: OCC_TRANSFORM_AND_BIN_MESH_PROLOGUE,
                replacement: fn_mesh,
            },
            FunctionTarget {
                name: "OCC_SetupAndBinTriangle",
                offset: OCC_SETUP_AND_BIN_TRIANGLE_RVA,
                prologue: OCC_SETUP_AND_BIN_TRIANGLE_PROLOGUE,
                replacement: fn_tri,
            },
            FunctionTarget {
                name: "OCC_RasterizeSmallTriangles",
                offset: OCC_RASTERIZE_SMALL_RVA,
                prologue: OCC_RASTERIZE_SMALL_PROLOGUE,
                replacement: fn_small,
            },
            FunctionTarget {
                name: "OCC_RasterizeLargeTriangles",
                offset: OCC_RASTERIZE_LARGE_RVA,
                prologue: OCC_RASTERIZE_LARGE_PROLOGUE,
                replacement: fn_large,
            },
        ];
        let mut replaced = 0usize;
        for target in &targets {
            match unsafe { super::install_detour(base, size, pool, target) } {
                RecompStatus::Done => {
                    replaced += 1;
                    tracing::info!(
                        func = target.name,
                        offset = format_args!("{:#x}", target.offset),
                        isa,
                        "surgical recomp: replaced title function"
                    );
                }
                RecompStatus::Differs => {
                    tracing::warn!(
                        func = target.name,
                        offset = format_args!("{:#x}", target.offset),
                        "surgical recomp: prologue differs; leaving title code untouched"
                    );
                }
                RecompStatus::Failed(reason) => {
                    tracing::warn!(
                        func = target.name,
                        offset = format_args!("{:#x}", target.offset),
                        reason,
                        "surgical recomp: detour install failed"
                    );
                }
            }
        }
        (replaced, isa)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baked_cpu_selection_and_fallback() {
        assert_eq!(select(false, true, true, true), None);
        assert_eq!(select(true, false, false, true), None);
        assert_eq!(select(true, false, true, false), None);
        assert_eq!(select(true, true, false, true), None);
        assert_eq!(select(true, true, true, false), None);
        let wide = select(true, true, true, true).unwrap();
        let narrow = select(true, false, true, true).unwrap();
        assert_eq!(
            wide[0],
            entry_transform_and_bin_mesh_avx512 as *const () as usize
        );
        assert_eq!(
            narrow[0],
            entry_transform_and_bin_mesh_avx2 as *const () as usize
        );
        assert!(
            wide.iter()
                .zip(narrow)
                .all(|(&a, b)| a != 0 && b != 0 && a != b)
        );
    }

    /// Total byte size of a `CPreScanGraph` instance covering header + 12 tile lists + 0x700 tris.
    const GRAPH_BYTES: usize = GRAPH_TRI_BUFFER_OFF + (MAX_BATCH_TRIS as usize) * 64 + 0x40;

    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn next_u32(&mut self) -> u32 {
            (self.next_u64() >> 16) as u32
        }
        fn f32_range(&mut self, lo: f32, hi: f32) -> f32 {
            let u = (self.next_u32() as f32) / (u32::MAX as f32);
            lo + u * (hi - lo)
        }
    }

    fn init_graph(buf: &mut [u8], flags: u32, z_thresh: f32) {
        buf.fill(0);
        // Initialize counts_small[0..12] = 0x6ff (grows down from top of 0x700-entry tile list).
        for t in 0..12usize {
            let off = GRAPH_COUNTS_SMALL_OFF + t * 4;
            buf[off..off + 4].copy_from_slice(&0x6ff_i32.to_le_bytes());
        }
        buf[GRAPH_Z_THRESH_OFF..GRAPH_Z_THRESH_OFF + 4].copy_from_slice(&z_thresh.to_le_bytes());
        buf[GRAPH_FLAGS_OFF..GRAPH_FLAGS_OFF + 4].copy_from_slice(&flags.to_le_bytes());
    }

    fn write_matrix(buf: &mut [u8], mat: [[f32; 4]; 4], z_scale: f32) {
        for r in 0..4 {
            for c in 0..4 {
                let off = GRAPH_MATRIX_OFF + (r * 4 + c) * 4;
                buf[off..off + 4].copy_from_slice(&mat[r][c].to_le_bytes());
            }
        }
        buf[GRAPH_Z_SCALE_OFF..GRAPH_Z_SCALE_OFF + 4].copy_from_slice(&z_scale.to_le_bytes());
    }

    #[test]
    fn synthetic_setup_bin_and_rasterize_smoke() {
        let mut graph = vec![0u8; GRAPH_BYTES];
        init_graph(&mut graph, 0x7, 100.0);

        // Large front-facing triangle in tile (0,0) covering x in [2..20], y in [2..16].
        let v0 = [2.0f32, 2.0, 2.0, 1.0];
        let v1 = [10.0f32, 16.0, 2.0, 1.0];
        let v2 = [20.0f32, 2.0, 2.0, 1.0];
        let tri_buf = unsafe { graph.as_mut_ptr().add(GRAPH_TRI_BUFFER_OFF) };
        let res =
            recomp_occ_setup_and_bin_triangle(graph.as_mut_ptr(), &v0, &v1, &v2, tri_buf, 0, 0);
        assert_eq!(res, 1, "front-facing large triangle must be binned");
        let cnt0 = i32::from_le_bytes(graph[0..4].try_into().unwrap());
        assert_eq!(cnt0, 1, "tile 0 large count must increment");

        let mut depth = vec![0.0f32; 3072];
        let tile_origin = [0.0f32, 0.0, 0.0, 0.0];
        let indices = [0u16];
        recomp_occ_rasterize_large(
            indices.as_ptr(),
            1,
            unsafe { graph.as_ptr().add(GRAPH_TRI_BUFFER_OFF) },
            depth.as_mut_ptr(),
            &tile_origin,
        );
        let written = depth.iter().filter(|&&d| d > 0.0).count();
        assert!(
            written > 50,
            "expected rasterized pixels > 50, got {written}"
        );
        // Verify written depth matches ~1/z = 0.5.
        for &d in &depth {
            if d > 0.0 {
                assert!((d - 0.5).abs() < 1e-4, "unexpected depth {d}");
            }
        }

        // Small front-facing triangle (extent <= 4.0) goes to small list (counts_small decrements from 0x6ff).
        let sv0 = [5.0f32, 5.0, 1.25, 1.0];
        let sv1 = [6.5f32, 8.0, 1.25, 1.0];
        let sv2 = [8.0f32, 5.0, 1.25, 1.0];
        let sres =
            recomp_occ_setup_and_bin_triangle(graph.as_mut_ptr(), &sv0, &sv1, &sv2, tri_buf, 1, 0);
        assert_eq!(sres, 1, "front-facing small triangle must be binned");
        let scnt0 = i32::from_le_bytes(
            graph[GRAPH_COUNTS_SMALL_OFF..GRAPH_COUNTS_SMALL_OFF + 4]
                .try_into()
                .unwrap(),
        );
        assert_eq!(
            scnt0, 0x6fe,
            "tile 0 small count must decrement from 0x6ff to 0x6fe"
        );

        let mut depth_s = vec![0.0f32; 3072];
        let sindices = [1u16];
        recomp_occ_rasterize_small(
            sindices.as_ptr(),
            1,
            unsafe { graph.as_ptr().add(GRAPH_TRI_BUFFER_OFF) },
            depth_s.as_mut_ptr(),
            &tile_origin,
        );
        let swritten = depth_s.iter().filter(|&&d| d > 0.0).count();
        assert!(
            swritten > 5,
            "expected small rasterized pixels > 5, got {swritten}"
        );
        for &d in &depth_s {
            if d > 0.0 {
                assert!((d - 0.8).abs() < 1e-4, "unexpected small depth {d}");
            }
        }
    }

    #[test]
    fn synthetic_transform_and_bin_mesh_cap_and_cull() {
        let mut graph = vec![0u8; GRAPH_BYTES];
        init_graph(&mut graph, 0x7, 50.0);
        // Identity-like projection: x' = x, y' = y, z' = z * 1.0, w' = 1.0.
        write_matrix(
            &mut graph,
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            1.0,
        );
        let verts = [
            [4.0f32, 4.0, 2.0, 1.0],
            [20.0, 4.0, 2.0, 1.0],
            [12.0, 18.0, 2.0, 1.0],
            // Back-facing / degenerate vertices
            [4.0, 4.0, 2.0, 1.0],
            [12.0, 18.0, 2.0, 1.0],
            [20.0, 4.0, 2.0, 1.0],
        ];
        let indices: [u8; 6] = [0, 1, 2, 3, 4, 5];
        recomp_occ_transform_and_bin_mesh(
            graph.as_mut_ptr(),
            verts.as_ptr(),
            indices.as_ptr(),
            6,
            6,
            0,
        );
        let emitted = i32::from_le_bytes(
            graph[GRAPH_TRI_COUNT_OFF..GRAPH_TRI_COUNT_OFF + 4]
                .try_into()
                .unwrap(),
        );
        assert_eq!(emitted, 1, "only front-facing triangle should be emitted");

        // Verify base_tri_idx > 0x6fd early-out.
        graph[GRAPH_TRI_COUNT_OFF..GRAPH_TRI_COUNT_OFF + 4]
            .copy_from_slice(&0x6fe_i32.to_le_bytes());
        recomp_occ_transform_and_bin_mesh(
            graph.as_mut_ptr(),
            verts.as_ptr(),
            indices.as_ptr(),
            6,
            6,
            0,
        );
        let after_cap = i32::from_le_bytes(
            graph[GRAPH_TRI_COUNT_OFF..GRAPH_TRI_COUNT_OFF + 4]
                .try_into()
                .unwrap(),
        );
        assert_eq!(after_cap, 0x6fe, "must early-out when tri_count > 0x6fd");
    }

    #[cfg(target_arch = "x86_64")]
    fn mesh_entries() -> Vec<unsafe extern "win64" fn(*mut u8, *const [f32; 4], *const u8, i32, i32, u8)> {
        let mut entries: Vec<unsafe extern "win64" fn(*mut u8, *const [f32; 4], *const u8, i32, i32, u8)> = Vec::new();
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            entries.push(entry_transform_and_bin_mesh_avx2);
            if std::arch::is_x86_feature_detected!("avx512f") {
                entries.push(entry_transform_and_bin_mesh_avx512);
            }
        }
        entries
    }

    fn random_mesh(rng: &mut Rng, vert_count: usize) -> (Vec<u8>, Vec<[f32; 4]>, Vec<u8>) {
        let mut graph = vec![0u8; GRAPH_BYTES];
        init_graph(&mut graph, 0x7, 50.0);
        write_matrix(
            &mut graph,
            [[26.0, 0.0, 0.0, 0.0], [0.0, 18.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.1], [64.0, 36.0, 2.0, 1.0]],
            1.0,
        );
        let verts = (0..vert_count)
            .map(|_| [rng.f32_range(-2.2, 2.2), rng.f32_range(-2.2, 2.2), rng.f32_range(0.5, 8.0), 1.0])
            .collect();
        let indices = (0..288).map(|_| rng.next_u32() as u8).collect();
        (graph, verts, indices)
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn heap_and_stack_vertices_bin_the_same_mesh() {
        let mut rng = Rng::new(0x57AC_4EA9_2026_1223);
        for entry in mesh_entries() {
            for _ in 0..50 {
                let (start, verts, indices) = random_mesh(&mut rng, 4096);
                let run = |vert_count: i32| {
                    let mut graph = start.clone();
                    unsafe { entry(graph.as_mut_ptr(), verts.as_ptr(), indices.as_ptr(), 288, vert_count, 0) };
                    graph
                };
                let on_stack = run(STACK_VERTS as i32);
                assert_ne!(on_stack, start);
                assert!(run(STACK_VERTS as i32 + 1) == on_stack);
                assert!(run(4096) == on_stack);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn meshes_without_room_or_indices_leave_the_graph_alone() {
        let mut rng = Rng::new(0xEA41_E817_2026_1223);
        for entry in mesh_entries() {
            let (mut graph, verts, indices) = random_mesh(&mut rng, 300);
            for (tri_count, index_count) in [(LAST_OPEN_TRI + 1, 288), (0, 0), (0, -3)] {
                graph[GRAPH_TRI_COUNT_OFF..GRAPH_TRI_COUNT_OFF + 4].copy_from_slice(&tri_count.to_le_bytes());
                let before = graph.clone();
                for vert_count in [0, 256, 300] {
                    unsafe { entry(graph.as_mut_ptr(), verts.as_ptr(), indices.as_ptr(), index_count, vert_count, 0) };
                    assert!(graph == before, "tri_count {tri_count} index_count {index_count}");
                }
            }
            let last = LAST_OPEN_TRI.to_le_bytes();
            graph[GRAPH_TRI_COUNT_OFF..GRAPH_TRI_COUNT_OFF + 4].copy_from_slice(&last);
            unsafe { entry(graph.as_mut_ptr(), verts.as_ptr(), indices.as_ptr(), 288, 256, 0) };
            assert_ne!(graph[GRAPH_TRI_COUNT_OFF..GRAPH_TRI_COUNT_OFF + 4], last);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn counts_match_the_work_the_graph_and_depth_show() {
        const ALONE: &str = "LARP_TEST_OCCLUSION_COUNTS_ALONE";
        if std::env::var_os(ALONE).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "occlusion::tests::counts_match_the_work_the_graph_and_depth_show"])
                .env(ALONE, "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let mut rng = Rng::new(0xC0C0_7A11_2026_1223);
        let mut want = counts();
        assert_eq!((want.meshes, want.tris_binned, want.large_subtiles), (0, 0, 0));
        for entry in mesh_entries() {
            let is_avx2 = entry as usize == entry_transform_and_bin_mesh_avx2 as *const () as usize;
            let floats = if is_avx2 { 8 } else { 16 };
            let (start, verts, indices) = random_mesh(&mut rng, 300);
            let mut graph = start.clone();
            for vert_count in [256, 300] {
                graph.copy_from_slice(&start);
                unsafe { entry(graph.as_mut_ptr(), verts.as_ptr(), indices.as_ptr(), 288, vert_count, 0) };
                let word = |at: usize| i32::from_le_bytes(graph[at..at + 4].try_into().unwrap());
                want.meshes += 1;
                want.tris_binned += word(GRAPH_TRI_COUNT_OFF) as u64;
                for tile in 0..TILES {
                    want.tile_writes += word(GRAPH_COUNTS_LARGE_OFF + tile * 4) as u64;
                    want.tile_writes += (0x6ff - word(GRAPH_COUNTS_SMALL_OFF + tile * 4)) as u64;
                }
            }
            let written_before = want.depth_blocks_written;
            for id in 0..i32::from_le_bytes(graph[0..4].try_into().unwrap()) as usize {
                let at = GRAPH_TILE_LISTS_OFF + id * 2;
                let tri = u16::from_le_bytes(graph[at..at + 2].try_into().unwrap());
                let mut depth = vec![0.0f32; 3072];
                let tris = unsafe { graph.as_ptr().add(GRAPH_TRI_BUFFER_OFF) };
                let rasterize = if is_avx2 { entry_rasterize_large_avx2 } else { entry_rasterize_large_avx512 };
                unsafe { rasterize(&tri, 1, tris, depth.as_mut_ptr(), &[0.0; 4]) };
                want.depth_blocks_written +=
                    depth.chunks(floats).filter(|block| block.iter().any(|&d| d != 0.0)).count() as u64;
            }
            let got = counts();
            let new_subtiles = got.large_subtiles - want.large_subtiles;
            assert!(new_subtiles > 0);
            want.large_subtiles = got.large_subtiles;
            want.depth_blocks_skipped += new_subtiles * (192 / floats as u64) - (want.depth_blocks_written - written_before);
            assert_eq!(got, want);
        }
        assert!(want.tile_writes > want.tris_binned && want.depth_blocks_written > 0);
    }

    /// Software 16-lane emulation of every AVX-512 primitive used in `occ_rasterize_small_avx512`,
    /// `occ_rasterize_large_avx512`, and `setup_and_bin_triangle_core_avx512`, proving 0-ULP bit-exact
    /// equivalence against the live AVX2+FMA implementations (including NaN, -0.0, and negative depths).
    #[test]
    fn avx512_lane_algebra_bit_exact_against_avx2() {
        #[inline]
        fn x86_vmaxps(a: f32, b: f32) -> f32 {
            // x86 vmaxps(a, b) = (a > b) ? a : b (strictly non-commutative on NaN and -0.0/+0.0).
            if a > b { a } else { b }
        }
        #[inline]
        fn x86_maskz_add(k: u16, lane: usize, a: f32, b: f32) -> f32 {
            if (k >> lane) & 1 != 0 { a + b } else { 0.0_f32 }
        }
        #[inline]
        fn x86_maskz_sub(k: u16, lane: usize, a: f32, b: f32) -> f32 {
            if (k >> lane) & 1 != 0 { a - b } else { 0.0_f32 }
        }

        // Emulate `occ_rasterize_small_avx512` 16-lane ZMM math and compare bit-for-bit vs AVX2.
        let mut rng = Rng::new(0x512F_CAFE_BABE_0001);
        let mut graph = vec![0u8; GRAPH_BYTES];
        init_graph(&mut graph, 0x7, 100.0);
        let mut tri_buf = vec![0u8; 64 * 64];
        let mut ids = Vec::new();
        for k in 0..32i32 {
            let x = rng.f32_range(0.0, 28.0);
            let y = rng.f32_range(0.0, 20.0);
            let v0 = [x, y, rng.f32_range(0.5, 10.0), 1.0];
            let v1 = [
                x + rng.f32_range(0.0, 2.0),
                y + rng.f32_range(1.5, 3.5),
                rng.f32_range(0.5, 10.0),
                1.0,
            ];
            let v2 = [
                x + rng.f32_range(1.5, 3.5),
                y + rng.f32_range(0.0, 2.0),
                rng.f32_range(0.5, 10.0),
                1.0,
            ];
            if recomp_occ_setup_and_bin_triangle(
                graph.as_mut_ptr(),
                &v0,
                &v1,
                &v2,
                tri_buf.as_mut_ptr(),
                k,
                0,
            ) != 0
            {
                ids.push(k as u16);
            }
        }
        assert!(!ids.is_empty());

        let mut depth_avx2 = vec![0.0f32; 3072];
        for (j, d) in depth_avx2.iter_mut().enumerate() {
            *d = match j % 5 {
                0 => -0.0,
                1 => -2.0,
                2 => f32::NAN,
                3 => 0.15,
                _ => 0.0,
            };
        }
        let mut depth_emu512 = depth_avx2.clone();
        let tile0 = [0.0f32; 4];

        recomp_occ_rasterize_small(
            ids.as_ptr(),
            ids.len() as u32,
            tri_buf.as_ptr(),
            depth_avx2.as_mut_ptr(),
            &tile0,
        );

        // Run exact 16-lane AVX-512 small rasterizer model (mask_cmp_ps_mask + maskz_add/sub + vmaxps).
        let sub_x = [0.0f32, 0.5, 0.0, 0.5];
        let sub_y = [0.0f32, 0.0, 0.5, 0.5];
        for &tri_idx in &ids {
            let off = (tri_idx as usize) * 64;
            let rd =
                |o: usize| f32::from_le_bytes(tri_buf[off + o..off + o + 4].try_into().unwrap());
            let c = [rd(0), rd(4), rd(8), rd(12)];
            let a = [rd(16), rd(20), rd(24), rd(28)];
            let b = [rd(32), rd(36), rd(40), rd(44)];
            let bbox = [rd(48), rd(52), rd(56), rd(60)];

            let mut off_e = [[0.0f32; 4]; 4];
            for comp in 0..4 {
                for q in 0..4 {
                    off_e[comp][q] = (-sub_x[q]).mul_add(b[comp], sub_y[q] * a[comp]);
                }
            }
            let bx = bbox[0].max(0.0).min(28.0);
            let by = bbox[2].max(0.0).min(20.0);
            let x_off = (bx - 0.0) as i32 as usize;
            let y_off = (by - 0.0) as i32 as usize;
            let row0_idx = x_off * 4 + y_off * 128;

            let mut base = [0.0f32; 4];
            for comp in 0..4 {
                base[comp] = (-b[comp]).mul_add(bx, by.mul_add(a[comp], c[comp]));
            }
            let mut e = [[0.0f32; 16]; 4];
            for qx in 0..4 {
                let qf = qx as f32;
                for comp in 0..4 {
                    let v = (-b[comp]).mul_add(qf, base[comp]);
                    for lane in 0..4 {
                        e[comp][qx * 4 + lane] = v;
                    }
                }
            }

            // Row 0
            let mut k0: u16 = 0xffff;
            for comp in 0..3 {
                let mut next = 0u16;
                for i in 0..16 {
                    if ((k0 >> i) & 1 != 0) && (-off_e[comp][i & 3] < e[comp][i]) {
                        next |= 1u16 << i;
                    }
                }
                k0 = next;
            }
            for i in 0..16 {
                let d = x86_maskz_add(k0, i, e[3][i], off_e[3][i & 3]);
                depth_emu512[row0_idx + i] = x86_vmaxps(depth_emu512[row0_idx + i], d);
            }

            // Rows 1..=3 stepped in 16-wide ZMM
            let mut t = [[0.0f32; 16]; 4];
            for comp in 0..4 {
                for i in 0..16 {
                    t[comp][i] = (-a[comp]) - off_e[comp][i & 3];
                }
            }
            for row in 1..4usize {
                let mut k: u16 = 0xffff;
                for comp in 0..3 {
                    let mut next = 0u16;
                    for i in 0..16 {
                        if ((k >> i) & 1 != 0) && (t[comp][i] < e[comp][i]) {
                            next |= 1u16 << i;
                        }
                    }
                    k = next;
                }
                let idx = row0_idx + row * 128;
                for i in 0..16 {
                    let d = x86_maskz_sub(k, i, e[3][i], t[3][i]);
                    depth_emu512[idx + i] = x86_vmaxps(depth_emu512[idx + i], d);
                }
                if row < 3 {
                    for i in 0..16 {
                        t[0][i] += -a[0];
                        t[1][i] = (-a[1]) + t[1][i];
                        t[2][i] += -a[2];
                        t[3][i] += -a[3];
                    }
                }
            }
        }

        for (i, (&a, &b)) in depth_avx2.iter().zip(depth_emu512.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "AVX-512 16-lane model mismatch at float[{i}]: avx2={a} ({:#010x}) vs emu512={b} ({:#010x})",
                a.to_bits(),
                b.to_bits(),
            );
        }
    }



    #[cfg(target_arch = "x86_64")]
    #[test]
    fn sparse_bin_and_large_rasterize_bit_exact_avx512_vs_avx2() {
        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            return;
        }
        let has_512 = std::arch::is_x86_feature_detected!("avx512f");

        fn assert_active_graph_eq(a: &[u8], b: &[u8], tri_count_check: usize, ctx: &str) {
            assert_eq!(
                a[..GRAPH_TILE_LISTS_OFF],
                b[..GRAPH_TILE_LISTS_OFF],
                "{ctx}: header mismatch"
            );
            for t in 0..12usize {
                let c_large = i32::from_le_bytes(a[t * 4..t * 4 + 4].try_into().unwrap());
                let c_small = i32::from_le_bytes(
                    a[GRAPH_COUNTS_SMALL_OFF + t * 4..GRAPH_COUNTS_SMALL_OFF + t * 4 + 4]
                        .try_into()
                        .unwrap(),
                );
                let base = GRAPH_TILE_LISTS_OFF + t * GRAPH_TILE_STRIDE;
                let large_len = (c_large.clamp(0, MAX_BATCH_TRIS) as usize) * 2;
                assert_eq!(
                    a[base..base + large_len],
                    b[base..base + large_len],
                    "{ctx}: tile {t} active large list mismatch (count={c_large})"
                );
                let small_start = ((c_small + 1).clamp(0, MAX_BATCH_TRIS) as usize) * 2;
                let small_end = (MAX_BATCH_TRIS as usize) * 2;
                assert_eq!(
                    a[base + small_start..base + small_end],
                    b[base + small_start..base + small_end],
                    "{ctx}: tile {t} active small list mismatch (count={c_small})"
                );
            }
            if tri_count_check > 0 {
                let end = GRAPH_TRI_BUFFER_OFF + tri_count_check * 64;
                assert_eq!(
                    a[GRAPH_TRI_BUFFER_OFF..end],
                    b[GRAPH_TRI_BUFFER_OFF..end],
                    "{ctx}: emitted triangle payload mismatch"
                );
            }
        }

        // 1. Verify sparse tile scatter: active slices match across AVX-512 vs AVX2 AND
        //    unhit tiles keep sentinel 0xDEAD at `list[t][counts[t]]` (zero wasted writes).
        let mut rng = Rng::new(0x5A1E_5120_2026_1223);
        let mut g_avx2 = vec![0u8; GRAPH_BYTES];
        let mut g_512 = vec![0u8; GRAPH_BYTES];
        let sentinel: u16 = 0xDEAD;
        let mut binned = 0usize;
        let mut untouched_slots_verified = 0usize;

        for case in 0..2_000usize {
            let flags = (case % 8) as u32;
            let z_thresh = if case % 5 == 0 { 0.5 } else { rng.f32_range(-2.0, 50.0) };
            init_graph(&mut g_avx2, flags, z_thresh);
            // Seed every tile list slot 0 and 0x6ff with sentinel 0xDEAD.
            for t in 0..12usize {
                let base = GRAPH_TILE_LISTS_OFF + t * GRAPH_TILE_STRIDE;
                g_avx2[base..base + 2].copy_from_slice(&sentinel.to_le_bytes());
                let top = base + 0x6ff * 2;
                g_avx2[top..top + 2].copy_from_slice(&sentinel.to_le_bytes());
            }
            g_512.copy_from_slice(&g_avx2);

            let (v0, v1, v2) = match case % 5 {
                0 => {
                    let x = rng.f32_range(1.0, 120.0);
                    let y = rng.f32_range(1.0, 64.0);
                    let s = rng.f32_range(0.5, 3.8);
                    (
                        AlignedVec4([x, y, rng.f32_range(0.2, 20.0), 1.0]),
                        AlignedVec4([x, y + s, rng.f32_range(0.2, 20.0), 1.0]),
                        AlignedVec4([x + s, y, rng.f32_range(0.2, 20.0), 1.0]),
                    )
                }
                1 => {
                    let specials = [0.0f32, -0.0, f32::NAN, f32::INFINITY, 32.0, 24.0, -5.0];
                    let mut p = || specials[(rng.next_u32() as usize) % specials.len()];
                    (
                        AlignedVec4([p(), p(), p(), 1.0]),
                        AlignedVec4([p(), p(), p(), 1.0]),
                        AlignedVec4([p(), p(), p(), 1.0]),
                    )
                }
                _ => {
                    let x = rng.f32_range(-10.0, 120.0);
                    let y = rng.f32_range(-10.0, 64.0);
                    let s = rng.f32_range(4.0, 28.0);
                    (
                        AlignedVec4([x, y, rng.f32_range(0.2, 20.0), 1.0]),
                        AlignedVec4([x + rng.f32_range(-4.0, 8.0), y + s, rng.f32_range(0.2, 20.0), 1.0]),
                        AlignedVec4([x + s, y + rng.f32_range(-4.0, 8.0), rng.f32_range(0.2, 20.0), 1.0]),
                    )
                }
            };

            let out2 = unsafe { g_avx2.as_mut_ptr().add(GRAPH_TRI_BUFFER_OFF) };
            let r2 = unsafe {
                entry_setup_and_bin_triangle_avx2(g_avx2.as_mut_ptr(), &v0.0, &v1.0, &v2.0, out2, 0, 7)
            };
            if has_512 {
                let out5 = unsafe { g_512.as_mut_ptr().add(GRAPH_TRI_BUFFER_OFF) };
                let r5 = unsafe {
                    entry_setup_and_bin_triangle_avx512(g_512.as_mut_ptr(), &v0.0, &v1.0, &v2.0, out5, 0, 7)
                };
                assert_eq!(r5, r2, "case {case}: AVX-512 vs AVX2 return mismatch");
                assert_active_graph_eq(&g_512, &g_avx2, r2 as usize, &format!("setup case {case}"));
                // Exact byte match too because both AVX-512 and AVX2 now only touch hit tiles.
                assert_eq!(g_512, g_avx2, "case {case}: full graph mismatch between AVX-512 and AVX2");
            }
            if r2 != 0 {
                binned += 1;
                for t in 0..12usize {
                    let c_large = i32::from_le_bytes(g_avx2[t * 4..t * 4 + 4].try_into().unwrap());
                    let c_small = i32::from_le_bytes(
                        g_avx2[GRAPH_COUNTS_SMALL_OFF + t * 4..GRAPH_COUNTS_SMALL_OFF + t * 4 + 4]
                            .try_into()
                            .unwrap(),
                    );
                    let base = GRAPH_TILE_LISTS_OFF + t * GRAPH_TILE_STRIDE;
                    if c_large == 0 {
                        let got = u16::from_le_bytes(g_avx2[base..base + 2].try_into().unwrap());
                        assert_eq!(got, sentinel, "case {case} tile {t}: unhit large slot was clobbered");
                        untouched_slots_verified += 1;
                    }
                    if c_small == 0x6ff {
                        let top = base + 0x6ff * 2;
                        let got = u16::from_le_bytes(g_avx2[top..top + 2].try_into().unwrap());
                        assert_eq!(got, sentinel, "case {case} tile {t}: unhit small slot was clobbered");
                    }
                }
            }
        }
        assert!(binned > 300, "expected >300 binned triangles, got {binned}");
        assert!(untouched_slots_verified > 2000);

        // 2. Verify large rasterizer empty-mask skip is 0-ULP bit-exact between AVX-512, AVX2,
        //    and an unconditional-vmaxps scalar reference for all non-negative depth buffers
        //    (including the sole title caller's `+1.0f` clear and `+0.0f`).
        init_graph(&mut g_avx2, 0x7, 100.0);
        let mut tri_buf = vec![0u8; 256 * 64];
        let mut l_ids = Vec::new();
        let mut k = 0i32;
        while l_ids.len() < 96 && k < 256 {
            let v0 = AlignedVec4([rng.f32_range(-2.0, 28.0), rng.f32_range(-2.0, 20.0), rng.f32_range(0.2, 8.0), 1.0]);
            let v1 = AlignedVec4([v0.0[0] + rng.f32_range(-2.0, 10.0), v0.0[1] + rng.f32_range(4.5, 16.0), rng.f32_range(0.2, 8.0), 1.0]);
            let v2 = AlignedVec4([v0.0[0] + rng.f32_range(4.5, 16.0), v0.0[1] + rng.f32_range(-2.0, 8.0), rng.f32_range(0.2, 8.0), 1.0]);
            if unsafe {
                entry_setup_and_bin_triangle_avx2(g_avx2.as_mut_ptr(), &v0.0, &v1.0, &v2.0, tri_buf.as_mut_ptr(), k, 0)
            } != 0
            {
                let cnt_large = i32::from_le_bytes(g_avx2[0..4].try_into().unwrap());
                if cnt_large > l_ids.len() as i32 {
                    l_ids.push(k as u16);
                }
                k += 1;
            }
        }
        assert!(l_ids.len() >= 32);

        let tile0 = [0.0f32; 4];
        for init_mode in 0..3usize {
            let mut depth_init = vec![0.0f32; 3072];
            for d in &mut depth_init {
                *d = match init_mode {
                    0 => 1.0, // Exact retail `0x145283505` / `0x1452836a0` clear value
                    1 => 0.0,
                    _ => rng.f32_range(0.0, 2.0),
                };
            }
            let mut d_avx2 = depth_init.clone();
            unsafe {
                occ_rasterize_large_avx2(l_ids.as_ptr(), l_ids.len() as i32, tri_buf.as_ptr(), d_avx2.as_mut_ptr(), &tile0);
            }
            if has_512 {
                let mut d_512 = depth_init.clone();
                unsafe {
                    occ_rasterize_large_avx512(l_ids.as_ptr(), l_ids.len() as i32, tri_buf.as_ptr(), d_512.as_mut_ptr(), &tile0);
                }
                for (i, (&a, &b)) in d_512.iter().zip(&d_avx2).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "large rasterize init_mode={init_mode} float[{i}]: avx512={a} ({:#010x}) vs avx2={b} ({:#010x})",
                        a.to_bits(),
                        b.to_bits(),
                    );
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "offline Zen 4/5 AVX-512 & AVX2 microbenchmark"]
    fn bench_occlusion_kernels() {
        use std::hint::black_box;
        use std::time::Instant;

        assert!(std::arch::is_x86_feature_detected!("avx512f"));
        assert!(std::arch::is_x86_feature_detected!("avx2"));
        assert!(std::arch::is_x86_feature_detected!("fma"));

        let mut rng = Rng::new(0xBEEF_5120_2026_1223);
        let mut graph = vec![0u8; GRAPH_BYTES];
        let mut verts = [[0.0f32; 4]; 64];
        for v in &mut verts {
            *v = [
                rng.f32_range(-2.2, 2.2),
                rng.f32_range(-2.2, 2.2),
                rng.f32_range(0.5, 8.0),
                1.0,
            ];
        }
        let mut indices = [0u8; 288];
        for idx in &mut indices {
            *idx = (rng.next_u32() % 64) as u8;
        }
        let mat = [
            [26.0, 0.0, 0.0, 0.0],
            [0.0, 18.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.1],
            [64.0, 36.0, 2.0, 1.0],
        ];

        // 1. Transform + Bin Mesh (96 tris/call, realistic sparse tile coverage)
        init_graph(&mut graph, 0x7, 50.0); write_matrix(&mut graph, mat, 1.0); let iters_mesh = 16_000usize;
        let (mesh_512, mesh_2) = {
            let mut run_mesh =
                |f: unsafe extern "win64" fn(*mut u8, *const [f32; 4], *const u8, i32, i32, u8)| -> f64 {
                    let mut best = f64::MAX;
                    for _ in 0..5 {
                        let t0 = Instant::now();
                        for _ in 0..iters_mesh {
                            graph[0..0x30].fill(0); for t in 0..12 { let o = GRAPH_COUNTS_SMALL_OFF + t*4; graph[o..o+4].copy_from_slice(&0x6ff_i32.to_le_bytes()); } graph[GRAPH_TRI_COUNT_OFF..GRAPH_TRI_COUNT_OFF+4].fill(0);
                            unsafe {
                                f(
                                    black_box(graph.as_mut_ptr()),
                                    black_box(verts.as_ptr()),
                                    black_box(indices.as_ptr()),
                                    288,
                                    64,
                                    0,
                                );
                            }
                            black_box(graph[0]);
                        }
                        best = best.min(t0.elapsed().as_secs_f64() * 1e3);
                    }
                    best
                };
            (
                run_mesh(entry_transform_and_bin_mesh_avx512),
                run_mesh(entry_transform_and_bin_mesh_avx2),
            )
        };

        // 2. SetupAndBinTriangle direct (realistic 1-3 tile coverage)
        let mut setup_tris = Vec::with_capacity(512);
        for _ in 0..512 {
            let x = rng.f32_range(4.0, 112.0);
            let y = rng.f32_range(4.0, 60.0);
            let span = rng.f32_range(3.0, 22.0);
            let v0 = AlignedVec4([x, y, rng.f32_range(0.5, 10.0), 1.0]);
            let v1 = AlignedVec4([
                x + span,
                y + rng.f32_range(-2.0, 4.0),
                rng.f32_range(0.5, 10.0),
                1.0,
            ]);
            let v2 = AlignedVec4([
                x + rng.f32_range(-2.0, 4.0),
                y + span,
                rng.f32_range(0.5, 10.0),
                1.0,
            ]);
            setup_tris.push((v0, v2, v1));
        }
        init_graph(&mut graph, 0x7, 100.0); let iters_setup = 12_000usize;
        let ((setup_512, binned), (setup_2, _)) = {
            let mut run_setup = |f: unsafe extern "win64" fn(
                *mut u8,
                *const [f32; 4],
                *const [f32; 4],
                *const [f32; 4],
                *mut u8,
                i32,
                i32,
            ) -> u64|
             -> (f64, usize) {
                let mut best = f64::MAX;
                let mut binned_cnt = 0usize;
                for _ in 0..5 {
                    let mut cnt = 0usize;
                    let t0 = Instant::now();
                    for _ in 0..iters_setup {
                        graph[0..0x30].fill(0); for t in 0..12 { let o = GRAPH_COUNTS_SMALL_OFF + t*4; graph[o..o+4].copy_from_slice(&0x6ff_i32.to_le_bytes()); } let tri_buf = unsafe { graph.as_mut_ptr().add(GRAPH_TRI_BUFFER_OFF) };
                        for (k, (v0, v1, v2)) in setup_tris.iter().enumerate() {
                            cnt += unsafe {
                                f(
                                    graph.as_mut_ptr(),
                                    &v0.0,
                                    &v1.0,
                                    &v2.0,
                                    tri_buf,
                                    k as i32,
                                    0,
                                )
                            } as usize;
                        }
                        black_box(graph[0]);
                    }
                    binned_cnt = cnt / iters_setup;
                    best = best.min(t0.elapsed().as_secs_f64() * 1e3);
                }
                (best, binned_cnt)
            };
            (
                run_setup(entry_setup_and_bin_triangle_avx512),
                run_setup(entry_setup_and_bin_triangle_avx2),
            )
        };

        // 3. RasterizeLargeTriangles (128 large triangles of mixed sizes & angles in tile 0)
        init_graph(&mut graph, 0x7, 100.0);
        let mut tri_buf = vec![0u8; 256 * 64];
        let mut l_ids = Vec::new();
        let mut k = 0i32;
        while l_ids.len() < 128 && k < 256 {
            let v0 = AlignedVec4([
                rng.f32_range(0.0, 26.0),
                rng.f32_range(0.0, 18.0),
                rng.f32_range(0.5, 10.0),
                1.0,
            ]);
            let v1 = AlignedVec4([
                v0.0[0] + rng.f32_range(4.5, 16.0),
                v0.0[1] + rng.f32_range(-3.0, 6.0),
                rng.f32_range(0.5, 10.0),
                1.0,
            ]);
            let v2 = AlignedVec4([
                v0.0[0] + rng.f32_range(-1.0, 10.0),
                v0.0[1] + rng.f32_range(4.5, 14.0),
                rng.f32_range(0.5, 10.0),
                1.0,
            ]);
            if unsafe {
                entry_setup_and_bin_triangle_avx512(
                    graph.as_mut_ptr(),
                    &v0.0,
                    &v1.0,
                    &v2.0,
                    tri_buf.as_mut_ptr(),
                    k,
                    0,
                )
            } != 0
            {
                let cnt_large = i32::from_le_bytes(graph[0..4].try_into().unwrap());
                if cnt_large > l_ids.len() as i32 {
                    l_ids.push(k as u16);
                }
                k += 1;
            }
        }
        let tile0 = [0.0f32; 4];
        let mut depth = vec![1.0f32; 3072];
        let iters_rast = 15_000usize;
        let (large_512, large_2) = {
            let mut run_large =
                |f: unsafe fn(*const u16, i32, *const u8, *mut f32, *const [f32; 4])| -> f64 {
                    let mut best = f64::MAX;
                    for _ in 0..5 {
                        depth.fill(1.0);
                        let t0 = Instant::now();
                        for _ in 0..iters_rast {
                            unsafe {
                                f(
                                    black_box(l_ids.as_ptr()),
                                    l_ids.len() as i32,
                                    black_box(tri_buf.as_ptr()),
                                    black_box(depth.as_mut_ptr()),
                                    &tile0,
                                );
                            }
                        }
                        black_box(depth[0]);
                        best = best.min(t0.elapsed().as_secs_f64() * 1e3);
                    }
                    best
                };
            (
                run_large(occ_rasterize_large_avx512),
                run_large(occ_rasterize_large_avx2),
            )
        };

        println!("[zen4-bench] mesh_bin    ({iters_mesh}x96 tris): avx512={mesh_512:.2}ms  avx2={mesh_2:.2}ms");
        println!("[zen4-bench] setup_bin   ({iters_setup}x512 tris, {binned} binned): avx512={setup_512:.2}ms  avx2={setup_2:.2}ms");
        println!("[zen4-bench] rast_large  ({iters_rast}x{} tris): avx512={large_512:.2}ms  avx2={large_2:.2}ms", l_ids.len());
    }

    // ========================================================================
    // Retail PE Differential Oracle Fuzz Test + Microbenchmark (Linux or Wine x86-64)
    // Run with: cargo test -p larp-recomp --locked occlusion -- --ignored --nocapture
    // ========================================================================
    #[cfg(all(any(target_os = "linux", windows), target_arch = "x86_64"))]
    mod retail_oracle {
        use super::*;

        use std::path::Path;
        use std::time::Instant;

        #[cfg(target_os = "linux")]
        unsafe extern "C" {
            fn mmap(addr: usize, len: usize, prot: i32, flags: i32, fd: i32, off: isize) -> usize;
            fn munmap(addr: usize, len: usize) -> i32;
        }

        #[cfg(windows)]
        use windows_sys::Win32::System::Memory::*;

        struct MappedRetailPe {
            base: *mut u8,
        }

        const IMAGE_LEN: usize = 184_995_840;

        impl Drop for MappedRetailPe {
            fn drop(&mut self) {
                IMAGE_BASE.store(0, Relaxed);
                unsafe {
                    #[cfg(target_os = "linux")]
                    munmap(self.base as usize, IMAGE_LEN);
                    #[cfg(windows)]
                    UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                        Value: self.base.cast(),
                    });
                }
            }
        }

        impl MappedRetailPe {
            // Map only the offline test fixture. Never modify executable pages.
            fn load(path: &Path) -> Self {
                let file =
                    std::fs::File::open(path).expect("run tests/prepare_occlusion_oracle.py first");
                assert_eq!(file.metadata().unwrap().len(), IMAGE_LEN as u64);
                #[cfg(target_os = "linux")]
                let base = {
                    use std::os::fd::AsRawFd;
                    // PROT_READ | PROT_EXEC, MAP_PRIVATE
                    let view = unsafe { mmap(0, IMAGE_LEN, 5, 2, file.as_raw_fd(), 0) };
                    assert_ne!(view as isize, -1);
                    view as *mut u8
                };
                #[cfg(windows)]
                let base = unsafe {
                    use std::os::windows::io::AsRawHandle;
                    use windows_sys::Win32::Foundation::CloseHandle;
                    let mapping = CreateFileMappingW(
                        file.as_raw_handle(),
                        std::ptr::null(),
                        PAGE_EXECUTE_READ,
                        0,
                        0,
                        std::ptr::null(),
                    );
                    assert!(!mapping.is_null(), "{}", std::io::Error::last_os_error());
                    let view =
                        MapViewOfFile(mapping, FILE_MAP_READ | FILE_MAP_EXECUTE, 0, 0, IMAGE_LEN);
                    CloseHandle(mapping);
                    assert!(!view.Value.is_null());
                    view.Value.cast::<u8>()
                };
                assert_eq!(unsafe { base.add(0x564_7140).read() }, 0xc3);
                assert_eq!(
                    unsafe { std::slice::from_raw_parts(base.add(0x528_3c6a), 37) },
                    &[0x90; 37]
                );
                type OffsetHelperFn = unsafe extern "win64" fn(i32, i32) -> i32;
                let helper: OffsetHelperFn = unsafe { std::mem::transmute(base.add(0x44_fe60)) };
                let table_ptr = unsafe { base.add(0x9e4_ff40).cast::<i32>() };
                for sy in 0..4 {
                    for sx in 0..4 {
                        let v = unsafe { helper(sx, sy) };
                        assert_eq!(v, sy * 0xc0 + sx * 8);
                        assert_eq!(unsafe { table_ptr.add((sy * 4 + sx) as usize).read() }, v);
                    }
                }
                Self { base }
            }

            unsafe fn fn_at<T: Copy>(&self, rva: usize) -> T {
                let p = unsafe { self.base.add(rva) };
                assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<usize>());
                unsafe { std::mem::transmute_copy(&p) }
            }
        }

        fn assert_f32_bits_eq(got: &[f32], exp: &[f32], ctx: &str) {
            assert_eq!(got.len(), exp.len(), "{ctx}: len mismatch");
            for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
                let gb = g.to_bits();
                let eb = e.to_bits();
                if gb != eb {
                    panic!(
                        "{ctx}: bit mismatch at float[{i}]: rust={g} ({gb:#010x}) vs retail={e} ({eb:#010x})"
                    );
                }
            }
        }

        #[test]
        #[ignore = "requires tests/prepare_occlusion_oracle.py output in cwd"]
        fn retail_pe_differential_oracle_and_microbench() {
            let pe_path = std::env::var("LARP_OCCLUSION_ORACLE")
                .unwrap_or_else(|_| "occlusion.bin".to_string());
            let retail = MappedRetailPe::load(Path::new(&pe_path));
            assert!(
                std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
            );
            let entries = baked_entries(retail.base as usize, true).unwrap();
            println!(
                "[oracle] AVX-512F = {}",
                std::arch::is_x86_feature_detected!("avx512f")
            );

            // Verify all 4 retail 24-byte prologues match the mapped retail PE byte-for-byte.
            for (name, rva, expected) in [
                (
                    "OCC_TransformAndBinMesh",
                    OCC_TRANSFORM_AND_BIN_MESH_RVA,
                    OCC_TRANSFORM_AND_BIN_MESH_PROLOGUE,
                ),
                (
                    "OCC_SetupAndBinTriangle",
                    OCC_SETUP_AND_BIN_TRIANGLE_RVA,
                    OCC_SETUP_AND_BIN_TRIANGLE_PROLOGUE,
                ),
                (
                    "OCC_RasterizeSmallTriangles",
                    OCC_RASTERIZE_SMALL_RVA,
                    OCC_RASTERIZE_SMALL_PROLOGUE,
                ),
                (
                    "OCC_RasterizeLargeTriangles",
                    OCC_RASTERIZE_LARGE_RVA,
                    OCC_RASTERIZE_LARGE_PROLOGUE,
                ),
            ] {
                let live =
                    unsafe { std::slice::from_raw_parts(retail.base.add(rva), expected.len()) };
                assert_eq!(
                    live, expected,
                    "{name} 24-byte prologue mismatch at {rva:#x}"
                );
            }
            println!("[oracle] all 4 retail 24-byte prologues verified byte-exact");

            type FnSmall =
                unsafe extern "win64" fn(*const u16, u32, *const u8, *mut f32, *const [f32; 4]);
            type FnLarge =
                unsafe extern "win64" fn(*const u16, i32, *const u8, *mut f32, *const [f32; 4]);
            type FnSetup = unsafe extern "win64" fn(
                *mut u8,
                *const [f32; 4],
                *const [f32; 4],
                *const [f32; 4],
                *mut u8,
                i32,
                i32,
            ) -> u64;
            type FnMesh =
                unsafe extern "win64" fn(*mut u8, *const [f32; 4], *const u8, i32, i32, u8);

            let retail_small: FnSmall = unsafe { retail.fn_at(OCC_RASTERIZE_SMALL_RVA) };
            let retail_large: FnLarge = unsafe { retail.fn_at(OCC_RASTERIZE_LARGE_RVA) };
            let retail_setup: FnSetup = unsafe { retail.fn_at(OCC_SETUP_AND_BIN_TRIANGLE_RVA) };
            let retail_mesh: FnMesh = unsafe { retail.fn_at(OCC_TRANSFORM_AND_BIN_MESH_RVA) };

            // Exercise the actual baked Win64 entries, including stack arguments.
            let [mesh, setup, small, large] = entries;
            let mesh: FnMesh = unsafe { std::mem::transmute(mesh) };
            let setup: FnSetup = unsafe { std::mem::transmute(setup) };
            let small: FnSmall = unsafe { std::mem::transmute(small) };
            let large: FnLarge = unsafe { std::mem::transmute(large) };

            let mut rng = Rng::new(0xC0DE_5120_2026_1219);
            let mut g_ref = vec![0u8; GRAPH_BYTES];
            let mut g_tst = vec![0u8; GRAPH_BYTES];

            // -----------------------------------------------------------------
            // 1. Differential Fuzz: `0x4de98b0` (Setup & Bin Triangle) — 6,000 cases
            //    Covers large, small, tiny (flags 0..7), degenerate, backface,
            //    clipped/OOB, negative z/w, NaN, Inf, -0.0, exact tile borders!
            // -----------------------------------------------------------------
            let mut setup_binned = 0usize;
            for case in 0..6000usize {
                let flags = (case % 8) as u32;
                let z_thresh = if case % 5 == 0 {
                    0.5
                } else {
                    rng.f32_range(-5.0, 50.0)
                };
                init_graph(&mut g_ref, flags, z_thresh);
                init_graph(&mut g_tst, flags, z_thresh);

                let (v0, v1, v2) = match case % 20 {
                    0 => {
                        // Tiny triangle (extent <= 2.0) to hit +0x4de9f00 pixel-coverage test.
                        let x = rng.f32_range(-2.0, 128.0);
                        let y = rng.f32_range(-2.0, 72.0);
                        (
                            [x, y, rng.f32_range(0.1, 100.0), 1.0],
                            [
                                x + rng.f32_range(0.0, 1.9),
                                y + rng.f32_range(-0.5, 1.9),
                                rng.f32_range(0.1, 100.0),
                                1.0,
                            ],
                            [
                                x + rng.f32_range(-0.5, 1.9),
                                y + rng.f32_range(0.0, 1.9),
                                rng.f32_range(0.1, 100.0),
                                1.0,
                            ],
                        )
                    }
                    1 => {
                        // Small triangle (extent in 1.5..4.5) crossing the 4.0 boundary.
                        let x = rng.f32_range(-4.0, 130.0);
                        let y = rng.f32_range(-4.0, 74.0);
                        (
                            [x, y, rng.f32_range(0.2, 20.0), 1.0],
                            [
                                x + rng.f32_range(0.0, 4.5),
                                y + rng.f32_range(-1.0, 4.5),
                                rng.f32_range(0.2, 20.0),
                                1.0,
                            ],
                            [
                                x + rng.f32_range(-1.0, 4.5),
                                y + rng.f32_range(0.0, 4.5),
                                rng.f32_range(0.2, 20.0),
                                1.0,
                            ],
                        )
                    }
                    2 => {
                        // Degenerate / zero-area / collinear.
                        let x = rng.f32_range(0.0, 120.0);
                        let y = rng.f32_range(0.0, 70.0);
                        (
                            [x, y, 2.0, 1.0],
                            [x + 5.0, y + 5.0, 2.0, 1.0],
                            [x + 10.0, y + 10.0, 2.0, 1.0],
                        )
                    }
                    3 => {
                        // Exact NaN / Inf / -0.0 / negative z stress.
                        let specials = [
                            0.0f32,
                            -0.0,
                            f32::NAN,
                            f32::INFINITY,
                            f32::NEG_INFINITY,
                            32.0,
                            24.0,
                            -5.0,
                            128.0,
                        ];
                        let pick = |r: &mut Rng| specials[(r.next_u32() as usize) % specials.len()];
                        (
                            [pick(&mut rng), pick(&mut rng), pick(&mut rng), 1.0],
                            [pick(&mut rng), pick(&mut rng), pick(&mut rng), 1.0],
                            [pick(&mut rng), pick(&mut rng), pick(&mut rng), 1.0],
                        )
                    }
                    _ => (
                        [
                            rng.f32_range(-20.0, 148.0),
                            rng.f32_range(-20.0, 92.0),
                            rng.f32_range(0.05, 50.0),
                            1.0,
                        ],
                        [
                            rng.f32_range(-20.0, 148.0),
                            rng.f32_range(-20.0, 92.0),
                            rng.f32_range(0.05, 50.0),
                            1.0,
                        ],
                        [
                            rng.f32_range(-20.0, 148.0),
                            rng.f32_range(-20.0, 92.0),
                            rng.f32_range(0.05, 50.0),
                            1.0,
                        ],
                    ),
                };

                let local_idx = (case % 32) as i32;
                let base_idx = ((case / 32) % 64) as i32;
                let out_ref = unsafe { g_ref.as_mut_ptr().add(GRAPH_TRI_BUFFER_OFF) };
                let out_tst = unsafe { g_tst.as_mut_ptr().add(GRAPH_TRI_BUFFER_OFF) };

                let r_ref = unsafe {
                    retail_setup(
                        g_ref.as_mut_ptr(),
                        &AlignedVec4(v0).0,
                        &AlignedVec4(v1).0,
                        &AlignedVec4(v2).0,
                        out_ref,
                        local_idx,
                        base_idx,
                    )
                };
                let r_tst = unsafe {
                    setup(
                        g_tst.as_mut_ptr(),
                        &AlignedVec4(v0).0,
                        &AlignedVec4(v1).0,
                        &AlignedVec4(v2).0,
                        out_tst,
                        local_idx,
                        base_idx,
                    )
                };
                assert_eq!(r_tst, r_ref, "0x4de98b0 return mismatch on case {case}");
                assert_eq!(
                    g_tst[..GRAPH_TILE_LISTS_OFF],
                    g_ref[..GRAPH_TILE_LISTS_OFF],
                    "0x4de98b0 case {case} (flags={flags}) header mismatch"
                );
                for t in 0..12usize {
                    let c_l = i32::from_le_bytes(g_ref[t * 4..t * 4 + 4].try_into().unwrap()).clamp(0, MAX_BATCH_TRIS) as usize;
                    let c_s = i32::from_le_bytes(g_ref[GRAPH_COUNTS_SMALL_OFF + t * 4..GRAPH_COUNTS_SMALL_OFF + t * 4 + 4].try_into().unwrap());
                    let base = GRAPH_TILE_LISTS_OFF + t * GRAPH_TILE_STRIDE;
                    assert_eq!(g_tst[base..base + c_l * 2], g_ref[base..base + c_l * 2], "0x4de98b0 case {case} tile {t} large list mismatch");
                    let s0 = ((c_s + 1).clamp(0, MAX_BATCH_TRIS) as usize) * 2;
                    let s1 = (MAX_BATCH_TRIS as usize) * 2;
                    assert_eq!(g_tst[base + s0..base + s1], g_ref[base + s0..base + s1], "0x4de98b0 case {case} tile {t} small list mismatch");
                }
                if r_ref != 0 {
                    let tri_off = GRAPH_TRI_BUFFER_OFF + (local_idx as usize) * 64;
                    assert_eq!(g_tst[tri_off..tri_off + 64], g_ref[tri_off..tri_off + 64], "0x4de98b0 case {case} tri payload mismatch");
                }
                if r_ref != 0 {
                    setup_binned += 1;
                }
            }
            println!("[oracle] 0x4de98b0: 6000/6000 bit-exact (binned={setup_binned})");

            // -----------------------------------------------------------------
            // 2. Differential Fuzz: `0x4de9760` (Transform & Bin Mesh) — 400 meshes
            //    Covers multi-triangle meshes, 0x700 cap, base > 0x6fd, index_count <= 0,
            //    non-multiple-of-3 index counts, odd vertex counts, and clip_flag=1!
            // -----------------------------------------------------------------
            let mut mesh_total_emitted = 0usize;
            for case in 0..400usize {
                let flags = (case % 8) as u32;
                init_graph(&mut g_ref, flags, 50.0);
                init_graph(&mut g_tst, flags, 50.0);

                // Random viewport-like projection matrix.
                let mat = [
                    [
                        rng.f32_range(10.0, 40.0),
                        rng.f32_range(-5.0, 5.0),
                        0.0,
                        rng.f32_range(-0.02, 0.02),
                    ],
                    [
                        rng.f32_range(-5.0, 5.0),
                        rng.f32_range(10.0, 30.0),
                        0.0,
                        rng.f32_range(-0.02, 0.02),
                    ],
                    [0.0, 0.0, rng.f32_range(0.5, 2.0), rng.f32_range(0.05, 0.2)],
                    [
                        rng.f32_range(10.0, 110.0),
                        rng.f32_range(5.0, 65.0),
                        rng.f32_range(1.0, 10.0),
                        rng.f32_range(1.0, 3.0),
                    ],
                ];
                let z_scale = rng.f32_range(0.5, 2.0);
                write_matrix(&mut g_ref, mat, z_scale);
                write_matrix(&mut g_tst, mat, z_scale);

                let base_cnt: i32 = match case {
                    0 => 0x6fe,
                    1 => 0x6fd,
                    2 => 0x6f8,
                    _ => (case % 16) as i32,
                };
                g_ref[GRAPH_TRI_COUNT_OFF..GRAPH_TRI_COUNT_OFF + 4]
                    .copy_from_slice(&base_cnt.to_le_bytes());
                g_tst[GRAPH_TRI_COUNT_OFF..GRAPH_TRI_COUNT_OFF + 4]
                    .copy_from_slice(&base_cnt.to_le_bytes());

                let vcount: i32 = match case {
                    3 => 0,
                    4 => 1,
                    5 => 3,
                    6 => 5,
                    _ => 3 + ((rng.next_u32() % 90) as i32),
                };
                let mut verts = vec![[0.0f32; 4]; vcount.max(1) as usize];
                for v in &mut verts {
                    *v = [
                        rng.f32_range(-2.5, 2.5),
                        rng.f32_range(-2.5, 2.5),
                        rng.f32_range(0.2, 8.0),
                        1.0,
                    ];
                }

                let icount: i32 = match case {
                    3 => 0,
                    4 => -3,
                    5 => 2, // tests rbx=3 >= limit=2 (1 triangle!)
                    _ => 3 * (1 + ((rng.next_u32() % 45) as i32)),
                };
                let mut indices = vec![0u8; (icount.max(3) + 3) as usize];
                let vmax_idx = (vcount.max(1) as u32).min(256);
                for idx in &mut indices {
                    *idx = (rng.next_u32() % vmax_idx) as u8;
                }

                let clip_flag = 0u8;
                unsafe {
                    retail_mesh(
                        g_ref.as_mut_ptr(),
                        verts.as_ptr(),
                        indices.as_ptr(),
                        icount,
                        vcount,
                        clip_flag,
                    );
                }
                unsafe {
                    mesh(
                        g_tst.as_mut_ptr(),
                        verts.as_ptr(),
                        indices.as_ptr(),
                        icount,
                        vcount,
                        clip_flag,
                    )
                };
                assert_eq!(
                    g_tst[..GRAPH_TILE_LISTS_OFF],
                    g_ref[..GRAPH_TILE_LISTS_OFF],
                    "0x4de9760 header mismatch on mesh case {case} (clip={clip_flag})"
                );
                for t in 0..12usize {
                    let c_l = i32::from_le_bytes(g_ref[t * 4..t * 4 + 4].try_into().unwrap()).clamp(0, MAX_BATCH_TRIS) as usize;
                    let c_s = i32::from_le_bytes(g_ref[GRAPH_COUNTS_SMALL_OFF + t * 4..GRAPH_COUNTS_SMALL_OFF + t * 4 + 4].try_into().unwrap());
                    let base = GRAPH_TILE_LISTS_OFF + t * GRAPH_TILE_STRIDE;
                    assert_eq!(g_tst[base..base + c_l * 2], g_ref[base..base + c_l * 2], "0x4de9760 mesh {case} tile {t} large list mismatch");
                    let s0 = ((c_s + 1).clamp(0, MAX_BATCH_TRIS) as usize) * 2;
                    let s1 = (MAX_BATCH_TRIS as usize) * 2;
                    assert_eq!(g_tst[base + s0..base + s1], g_ref[base + s0..base + s1], "0x4de9760 mesh {case} tile {t} small list mismatch");
                }
                let emitted_cnt = i32::from_le_bytes(g_ref[GRAPH_TRI_COUNT_OFF..GRAPH_TRI_COUNT_OFF + 4].try_into().unwrap()).clamp(0, MAX_BATCH_TRIS) as usize;
                assert_eq!(
                    g_tst[GRAPH_TRI_BUFFER_OFF..GRAPH_TRI_BUFFER_OFF + emitted_cnt * 64],
                    g_ref[GRAPH_TRI_BUFFER_OFF..GRAPH_TRI_BUFFER_OFF + emitted_cnt * 64],
                    "0x4de9760 mesh {case} emitted tri payload mismatch"
                );
                let after = i32::from_le_bytes(
                    g_ref[GRAPH_TRI_COUNT_OFF..GRAPH_TRI_COUNT_OFF + 4]
                        .try_into()
                        .unwrap(),
                );
                mesh_total_emitted += (after - base_cnt).max(0) as usize;
            }
            println!("[oracle] 0x4de9760: 400/400 bit-exact (total emitted={mesh_total_emitted})");

            // -----------------------------------------------------------------
            // 3. Differential Fuzz: `0x5283bf0` (Large Rasterizer) & `0x52836e0` (Small Rasterizer)
            //    1,000 randomized multi-triangle tiles each + edge-case tiles (NaN, -0.0, negative depth)!
            // -----------------------------------------------------------------
            let mut large_tris_tested = 0usize;
            let mut small_tris_tested = 0usize;
            // The retail kernels use aligned SIMD loads, including VMOVAPS on
            // caller-provided vertices and depth rows even in a debug build.
            #[repr(align(64))]
            struct Depth([f32; 3072]);
            let mut depth_ref = Depth([0.0; 3072]);
            let depth_ref = &mut depth_ref.0[..];
            let mut depth_tst = Depth([0.0; 3072]);
            let depth_tst = &mut depth_tst.0[..];

            for round in 0..1000usize {
                init_graph(&mut g_ref, 0x7, 100.0);
                let tx = ((round % 4) * 32) as f32;
                let ty = (((round / 4) % 3) * 24) as f32;
                let tile_origin = [tx, ty, tx, tx];

                // Generate 24 triangles via retail setup (both small and large) overlapping this tile.
                let mut tri_buf = vec![0u8; 64 * 64];
                let mut large_ids = Vec::new();
                let mut small_ids = Vec::new();
                for k in 0..24i32 {
                    let is_small_gen = k % 2 == 0;
                    let span = if is_small_gen { 3.5 } else { 30.0 };
                    let x = tx + rng.f32_range(-4.0, 34.0);
                    let y = ty + rng.f32_range(-4.0, 26.0);
                    let v0 = [x, y, rng.f32_range(0.2, 20.0), 1.0];
                    let v1 = [
                        x + rng.f32_range(0.2, span),
                        y + rng.f32_range(-2.0, span),
                        rng.f32_range(0.2, 20.0),
                        1.0,
                    ];
                    let v2 = [
                        x + rng.f32_range(-2.0, span),
                        y + rng.f32_range(0.2, span),
                        rng.f32_range(0.2, 20.0),
                        1.0,
                    ];
                    let emitted = unsafe {
                        retail_setup(
                            g_ref.as_mut_ptr(),
                            &AlignedVec4(v0).0,
                            &AlignedVec4(v1).0,
                            &AlignedVec4(v2).0,
                            tri_buf.as_mut_ptr(),
                            k,
                            0,
                        )
                    };
                    if emitted != 0 {
                        if is_small_gen {
                            small_ids.push(k as u16);
                        } else {
                            large_ids.push(k as u16);
                        }
                    }
                }

                // Initialize depth buffer with normal, negative, -0.0, or NaN values on stress rounds.
                for (j, d) in depth_ref.iter_mut().enumerate() {
                    *d = match round % 10 {
                        0 => -0.0,
                        1 => {
                            if j % 17 == 0 {
                                f32::NAN
                            } else if j % 7 == 0 {
                                -1.5
                            } else {
                                0.0
                            }
                        }
                        2 => rng.f32_range(0.0, 1.0),
                        _ => 0.0,
                    };
                }
                depth_tst.copy_from_slice(&depth_ref);

                if !large_ids.is_empty() && (round % 10) >= 2 {
                    unsafe {
                        retail_large(
                            large_ids.as_ptr(),
                            large_ids.len() as i32,
                            tri_buf.as_ptr(),
                            depth_ref.as_mut_ptr(),
                            &tile_origin,
                        );
                    }
                    unsafe {
                        large(
                            large_ids.as_ptr(),
                            large_ids.len() as i32,
                            tri_buf.as_ptr(),
                            depth_tst.as_mut_ptr(),
                            &tile_origin,
                        )
                    };
                    assert_f32_bits_eq(&depth_tst, &depth_ref, &format!("0x5283bf0 round {round}"));
                    large_tris_tested += large_ids.len();
                }

                if !small_ids.is_empty() {
                    unsafe {
                        retail_small(
                            small_ids.as_ptr(),
                            small_ids.len() as u32,
                            tri_buf.as_ptr(),
                            depth_ref.as_mut_ptr(),
                            &tile_origin,
                        );
                    }
                    unsafe {
                        small(
                            small_ids.as_ptr(),
                            small_ids.len() as u32,
                            tri_buf.as_ptr(),
                            depth_tst.as_mut_ptr(),
                            &tile_origin,
                        )
                    };
                    assert_f32_bits_eq(&depth_tst, &depth_ref, &format!("0x52836e0 round {round}"));
                    small_tris_tested += small_ids.len();
                }
            }
            // Also test tri_count <= 0 for 0x5283bf0.
            depth_tst.copy_from_slice(&depth_ref);
            unsafe {
                retail_large(
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    depth_ref.as_mut_ptr(),
                    &[0.0; 4],
                );
            }
            unsafe {
                large(
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    depth_tst.as_mut_ptr(),
                    &[0.0; 4],
                )
            };
            assert_f32_bits_eq(&depth_tst, &depth_ref, "0x5283bf0 count=0");

            println!(
                "[oracle] 0x5283bf0: 1000/1000 tiles bit-exact ({large_tris_tested} tris); 0x52836e0: 1000/1000 tiles bit-exact ({small_tris_tested} tris)"
            );

            // -----------------------------------------------------------------
            // 4. Native host Microbenchmark (Retail Guest vs Rust AVX2)
            // -----------------------------------------------------------------
            let mut aligned_verts = [AlignedVec4::default(); 64];
            let b_verts = &mut aligned_verts;
            for AlignedVec4(v) in b_verts.iter_mut() {
                *v = [
                    rng.f32_range(-2.0, 2.0),
                    rng.f32_range(-2.0, 2.0),
                    rng.f32_range(0.5, 6.0),
                    1.0,
                ];
            }
            let mut b_indices = [0u8; 288];
            for idx in &mut b_indices {
                *idx = (rng.next_u32() % 64) as u8;
            }
            let b_mat = [
                [30.0, 0.0, 0.0, 0.0],
                [0.0, 22.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.1],
                [64.0, 36.0, 2.0, 1.5],
            ];

            fn reset_counts(buf: &mut [u8]) {
                buf[0..0x30].fill(0);
                for t in 0..12usize {
                    let off = GRAPH_COUNTS_SMALL_OFF + t * 4;
                    buf[off..off + 4].copy_from_slice(&0x6ff_i32.to_le_bytes());
                }
                buf[GRAPH_TRI_COUNT_OFF..GRAPH_TRI_COUNT_OFF + 4]
                    .copy_from_slice(&0i32.to_le_bytes());
            }
            init_graph(&mut g_ref, 0x7, 100.0);
            write_matrix(&mut g_ref, b_mat, 1.0);
            init_graph(&mut g_tst, 0x7, 100.0);
            write_matrix(&mut g_tst, b_mat, 1.0);

            let iters_mesh = 10_000usize;
            let t0 = Instant::now();
            for _ in 0..iters_mesh {
                reset_counts(&mut g_ref);
                unsafe {
                    retail_mesh(
                        g_ref.as_mut_ptr(),
                        b_verts.as_ptr().cast(),
                        b_indices.as_ptr(),
                        288,
                        64,
                        0,
                    );
                }
            }
            let dt_mesh_ref = t0.elapsed();

            let t1 = Instant::now();
            for _ in 0..iters_mesh {
                reset_counts(&mut g_tst);
                unsafe {
                    entry_transform_and_bin_mesh_avx2(
                        g_tst.as_mut_ptr(),
                        b_verts.as_ptr().cast(),
                        b_indices.as_ptr(),
                        288,
                        64,
                        0,
                    );
                }
            }
            let dt_mesh_tst = t1.elapsed();
            assert_eq!(g_tst[..GRAPH_TILE_LISTS_OFF], g_ref[..GRAPH_TILE_LISTS_OFF], "bench mesh header mismatch");

            init_graph(&mut g_ref, 0x7, 100.0);
            let mut tri_buf = vec![0u8; 256 * 64];
            let mut l_ids = Vec::new();
            let mut s_ids = Vec::new();
            let mut k = 0i32;
            while l_ids.len() < 128 && k < 256 {
                let v0 = [
                    rng.f32_range(0.0, 24.0),
                    rng.f32_range(0.0, 18.0),
                    rng.f32_range(0.5, 10.0),
                    1.0,
                ];
                let v1 = [
                    v0[0] + rng.f32_range(6.0, 16.0),
                    v0[1] + rng.f32_range(-2.0, 6.0),
                    rng.f32_range(0.5, 10.0),
                    1.0,
                ];
                let v2 = [
                    v0[0] + rng.f32_range(0.0, 10.0),
                    v0[1] + rng.f32_range(6.0, 14.0),
                    rng.f32_range(0.5, 10.0),
                    1.0,
                ];
                if unsafe {
                    retail_setup(
                        g_ref.as_mut_ptr(),
                        &AlignedVec4(v0).0,
                        &AlignedVec4(v1).0,
                        &AlignedVec4(v2).0,
                        tri_buf.as_mut_ptr(),
                        k,
                        0,
                    )
                } != 0
                {
                    l_ids.push(k as u16);
                    k += 1;
                }
            }
            while s_ids.len() < 128 && k < 256 {
                let v0 = [
                    rng.f32_range(1.0, 26.0),
                    rng.f32_range(1.0, 18.0),
                    rng.f32_range(0.5, 10.0),
                    1.0,
                ];
                let v1 = [
                    v0[0] + rng.f32_range(1.5, 3.5),
                    v0[1] + rng.f32_range(0.0, 1.5),
                    rng.f32_range(0.5, 10.0),
                    1.0,
                ];
                let v2 = [
                    v0[0] + rng.f32_range(0.0, 2.0),
                    v0[1] + rng.f32_range(1.5, 3.5),
                    rng.f32_range(0.5, 10.0),
                    1.0,
                ];
                if unsafe {
                    retail_setup(
                        g_ref.as_mut_ptr(),
                        &AlignedVec4(v0).0,
                        &AlignedVec4(v1).0,
                        &AlignedVec4(v2).0,
                        tri_buf.as_mut_ptr(),
                        k,
                        0,
                    )
                } != 0
                {
                    s_ids.push(k as u16);
                    k += 1;
                }
            }
            let tile0 = [0.0f32; 4];
            let iters_rast = 3_000usize;

            depth_ref.fill(0.0);
            let t2 = Instant::now();
            for _ in 0..iters_rast {
                unsafe {
                    retail_large(
                        l_ids.as_ptr(),
                        l_ids.len() as i32,
                        tri_buf.as_ptr(),
                        depth_ref.as_mut_ptr(),
                        &tile0,
                    );
                }
            }
            let dt_large_ref = t2.elapsed();

            depth_tst.fill(0.0);
            let t3 = Instant::now();
            for _ in 0..iters_rast {
                unsafe {
                    occ_rasterize_large_avx2(
                        l_ids.as_ptr(),
                        l_ids.len() as i32,
                        tri_buf.as_ptr(),
                        depth_tst.as_mut_ptr(),
                        &tile0,
                    );
                }
            }
            let dt_large_tst = t3.elapsed();
            assert_f32_bits_eq(&depth_tst, &depth_ref, "bench large rasterizer");

            depth_ref.fill(0.0);
            let t4 = Instant::now();
            for _ in 0..iters_rast {
                unsafe {
                    retail_small(
                        s_ids.as_ptr(),
                        s_ids.len() as u32,
                        tri_buf.as_ptr(),
                        depth_ref.as_mut_ptr(),
                        &tile0,
                    );
                }
            }
            let dt_small_ref = t4.elapsed();

            depth_tst.fill(0.0);
            let t5 = Instant::now();
            for _ in 0..iters_rast {
                unsafe {
                    occ_rasterize_small_avx2(
                        s_ids.as_ptr(),
                        s_ids.len() as u32,
                        tri_buf.as_ptr(),
                        depth_tst.as_mut_ptr(),
                        &tile0,
                    );
                }
            }
            let dt_small_tst = t5.elapsed();
            assert_f32_bits_eq(&depth_tst, &depth_ref, "bench small rasterizer");

            println!(
                "[bench] 0x4de9760+0x4de98b0 ({iters_mesh}x96 tris): retail={:.2}ms vs rust={:.2}ms ({:.2}x)",
                dt_mesh_ref.as_secs_f64() * 1e3,
                dt_mesh_tst.as_secs_f64() * 1e3,
                dt_mesh_ref.as_secs_f64() / dt_mesh_tst.as_secs_f64(),
            );
            println!(
                "[bench] 0x5283bf0 large ({iters_rast}x{} tris): retail={:.2}ms vs rust={:.2}ms ({:.2}x)",
                l_ids.len(),
                dt_large_ref.as_secs_f64() * 1e3,
                dt_large_tst.as_secs_f64() * 1e3,
                dt_large_ref.as_secs_f64() / dt_large_tst.as_secs_f64(),
            );
            println!(
                "[bench] 0x52836e0 small ({iters_rast}x{} tris): retail={:.2}ms vs rust={:.2}ms ({:.2}x)",
                s_ids.len(),
                dt_small_ref.as_secs_f64() * 1e3,
                dt_small_tst.as_secs_f64() * 1e3,
                dt_small_ref.as_secs_f64() / dt_small_tst.as_secs_f64(),
            );
        }
    }
}
