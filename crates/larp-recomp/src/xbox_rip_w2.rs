//! Production Xbox (`scarlett.exe`) rip-out Wave 2 (live `.lsnap2`-captured compute targets).

#[derive(Debug, Clone, Copy)]
pub struct W2Spec {
    pub rva: u32,
    pub func_key: &'static str,
    pub group: &'static str,
    pub name: &'static str,
    pub func_ptr: usize,
    pub needs_image_base: bool,
    /// One of: "void", "u8", "u16", "u32", "u64", "f32", "f64", "xmm128"
    pub return_abi: &'static str,
}

/// Wave 2 registry; empty unless the host has the AVX2, FMA, BMI1, BMI2 and F16C features the retail code already requires.
pub fn raw_entries() -> &'static [W2Spec] {
    #[cfg(target_arch = "x86_64")]
    {
        imp::entries()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        &[]
    }
}

#[cfg(target_arch = "x86_64")]
mod imp {
    use super::W2Spec;
    use crate::xbox_rip_w1::residency::{Residency, choose_cached, prefetch_line, stream};
    use core::arch::x86_64::*;
    use core::cell::Cell;
    #[cfg(test)]
    use core::sync::atomic::Ordering;
    use std::sync::LazyLock;

    const LIVE: &str = "wave2_live";

    const RVA_CELL_BIT: u32 = 0x4e51f40;
    const RVA_KEYED_SLOT: u32 = 0x4dd9c90;
    const RVA_SOLVE_POSE: u32 = 0x4da5ae0;
    const RVA_POSE_BONES: u32 = 0x4da5740;
    const RVA_TRI_SELECT: u32 = 0x4da09d0;
    const RVA_POSE_DEFAULTS: u32 = 0x55925a0;
    const RVA_LOD_PACK: u32 = 0x4da91d0;
    const RVA_EULER_FRAME: u32 = 0x4e97a10;
    const RVA_HIZ_TEST: u32 = 0x4e3c0e0;
    const RVA_POSE_MATRICES: u32 = 0x4e333f0;
    const RVA_BONE_MATRIX: usize = 0x4ec0a70;
    const RVA_PACK_ALLOC: usize = 0x4e333d0;

    const POSE_BYTES: usize = 48;
    const CHANNEL_BYTES: usize = 12;
    const FALLBACK_BYTES: usize = 0x50;
    const PREFETCHED_BONES: usize = 8;

    const LOD_STATE: usize = 0x8d3b9f8;
    const LOD_WEIGHTS: usize = 0x8d3bc00;
    const LOD_FIRST: usize = 0x8d3bc20;
    const LOD_WEIGHT_SLOT: usize = 0x6b526f8;
    const LOD_POSITION_SLOT: usize = 0x6b526fc;
    const LOD_FAR: usize = 0x6159c5c;
    const VIEW_ORIGIN: usize = 0xa02cf70;
    const VIEW_SCALE: usize = 0x6159c90;

    const CELL_WORLD: usize = 0x764b240;
    const SLOT_POOL: usize = 0x758fc30;

    const ONE_BITS: u32 = 0x3f80_0000;
    const HALF_BITS: u32 = 0x3f00_0000;
    const SIGN_BIT: u32 = 0x8000_0000;
    const LOWEST_BITS: u32 = 0xff7f_ffff;
    const THREE_BITS: u32 = 0x4040_0000;
    const NEG_HALF_BITS: u32 = 0xbf00_0000;
    const MIN_NORMAL_BITS: u32 = 0x0080_0000;
    const MICRO_BITS: u32 = 0x3586_37bd;
    const NEG_EPS_BITS: u32 = 0xb400_0000;
    const EPS_BITS: u32 = 0x3400_0000;

    #[cfg(test)]
    pub(super) static TEST_IMAGE_BASE: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

    #[inline(always)]
    fn image_base() -> usize {
        #[cfg(test)]
        {
            let base = TEST_IMAGE_BASE.load(Ordering::Acquire);
            if base != 0 {
                return base;
            }
        }
        crate::xbox_rip::image_base()
    }

    #[inline(always)]
    unsafe fn rd<T: Copy>(base: usize, off: usize) -> T {
        unsafe { (base.wrapping_add(off) as *const T).read_unaligned() }
    }

    #[inline(always)]
    unsafe fn wr<T>(base: usize, off: usize, value: T) {
        unsafe { (base.wrapping_add(off) as *mut T).write_unaligned(value) }
    }

    macro_rules! pinned_binary {
        ($($name:ident => $insn:literal),* $(,)?) => {$(
            #[inline(always)]
            unsafe fn $name(a: __m128, b: __m128) -> __m128 {
                let out: __m128;
                unsafe {
                    core::arch::asm!(
                        concat!($insn, " {out}, {a}, {b}"),
                        out = lateout(xmm_reg) out,
                        a = in(xmm_reg) a,
                        b = in(xmm_reg) b,
                        options(pure, nomem, nostack, preserves_flags),
                    );
                }
                out
            }
        )*};
    }

    macro_rules! pinned_fused {
        ($($name:ident => $insn:literal),* $(,)?) => {$(
            #[inline(always)]
            unsafe fn $name(mut dst: __m128, a: __m128, b: __m128) -> __m128 {
                unsafe {
                    core::arch::asm!(
                        concat!($insn, " {dst}, {a}, {b}"),
                        dst = inout(xmm_reg) dst,
                        a = in(xmm_reg) a,
                        b = in(xmm_reg) b,
                        options(pure, nomem, nostack, preserves_flags),
                    );
                }
                dst
            }
        )*};
    }

    pinned_binary!(
        vadd => "{{vex3}} vaddps",
        vsub => "{{vex3}} vsubps",
        vmul => "{{vex3}} vmulps",
        vhadd => "{{vex3}} vhaddps",
    );
    pinned_fused!(
        vfmadd132 => "{{vex3}} vfmadd132ps",
        vfmadd213 => "{{vex3}} vfmadd213ps",
        vfmadd231 => "{{vex3}} vfmadd231ps",
        vfmsub213 => "{{vex3}} vfmsub213ps",
        vfnmadd132 => "{{vex3}} vfnmadd132ps",
        vfnmadd213 => "{{vex3}} vfnmadd213ps",
        vfnmadd231 => "{{vex3}} vfnmadd231ps",
        vfnmsub213 => "{{vex3}} vfnmsub213ps",
    );

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn ld(base: usize, off: usize) -> __m128 {
        unsafe { _mm_loadu_ps(base.wrapping_add(off) as *const f32) }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn st(base: usize, off: usize, v: __m128) {
        unsafe { _mm_storeu_ps(base.wrapping_add(off) as *mut f32, v) }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn splat_at(base: usize, off: usize) -> __m128 {
        unsafe { _mm_set1_ps(rd(base, off)) }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn splat_bits(bits: u32) -> __m128 {
        _mm_castsi128_ps(_mm_set1_epi32(bits as i32))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn lane<const L: i32>(v: __m128) -> __m128 {
        match L {
            0 => _mm_broadcastss_ps(v),
            1 => _mm_shuffle_ps::<0x55>(v, v),
            2 => _mm_shuffle_ps::<0xaa>(v, v),
            _ => _mm_shuffle_ps::<0xff>(v, v),
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn swap_halves(a: __m128, b: __m128) -> __m128 {
        _mm_castpd_ps(_mm_shuffle_pd::<1>(_mm_castps_pd(a), _mm_castps_pd(b)))
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn cell_bit(id: u32) -> u8 {
        unsafe {
            let world: usize = rd(image_base(), CELL_WORLD);
            let id = id & 0x0fff_ffff;
            if id == 0x0fff_ffff {
                let flags: u32 = rd(rd::<usize>(world, 0x7688), 0x104948);
                return u8::from(flags & 0x4000 != 0);
            }
            let magic = u64::from(id) * 0x1049_49cd;
            let row = (magic >> 37) as u32;
            let column = id.wrapping_sub(row.wrapping_mul(0x1f7));
            let words: usize = rd(world, 0x68 + column as usize * 0xa0);
            let word: u32 = rd(words, (magic >> 42) as usize * 4);
            u8::from(word >> (row & 31) & 1 != 0)
        }
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn keyed_slot(table: usize, key: u32) -> usize {
        unsafe {
            if rd::<u8>(table, 0x46) & 8 == 0 {
                return 0;
            }
            let count = usize::from(rd::<u16>(table, 0x20));
            if count == 0 {
                return 0;
            }
            let entries: usize = rd(table, 0x18);
            let mut base = entries;
            let mut len = count;
            loop {
                let half = len >> 1;
                let mid = base + half * 8;
                let below = rd::<u32>(mid, 0) < key;
                base = if below { mid + 8 } else { base };
                len = if below { len - half - 1 } else { half };
                if len == 0 {
                    break;
                }
            }
            if base == entries + count * 8 || rd::<u32>(base, 0) != key {
                return 0;
            }
            let pool: usize = rd(image_base(), SLOT_POOL);
            let slot = u32::from(rd::<u16>(base, 4));
            let live: u32 = rd(rd::<usize>(pool, 0x28), slot as usize * 4);
            if !live & rd::<u32>(pool, 0x30) != 0 {
                return 0;
            }
            (slot.wrapping_mul(rd::<u32>(pool, 8)) as usize).wrapping_add(rd::<usize>(pool, 0))
        }
    }

    #[inline]
    fn pose_layout(poses: usize, index: i32) -> usize {
        poses.wrapping_add((index as isize as usize).wrapping_mul(96)).wrapping_add(0x30)
    }

    #[inline]
    unsafe fn bone_matrix_row(skeleton: usize, bone: i32) -> usize {
        unsafe {
            let split: i32 = rd(skeleton, 0x1d0);
            if bone >= split {
                let rows: usize = rd(skeleton, 0x1a0);
                rows.wrapping_add((bone.wrapping_sub(split) as isize as usize) << 6)
            } else {
                let rows: usize = rd(rd::<usize>(skeleton, 0x18), 0x30);
                rows.wrapping_add((bone as isize as usize) << 6)
            }
        }
    }

    #[inline]
    unsafe fn bone_parent(skeleton: usize, bone: i32) -> i32 {
        unsafe {
            let split: i32 = rd(skeleton, 0x1d0);
            let (table, base) = if split <= bone {
                (skeleton + 0x198, split)
            } else {
                (rd::<usize>(skeleton, 0x18).wrapping_add(0x40), 0)
            };
            let parents: usize = rd(table, 0);
            i32::from(rd::<i16>(parents, (bone.wrapping_sub(base) as isize as usize).wrapping_mul(2)))
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn inverse_rsqrt(x: __m128, y: __m128, half: __m128, scaled_first: bool) -> __m128 {
        unsafe {
            let squared = vmul(y, y);
            let e = if scaled_first { vmul(x, squared) } else { vmul(squared, x) };
            vfmadd132(vfnmadd213(e, half, half), y, y)
        }
    }

    #[inline(always)]
    unsafe fn relative_pose(skeleton: usize, bone: i32, slot: i32) -> (__m128, __m128, __m128) {
        unsafe {
            let zero = _mm_setzero_ps();
            let half = splat_bits(HALF_BITS);
            let one = splat_bits(ONE_BITS);
            let own = bone_matrix_row(skeleton, bone);
            let (m0, m1, m2) = (ld(own, 0), ld(own, 0x10), ld(own, 0x20));
            let lo = _mm_unpacklo_ps(m0, m2);
            let mid = _mm_unpacklo_ps(m1, zero);
            let c0 = _mm_unpacklo_ps(lo, mid);
            let c1 = _mm_unpackhi_ps(lo, mid);
            let c2 = _mm_unpacklo_ps(_mm_unpackhi_ps(m0, m2), _mm_unpackhi_ps(m1, zero));
            let back = vmul(c0, splat_at(own, 0x30));
            let back = vfmadd213(splat_at(own, 0x34), c1, back);
            let back = vfnmsub213(splat_at(own, 0x38), c2, back);

            let parent = bone_matrix_row(skeleton, slot);
            let (p0, p1, p2) = (ld(parent, 0), ld(parent, 0x10), ld(parent, 0x20));
            let r0 = vfmadd231(vfmadd231(vmul(p0, lane::<0>(m0)), p1, lane::<0>(m1)), p2, lane::<0>(m2));
            let r1 = vfmadd231(vfmadd231(vmul(p0, lane::<1>(m0)), p1, lane::<1>(m1)), p2, lane::<1>(m2));
            let r2 = vfmadd231(vfmadd231(vmul(p0, lane::<2>(m0)), p1, lane::<2>(m1)), p2, lane::<2>(m2));
            let t = vfmadd213(lane::<0>(back), p0, ld(parent, 0x30));
            let t = vfmadd231(t, p1, lane::<1>(back));
            let t = vfmadd231(t, p2, lane::<2>(back));

            let xz_lo = _mm_unpacklo_ps(r0, r2);
            let y_lo = _mm_unpacklo_ps(r1, zero);
            let k0 = _mm_unpacklo_ps(xz_lo, y_lo);
            let k1 = _mm_unpackhi_ps(xz_lo, y_lo);
            let k2 = _mm_unpacklo_ps(_mm_unpackhi_ps(r0, r2), _mm_unpackhi_ps(r1, zero));
            let lengths = vfmadd231(vfmadd231(vmul(k0, k0), k1, k1), k2, k2);
            let inv = inverse_rsqrt(lengths, _mm_rsqrt_ps(lengths), half, true);
            let n0 = vmul(lane::<0>(inv), r0);
            let n1 = vmul(lane::<1>(inv), r1);
            let n2 = vmul(lane::<2>(inv), r2);

            let quartic = _mm_blend_ps::<8>(vmul(lengths, lengths), zero);
            let quartic = vhadd(quartic, quartic);
            let quartic = vhadd(quartic, quartic);
            let nonzero = _mm_cmpneq_ps(quartic, zero);

            let diagonal = _mm_blend_ps::<3>(n2, _mm_blend_ps::<2>(n0, n1));
            let off_a = _mm_blend_ps::<2>(_mm_blend_ps::<3>(n0, n1), n2);
            let off_a = _mm_shuffle_ps::<9>(off_a, off_a);
            let rot_a = _mm_shuffle_ps::<0x49>(diagonal, diagonal);
            let rot_b = _mm_shuffle_ps::<0x92>(diagonal, diagonal);
            let rot_c = _mm_shuffle_ps::<0x24>(diagonal, diagonal);
            let others = vadd(rot_b, rot_a);
            let trace = vadd(others, rot_c);
            let terms = _mm_blend_ps::<8>(vsub(diagonal, others), trace);
            let positive = _mm_movemask_ps(_mm_cmplt_ss(zero, trace)) & 1 != 0;
            let terms = vadd(terms, one);
            let root = inverse_rsqrt(terms, _mm_rsqrt_ps(terms), half, false);
            let root = vmul(root, half);

            let off_b = _mm_shuffle_ps::<0x12>(_mm_blend_ps::<3>(n1, n2), n0);
            let sums = vadd(off_b, off_a);
            let diffs = vsub(off_b, off_a);
            let pick_y = _mm_movemask_ps(_mm_cmplt_ss(diagonal, lane::<1>(diagonal))) & 1 != 0;
            let pick_z = _mm_movemask_ps(_mm_cmplt_ps(diagonal, lane::<2>(diagonal))) & 3 == 3;

            // Build only the quaternion row selected by the original blend masks.
            let (row, scale) = if positive {
                (_mm_blend_ps::<8>(diffs, terms), lane::<3>(root))
            } else if pick_z {
                (_mm_blend_ps::<4>(_mm_shuffle_ps::<0xa1>(sums, diffs), terms), lane::<2>(root))
            } else if pick_y {
                let y = _mm_blend_ps::<2>(sums, diffs);
                (_mm_blend_ps::<2>(swap_halves(y, y), terms), lane::<1>(root))
            } else {
                let x = _mm_blend_ps::<1>(sums, diffs);
                (_mm_blend_ps::<1>(_mm_shuffle_ps::<0x18>(x, x), terms), lane::<0>(root))
            };
            let q = vmul(scale, row);

            let norm = vmul(q, q);
            let norm = vhadd(norm, norm);
            let norm = vhadd(norm, norm);
            let scale = inverse_rsqrt(norm, _mm_rsqrt_ps(norm), half, false);
            let q = _mm_blendv_ps(_mm_setr_ps(0.0, 0.0, 0.0, 1.0), vmul(q, scale), nonzero);
            let r = _mm_rcp_ps(inv);
            let s = vfnmadd132(vfmsub213(inv, r, one), r, r);
            (q, t, _mm_and_ps(nonzero, s))
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn rotate_offset(q: __m128, v: __m128, first: bool) -> __m128 {
        unsafe {
            let yzx = _mm_shuffle_ps::<0xc9>(q, q);
            let zxy = _mm_shuffle_ps::<0xd2>(q, q);
            let v_zxy = _mm_shuffle_ps::<0xd2>(v, v);
            let c = if first { vmul(yzx, v_zxy) } else { vmul(v_zxy, yzx) };
            let c = vfnmadd231(c, zxy, _mm_shuffle_ps::<0xc9>(v, v));
            vadd(c, c)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn second_cross(q: __m128, c: __m128) -> __m128 {
        unsafe {
            let d = vmul(_mm_shuffle_ps::<0xd2>(c, c), _mm_shuffle_ps::<0xc9>(q, q));
            vfnmadd231(d, _mm_shuffle_ps::<0xd2>(q, q), _mm_shuffle_ps::<0xc9>(c, c))
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn quat_mul(parent: usize, scaled_w: __m128, child: __m128) -> __m128 {
        unsafe {
            let negated = _mm_xor_ps(child, splat_bits(SIGN_BIT));
            let a = _mm_blend_ps::<0xa>(negated, child);
            let a = vfmadd213(_mm_shuffle_ps::<0x1b>(a, a), splat_at(parent, 0), scaled_w);
            let b = vfmadd213(swap_halves(child, negated), splat_at(parent, 4), a);
            let c = _mm_blend_ps::<9>(negated, child);
            vfmadd213(_mm_shuffle_ps::<0xb1>(c, c), splat_at(parent, 8), b)
        }
    }

    // Inline into the title entry so the output rows go directly to the
    // caller's buffer. Keep an out-of-line solver for cache misses elsewhere.
    #[inline(always)]
    unsafe fn solve_pose_core(skeleton: usize, bone: i32) -> [__m128; 3] {
        unsafe {
            let index: i32 = rd(skeleton, 0x1d8);
            let poses: usize = rd(skeleton, 0);
            let lod: u32 = rd(skeleton, 0x1d4);
            let layout = poses.wrapping_add((index as isize as usize).wrapping_mul(96)).wrapping_add(0x30);
            let slot = i32::from(rd::<i16>(layout.wrapping_add(lod as usize * 2), (bone as isize as usize).wrapping_mul(2)));
            let (q, t, s, mapped) = if slot == -1 {
                (_mm_setr_ps(0.0, 0.0, 0.0, 1.0), _mm_setzero_ps(), splat_bits(ONE_BITS), usize::MAX)
            } else {
                let mapped = rd::<i16>(layout, (slot as isize as usize).wrapping_mul(2)) as isize as usize;
                let (q, t, s) = relative_pose(skeleton, bone, slot);
                (q, t, s, mapped)
            };
            let entry = poses
                .wrapping_add(index as u32 as usize * 48)
                .wrapping_add(mapped.wrapping_mul(48))
                .wrapping_add(0x30);
            let entry_scale = ld(entry, 0x20);
            let t = vmul(entry_scale, t);
            let s = vmul(entry_scale, s);
            let c = rotate_offset(ld(entry, 0), t, true);
            let w = splat_at(entry, 0xc);
            let moved = vfmadd231(vadd(t, ld(entry, 0x10)), w, c);
            let moved = vadd(moved, second_cross(ld(entry, 0), c));
            [quat_mul(entry, vmul(w, q), q), moved, s]
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn solve_pose(skeleton: usize, bone: i32) -> [__m128; 3] {
        unsafe { solve_pose_core(skeleton, bone) }
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn solve_pose_entry(skeleton: usize, out: *mut [__m128; 3], bone: i32) {
        unsafe {
            let [q, t, s] = solve_pose_core(skeleton, bone);
            let out = out as usize;
            st(out, 0, q);
            st(out, 0x10, t);
            st(out, 0x20, s);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn gather_channel(table: usize, index: u16, fallback: __m128) -> __m128 {
        unsafe {
            let v = ld(table, usize::from(index & 0x7fff) * 4);
            let missing = _mm_cmpeq_epi32(_mm_castps_si128(v), _mm_set1_epi32(-1));
            _mm_blendv_ps(v, fallback, _mm_castsi128_ps(missing))
        }
    }

    thread_local! {
        static POSE_RESIDENCY: Cell<Residency> = const { Cell::new(Residency::UNKNOWN) };
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn store_local<const STREAM: bool>(base: usize, off: usize, v: __m128) {
        unsafe {
            if STREAM {
                stream(base.wrapping_add(off), v);
            } else {
                st(base, off, v);
            }
        }
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn pose_bones(skeleton: usize, table: usize, indices: usize) {
        unsafe {
            let groups = rd::<u32>(skeleton, 0x14) as usize;
            if writes_a_pose(skeleton, groups) {
                let first_local_pose: usize = rd(skeleton, 0);
                if choose_cached(&POSE_RESIDENCY, first_local_pose, 0) {
                    write_pose_bones::<false>(skeleton, table, indices, groups);
                } else {
                    write_pose_bones::<true>(skeleton, table, indices, groups);
                }
            }
            _mm_sfence();
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe fn writes_a_pose(skeleton: usize, groups: usize) -> bool {
        unsafe {
            let mut first_bone = 0usize;
            for group in 0..groups {
                let node: usize = rd(skeleton, group * 8 + 0x18);
                let count = usize::from(rd::<u16>(node, 0x6c));
                if count == 0 {
                    continue;
                }
                let layout = pose_layout(rd(skeleton, 0), rd(skeleton, 0x1d8));
                if unmapped_run(layout.wrapping_add(first_bone.wrapping_mul(2)), count) != count {
                    return true;
                }
                first_bone = i64::from(first_bone.wrapping_add(count) as i32) as usize;
            }
            false
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe fn unmapped_run(layout: usize, limit: usize) -> usize {
        unsafe {
            let mut run = 0;
            while limit - run >= 16 {
                let slots: __m256i = rd(layout, run * 2);
                let unmapped = _mm256_movemask_epi8(_mm256_cmpeq_epi16(slots, _mm256_set1_epi16(-1)));
                if unmapped != -1 {
                    return run + unmapped.trailing_ones() as usize / 2;
                }
                run += 16;
            }
            while run < limit && rd::<i16>(layout, run * 2) == -1 {
                run += 1;
            }
            run
        }
    }

    struct MappedBones {
        layout: usize,
        table: usize,
        channels: usize,
        fallback: usize,
        next: usize,
        count: usize,
    }

    impl MappedBones {
        #[inline]
        #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
        unsafe fn prefetch_next(&mut self) {
            unsafe {
                self.next += unmapped_run(self.layout.wrapping_add(self.next * 2), self.count - self.next);
                if self.next == self.count {
                    return;
                }
                let channels: [u16; 3] = rd(self.channels, self.next * CHANNEL_BYTES);
                for channel in channels {
                    prefetch_line(self.table.wrapping_add(usize::from(channel & 0x7fff) * 4));
                }
                let fallback = self.fallback.wrapping_add(self.next * FALLBACK_BYTES);
                prefetch_line(fallback);
                prefetch_line(fallback.wrapping_add(POSE_BYTES - 1));
                self.next += 1;
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn write_pose_bones<const STREAM: bool>(skeleton: usize, table: usize, indices: usize, groups: usize) {
        unsafe {
            let first_poses: usize = rd(skeleton, 0);
            let first_index: u32 = rd(skeleton, 0x1d8);
            let world = first_poses.wrapping_add(first_index as usize * 48).wrapping_add(0x30);
            let mut bone: i64 = 0;
            let mut written: i32 = 0;
            for group in 0..groups {
                let node: usize = rd(skeleton, group * 8 + 0x18);
                let count = usize::from(rd::<u16>(node, 0x6c));
                if count == 0 {
                    continue;
                }
                let fallbacks: usize = rd(node, 0x28);
                let first_bone = i64::from(bone as i32) as usize;
                let group_channels = indices.wrapping_add(first_bone.wrapping_mul(CHANNEL_BYTES));
                bone = first_bone.wrapping_add(count) as i64;
                let mut upcoming = MappedBones {
                    layout: pose_layout(rd(skeleton, 0), rd(skeleton, 0x1d8)).wrapping_add(first_bone.wrapping_mul(2)),
                    table,
                    channels: group_channels,
                    fallback: fallbacks,
                    next: 0,
                    count,
                };
                if STREAM {
                    for _ in 0..PREFETCHED_BONES {
                        upcoming.prefetch_next();
                    }
                }
                let mut member = 0;
                loop {
                    let index: i32 = rd(skeleton, 0x1d8);
                    let poses: usize = rd(skeleton, 0);
                    let layout = pose_layout(poses, index);
                    member += unmapped_run(layout.wrapping_add(first_bone.wrapping_add(member).wrapping_mul(2)), count - member);
                    if member == count {
                        break;
                    }
                    let bone = first_bone.wrapping_add(member);
                    let channels = group_channels.wrapping_add(member * CHANNEL_BYTES);
                    let fallback = fallbacks.wrapping_add(member * FALLBACK_BYTES);
                    let local_q = gather_channel(table, rd(channels, 2), ld(fallback, 0));
                    let local_t = gather_channel(table, rd(channels, 0), ld(fallback, 0x10));
                    let local_s = gather_channel(table, rd(channels, 4), ld(fallback, 0x20));
                    let parent = bone_parent(skeleton, bone as i32);
                    let base = poses.wrapping_add(index as u32 as usize * 48);
                    let [pq, pt, ps] = if parent == -1 {
                        [ld(base, 0), ld(base, 0x10), ld(base, 0x20)]
                    } else {
                        let slot = rd::<i16>(layout, (parent as isize as usize).wrapping_mul(2));
                        if slot == -1 {
                            solve_pose(skeleton, parent)
                        } else {
                            let at = base.wrapping_add((slot as isize as usize).wrapping_mul(48)).wrapping_add(0x30);
                            [ld(at, 0), ld(at, 0x10), ld(at, 0x20)]
                        }
                    };
                    let scale = vmul(ps, local_s);
                    let offset = vmul(local_t, ps);
                    let c = rotate_offset(pq, offset, false);
                    let pw = lane::<3>(pq);
                    let moved = vfmadd231(vadd(offset, pt), pw, c);
                    let moved = vadd(moved, second_cross(pq, c));
                    let q = quat_mul_local(pq, vmul(local_q, pw), local_q);
                    let at = (written as isize as usize).wrapping_mul(48);
                    written = written.wrapping_add(1);
                    st(world, at, q);
                    st(world, at + 0x10, moved);
                    st(world, at + 0x20, scale);
                    store_local::<STREAM>(first_poses, at, local_q);
                    store_local::<STREAM>(first_poses, at + 0x10, local_t);
                    store_local::<STREAM>(first_poses, at + 0x20, local_s);
                    if STREAM {
                        upcoming.prefetch_next();
                    }
                    member += 1;
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn quat_mul_local(parent: __m128, scaled_w: __m128, child: __m128) -> __m128 {
        unsafe {
            let negated = _mm_xor_ps(child, splat_bits(SIGN_BIT));
            let a = _mm_blend_ps::<0xa>(negated, child);
            let a = vfmadd213(_mm_shuffle_ps::<0x1b>(a, a), lane::<0>(parent), scaled_w);
            let b = vfmadd213(swap_halves(child, negated), lane::<1>(parent), a);
            let c = _mm_blend_ps::<9>(negated, child);
            vfmadd213(_mm_shuffle_ps::<0xb1>(c, c), lane::<2>(parent), b)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn barycentric(rows: usize, i: usize, p: __m128) -> __m128 {
        unsafe {
            let zero = _mm_setzero_ps();
            let row = rows.wrapping_add(i.wrapping_mul(0x30));
            let (m0, m1, m2) = (ld(row, 0), ld(row, 0x10), ld(row, 0x20));
            let lo = _mm_unpacklo_ps(m0, m2);
            let mid = _mm_unpacklo_ps(m1, zero);
            let c2 = _mm_unpacklo_ps(_mm_unpackhi_ps(m0, m2), _mm_unpackhi_ps(m1, zero));
            let v = vmul(lane::<0>(p), _mm_unpacklo_ps(lo, mid));
            let v = vfmadd213(lane::<1>(p), _mm_unpackhi_ps(lo, mid), v);
            vfmadd213(lane::<2>(p), c2, v)
        }
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn select_triangle(mode: u32, point: usize, mesh: usize, out: usize) -> u32 {
        unsafe {
            let zero = _mm_setzero_ps();
            st(out, 0, zero);
            let mode = mode & !2;
            if mode > 1 {
                return u32::MAX;
            }
            let mut count = i64::from(rd::<i32>(mesh, 4));
            if count <= 0 {
                return u32::MAX;
            }
            let mut p = ld(point, 0);
            let mut rows: usize = rd(mesh, 8);
            let mut found = u32::MAX;
            let mut i: i64 = 0;
            if mode == 0 {
                let one = splat_bits(ONE_BITS);
                let mut best_min = splat_bits(LOWEST_BITS);
                let mut best_negatives = splat_bits(THREE_BITS);
                while i < count {
                    let v = barycentric(rows, i as usize, p);
                    let low = _mm_min_ps(_mm_min_ps(lane::<0>(v), lane::<1>(v)), lane::<2>(v));
                    if _mm_movemask_ps(_mm_cmplt_ps(best_min, low)) != 0 {
                        let sign = _mm_and_ps(_mm_cmpneq_ps(v, zero), _mm_or_ps(v, one));
                        let negatives = _mm_blendv_ps(zero, one, sign);
                        let negatives = vhadd(negatives, negatives);
                        let negatives = vhadd(negatives, negatives);
                        if _mm_movemask_ps(_mm_cmple_ps(negatives, best_negatives)) != 0 {
                            st(out, 0, v);
                            found = (i as u32).wrapping_mul(3);
                            best_min = low;
                            best_negatives = negatives;
                            p = ld(point, 0);
                            count = i64::from(rd::<i32>(mesh, 4));
                            rows = rd(mesh, 8);
                        }
                    }
                    i += 1;
                }
            } else {
                let neg_half = splat_bits(NEG_HALF_BITS);
                let min_normal = splat_bits(MIN_NORMAL_BITS);
                let sign = splat_bits(SIGN_BIT);
                let one = splat_bits(ONE_BITS);
                let micro = splat_bits(MICRO_BITS);
                loop {
                    let v = barycentric(rows, i as usize, p);
                    let sq = _mm_blend_ps::<8>(vmul(v, v), zero);
                    let sq = vhadd(sq, sq);
                    let sq = vhadd(sq, sq);
                    let y = _mm_rsqrt_ps(sq);
                    let e = vmul(vmul(y, y), sq);
                    let e = vfmadd132(vfmsub213(e, neg_half, neg_half), y, y);
                    let length = _mm_and_ps(vmul(e, sq), _mm_cmple_ps(min_normal, sq));
                    let r = _mm_rcp_ps(length);
                    let nonzero = _mm_cmpneq_ps(_mm_xor_ps(length, sign), length);
                    let inv = vfnmadd132(vfmsub213(r, length, one), r, r);
                    let unit = _mm_and_ps(vmul(inv, v), nonzero);
                    if _mm_movemask_ps(_mm_cmplt_ps(micro, unit)) & 7 == 7 {
                        st(out, 0, unit);
                        found = (i as u32).wrapping_mul(3);
                        p = ld(point, 0);
                        count = i64::from(rd::<i32>(mesh, 4));
                        rows = rd(mesh, 8);
                    }
                    i += 1;
                    if i >= count {
                        break;
                    }
                }
            }
            found
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn near_mask(reference: __m128, value: __m128, low: __m128, high: __m128) -> i32 {
        unsafe {
            let inside = _mm_and_ps(_mm_cmple_ps(vadd(reference, low), value), _mm_cmple_ps(value, vadd(reference, high)));
            _mm_movemask_ps(inside)
        }
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn pose_matches_defaults(skeleton: usize) -> u8 {
        unsafe {
            let lod: i32 = rd(skeleton, 0x1d4);
            if lod > 0x40 {
                return 0;
            }
            let groups = rd::<u32>(skeleton, 0x14) as usize;
            if groups == 0 {
                return 2;
            }
            let low = splat_bits(NEG_EPS_BITS);
            let high = splat_bits(EPS_BITS);
            let one = splat_bits(ONE_BITS);
            let poses: usize = rd(skeleton, 0);
            let index: i32 = rd(skeleton, 0x1d8);
            let layout = poses.wrapping_add((index as isize as usize).wrapping_mul(96)).wrapping_add(0x30);
            let bits = layout.wrapping_add((lod as isize as usize).wrapping_mul(4));
            let mut clear = true;
            let mut inside = true;
            let mut unit = true;
            let mut bone: i32 = 0;
            let mut done: i32 = 0;
            for group in 0..groups {
                let node: usize = rd(skeleton, group * 8 + 0x18);
                let count = usize::from(rd::<u16>(node, 0x6c));
                if count != 0 && inside {
                    let mut row: usize = rd(node, 0x28);
                    let mut b = i64::from(bone);
                    for k in 1..=count {
                        if rd::<i16>(layout, (b as usize).wrapping_mul(2)) != -1 {
                            let entry = poses.wrapping_add((done as isize as usize).wrapping_mul(48));
                            inside = near_mask(ld(row, 0x10), ld(entry, 0x10), low, high) & 7 == 7
                                && near_mask(ld(row, 0), ld(entry, 0), low, high) == 15
                                && near_mask(ld(row, 0x20), ld(entry, 0x20), low, high) & 7 == 7;
                            if unit {
                                let scale = ld(entry, 0x20);
                                let fits = _mm_and_ps(_mm_cmple_ps(vadd(scale, low), one), _mm_cmple_ps(one, vadd(scale, high)));
                                unit = _mm_movemask_ps(fits) & 7 == 7;
                            }
                            if clear {
                                let lane = b as u32;
                                let word: u32 = rd(bits, (lane >> 5) as usize * 4);
                                clear = word >> (lane & 31) & 1 == 0;
                            }
                            done = done.wrapping_add(1);
                        }
                        b += 1;
                        if k >= count || !inside {
                            break;
                        }
                        row = row.wrapping_add(0x50);
                    }
                    bone = b as i32;
                }
                if !inside {
                    break;
                }
            }
            u8::from(clear && inside && unit) + 1
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn lod_weight(weights: usize, high: usize, low: usize, slot: u32) -> __m128 {
        unsafe {
            let at = slot as usize;
            let base = i32::from(rd::<u16>(low, at * 2));
            let delta = i32::from(rd::<u16>(high, at * 2)).wrapping_sub(base);
            let zero = _mm_setzero_ps();
            _mm_fmadd_ss(_mm_cvtsi32_ss(zero, delta), _mm_load_ss((weights + at * 4) as *const f32), _mm_cvtsi32_ss(zero, base))
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn half_bits(v: __m128) -> u32 {
        _mm_cvtsi128_si32(_mm_cvtps_ph::<3>(v)) as u32 & 0xffff
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn view_origin(image: usize) -> __m128 {
        unsafe {
            let raw = _mm_loadu_si128((image + VIEW_ORIGIN) as *const __m128i);
            let tail = _mm_cvtepi32_ps(_mm_srai_epi32::<16>(_mm_unpackhi_epi16(raw, raw)));
            let tail = _mm_castpd_ps(_mm_shuffle_pd::<3>(_mm_castps_pd(tail), _mm_castps_pd(tail)));
            vfmadd132(tail, _mm_castsi128_ps(raw), ld(image, VIEW_SCALE))
        }
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2,f16c")]
    unsafe extern "win64" fn pack_lod_records(source: usize, extra: usize) -> usize {
        unsafe {
            let image = image_base();
            let alloc: unsafe extern "win64" fn(u32, u32, u32, u32) -> usize = core::mem::transmute(image + RVA_PACK_ALLOC);
            let out = alloc(rd::<u32>(source, 4).wrapping_mul(28), 4, 1, 1);
            if out == 0 {
                return 0;
            }
            let state = image + LOD_STATE;
            let level: u32 = rd(state, 4);
            let previous = level.wrapping_sub(1);
            let near = _mm_load_ss((state + previous as usize * 4 + 8) as *const f32);
            let origin = view_origin(image);
            let count = rd::<u32>(source, 4) as usize;
            if count == 0 {
                return out;
            }
            let records: usize = rd(source, 8);
            let first: u32 = rd(image, LOD_FIRST);
            let cold_pack = half_bits(_mm_load_ss((image + LOD_FAR) as *const f32)) << 16 | half_bits(near);
            let position = rd::<u32>(image, LOD_POSITION_SLOT) as usize * 12;
            let weight_slot: u32 = rd(image, LOD_WEIGHT_SLOT);
            let tags: usize = rd(extra, 8);
            let weights = image + LOD_WEIGHTS;
            let half = splat_bits(HALF_BITS);
            let zero = _mm_setzero_ps();
            for i in 0..count {
                let record = records + i * 0x70;
                let dst = out + i * 28;
                wr::<u32>(dst, 0x10, rd(record, 0x2c));
                wr::<u32>(dst, 0x14, u32::MAX);
                if rd::<u32>(record, 0x44) != level || rd::<u32>(record, 0x54) != level || rd::<u32>(record, 0x64) != previous {
                    let mid = _mm_castps_si128(vmul(vadd(ld(record, 0x10), ld(record, 0)), half));
                    wr::<i64>(dst, 0, _mm_cvtsi128_si64(mid));
                    wr::<i32>(dst, 8, _mm_extract_epi32::<2>(mid));
                    wr::<u32>(dst, 0xc, cold_pack);
                    continue;
                }
                let points: usize = rd(record, 0x68);
                let high: usize = rd(record, 0x48);
                let low: usize = rd(record, 0x58);
                let threshold = if first > 5 {
                    zero
                } else {
                    let mut slot = first;
                    while slot != 5 {
                        let d = lod_weight(weights, high, low, slot);
                        let at = points + slot as usize * 12;
                        let x: i32 = rd(at, 0);
                        let q = _mm_castsi128_ps(_mm_setr_epi32(x, rd(at, 4), rd(at, 8), x));
                        let diff = vsub(q, origin);
                        let sq = _mm_blend_ps::<8>(vmul(diff, diff), zero);
                        let sq = vhadd(sq, sq);
                        if _mm_ucomigt_ss(_mm_mul_ss(d, d), vhadd(sq, sq)) != 0 {
                            break;
                        }
                        slot += 1;
                    }
                    _mm_load_ss((state + slot as usize * 4 + 8) as *const f32)
                };
                let weight = lod_weight(weights, high, low, weight_slot);
                wr::<u64>(dst, 0, rd(points, position));
                wr::<u32>(dst, 8, rd(points, position + 8));
                wr::<u32>(dst, 0xc, half_bits(weight) << 16 | half_bits(threshold));
                wr::<u32>(dst, 0x18, rd(tags, i * 4));
            }
            out
        }
    }

    macro_rules! pinned_wide {
        ($($name:ident => $insn:literal),* $(,)?) => {$(
            #[inline]
            #[target_feature(enable = "avx2,fma")]
            unsafe fn $name(a: __m256, b: __m256) -> __m256 {
                let out: __m256;
                unsafe {
                    core::arch::asm!(
                        concat!($insn, " {out}, {a}, {b}"),
                        out = lateout(ymm_reg) out,
                        a = in(ymm_reg) a,
                        b = in(ymm_reg) b,
                        options(pure, nomem, nostack, preserves_flags),
                    );
                }
                out
            }
        )*};
    }

    pinned_wide!(
        vmul8 => "{{vex3}} vmulps",
        vadd8 => "{{vex3}} vaddps",
    );

    pinned_fused!(vfmsub132 => "{{vex3}} vfmsub132ps");

    const DEG_QUADRANT_BITS: u32 = 0x3bb6_0b60;
    const DEG_HALF_RAD_BITS: u32 = 0x3c0e_fa35;
    const TWO_OVER_PI_BITS: u32 = 0x3f22_f983;
    const PIO2_HI_BITS: u32 = 0xbfc9_0fda;
    const PIO2_LO_BITS: u32 = 0xb3a2_2169;
    const SIN_POLY: [u32; 3] = [0xb94c_8c6e, 0x3c08_8342, 0xbe2a_aaa1];
    const COS_POLY: [u32; 3] = [0xbab2_4993, 0x3d2a_a036, 0xbeff_ffdf];
    const ATAN_HEAD: [u32; 3] = [0xbe11_7fc7, 0x3e4c_bbe5, 0xbeaa_aa6c];
    const ATAN_TAIL: [u32; 5] = [0x3b3b_d74a, 0xbc84_6e02, 0x3d2f_c1fe, 0xbd9a_3174, 0x3dda_3d83];
    const SQRT2_BITS: u32 = 0x3fb5_04f3;
    const POLE_BITS: u32 = 0x3f7f_ffef;
    const ABS_BITS: u32 = 0x7fff_ffff;
    const HALF_PI_BITS: u32 = 0x3fc9_0fdb;
    const PI_BITS: u32 = 0x4049_0fdb;

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn wide_bits(bits: u32) -> __m256 {
        _mm256_castsi256_ps(_mm256_set1_epi32(bits as i32))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn sincos_wide(scaled: __m256, start: __m256) -> (__m256, __m256) {
        let sign = wide_bits(SIGN_BIT);
        let bias = _mm256_or_ps(_mm256_and_ps(scaled, sign), wide_bits(HALF_BITS));
        let quadrant = _mm256_cvttps_epi32(_mm256_add_ps(scaled, bias));
        let turns = _mm256_cvtepi32_ps(quadrant);
        let r = _mm256_fmadd_ps(turns, wide_bits(PIO2_HI_BITS), start);
        let r = _mm256_fmadd_ps(wide_bits(PIO2_LO_BITS), turns, r);
        let r2 = _mm256_mul_ps(r, r);
        let r3 = _mm256_mul_ps(r2, r);
        let s = _mm256_fmadd_ps(r2, wide_bits(SIN_POLY[0]), wide_bits(SIN_POLY[1]));
        let s = _mm256_fmadd_ps(r2, s, wide_bits(SIN_POLY[2]));
        let s = _mm256_fmadd_ps(r3, s, r);
        let c = _mm256_fmadd_ps(r2, wide_bits(COS_POLY[0]), wide_bits(COS_POLY[1]));
        let c = _mm256_fmadd_ps(r2, c, wide_bits(COS_POLY[2]));
        let c = _mm256_fmadd_ps(r2, c, wide_bits(ONE_BITS));
        let zero = _mm256_setzero_si256();
        let odd = _mm256_and_si256(quadrant, _mm256_set1_epi32(1));
        let even = _mm256_castsi256_ps(_mm256_cmpeq_epi32(zero, odd));
        let flip = _mm256_castsi256_ps(_mm256_sub_epi32(zero, odd));
        let a = _mm256_blendv_ps(c, s, even);
        let b = _mm256_blendv_ps(c, s, flip);
        let two = _mm256_set1_epi32(2);
        let keep_a = _mm256_castsi256_ps(_mm256_cmpeq_epi32(zero, _mm256_and_si256(two, quadrant)));
        let next = _mm256_sub_epi32(quadrant, _mm256_set1_epi32(-1));
        let keep_b = _mm256_castsi256_ps(_mm256_cmpeq_epi32(zero, _mm256_and_si256(two, next)));
        (_mm256_blendv_ps(_mm256_xor_ps(a, sign), a, keep_a), _mm256_blendv_ps(_mm256_xor_ps(b, sign), b, keep_b))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn sincos(scaled: __m128, start: __m128) -> (__m128, __m128) {
        let (s, c) = sincos_wide(_mm256_zextps128_ps256(scaled), _mm256_zextps128_ps256(start));
        (_mm256_castps256_ps128(s), _mm256_castps256_ps128(c))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn euler_angles(source: usize) -> __m256 {
        unsafe {
            let base: usize = rd(source, 0);
            _mm256_castsi256_ps(_mm256_setr_epi32(
                rd(base, 0x1c),
                rd(base, 0x20),
                rd(base, 0x24),
                rd(base, 0x1c),
                rd(source, 0x08),
                rd(source, 0x0c),
                rd(source, 0x10),
                rd(source, 0x08),
            ))
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn euler_quats(angles: __m256) -> (__m128, __m128) {
        unsafe {
            let (s, c) = sincos_wide(_mm256_mul_ps(angles, wide_bits(DEG_QUADRANT_BITS)), _mm256_mul_ps(angles, wide_bits(DEG_HALF_RAD_BITS)));
            let lead = vmul8(_mm256_shuffle_ps::<0x55>(s, c), _mm256_shuffle_ps::<0x00>(c, c));
            let cross = vmul8(_mm256_shuffle_ps::<0x00>(s, s), _mm256_shuffle_ps::<0x55>(c, s));
            let lead = vmul8(lead, _mm256_permute_ps::<0xd8>(_mm256_shuffle_ps::<0xaa>(s, c)));
            let cross = vmul8(cross, _mm256_permute_ps::<0xd8>(_mm256_shuffle_ps::<0xaa>(c, s)));
            let first = _mm256_castsi256_ps(_mm256_setr_epi32(SIGN_BIT as i32, 0, 0, 0, SIGN_BIT as i32, 0, 0, 0));
            let third = _mm256_castsi256_ps(_mm256_setr_epi32(0, 0, SIGN_BIT as i32, 0, 0, 0, SIGN_BIT as i32, 0));
            let q = vadd8(_mm256_xor_ps(lead, first), _mm256_xor_ps(third, cross));
            (_mm256_castps256_ps128(q), _mm256_extractf128_ps::<1>(q))
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn swing_angles(qa: __m128, qb: __m128) -> (__m128, __m128) {
        unsafe {
            let sign = splat_bits(SIGN_BIT);
            let zero = _mm_setzero_ps();
            let one = splat_bits(ONE_BITS);
            let na = _mm_xor_ps(qa, sign);
            let acc = vmul(lane::<3>(qb), qa);
            let odd = _mm_blend_ps::<0xa>(na, qa);
            let acc = vfmadd213(_mm_shuffle_ps::<0x1b>(odd, odd), lane::<0>(qb), acc);
            let acc = vfmadd213(swap_halves(qa, na), lane::<1>(qb), acc);
            let outer = _mm_blend_ps::<9>(na, qa);
            let q = vfmadd213(_mm_shuffle_ps::<0xb1>(outer, outer), lane::<2>(qb), acc);
            let x = _mm_mul_ps(q, splat_bits(SQRT2_BITS));
            let pairs = vmul(_mm_shuffle_ps::<0x01>(x, x), _mm_shuffle_ps::<0x5a>(x, x));
            let pairs = _mm_xor_ps(pairs, _mm_castsi128_ps(_mm_setr_epi32(0, SIGN_BIT as i32, 0, SIGN_BIT as i32)));
            let squares = _mm_mul_ps(x, x);
            let cosines = _mm_sub_ps(one, vadd(squares, lane::<1>(squares)));
            let sines = vfmadd231(pairs, x, lane::<3>(x));
            let pitch = _mm_sub_ps(one, _mm_min_ps(one, _mm_mul_ps(sines, sines)));
            let guess = _mm_rsqrt_ps(pitch);
            let step = vmul(_mm_mul_ps(guess, guess), pitch);
            let step = _mm_fmsub_ps(step, splat_bits(NEG_HALF_BITS), splat_bits(NEG_HALF_BITS));
            let root = vmul(vfmadd132(step, guess, guess), pitch);
            let root = _mm_and_ps(root, _mm_cmple_ps(splat_bits(MIN_NORMAL_BITS), pitch));
            let pole = _mm_cmplt_ps(splat_bits(POLE_BITS), _mm_and_ps(splat_bits(ABS_BITS), lane::<1>(sines)));
            let pick = _mm_blend_ps::<1>(zero, pole);
            let den = _mm_blendv_ps(_mm_blend_ps::<2>(cosines, root), lane::<3>(x), pick);
            let num = _mm_blendv_ps(sines, lane::<0>(x), pick);
            let inv = _mm_rcp_ps(den);
            let inv = vfnmadd132(vfmsub213(inv, den, one), inv, inv);
            let ratio = vmul(inv, num);
            let flip = _mm_rcp_ps(ratio);
            let wide = _mm_cmplt_ps(one, _mm_and_ps(splat_bits(ABS_BITS), ratio));
            let flipped = vfmsub132(vfmsub213(flip, ratio, one), flip, flip);
            let shift = _mm_and_ps(wide, _mm_or_ps(_mm_and_ps(ratio, sign), splat_bits(HALF_PI_BITS)));
            let t = _mm_blendv_ps(ratio, flipped, wide);
            let t2 = _mm_mul_ps(t, t);
            let shift = vadd(shift, t);
            let head = _mm_fmadd_ps(t2, splat_bits(ATAN_HEAD[0]), splat_bits(ATAN_HEAD[1]));
            let head = vfmadd231(splat_bits(ATAN_HEAD[2]), t2, head);
            let head = vfmadd213(head, vmul(t, t2), shift);
            let tail = _mm_fmadd_ps(t2, splat_bits(ATAN_TAIL[0]), splat_bits(ATAN_TAIL[1]));
            let tail = vfmadd231(splat_bits(ATAN_TAIL[2]), t2, tail);
            let tail = vfmadd231(splat_bits(ATAN_TAIL[3]), t2, tail);
            let tail = vfmadd231(splat_bits(ATAN_TAIL[4]), t2, tail);
            let t4 = _mm_mul_ps(t2, t2);
            let atan = vfmadd231(head, vmul(t, _mm_mul_ps(t4, t4)), tail);
            let below = _mm_cmplt_ps(num, zero);
            let above = _mm_cmplt_ps(zero, num);
            let wrap = vadd(atan, _mm_blendv_ps(splat_bits(PI_BITS), splat_bits(PI_BITS | SIGN_BIT), below));
            let negated = _mm_xor_ps(den, sign);
            let angle = _mm_blendv_ps(atan, wrap, _mm_cmplt_ps(den, negated));
            let vertical = _mm_blendv_ps(splat_bits(HALF_PI_BITS | SIGN_BIT), splat_bits(HALF_PI_BITS), above);
            let angle = _mm_blendv_ps(angle, vertical, _mm_cmpeq_ps(negated, den));
            let scale = _mm_blendv_ps(one, _mm_castsi128_ps(_mm_setr_epi32(0x4000_0000, ONE_BITS as i32, 0, 0)), pole);
            (_mm_blend_ps::<8>(vmul(scale, angle), zero), pole)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe extern "win64" fn euler_frame(source: usize, out: usize) {
        unsafe {
            let base: usize = rd(source, 0);
            let offset = vadd(
                _mm_castsi128_ps(_mm_setr_epi32(rd(base, 4), rd(base, 8), rd(base, 0xc), rd(base, 4))),
                _mm_castsi128_ps(_mm_setr_epi32(rd(source, 0x14), rd(source, 0x18), rd(source, 0x1c), rd(source, 0x14))),
            );
            let (qa, qb) = euler_quats(euler_angles(source));
            let (angle, _) = swing_angles(qa, qb);
            let sign = splat_bits(SIGN_BIT);
            let zero = _mm_setzero_ps();
            let (s, c) = sincos(_mm_mul_ps(angle, splat_bits(TWO_OVER_PI_BITS)), angle);
            let ns = _mm_xor_ps(s, sign);
            let high = _mm_unpackhi_ps(c, s);
            let s0 = lane::<0>(s);
            let c0 = lane::<0>(c);
            let tail_row = _mm_blend_ps::<8>(_mm_unpackhi_ps(ns, c), zero);
            let spun = vmul(high, _mm_shuffle_ps::<0x15>(s, c));
            let row0 = vmul(high, _mm_shuffle_ps::<0x15>(c, ns));
            let row1 = vfmadd231(vmul(spun, s0), tail_row, c0);
            let row2 = vfnmadd231(vmul(spun, c0), s0, tail_row);
            st(out, 0, row0);
            st(out, 0x10, row1);
            st(out, 0x20, row2);
            st(out, 0x30, offset);
        }
    }

    const HIZ_CAMERA: usize = 0x7528e90;
    const HIZ_DEPTH_SCALE: usize = 0x7528f50;
    const HIZ_VIEWS: usize = 0x928e5e0;
    const HIZ_TILES_WIDE: f32 = 64.0;
    const HIZ_TILES_HIGH: f32 = 36.0;

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn camera_lanes<const IMM: i32>(row: __m128) -> __m256 {
        let pairs = _mm256_zextps128_ps256(_mm_shuffle_ps::<IMM>(row, row));
        _mm256_castpd_ps(_mm256_permute4x64_pd::<0x50>(_mm256_castps_pd(pairs)))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn all_lanes(mask: __m128) -> bool {
        _mm_movemask_ps(mask) == 0xf
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn not_above(a: __m128, b: __m128) -> bool {
        let zero = _mm_setzero_ps();
        all_lanes(_mm_and_ps(_mm_cmple_ps(a, zero), _mm_cmple_ps(b, zero)))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn reciprocal(v: __m128) -> __m128 {
        let guess = _mm_rcp_ps(v);
        _mm_fnmadd_ps(_mm_fmsub_ps(guess, v, splat_bits(ONE_BITS)), guess, guess)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn screen_bounds(nx: __m128, ny: __m128, fx: __m128, fy: __m128, nw: __m128, fw: __m128, zmin: __m128, zmax: __m128) -> (__m128, __m128) {
        let near = reciprocal(nw);
        let far = reciprocal(fw);
        let (sxn, syn) = (_mm_mul_ps(near, nx), _mm_mul_ps(near, ny));
        let (syf, sxf) = (_mm_mul_ps(far, fy), _mm_mul_ps(far, fx));
        let (lx, ly) = (_mm_min_ps(sxn, sxf), _mm_min_ps(syn, syf));
        let (hx, hy) = (_mm_max_ps(sxn, sxf), _mm_max_ps(syn, syf));
        let a = _mm_unpacklo_ps(lx, zmin);
        let b = _mm_unpacklo_ps(ly, zmin);
        let c = _mm_unpackhi_ps(lx, zmin);
        let d = _mm_unpackhi_ps(ly, zmin);
        let low = _mm_min_ps(
            _mm_min_ps(_mm_unpacklo_ps(a, b), _mm_unpackhi_ps(a, b)),
            _mm_min_ps(_mm_unpacklo_ps(c, d), _mm_unpackhi_ps(c, d)),
        );
        let e = _mm_unpacklo_ps(hx, zmax);
        let f = _mm_unpackhi_ps(hx, zmax);
        let g = _mm_unpacklo_ps(hy, zmax);
        let h = _mm_unpackhi_ps(hy, zmax);
        let high = _mm_max_ps(
            _mm_max_ps(_mm_unpacklo_ps(e, g), _mm_unpackhi_ps(e, g)),
            _mm_max_ps(_mm_unpacklo_ps(f, h), _mm_unpackhi_ps(f, h)),
        );
        (low, high)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn depth_bounds(zmin: __m128, zmax: __m128) -> (__m128, __m128) {
        let low = _mm_min_ps(_mm_min_ps(lane::<0>(zmin), lane::<1>(zmin)), _mm_min_ps(lane::<2>(zmin), lane::<3>(zmin)));
        let high = _mm_max_ps(_mm_max_ps(lane::<0>(zmax), lane::<1>(zmax)), _mm_max_ps(lane::<2>(zmax), lane::<3>(zmax)));
        let edges = _mm_setr_ps(HIZ_TILES_WIDE, HIZ_TILES_HIGH, 0.0, HIZ_TILES_WIDE);
        (_mm_blend_ps::<4>(_mm_setzero_ps(), low), _mm_blend_ps::<0xb>(high, edges))
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe extern "win64" fn hiz_occluded(lo: usize, hi: usize) -> u8 {
        unsafe {
            let image = image_base();
            let a = ld(lo, 0);
            let b = ld(hi, 0);
            let rows = [ld(image, HIZ_CAMERA), ld(image, HIZ_CAMERA + 0x10), ld(image, HIZ_CAMERA + 0x20), ld(image, HIZ_CAMERA + 0x30)];
            let ys = _mm_shuffle_ps::<0x55>(a, b);
            let y = _mm256_set_m128(ys, ys);
            let xs = _mm_permute_ps::<0xd8>(_mm_shuffle_ps::<0x00>(a, b));
            let x = _mm256_set_m128(xs, xs);
            let za = _mm256_set1_ps(rd(lo, 8));
            let zb = _mm256_set1_ps(rd(hi, 8));
            let [c0, c1, c2, c3] = [camera_lanes::<0x50>(rows[0]), camera_lanes::<0x50>(rows[1]), camera_lanes::<0x50>(rows[2]), camera_lanes::<0x50>(rows[3])];
            let near = _mm256_fmadd_ps(c2, za, c3);
            let far = _mm256_fmadd_ps(zb, c2, c3);
            let near = _mm256_fmadd_ps(c1, y, near);
            let far = _mm256_fmadd_ps(y, c1, far);
            let near = _mm256_fmadd_ps(c0, x, near);
            let far = _mm256_fmadd_ps(x, c0, far);
            let (nx, ny) = (_mm256_castps256_ps128(near), _mm256_extractf128_ps::<1>(near));
            let (fx, fy) = (_mm256_castps256_ps128(far), _mm256_extractf128_ps::<1>(far));
            if not_above(nx, fx) || not_above(ny, fy) {
                return 1;
            }
            let [d0, d1, d2, d3] = [camera_lanes::<0xfa>(rows[0]), camera_lanes::<0xfa>(rows[1]), camera_lanes::<0xfa>(rows[2]), camera_lanes::<0xfa>(rows[3])];
            let near = _mm256_fmadd_ps(d2, za, d3);
            let far = _mm256_fmadd_ps(d2, zb, d3);
            let near = _mm256_fmadd_ps(d1, y, near);
            let far = _mm256_fmadd_ps(d1, y, far);
            let far = _mm256_fmadd_ps(d0, x, far);
            let near = _mm256_fmadd_ps(d0, x, near);
            let (nz, nw) = (_mm256_castps256_ps128(near), _mm256_extractf128_ps::<1>(near));
            let (fz, fw) = (_mm256_castps256_ps128(far), _mm256_extractf128_ps::<1>(far));
            if not_above(nz, fz) {
                return 1;
            }
            let tall = _mm_set1_ps(HIZ_TILES_HIGH);
            if all_lanes(_mm_and_ps(_mm_cmplt_ps(_mm_mul_ps(nw, tall), ny), _mm_cmplt_ps(_mm_mul_ps(tall, fw), fy))) {
                return 1;
            }
            let wide = _mm_set1_ps(HIZ_TILES_WIDE);
            if all_lanes(_mm_and_ps(_mm_cmplt_ps(_mm_mul_ps(nw, wide), nx), _mm_cmplt_ps(_mm_mul_ps(fw, wide), fx))) {
                return 1;
            }
            let scale = splat_at(image, HIZ_DEPTH_SCALE);
            let zn = _mm_mul_ps(scale, nz);
            let zf = _mm_mul_ps(scale, fz);
            let zmin = _mm_min_ps(zn, zf);
            let zmax = _mm_max_ps(zn, zf);
            let ahead = all_lanes(_mm_cmplt_ps(_mm_xor_ps(nw, splat_bits(SIGN_BIT)), nw)) && all_lanes(_mm_cmplt_ps(_mm_setzero_ps(), fw));
            let (low, high) = if ahead {
                screen_bounds(nx, ny, fx, fy, nw, fw, zmin, zmax)
            } else {
                depth_bounds(zmin, zmax)
            };
            let half = splat_bits(HALF_BITS);
            let zero = _mm_setzero_ps();
            let start = _mm_round_ps::<0x03>(_mm_mul_ps(low, half));
            let span = _mm_unpacklo_ps(_mm_add_ps(start, start), _mm_round_ps::<0x02>(high));
            let span = _mm_min_ps(_mm_max_ps(span, zero), _mm_setr_ps(HIZ_TILES_WIDE, HIZ_TILES_WIDE, HIZ_TILES_HIGH, HIZ_TILES_HIGH));
            let tiles = _mm_cvttps_epi32(span);
            let row0 = _mm_extract_epi32::<2>(tiles);
            let row_count = _mm_extract_epi32::<3>(tiles).wrapping_sub(row0);
            if row_count <= 0 {
                return 1;
            }
            let col0 = _mm_cvtsi128_si32(tiles);
            let col_count = _mm_extract_epi32::<1>(tiles).wrapping_sub(col0);
            if col_count <= 0 {
                return 1;
            }
            let inv_depth = reciprocal(_mm_max_ps(lane::<2>(low), splat_bits(MIN_NORMAL_BITS)));
            let clamp = _mm_setr_ps(HIZ_TILES_WIDE, HIZ_TILES_HIGH, HIZ_TILES_HIGH, HIZ_TILES_HIGH);
            let two = _mm_set1_ps(2.0);
            let quarter = _mm_set1_ps(-0.25);
            let l = _mm_round_ps::<0x03>(_mm_fmadd_ps(_mm_min_ps(_mm_max_ps(low, zero), clamp), two, quarter));
            let h = _mm_round_ps::<0x02>(_mm_fmsub_ps(_mm_min_ps(_mm_max_ps(high, zero), clamp), two, quarter));
            let (l, h) = (_mm_mul_ps(l, half), _mm_mul_ps(h, half));
            let center = _mm_mul_ps(_mm_add_ps(h, l), half);
            let extent = _mm_mul_ps(_mm_sub_ps(h, l), half);
            let dx = _mm_sub_ps(_mm_add_ps(lane::<0>(span), _mm_setr_ps(0.0, 0.5, 0.0, 0.5)), lane::<0>(center));
            let dx_start = _mm256_set_m128(_mm_add_ps(dx, splat_bits(ONE_BITS)), dx);
            let dy = _mm_sub_ps(_mm_add_ps(lane::<2>(span), _mm_setr_ps(0.0, 0.0, 0.5, 0.5)), lane::<1>(center));
            let mut dy = _mm256_set_m128(dy, dy);
            let reach_x = _mm256_broadcastss_ps(extent);
            let reach_y = _mm256_broadcastss_ps(lane::<1>(extent));
            let inv_depth = _mm256_set_m128(inv_depth, inv_depth);
            let abs = _mm256_castsi256_ps(_mm256_set1_epi32(ABS_BITS as i32));
            let one = _mm256_set1_ps(1.0);
            let step = _mm256_set1_ps(2.0);
            let tiles_base: usize = rd(rd::<usize>(image, HIZ_VIEWS), 0x1d50);
            let mut row = tiles_base
                .wrapping_add((col0 as isize as usize) << 4)
                .wrapping_add(((row0 << 6) as isize as usize) << 4);
            let mut done = 0;
            loop {
                let upper = _mm256_cmp_ps::<_CMP_LE_OS>(_mm256_and_ps(dy, abs), reach_y);
                let lower = _mm256_cmp_ps::<_CMP_LE_OS>(_mm256_and_ps(_mm256_add_ps(dy, one), abs), reach_y);
                let reach_upper = _mm256_and_ps(upper, reach_x);
                let reach_lower = _mm256_and_ps(lower, reach_x);
                let mut dx = dx_start;
                let mut at = row;
                let mut col = 0;
                loop {
                    let far_row = _mm256_loadu_ps(at.wrapping_add(0x400) as *const f32);
                    let near_row = _mm256_loadu_ps(at as *const f32);
                    let ax = _mm256_and_ps(dx, abs);
                    let hit_upper = _mm256_and_ps(
                        _mm256_cmp_ps::<_CMP_LE_OS>(ax, reach_upper),
                        _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OS>(near_row, inv_depth), upper),
                    );
                    let hit_lower = _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OS>(far_row, inv_depth), _mm256_cmp_ps::<_CMP_LE_OS>(ax, reach_lower));
                    let hit = _mm256_or_ps(hit_upper, hit_lower);
                    if _mm256_testz_ps(hit, hit) == 0 {
                        return 0;
                    }
                    dx = _mm256_add_ps(dx, step);
                    at = at.wrapping_add(0x20);
                    col += 2;
                    if col >= col_count {
                        break;
                    }
                }
                dy = _mm256_add_ps(step, dy);
                row = row.wrapping_add(0x800);
                done += 2;
                if done >= row_count {
                    return 1;
                }
            }
        }
    }

    pinned_fused!(
        vfmsub231 => "{{vex3}} vfmsub231ps",
        vfnmsub231 => "{{vex3}} vfnmsub231ps",
    );

    #[inline]
    unsafe fn bone_flagged(bits: usize, bone: i32) -> bool {
        unsafe { rd::<u32>(bits, (bone as u32 >> 5) as usize * 4) >> (bone as u32 & 31) & 1 != 0 }
    }

    #[inline]
    unsafe fn bone_group(skeleton: usize, bone: i32) -> Option<(u32, i32)> {
        unsafe {
            let groups: i32 = rd(skeleton, 0x14);
            let mut first = 0i32;
            for group in 0..groups.max(0) as usize {
                let size = i32::from(rd::<u16>(rd::<usize>(skeleton, 0x18 + group * 8), 0x6c));
                first = first.wrapping_add(size);
                if first > bone {
                    return Some((group as u32, size.wrapping_add(bone).wrapping_sub(first)));
                }
            }
            None
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn pose_rows(at: usize) -> [__m128; 3] {
        unsafe { [ld(at, 0), ld(at, 0x10), ld(at, 0x20)] }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn slot_base(skeleton: usize) -> usize {
        unsafe { rd::<usize>(skeleton, 0).wrapping_add(rd::<u32>(skeleton, 0x1d8) as usize * 48) }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn cached_pose(skeleton: usize, layout: usize, bone: i32) -> [__m128; 3] {
        unsafe {
            let cached = rd::<i16>(layout, (bone as isize as usize).wrapping_mul(2));
            if cached == -1 {
                solve_pose(skeleton, bone)
            } else {
                pose_rows(slot_base(skeleton).wrapping_add((cached as isize as usize).wrapping_mul(48)).wrapping_add(0x30))
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn ancestor_pose(skeleton: usize, bits: usize, layout: usize, bone: i32) -> [__m128; 3] {
        unsafe {
            let mut at = bone;
            while at != 0 {
                let parent = bone_parent(skeleton, at);
                if !bone_flagged(bits, parent) {
                    if at == -1 {
                        return pose_rows(slot_base(skeleton));
                    }
                    return cached_pose(skeleton, layout, at);
                }
                at = parent;
            }
            cached_pose(skeleton, layout, 0)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn quat_basis(q: __m128) -> [__m128; 3] {
        unsafe {
            let one = splat_bits(ONE_BITS);
            let d = vadd(q, q);
            let w = lane::<3>(q);
            let a = _mm_shuffle_ps::<0xc9>(q, q);
            let b = _mm_shuffle_ps::<0xd2>(q, q);
            let dc = _mm_shuffle_ps::<0xc9>(d, d);
            let dd = _mm_shuffle_ps::<0xd2>(d, d);
            let x = vfmadd231(vmul(dc, w), b, d);
            let z = vfnmsub231(vfmsub213(dc, a, one), dd, b);
            let y = vfnmadd231(vmul(a, d), w, dd);
            let r0 = _mm_blend_ps::<3>(y, _mm_blend_ps::<2>(z, x));
            let r1 = _mm_blend_ps::<3>(x, _mm_blend_ps::<2>(y, z));
            let r2 = _mm_blend_ps::<3>(z, _mm_blend_ps::<2>(x, y));
            [r0, r1, r2]
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn store_columns(out: usize, a: __m128, b: __m128, c: __m128, d: __m128) {
        unsafe {
            let ac_lo = _mm_unpacklo_ps(a, c);
            let bd_lo = _mm_unpacklo_ps(b, d);
            st(out, 0, _mm_unpacklo_ps(ac_lo, bd_lo));
            st(out, 0x10, _mm_unpackhi_ps(ac_lo, bd_lo));
            st(out, 0x20, _mm_unpacklo_ps(_mm_unpackhi_ps(a, c), _mm_unpackhi_ps(b, d)));
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn basis_row(mat: usize, off: usize, axes: [__m128; 3], scale_first: bool) -> __m128 {
        unsafe {
            let [a, b, c] = axes;
            let m = splat_at(mat, off);
            let lead = if scale_first { vmul(a, m) } else { vmul(m, a) };
            vfmadd231(vfmadd231(lead, b, splat_at(mat, off + 4)), c, splat_at(mat, off + 8))
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn local_matrix(mat: usize, q: __m128, t: __m128, s: __m128) -> [__m128; 4] {
        unsafe {
            let [r0, r1, r2] = quat_basis(q);
            let a = vmul(r0, lane::<0>(s));
            let b = vmul(r1, lane::<1>(s));
            let c = vmul(r2, lane::<2>(s));
            let x = basis_row(mat, 0, [a, b, c], false);
            let y = basis_row(mat, 0x10, [a, b, c], false);
            let z = basis_row(mat, 0x20, [a, b, c], false);
            let w = vfmadd231(vfmadd231(vfmadd213(splat_at(mat, 0x30), a, t), b, splat_at(mat, 0x34)), c, splat_at(mat, 0x38));
            [x, y, z, w]
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn relative_matrix(mat: usize, pose: [__m128; 3], target: [__m128; 3]) -> [__m128; 4] {
        unsafe {
            let [q, t, s] = pose;
            let [tq, tt, ts] = target;
            let one = splat_bits(ONE_BITS);
            let sign = splat_bits(SIGN_BIT);
            let zero_scale = !_mm_movemask_ps(_mm_cmpeq_ps(ts, _mm_setzero_ps())) & 7 == 0;
            let divisor = if zero_scale { one } else { ts };
            let guess = _mm_rcp_ps(divisor);
            let delta = vsub(t, tt);
            let flipped = _mm_xor_ps(sign, tq);
            let conj = _mm_blend_ps::<8>(flipped, tq);
            let error = vfmsub213(guess, divisor, one);
            let live = _mm_cmpneq_ps(divisor, _mm_xor_ps(sign, divisor));
            let cc = _mm_shuffle_ps::<0xc9>(conj, conj);
            let cd = _mm_shuffle_ps::<0xd2>(conj, conj);
            let cross = vmul(_mm_shuffle_ps::<0xd2>(delta, delta), cc);
            let inverse = _mm_and_ps(vfnmadd132(error, guess, guess), live);
            let scale = vmul(s, inverse);
            let cross = vfnmadd231(cross, cd, _mm_shuffle_ps::<0xc9>(delta, delta));
            let cross = vadd(cross, cross);
            let twist = vfmsub231(vmul(_mm_shuffle_ps::<0xd2>(cross, cross), cc), cd, _mm_shuffle_ps::<0xc9>(cross, cross));
            let tw = lane::<3>(tq);
            let lead = vfnmsub213(cross, tw, delta);
            let scaled = vmul(q, tw);
            let offset = vmul(inverse, vadd(lead, twist));
            let negated = _mm_xor_ps(q, sign);
            let ab = _mm_blend_ps::<0xa>(negated, q);
            let mixed = vfmsub213(_mm_shuffle_ps::<0x1b>(ab, ab), lane::<0>(tq), scaled);
            let mixed = vfmadd213(swap_halves(q, negated), lane::<1>(tq), mixed);
            let cd9 = _mm_blend_ps::<9>(negated, q);
            let rotation = vfnmsub213(_mm_shuffle_ps::<0xb1>(cd9, cd9), lane::<2>(tq), mixed);
            let [r0, r1, r2] = quat_basis(rotation);
            let a = vmul(lane::<0>(scale), r0);
            let b = vmul(lane::<1>(scale), r1);
            let c = vmul(lane::<2>(scale), r2);
            let x = basis_row(mat, 0, [a, b, c], true);
            let y = basis_row(mat, 0x10, [a, b, c], true);
            let z = basis_row(mat, 0x20, [a, b, c], true);
            let w = vfmsub231(vfnmadd231(vfnmadd213(splat_at(mat, 0x30), a, offset), b, splat_at(mat, 0x34)), c, splat_at(mat, 0x38));
            [x, y, z, w]
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn group_matrix(skeleton: usize, pose: [__m128; 3], group: u32, offset: i32, bone: i32) -> [__m128; 4] {
        unsafe {
            let record: usize = rd(skeleton, 0x18 + group as usize * 8);
            let first = bone.wrapping_sub(offset);
            let split: i32 = rd(skeleton, 0x1d0);
            let anchor = if first < split {
                0
            } else {
                i32::from(rd::<i16>(rd::<usize>(skeleton, 0x198), (first.wrapping_sub(split) as isize as usize).wrapping_mul(2)))
            };
            let target = if anchor == -1 {
                pose_rows(slot_base(skeleton))
            } else {
                let base: usize = rd(skeleton, 0);
                let slot: i32 = rd(skeleton, 0x1d8);
                let layout = base.wrapping_add((slot.wrapping_mul(2) as isize as usize).wrapping_mul(48)).wrapping_add(0x30);
                cached_pose(skeleton, layout, anchor)
            };
            let mat = rd::<usize>(record, 0x30).wrapping_add((offset as isize as usize) << 6);
            relative_matrix(mat, pose, target)
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn stock_bone_matrices(skeleton: usize, mut out: usize, indices: usize, count: u32) {
        unsafe {
            type BoneMatrix = unsafe extern "win64" fn(usize, u32, *mut [__m128; 4]);
            let bone_matrix: BoneMatrix = core::mem::transmute(image_base().wrapping_add(RVA_BONE_MATRIX));
            for i in 0..count as usize {
                let bone = if indices != 0 { u32::from(rd::<u16>(indices, i * 2)) } else { i as u32 };
                let mut rows = [_mm_setzero_ps(); 4];
                bone_matrix(skeleton, bone, &mut rows);
                store_columns(out, rows[0], rows[1], rows[2], rows[3]);
                out = out.wrapping_add(0x30);
            }
        }
    }

    #[target_feature(enable = "avx2,fma,bmi1,bmi2")]
    unsafe extern "win64" fn pose_matrices(job: usize) {
        unsafe {
            let skeleton: usize = rd(job, 0);
            let mut out: usize = rd(job, 8);
            let indices: usize = rd(job, 0x18);
            let count: u32 = if indices != 0 { u32::from(rd::<u16>(job, 0x20)) } else { rd(skeleton, 0x1d4) };
            if rd::<u8>(job, 0x23) == 1 {
                let zero = _mm_setzero_ps();
                st(out, 0, zero);
                st(out, 0x10, zero);
                st(out, 0x20, zero);
                out = out.wrapping_add(0x30);
            }
            if rd::<u32>(job, 0x10) != 1 {
                stock_bone_matrices(skeleton, out, indices, count);
                return;
            }
            let bits = rd::<usize>(skeleton, 0)
                .wrapping_add((rd::<i32>(skeleton, 0x1d8) as isize as usize).wrapping_mul(96))
                .wrapping_add((rd::<i32>(skeleton, 0x1d4) as isize as usize).wrapping_mul(4))
                .wrapping_add(0x30);
            let relative = rd::<u8>(job, 0x22) == 1;
            for i in 0..count as usize {
                let bone = if indices != 0 { i32::from(rd::<u16>(indices, i * 2)) } else { i as i32 };
                let base: usize = rd(skeleton, 0);
                let layout = base.wrapping_add((rd::<i32>(skeleton, 0x1d8) as isize as usize).wrapping_mul(96)).wrapping_add(0x30);
                let pose = if bone_flagged(bits, bone) {
                    let [q, t, _] = ancestor_pose(skeleton, bits, layout, bone);
                    [q, t, _mm_setzero_ps()]
                } else {
                    cached_pose(skeleton, layout, bone)
                };
                let group = if relative { bone_group(skeleton, bone).filter(|&(g, _)| g as i32 > 0) } else { None };
                let [x, y, z, w] = match group {
                    Some((g, offset)) => group_matrix(skeleton, pose, g, offset, bone),
                    None => local_matrix(bone_matrix_row(skeleton, bone), pose[0], pose[1], pose[2]),
                };
                store_columns(out, x, y, z, w);
                out = out.wrapping_add(0x30);
            }
        }
    }

    pub(super) fn host_supported() -> bool {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("f16c")
    }

    fn spec(rva: u32, func_key: &'static str, name: &'static str, func_ptr: usize, needs_image_base: bool, return_abi: &'static str) -> W2Spec {
        W2Spec {
            rva,
            func_key,
            group: LIVE,
            name,
            func_ptr,
            needs_image_base,
            return_abi,
        }
    }

    fn build() -> Vec<W2Spec> {
        if !host_supported() {
            return Vec::new();
        }
        vec![
            spec(RVA_SOLVE_POSE, "GAME+0x4da5ae0", "solve_bone_pose", solve_pose_entry as *const () as usize, false, "void"),
            spec(RVA_POSE_BONES, "GAME+0x4da5740", "pose_bone_groups", pose_bones as *const () as usize, false, "void"),
            spec(RVA_TRI_SELECT, "GAME+0x4da09d0", "select_triangle_barycentric", select_triangle as *const () as usize, false, "u32"),
            spec(RVA_POSE_DEFAULTS, "GAME+0x55925a0", "pose_matches_defaults", pose_matches_defaults as *const () as usize, false, "u8"),
            spec(RVA_LOD_PACK, "GAME+0x4da91d0", "pack_lod_records", pack_lod_records as *const () as usize, true, "u64"),
            spec(RVA_CELL_BIT, "GAME+0x4e51f40", "cell_occupancy_bit", cell_bit as *const () as usize, true, "u8"),
            spec(RVA_KEYED_SLOT, "GAME+0x4dd9c90", "keyed_pool_slot", keyed_slot as *const () as usize, true, "u64"),
            spec(RVA_EULER_FRAME, "GAME+0x4e97a10", "euler_offset_frame", euler_frame as *const () as usize, false, "void"),
            spec(RVA_HIZ_TEST, "GAME+0x4e3c0e0", "hiz_box_occluded", hiz_occluded as *const () as usize, true, "u8"),
            spec(RVA_POSE_MATRICES, "GAME+0x4e333f0", "pose_bone_matrices", pose_matrices as *const () as usize, true, "void"),
        ]
    }

    static ENTRIES: LazyLock<Vec<W2Spec>> = LazyLock::new(build);

    pub(super) fn entries() -> &'static [W2Spec] {
        ENTRIES.as_slice()
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::collections::HashSet;

        #[test]
        fn registry_is_unique_and_well_formed() {
            let list = build();
            if !host_supported() {
                assert!(list.is_empty());
                return;
            }
            let mut seen = HashSet::new();
            for e in &list {
                assert!(seen.insert(e.rva), "duplicate rva {:#x}", e.rva);
                assert_eq!(e.func_key, format!("GAME+{:#x}", e.rva));
                assert_eq!(e.group, LIVE);
                assert_ne!(e.func_ptr, 0);
                assert!(!e.name.is_empty());
                assert!(["void", "u8", "u16", "u32", "u64", "f32", "f64", "xmm128"].contains(&e.return_abi));
            }
            assert_eq!(entries().len(), list.len());
        }

        #[cfg(target_os = "linux")]
        mod retail {
            use super::*;
            use std::sync::{Mutex, MutexGuard, OnceLock};

            unsafe extern "C" {
                fn mmap(addr: usize, len: usize, prot: i32, flags: i32, fd: i32, off: isize) -> usize;
            }

            const DEFAULT_PE: &str = "./fixtures/re-db/scarlett.exe";

            struct Image {
                base: usize,
                len: usize,
            }

            static IMAGE: OnceLock<Option<Image>> = OnceLock::new();
            static SERIAL: Mutex<()> = Mutex::new(());

            fn u16_at(data: &[u8], at: usize) -> usize {
                u16::from_le_bytes([data[at], data[at + 1]]) as usize
            }

            fn u32_at(data: &[u8], at: usize) -> usize {
                u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize
            }

            fn load() -> Option<Image> {
                let path = std::env::var_os("LARP_RETAIL_PE").unwrap_or_else(|| DEFAULT_PE.into());
                let data = std::fs::read(path).ok()?;
                let pe = u32_at(&data, 0x3c);
                assert_eq!(&data[pe..pe + 4], b"PE\0\0");
                assert_eq!(u16_at(&data, pe + 4), 0x8664);
                let sections = u16_at(&data, pe + 6);
                let optional = pe + 24;
                let optional_size = u16_at(&data, pe + 20);
                let len = u32_at(&data, optional + 56);
                let view = unsafe { mmap(0, len, 7, 0x22, -1, 0) };
                assert_ne!(view as isize, -1, "mmap failed");
                let image = unsafe { core::slice::from_raw_parts_mut(view as *mut u8, len) };
                let headers = u32_at(&data, optional + 60);
                image[..headers].copy_from_slice(&data[..headers]);
                for section in 0..sections {
                    let at = optional + optional_size + section * 40;
                    let rva = u32_at(&data, at + 12);
                    let size = u32_at(&data, at + 16);
                    let offset = u32_at(&data, at + 20);
                    image[rva..rva + size].copy_from_slice(&data[offset..offset + size]);
                }
                Some(Image { base: view, len })
            }

            pub(super) struct Session {
                pub(super) base: usize,
                _serial: MutexGuard<'static, ()>,
            }

            impl Drop for Session {
                fn drop(&mut self) {
                    TEST_IMAGE_BASE.store(0, Ordering::Release);
                }
            }

            pub(super) fn session(prologues: &[(u32, &[u8])]) -> Option<Session> {
                if !host_supported() {
                    eprintln!("host lacks AVX2/FMA/BMI/F16C; skipping");
                    return None;
                }
                let serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
                let Some(image) = IMAGE.get_or_init(load).as_ref() else {
                    eprintln!("retail PE absent; skipping");
                    return None;
                };
                for (rva, bytes) in prologues {
                    let at = *rva as usize;
                    assert!(at + bytes.len() < image.len);
                    let live = unsafe { core::slice::from_raw_parts((image.base + at) as *const u8, bytes.len()) };
                    assert_eq!(live, *bytes, "retail bytes differ at {rva:#x}");
                }
                TEST_IMAGE_BASE.store(image.base, Ordering::Release);
                Some(Session {
                    base: image.base,
                    _serial: serial,
                })
            }

            pub(super) unsafe fn retail<T: Copy>(base: usize, rva: u32) -> T {
                assert_eq!(core::mem::size_of::<T>(), 8);
                unsafe { core::mem::transmute_copy(&(base + rva as usize)) }
            }

            pub(super) struct Global {
                at: usize,
                saved: [u8; 8],
            }

            impl Global {
                pub(super) fn set(base: usize, rva: usize, value: usize) -> Self {
                    let at = base + rva;
                    let saved = unsafe { rd::<[u8; 8]>(at, 0) };
                    unsafe { wr(at, 0, value) };
                    Self { at, saved }
                }
            }

            impl Drop for Global {
                fn drop(&mut self) {
                    unsafe { wr(self.at, 0, self.saved) };
                }
            }

            pub(super) struct Rng(pub(super) u64);

            impl Rng {
                pub(super) fn next(&mut self) -> u64 {
                    self.0 ^= self.0 << 13;
                    self.0 ^= self.0 >> 7;
                    self.0 ^= self.0 << 17;
                    self.0
                }

                pub(super) fn below(&mut self, n: u64) -> u64 {
                    self.next() % n
                }

                pub(super) fn f32(&mut self) -> f32 {
                    const SPECIAL: [u32; 14] = [
                        0x0000_0000,
                        0x8000_0000,
                        0x7fc0_0000,
                        0x7fa1_2345,
                        0xffc0_0001,
                        0xff81_0203,
                        0x7f80_0000,
                        0xff80_0000,
                        0x0000_1234,
                        0x8000_0042,
                        0x0080_0000,
                        0x7f7f_ffff,
                        0x3f80_0000,
                        0xbf80_0000,
                    ];
                    match self.below(8) {
                        0 => f32::from_bits(SPECIAL[self.below(14) as usize]),
                        1 => f32::from_bits(self.next() as u32),
                        _ => (self.below(2_000_001) as f32 - 1_000_000.0) / 250_000.0,
                    }
                }

                pub(super) fn tame(&mut self, wild: bool) -> f32 {
                    if wild && self.below(3) == 0 {
                        self.f32()
                    } else {
                        (self.below(4001) as f32 - 2000.0) / 1000.0
                    }
                }
            }

            pub(super) struct Buf {
                at: usize,
                layout: std::alloc::Layout,
            }

            impl Buf {
                pub(super) fn new(bytes: usize) -> Self {
                    let layout = std::alloc::Layout::from_size_align(bytes.max(16).next_multiple_of(16), 16).unwrap();
                    let at = unsafe { std::alloc::alloc_zeroed(layout) } as usize;
                    assert_ne!(at, 0);
                    Self { at, layout }
                }

                pub(super) fn at(&self) -> usize {
                    self.at
                }

                pub(super) fn len(&self) -> usize {
                    self.layout.size()
                }

                pub(super) fn bytes(&self) -> Vec<u8> {
                    snapshot(self.at, self.layout.size())
                }

                pub(super) fn fill(&self, rng: &mut Rng, wild: bool) {
                    for k in 0..self.len() / 4 {
                        let v = rng.tame(wild);
                        unsafe { wr(self.at, k * 4, v) };
                    }
                }

                pub(super) fn restore(&self, bytes: &[u8]) {
                    unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), self.at as *mut u8, bytes.len()) };
                }
            }

            impl Drop for Buf {
                fn drop(&mut self) {
                    unsafe { std::alloc::dealloc(self.at as *mut u8, self.layout) };
                }
            }

            pub(super) fn snapshot(at: usize, len: usize) -> Vec<u8> {
                unsafe { core::slice::from_raw_parts(at as *const u8, len) }.to_vec()
            }

            pub(super) fn first_diff(a: &[u8], b: &[u8]) -> Option<usize> {
                a.chunks(16).zip(b.chunks(16)).position(|(x, y)| x != y)
            }

            #[test]
            fn cell_bit_matches_retail() {
                let Some(s) = session(&[(RVA_CELL_BIT, &[0x56, 0x48, 0x83, 0xec, 0x20, 0x89, 0xce])]) else {
                    return;
                };
                type F = unsafe extern "win64" fn(u32) -> u64;
                let stock: F = unsafe { retail(s.base, RVA_CELL_BIT) };
                let world = Buf::new(0x68 + 503 * 0xa0 + 0x7690);
                let words = Buf::new(0x8000 * 4);
                let flags = Buf::new(0x104950);
                let mut rng = Rng(0x0bad_cafe_1234_5678);
                for k in 0..0x8000 {
                    unsafe { wr(words.at(), k * 4, rng.next() as u32) };
                }
                for column in 0..503 {
                    unsafe { wr(world.at(), 0x68 + column * 0xa0, words.at() + rng.below(0x2000) as usize * 4) };
                }
                unsafe { wr(world.at(), 0x7688, flags.at()) };
                let _world = Global::set(s.base, CELL_WORLD, world.at());
                let mut sentinel = 0;
                for trial in 0..400_000u32 {
                    let id = match trial % 7 {
                        0 => u32::MAX - rng.below(4) as u32 * 0x1000_0000,
                        1 => rng.next() as u32,
                        _ => rng.below(0x2000 * 16096 / 4) as u32 | (rng.next() as u32 & 0xf000_0000),
                    };
                    if trial % 7 == 0 {
                        unsafe { wr(flags.at(), 0x104948, rng.next() as u32) };
                    }
                    if id & 0x0fff_ffff == 0x0fff_ffff {
                        sentinel += 1;
                    }
                    let a = unsafe { stock(id) } as u8;
                    let b = unsafe { cell_bit(id) };
                    assert_eq!(a, b, "id {id:#x}");
                }
                assert!(sentinel > 1000);
            }

            #[test]
            fn keyed_slot_matches_retail() {
                let Some(s) = session(&[(RVA_KEYED_SLOT, &[0x56, 0xf6, 0x41, 0x46, 0x08, 0x74, 0x70])]) else {
                    return;
                };
                type F = unsafe extern "win64" fn(usize, u32) -> usize;
                let stock: F = unsafe { retail(s.base, RVA_KEYED_SLOT) };
                let pool = Buf::new(0x40);
                let live = Buf::new(0x10000 * 4);
                let mut rng = Rng(0x7777_1111_dead_beef);
                for k in 0..0x10000 {
                    unsafe { wr(live.at(), k * 4, rng.next() as u32 | rng.next() as u32) };
                }
                unsafe {
                    wr(pool.at(), 0, 0x1234_5678_0000usize);
                    wr(pool.at(), 8, 0x9e37_79b9u32);
                    wr(pool.at(), 0x28, live.at());
                    wr(pool.at(), 0x30, 0x0100_0010u32);
                }
                let _pool = Global::set(s.base, SLOT_POOL, pool.at());
                let table = Buf::new(0x50);
                let mut hits = 0;
                for trial in 0..60_000 {
                    let n = match trial % 5 {
                        0 => rng.below(4) as usize,
                        1 => 1 + rng.below(3000) as usize,
                        _ => 1 + rng.below(70) as usize,
                    };
                    let entries = Buf::new(n * 8 + 16);
                    let mut key = rng.below(4) as u32;
                    for k in 0..n {
                        key = key.wrapping_add(rng.below(3) as u32);
                        unsafe {
                            wr(entries.at(), k * 8, key);
                            wr(entries.at(), k * 8 + 4, rng.next() as u16);
                            wr(entries.at(), k * 8 + 6, rng.next() as u16);
                        }
                    }
                    unsafe {
                        wr(table.at(), 0x18, entries.at());
                        wr(table.at(), 0x20, n as u16);
                        wr(table.at(), 0x46, if trial % 11 == 0 { 0xf7u8 } else { 0x08 | rng.next() as u8 });
                    }
                    for _ in 0..16 {
                        let probe = match rng.below(4) {
                            0 => rng.next() as u32,
                            _ => rng.below(u64::from(key) + 3) as u32,
                        };
                        let a = unsafe { stock(table.at(), probe) };
                        let b = unsafe { keyed_slot(table.at(), probe) };
                        assert_eq!(a, b, "trial {trial} n {n} probe {probe}");
                        hits += usize::from(a != 0);
                    }
                }
                assert!(hits > 50_000, "{hits}");
            }

            #[test]
            fn select_triangle_matches_retail_bitwise() {
                let Some(s) = session(&[(RVA_TRI_SELECT, &[0x56, 0x57, 0x48, 0x83, 0xec, 0x68])]) else {
                    return;
                };
                type F = unsafe extern "win64" fn(u32, usize, usize, usize) -> u64;
                let stock: F = unsafe { retail(s.base, RVA_TRI_SELECT) };
                let mut rng = Rng(0x5151_dead_7a7a_0042);
                let mut hits = [0usize; 2];
                for trial in 0..120_000 {
                    let n = rng.below(24) as usize;
                    let wild = trial % 4 == 0;
                    let rows = Buf::new(n * 48 + 48);
                    rows.fill(&mut rng, wild);
                    let point = Buf::new(16);
                    point.fill(&mut rng, wild);
                    let mesh = Buf::new(16);
                    let count = if rng.below(16) == 0 { -(rng.below(3) as i32) } else { n as i32 };
                    unsafe {
                        wr(mesh.at(), 4, count);
                        wr(mesh.at(), 8, rows.at());
                    }
                    let spare = Buf::new(16);
                    let out = match trial % 4 {
                        0 => point.at(),
                        1 if n > 0 => rows.at() + rng.below(3 * n as u64) as usize * 16,
                        _ => spare.at(),
                    };
                    let mode = [0u32, 0, 1, 1, 2, 3, 4, 7, u32::MAX][rng.below(9) as usize];
                    let inputs = (rows.bytes(), point.bytes(), spare.bytes());
                    let want_ret = unsafe { stock(mode, point.at(), mesh.at(), out) } as u32;
                    let want = (rows.bytes(), point.bytes(), spare.bytes());
                    rows.restore(&inputs.0);
                    point.restore(&inputs.1);
                    spare.restore(&inputs.2);
                    let got_ret = unsafe { select_triangle(mode, point.at(), mesh.at(), out) };
                    let got = (rows.bytes(), point.bytes(), spare.bytes());
                    assert_eq!(want_ret, got_ret, "trial {trial} mode {mode} n {n}");
                    assert!(want == got, "trial {trial} mode {mode} n {n}");
                    if want_ret != u32::MAX {
                        hits[(mode & !2) as usize] += 1;
                    }
                }
                assert!(hits.iter().all(|&h| h > 3000), "{hits:?}");
            }

            #[test]
            fn pose_matches_defaults_matches_retail() {
                let Some(s) = session(&[
                    (RVA_POSE_DEFAULTS, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53]),
                    (0x4dacd30, &[0x48, 0x63, 0x81, 0xd8, 0x01, 0, 0]),
                ]) else {
                    return;
                };
                type F = unsafe extern "win64" fn(usize) -> u64;
                let stock: F = unsafe { retail(s.base, RVA_POSE_DEFAULTS) };
                let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
                let mut outcomes = [0usize; 3];
                for trial in 0..60_000 {
                    let groups = rng.below(5) as usize;
                    let sk = skeleton(&mut rng, trial % 5 == 0, groups);
                    let n = sk.bones;
                    let sk_at = sk.skeleton.at();
                    let poses = sk.poses.at();
                    let index = unsafe { rd::<u32>(sk_at, 0x1d8) } as usize;
                    let layout = poses + index * 96 + 0x30;
                    let first_row: usize = unsafe { rd(rd::<usize>(sk_at, 0x18), 0x28) };
                    let noise = 1 + rng.below(3 * n as u64 + 2);
                    let mut done = 0;
                    for b in 0..if groups == 0 { 0 } else { n } {
                        let row = first_row + b * 0x50;
                        if rng.below(2) == 0 {
                            unsafe { wr(row, 0x20, [1.0f32, 1.0, 1.0, rng.tame(true)]) };
                        }
                        if unsafe { rd::<i16>(layout, b * 2) } == -1 {
                            continue;
                        }
                        let entry = poses + done * 48;
                        done += 1;
                        let mut copy: [u32; 12] = unsafe { rd(row, 0) };
                        if rng.below(noise) == 0 {
                            let lane = rng.below(12) as usize;
                            copy[lane] = match rng.below(4) {
                                0 => copy[lane].wrapping_add(1),
                                1 => copy[lane].wrapping_sub(rng.below(3) as u32),
                                2 => rng.f32().to_bits(),
                                _ => copy[lane] ^ 0x0040_0000,
                            };
                        }
                        unsafe { wr(entry, 0, copy) };
                    }
                    let bits = layout + n * 4;
                    let words = [
                        if rng.below(3) == 0 { 1u32 << rng.below(32) } else { 0 },
                        if rng.below(3) == 0 { 1u32 << rng.below(32) } else { 0 },
                    ];
                    unsafe { wr(bits, 0, words) };
                    if rng.below(25) == 0 {
                        unsafe { wr(sk_at, 0x1d4, 0x41u32 + rng.below(3) as u32) };
                    }
                    let want = unsafe { stock(sk_at) } as u8;
                    let got = unsafe { pose_matches_defaults(sk_at) };
                    assert_eq!(want, got, "trial {trial} n {n} groups {groups}");
                    outcomes[want as usize] += 1;
                }
                assert!(outcomes.iter().all(|&o| o > 1000), "{outcomes:?}");
            }

            pub(super) struct Bytes {
                at: usize,
                saved: Vec<u8>,
            }

            impl Bytes {
                pub(super) fn hold(base: usize, rva: usize, len: usize) -> Self {
                    Self {
                        at: base + rva,
                        saved: snapshot(base + rva, len),
                    }
                }
            }

            impl Drop for Bytes {
                fn drop(&mut self) {
                    unsafe { core::ptr::copy_nonoverlapping(self.saved.as_ptr(), self.at as *mut u8, self.saved.len()) };
                }
            }

            pub(super) struct Patch {
                at: usize,
                saved: [u8; 12],
            }

            impl Patch {
                pub(super) fn jump(base: usize, rva: usize, target: usize) -> Self {
                    let at = base + rva;
                    let saved = unsafe { rd::<[u8; 12]>(at, 0) };
                    let mut code = [0u8; 12];
                    code[0] = 0x48;
                    code[1] = 0xb8;
                    code[2..10].copy_from_slice(&(target as u64).to_le_bytes());
                    code[10] = 0xff;
                    code[11] = 0xe0;
                    unsafe { wr(at, 0, code) };
                    Self { at, saved }
                }
            }

            impl Drop for Patch {
                fn drop(&mut self) {
                    unsafe { wr(self.at, 0, self.saved) };
                }
            }

            static ARENA: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
            static ARENA_FAIL: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
            static ARENA_ARGS: Mutex<Vec<[u32; 4]>> = Mutex::new(Vec::new());
            const ARENA_LEN: usize = 0x8000;

            unsafe extern "win64" fn arena_alloc(size: u32, align: u32, a: u32, b: u32) -> usize {
                ARENA_ARGS.lock().unwrap_or_else(|e| e.into_inner()).push([size, align, a, b]);
                if ARENA_FAIL.load(Ordering::Relaxed) {
                    return 0;
                }
                let at = ARENA.load(Ordering::Relaxed);
                unsafe { core::ptr::write_bytes(at as *mut u8, 0xa5, ARENA_LEN) };
                at
            }

            #[test]
            fn pack_lod_records_matches_retail() {
                let Some(s) = session(&[
                    (RVA_LOD_PACK, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53]),
                    (RVA_PACK_ALLOC as u32, &[0x48, 0x83, 0xec, 0x28, 0x4c, 0x89, 0xc0]),
                    (0x4f2b0e0, &[0xc5, 0xf9, 0x6f, 0x05]),
                    (0x4da94d0, &[0x44, 0x89, 0xc0]),
                ]) else {
                    return;
                };
                type F = unsafe extern "win64" fn(usize, usize) -> usize;
                let stock: F = unsafe { retail(s.base, RVA_LOD_PACK) };
                let arena = Buf::new(ARENA_LEN);
                ARENA.store(arena.at(), Ordering::Relaxed);
                let _alloc = Patch::jump(s.base, RVA_PACK_ALLOC, arena_alloc as *const () as usize);
                let _state = Bytes::hold(s.base, LOD_STATE, 0x230);
                let _slots = Bytes::hold(s.base, LOD_WEIGHT_SLOT, 8);
                let _origin = Bytes::hold(s.base, VIEW_ORIGIN, 16);
                let mut rng = Rng(0x0c0f_fee0_dead_d00d);
                let mut paths = [0usize; 5];
                for trial in 0..40_000 {
                    let wild = trial % 6 == 0;
                    let level = 1 + rng.below(6) as u32;
                    unsafe {
                        wr(s.base, LOD_STATE + 4, level);
                        for k in 0..8 {
                            wr(s.base, LOD_STATE + 8 + k * 4, rng.tame(wild) * 40.0);
                            wr(s.base, LOD_WEIGHTS + k * 4, if wild { rng.f32() } else { 0.25 + rng.below(8) as f32 / 4.0 });
                        }
                        wr(s.base, LOD_FIRST, if rng.below(8) == 0 { 6 + rng.below(3) as u32 } else { rng.below(6) as u32 });
                        wr(s.base, LOD_WEIGHT_SLOT, rng.below(8) as u32);
                        wr(s.base, LOD_POSITION_SLOT, rng.below(6) as u32);
                        let lanes = [rng.tame(wild) * 30.0, rng.tame(wild) * 30.0, rng.tame(wild) * 30.0, rng.tame(true)];
                        wr(s.base, VIEW_ORIGIN, lanes);
                    }
                    let n = if rng.below(10) == 0 { 0 } else { 1 + rng.below(40) as usize };
                    let records = Buf::new(n * 0x70 + 16);
                    records.fill(&mut rng, wild);
                    let mut keep = Vec::new();
                    for i in 0..n {
                        let record = records.at() + i * 0x70;
                        let high = Buf::new(16);
                        let low = Buf::new(16);
                        let points = Buf::new(6 * 12 + 16);
                        for k in 0..8 {
                            unsafe {
                                wr(high.at(), k * 2, rng.below(if wild { 65536 } else { 120 }) as u16);
                                wr(low.at(), k * 2, rng.below(if wild { 65536 } else { 120 }) as u16);
                            }
                        }
                        for k in 0..18 {
                            unsafe { wr(points.at(), k * 4, rng.tame(wild) * 60.0) };
                        }
                        let matched = rng.below(6) != 0;
                        unsafe {
                            wr(record, 0x44, if matched || rng.below(2) == 0 { level } else { level + 1 });
                            wr(record, 0x54, if matched || rng.below(2) == 0 { level } else { 0 });
                            wr(record, 0x64, if matched { level - 1 } else { level });
                            wr(record, 0x48, high.at());
                            wr(record, 0x58, low.at());
                            wr(record, 0x68, points.at());
                        }
                        keep.push((high, low, points));
                    }
                    let tags = Buf::new(n * 4 + 4);
                    tags.fill(&mut rng, true);
                    let extra = Buf::new(16);
                    unsafe { wr(extra.at(), 8, tags.at()) };
                    let source = Buf::new(16);
                    unsafe {
                        wr(source.at(), 4, n as u32);
                        wr(source.at(), 8, records.at());
                    }
                    let fail = rng.below(20) == 0;
                    ARENA_FAIL.store(fail, Ordering::Relaxed);
                    ARENA_ARGS.lock().unwrap().clear();
                    let a = unsafe { stock(source.at(), extra.at()) };
                    let want = arena.bytes();
                    let b = unsafe { pack_lod_records(source.at(), extra.at()) };
                    let got = arena.bytes();
                    assert_eq!(a, b, "trial {trial}");
                    assert!(want == got, "trial {trial} n {n} row {:?}", first_diff(&want, &got));
                    let args = ARENA_ARGS.lock().unwrap().clone();
                    assert_eq!(args.len(), 2);
                    assert_eq!(args[0], args[1]);
                    paths[if fail { 0 } else if n == 0 { 1 } else { 2 }] += 1;
                    let first = unsafe { rd::<u32>(s.base, LOD_FIRST) };
                    paths[3 + usize::from(first > 5)] += usize::from(!fail && n > 0);
                }
                assert!(paths.iter().all(|&p| p > 1000), "{paths:?}");
            }

            pub(super) struct Skeleton {
                pub(super) skeleton: Buf,
                pub(super) poses: Buf,
                _aux: Buf,
                _parents: Buf,
                _matrices: Buf,
                _rows: Buf,
                _nodes: Vec<Buf>,
                pub(super) bones: usize,
            }

            pub(super) fn skeleton(rng: &mut Rng, wild: bool, groups: usize) -> Skeleton {
                let n = 1 + rng.below(40) as usize;
                let split = rng.below(n as u64 + 1) as i32;
                let index = n + 2 + rng.below(3) as usize;
                let poses = Buf::new(index * 96 + 0x30 + 4 * n + 64);
                poses.fill(rng, wild);
                let layout = poses.at() + index * 96 + 0x30;
                for b in 0..n {
                    let slot = if rng.below(6) == 0 { -1 } else { rng.below(n as u64) as i16 };
                    let remap = if rng.below(8) == 0 { -1 } else { rng.below(n as u64) as i16 };
                    unsafe {
                        wr(layout, b * 2, slot);
                        wr(layout, 2 * n + b * 2, remap);
                    }
                }
                let parents = Buf::new(2 * n);
                for b in 0..n {
                    let parent = if b == 0 || rng.below(9) == 0 { -1 } else { rng.below(b as u64) as i16 };
                    unsafe { wr(parents.at(), b * 2, parent) };
                }
                let matrices = Buf::new(64 * n);
                matrices.fill(rng, wild);
                let rows = Buf::new(0x50 * n + 0x50);
                rows.fill(rng, wild);
                let aux = Buf::new(0x80);
                let skeleton = Buf::new(0x200);
                let mut nodes = Vec::new();
                let mut left = n;
                unsafe {
                    wr(aux.at(), 0x30, matrices.at());
                    wr(aux.at(), 0x40, parents.at());
                    wr(skeleton.at(), 0, poses.at());
                    wr(skeleton.at(), 0x18, aux.at());
                    wr(skeleton.at(), 0x198, parents.at() + 2 * split as usize);
                    wr(skeleton.at(), 0x1a0, matrices.at() + 64 * split as usize);
                    wr(skeleton.at(), 0x1d0, split);
                    wr(skeleton.at(), 0x1d4, n as u32);
                    wr(skeleton.at(), 0x1d8, index as u32);
                    wr(skeleton.at(), 0x14, groups as u32);
                    let mut bone = 0;
                    for g in 0..groups {
                        let node = if g == 0 { aux.at() } else { nodes.push(Buf::new(0x80)); nodes.last().unwrap().at() };
                        let take = if g + 1 == groups { left } else { rng.below(left as u64 + 1) as usize };
                        left -= take;
                        wr(skeleton.at(), 0x18 + g * 8, node);
                        wr(node, 0x6c, take as u16);
                        wr(node, 0x28, rows.at() + 0x50 * bone);
                        bone += take;
                    }
                }
                Skeleton {
                    skeleton,
                    poses,
                    _aux: aux,
                    _parents: parents,
                    _matrices: matrices,
                    _rows: rows,
                    _nodes: nodes,
                    bones: n,
                }
            }

            #[test]
            fn solve_pose_matches_retail_bitwise() {
                let Some(s) = session(&[(RVA_SOLVE_POSE, &[0x56, 0x57, 0x48, 0x81, 0xec, 0xa8, 0, 0, 0])]) else {
                    return;
                };
                type F = unsafe extern "win64" fn(usize, usize, i32);
                let stock: F = unsafe { retail(s.base, RVA_SOLVE_POSE) };
                let mut rng = Rng(0x2545_f491_4f6c_dd1d);
                let mut paths = [0usize; 4];
                for trial in 0..30_000 {
                    let sk = skeleton(&mut rng, trial % 3 == 0, 1);
                    let original = sk.poses.bytes();
                    for _ in 0..8 {
                        let bone = rng.below(sk.bones as u64) as i32;
                        let a = Buf::new(48);
                        let b = Buf::new(64);
                        unsafe { stock(sk.skeleton.at(), a.at(), bone) };
                        let skew = [0usize, 4, 8, 12][trial % 4];
                        unsafe { solve_pose_entry(sk.skeleton.at(), (b.at() + skew) as *mut [__m128; 3], bone) };
                        let got = snapshot(b.at() + skew, 48);
                        let want = a.bytes();
                        assert!(want == got, "trial {trial} bone {bone} row {:?} {:08x?} {:08x?}", first_diff(&want, &got), want, got);
                        let layout = sk.poses.at() + unsafe { rd::<u32>(sk.skeleton.at(), 0x1d8) } as usize * 96 + 0x30;
                        let slot = unsafe { rd::<i16>(layout, 2 * sk.bones + 2 * bone as usize) };
                        let split = unsafe { rd::<i32>(sk.skeleton.at(), 0x1d0) };
                        let quat_nan = unsafe { rd::<[f32; 4]>(a.at(), 0) }.iter().any(|v| v.is_nan());
                        paths[if slot == -1 { 0 } else if bone >= split { 1 } else { 2 }] += 1;
                        paths[3] += usize::from(quat_nan);
                    }
                    assert_eq!(sk.poses.bytes(), original);
                }
                assert!(paths[..3].iter().all(|&p| p > 5000) && paths[3] > 100, "{paths:?}");
            }

            #[test]
            fn unmapped_run_matches_scalar_scan_at_a_page_end() {
                const PAGE: usize = 4096;
                const SLOTS: usize = 80;
                unsafe extern "C" {
                    fn mprotect(addr: usize, len: usize, prot: i32) -> i32;
                    fn munmap(addr: usize, len: usize) -> i32;
                }
                let pages = unsafe { mmap(0, 2 * PAGE, 3, 0x22, -1, 0) };
                assert_ne!(pages, usize::MAX);
                assert_eq!(unsafe { mprotect(pages + PAGE, PAGE, 0) }, 0);
                let slots = pages + PAGE - 2 * SLOTS;
                let mut rng = Rng(0x7f4a_7c15_9e37_79b9);
                for trial in 0..4_000 {
                    let rarity = [2, 20, 200][trial % 3];
                    let layout: Vec<i16> = (0..SLOTS).map(|_| if rng.below(rarity) == 0 { rng.next() as i16 } else { -1 }).collect();
                    for (i, &slot) in layout.iter().enumerate() {
                        unsafe { wr(slots, 2 * i, slot) };
                    }
                    for start in 0..=SLOTS {
                        let limit = SLOTS - start;
                        let want = layout[start..].iter().take_while(|&&slot| slot == -1).count();
                        assert_eq!(unsafe { unmapped_run(slots + 2 * start, limit) }, want, "trial {trial} start {start}");
                        let short = rng.below(limit as u64 + 1) as usize;
                        assert_eq!(unsafe { unmapped_run(slots + 2 * start, short) }, want.min(short), "trial {trial} start {start} limit {short}");
                    }
                }
                assert_eq!(unsafe { munmap(pages, 2 * PAGE) }, 0);
            }

            #[test]
            fn pose_bones_matches_retail_bitwise() {
                let Some(s) = session(&[
                    (RVA_POSE_BONES, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53]),
                    (RVA_SOLVE_POSE, &[0x56, 0x57, 0x48, 0x81, 0xec, 0xa8, 0, 0, 0]),
                    (0x4da5a50, &[0x4c, 0x8b, 0x41, 0x18, 0x8b, 0x81, 0xd0, 0x01, 0, 0]),
                    (0x4da5a80, &[0x41, 0x0f, 0xb7, 0x40, 0x02]),
                ]) else {
                    return;
                };
                type F = unsafe extern "win64" fn(usize, usize, usize);
                type PoseWriter = unsafe extern "win64" fn(usize, usize, usize, usize);
                let stock: F = unsafe { retail(s.base, RVA_POSE_BONES) };
                let mut rng = Rng(0x0123_4567_89ab_cdef);
                let mut solved = 0usize;
                for trial in 0..20_000 {
                    let groups = rng.below(5) as usize;
                    let sk = skeleton(&mut rng, trial % 3 == 0, groups);
                    let n = sk.bones;
                    let table = Buf::new(256 * 4 + 16);
                    table.fill(&mut rng, trial % 2 == 0);
                    for _ in 0..rng.below(40) {
                        unsafe { wr(table.at(), rng.below(256) as usize * 4, u32::MAX) };
                    }
                    let channels = Buf::new(12 * n + 12);
                    for k in 0..6 * n {
                        let v = rng.below(64) as u16 * 4 | if rng.below(4) == 0 { 0x8000 } else { 0 };
                        unsafe { wr(channels.at(), k * 2, v) };
                    }
                    if trial % 4 == 0 {
                        let layout = sk.poses.at() + unsafe { rd::<u32>(sk.skeleton.at(), 0x1d8) } as usize * 96 + 0x30;
                        let first = rng.below(n as u64 + 1) as usize;
                        for bone in first..(first + 24).min(n) {
                            unsafe { wr(layout, bone * 2, -1i16) };
                        }
                    }
                    let original = sk.poses.bytes();
                    unsafe { stock(sk.skeleton.at(), table.at(), channels.at()) };
                    unsafe { _mm_sfence() };
                    let want = sk.poses.bytes();
                    sk.poses.restore(&original);
                    unsafe { pose_bones(sk.skeleton.at(), table.at(), channels.at()) };
                    let got = sk.poses.bytes();
                    assert!(want == got, "trial {trial} n {n} groups {groups} row {:?}", first_diff(&want, &got));
                    for (arm, write) in [("streamed", write_pose_bones::<true> as PoseWriter), ("cached", write_pose_bones::<false>)] {
                        sk.poses.restore(&original);
                        unsafe { write(sk.skeleton.at(), table.at(), channels.at(), groups) };
                        unsafe { _mm_sfence() };
                        let got = sk.poses.bytes();
                        assert!(want == got, "{arm} trial {trial} n {n} groups {groups} row {:?}", first_diff(&want, &got));
                    }
                    let skew = [4usize, 1, 8][trial % 3];
                    let skewed = Buf::new(original.len() + 16);
                    unsafe {
                        core::ptr::copy_nonoverlapping(original.as_ptr(), (skewed.at() + skew) as *mut u8, original.len());
                        wr(sk.skeleton.at(), 0, skewed.at() + skew);
                    }
                    POSE_RESIDENCY.set(Residency::STREAMING);
                    unsafe { pose_bones(sk.skeleton.at(), table.at(), channels.at()) };
                    assert!(snapshot(skewed.at() + skew, original.len()) == want, "skew {skew} trial {trial} n {n} groups {groups}");
                    solved += usize::from(want != original);
                }
                assert!(solved > 10_000, "{solved}");
            }

            #[test]
            fn pose_bones_without_a_mapped_bone_never_touch_the_local_poses() {
                const PAGE: usize = 4096;
                const POSES_PER_HIDDEN_PAGE: usize = PAGE.div_ceil(96);
                unsafe extern "C" {
                    fn mprotect(addr: usize, len: usize, prot: i32) -> i32;
                    fn munmap(addr: usize, len: usize) -> i32;
                }
                let Some(s) = session(&[(RVA_POSE_BONES, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53])]) else {
                    return;
                };
                type F = unsafe extern "win64" fn(usize, usize, usize);
                let stock: F = unsafe { retail(s.base, RVA_POSE_BONES) };
                let pages = unsafe { mmap(0, 2 * PAGE, 3, 0x22, -1, 0) };
                assert_ne!(pages, usize::MAX);
                unsafe { core::ptr::write_bytes((pages + PAGE) as *mut u8, 0xff, PAGE) };
                assert_eq!(unsafe { mprotect(pages, PAGE, 0) }, 0);
                let null_local_pose = core::ptr::null_mut::<[__m128; 3]>() as usize;
                for (local_pose, members) in [(null_local_pose, 0u16), (pages, 40)] {
                    for groups in 1..=5usize {
                        let skeleton = Buf::new(0x200);
                        let node = Buf::new(0x80);
                        unsafe {
                            wr(skeleton.at(), 0, local_pose);
                            wr(skeleton.at(), 0x14, groups as u32);
                            wr(skeleton.at(), 0x1d8, POSES_PER_HIDDEN_PAGE as u32);
                            wr(node.at(), 0x6c, members);
                            for group in 0..groups {
                                wr(skeleton.at(), 0x18 + group * 8, node.at());
                            }
                        }
                        let before = (skeleton.bytes(), node.bytes());
                        for history in [Residency::UNKNOWN, Residency::STREAMING] {
                            for run in [stock, pose_bones as F] {
                                POSE_RESIDENCY.set(history);
                                unsafe { run(skeleton.at(), 0, 0) };
                                assert!((skeleton.bytes(), node.bytes()) == before, "groups {groups} members {members}");
                                assert!(snapshot(pages + PAGE, PAGE).iter().all(|&byte| byte == 0xff), "groups {groups} members {members}");
                            }
                        }
                    }
                }
                assert_eq!(unsafe { munmap(pages, 2 * PAGE) }, 0);
            }

            fn degrees(rng: &mut Rng, wild: bool) -> u32 {
                let v = match rng.below(5) {
                    0 => (rng.below(9) as f32 - 4.0) * 90.0,
                    1 => (rng.below(9) as f32 - 4.0) * 90.0 + rng.tame(false) * 1e-3,
                    2 => rng.below(1441) as f32 - 720.0,
                    3 if wild => rng.f32(),
                    _ => rng.tame(false) * 180.0,
                };
                v.to_bits()
            }

            #[test]
            fn euler_frame_matches_retail_bitwise() {
                let Some(s) = session(&[(RVA_EULER_FRAME, &[0x48, 0x81, 0xec, 0xb8, 0, 0, 0])]) else {
                    return;
                };
                type F = unsafe extern "win64" fn(usize, usize);
                let stock: F = unsafe { retail(s.base, RVA_EULER_FRAME) };
                let mut rng = Rng(0x5eed_f00d_2468_ace1);
                let base = Buf::new(0x30);
                let source = Buf::new(0x30);
                let want = Buf::new(0x40);
                let got = Buf::new(0x40);
                unsafe { wr(source.at(), 0, base.at()) };
                let mut poles = 0usize;
                for trial in 0..400_000 {
                    let wild = trial % 3 == 0;
                    for k in 1..12 {
                        unsafe { wr(base.at(), k * 4, degrees(&mut rng, wild)) };
                    }
                    for k in 2..12 {
                        unsafe { wr(source.at(), k * 4, degrees(&mut rng, wild)) };
                    }
                    unsafe { stock(source.at(), want.at()) };
                    unsafe { euler_frame(source.at(), got.at()) };
                    let (a, b) = (want.bytes(), got.bytes());
                    assert!(a == b, "trial {trial} row {:?}", first_diff(&a, &b));
                    let (qa, qb) = unsafe { euler_quats(euler_angles(source.at())) };
                    let pole = unsafe { _mm_movemask_ps(swing_angles(qa, qb).1) };
                    poles += usize::from(pole != 0);
                }
                assert!(poles > 1000, "{poles}");
            }

            #[test]
            fn hiz_occluded_matches_retail() {
                let Some(s) = session(&[
                    (RVA_HIZ_TEST, &[0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xec, 0x40, 0x01, 0, 0]),
                    (0x4dd4320, &[0x89, 0xc8, 0x48, 0x8d, 0x15, 0xb7, 0xa2, 0x4b, 0x04, 0x48, 0x8b, 0x04, 0xc2]),
                ]) else {
                    return;
                };
                type F = unsafe extern "win64" fn(usize, usize) -> u64;
                let stock: F = unsafe { retail(s.base, RVA_HIZ_TEST) };
                let _camera = Bytes::hold(s.base, HIZ_CAMERA, 0x40);
                let _scale = Bytes::hold(s.base, HIZ_DEPTH_SCALE, 4);
                let tiles = Buf::new(0x400 * 40 + 0x40);
                let tiles_at = tiles.at().next_multiple_of(32);
                let tile_words = 0x400 * 39 / 4;
                let views = Buf::new(0x1d60);
                unsafe { wr(views.at(), 0x1d50, tiles_at) };
                let _views = Global::set(s.base, HIZ_VIEWS, views.at());
                let boxes = Buf::new(0x20);
                let mut rng = Rng(0x0dd5_1234_9876_fedc);
                let mut results = [0usize; 2];
                let mut behind = 0usize;
                for trial in 0..200_000 {
                    let wild = trial % 5 == 0;
                    if trial % 64 == 0 {
                        let mode = rng.below(3);
                        for k in 0..tile_words {
                            let v = match mode {
                                0 => rng.below(1200) as f32 / 1000.0,
                                1 if rng.below(40) != 0 => 4.0,
                                1 => rng.below(1200) as f32 / 1000.0,
                                _ => 4.0,
                            };
                            unsafe { wr(tiles_at, k * 4, v) };
                        }
                        let camera: [f32; 16] = [8.0, 0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 32.0, 18.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
                        for (k, v) in camera.iter().enumerate() {
                            let jitter = if rng.below(3) == 0 { rng.tame(false) * 0.25 } else { 0.0 };
                            let v = if wild && rng.below(10) == 0 { rng.f32() } else { v + jitter };
                            unsafe { wr(s.base + HIZ_CAMERA, k * 4, v) };
                        }
                        let scale = if wild && rng.below(4) == 0 { rng.f32() } else { 1.0 + rng.tame(false) * 0.25 };
                        unsafe { wr(s.base + HIZ_DEPTH_SCALE, 0, scale) };
                    }
                    let depth = if rng.below(6) == 0 { rng.tame(false) * 3.0 } else { 1.0 + rng.below(20_000) as f32 / 1000.0 };
                    let lo = [rng.tame(false) * 4.0 * depth.abs().max(1.0), rng.tame(false) * 2.0 * depth.abs().max(1.0), depth];
                    let size = [rng.below(4000) as f32 / 1000.0, rng.below(4000) as f32 / 1000.0, rng.below(3000) as f32 / 1000.0];
                    for k in 0..3 {
                        let mut a = lo[k];
                        let mut b = lo[k] + size[k] * if rng.below(10) == 0 { 8.0 } else { 1.0 };
                        if wild && rng.below(6) == 0 {
                            a = rng.f32();
                        }
                        if wild && rng.below(6) == 0 {
                            b = rng.f32();
                        }
                        unsafe { wr(boxes.at(), k * 4, a) };
                        unsafe { wr(boxes.at(), 0x10 + k * 4, b) };
                    }
                    unsafe { wr(boxes.at(), 0xc, rng.f32()) };
                    unsafe { wr(boxes.at(), 0x1c, rng.f32()) };
                    behind += usize::from(depth < 0.5);
                    let want = unsafe { stock(boxes.at(), boxes.at() + 0x10) } as u8;
                    let got = unsafe { hiz_occluded(boxes.at(), boxes.at() + 0x10) };
                    assert_eq!(want, got, "trial {trial}");
                    results[usize::from(got)] += 1;
                }
                assert!(results.iter().all(|&n| n > 20_000) && behind > 10_000, "{results:?} {behind}");
            }

            #[test]
            fn pose_matrices_match_retail_bitwise() {
                let Some(s) = session(&[
                    (RVA_POSE_MATRICES, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xec, 0xf8, 0, 0, 0]),
                    (RVA_BONE_MATRIX as u32, &[0x56, 0x48, 0x81, 0xec, 0x80, 0, 0, 0]),
                    (0x4ec90d0, &[0x56, 0x44, 0x8b, 0x51, 0x14]),
                    (0x4da5a50, &[0x4c, 0x8b, 0x41, 0x18, 0x8b, 0x81, 0xd0, 0x01, 0, 0]),
                ]) else {
                    return;
                };
                type F = unsafe extern "win64" fn(usize);
                let stock: F = unsafe { retail(s.base, RVA_POSE_MATRICES) };
                let mut rng = Rng(0x6a09_e667_f3bc_c909);
                let mut seen = [0usize; 8];
                for trial in 0..40_000 {
                    let groups = 1 + rng.below(4) as usize;
                    let sk = skeleton(&mut rng, trial % 3 == 0, groups);
                    let n = sk.bones;
                    let records = Buf::new(64 * n);
                    records.fill(&mut rng, trial % 3 == 0);
                    let at = sk.skeleton.at();
                    for g in 1..groups {
                        unsafe { wr(rd::<usize>(at, 0x18 + g * 8), 0x30, records.at()) };
                    }
                    let index: u32 = unsafe { rd(at, 0x1d8) };
                    let bits = sk.poses.at() + index as usize * 96 + 0x30 + 4 * n;
                    if rng.below(8) == 0 {
                        let entries = sk.poses.at() + index as usize * 48;
                        for entry in core::iter::once(entries + 0x20).chain((0..n).map(|c| entries + c * 48 + 0x50)) {
                            if rng.below(3) == 0 {
                                let skip = if rng.below(4) == 0 { rng.below(3) as usize } else { 3 };
                                for lane in (0..3).filter(|&l| l != skip) {
                                    unsafe { wr(entry, lane * 4, if rng.below(2) == 0 { 0.0f32 } else { -0.0f32 }) };
                                }
                            }
                        }
                    }
                    let density = rng.below(4);
                    for word in 0..n.div_ceil(32) {
                        unsafe { wr(bits, word * 4, 0u32) };
                    }
                    for b in 0..n {
                        let orphan = b != 0 && unsafe { bone_parent(at, b as i32) } == -1;
                        if !orphan && rng.below(4) < density {
                            unsafe { wr(bits, b / 32 * 4, rd::<u32>(bits, b / 32 * 4) | 1 << (b % 32)) };
                        }
                    }
                    let listed = rng.below(2) == 0;
                    let count = if listed { rng.below(2 * n as u64 + 1) as usize } else { n };
                    let indices = Buf::new(2 * count + 2);
                    for k in 0..count {
                        unsafe { wr(indices.at(), 2 * k, rng.below(n as u64) as u16) };
                    }
                    let mode = if rng.below(5) == 0 { rng.below(3) as u32 * 2 } else { 1 };
                    let relative = rng.below(3) != 0;
                    let zero_first = rng.below(4) == 0;
                    let job = Buf::new(0x30);
                    let outputs = [Buf::new(0x30 * count + 0x40), Buf::new(0x30 * count + 0x40)];
                    for (o, out) in outputs.iter().enumerate() {
                        out.fill(&mut Rng(trial as u64 + 1), false);
                        unsafe {
                            wr(job.at(), 0, at);
                            wr(job.at(), 8, out.at());
                            wr(job.at(), 0x10, mode);
                            wr(job.at(), 0x18, if listed { indices.at() } else { 0 });
                            wr(job.at(), 0x20, count as u16);
                            wr(job.at(), 0x22, u8::from(relative));
                            wr(job.at(), 0x23, u8::from(zero_first));
                            if o == 0 {
                                stock(job.at());
                            } else {
                                pose_matrices(job.at());
                            }
                        }
                    }
                    let want = outputs[0].bytes();
                    let got = outputs[1].bytes();
                    assert!(want == got, "trial {trial} mode {mode} row {:?}", first_diff(&want, &got));
                    seen[usize::from(mode != 1)] += 1;
                    if mode == 1 {
                        for k in 0..count {
                            let bone = if listed { i32::from(unsafe { rd::<u16>(indices.at(), 2 * k) }) } else { k as i32 };
                            let flagged = unsafe { bone_flagged(bits, bone) };
                            seen[2 + usize::from(flagged)] += 1;
                            let group = if relative { unsafe { bone_group(at, bone) }.filter(|&(g, _)| g > 0) } else { None };
                            if let Some((_, offset)) = group {
                                seen[4] += 1;
                                let first = bone - offset;
                                let split: i32 = unsafe { rd(at, 0x1d0) };
                                seen[5] += usize::from(first >= split && unsafe { bone_parent(at, first) } == -1);
                            } else {
                                seen[6 + usize::from(bone >= unsafe { rd::<i32>(at, 0x1d0) })] += 1;
                            }
                        }
                    }
                }
                assert!(seen.iter().all(|&n| n > 500), "{seen:?}");
            }
        }
    }
}
