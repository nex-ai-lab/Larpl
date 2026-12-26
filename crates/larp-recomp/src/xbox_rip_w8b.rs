//! Production Xbox (`scarlett.exe`) rip-out Wave 8b (Top-400 newly harvested hotspots).

#[derive(Debug, Clone, Copy)]
pub struct W8bSpec {
    pub rva: u32,
    pub func_key: &'static str,
    pub group: &'static str,
    pub name: &'static str,
    pub func_ptr: usize,
    pub needs_image_base: bool,
    /// One of: "void", "u8", "u16", "u32", "u64", "f32", "f64", "xmm128"
    pub return_abi: &'static str,
}

/// Wave 8b registry of bit-exact retail replacements; empty off x86_64.
pub fn raw_entries() -> &'static [W8bSpec] {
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
    use super::W8bSpec;
    use core::arch::x86_64::*;
    use core::mem::transmute;
    use core::ptr::{read_unaligned, write_unaligned};
    use std::sync::LazyLock;

    const LIVE: &str = "wave8b_live";

    const RVA_FDN_REVERB_SVF: u32 = 0x5337180;
    const RVA_TRANSFORM_PN64: u32 = 0x55d2700;
    const RVA_BVH_NEXT_HIT: u32 = 0x4e38fb0;
    const RVA_CURVE_EVAL_GROUP: u32 = 0x4e4be50;

    // Retail helper RVAs
    const RVA_PN64_DEVIRT_COUNT: usize = 0x4f73280;
    const RVA_BVH_SHAPE_TEST: usize = 0x4e39140;
    const RVA_BVH_STACK_GROW: usize = 0x2aea220;
    const RVA_CURVE_MODE0: usize = 0x3aff0;
    const RVA_CURVE_MODE3: usize = 0x4ad1390;

    #[cfg(test)]
    pub(super) static TEST_IMAGE_BASE: core::sync::atomic::AtomicUsize =
        core::sync::atomic::AtomicUsize::new(0);

    #[inline(always)]
    fn image_base() -> usize {
        #[cfg(test)]
        {
            let base = TEST_IMAGE_BASE.load(core::sync::atomic::Ordering::Acquire);
            if base != 0 {
                return base;
            }
        }
        crate::xbox_rip::image_base()
    }

    #[inline(always)]
    unsafe fn rd<T: Copy>(base: usize, off: usize) -> T {
        unsafe { read_unaligned(base.wrapping_add(off) as *const T) }
    }

    #[inline(always)]
    unsafe fn wr<T: Copy>(base: usize, off: usize, val: T) {
        unsafe { write_unaligned(base.wrapping_add(off) as *mut T, val) }
    }

    #[inline(always)]
    fn disjoint(a: usize, a_len: usize, b: usize, b_len: usize) -> bool {
        let (Some(ae), Some(be)) = (a.checked_add(a_len), b.checked_add(b_len)) else {
            return false;
        };
        ae <= b || be <= a
    }

    // -------------------------------------------------------------------------
    // 1. 0x5337180: 16-frame 4-channel FDN reverb + 12x 4x-oversampled SVF bank
    //    256-bit AVX2 allpasses/taps + 3-way interleaved YMM SVF chains.
    // -------------------------------------------------------------------------

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_i16x8_as_f32x8(ptr: *const i16) -> __m256 {
        unsafe {
            let raw = _mm_loadu_si128(ptr as *const __m128i);
            _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(raw))
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn pack_f32x8_to_i16x8(v: __m256, scale32768: __m256) -> __m128i {
        let i = _mm256_cvttps_epi32(_mm256_mul_ps(v, scale32768));
        let lo = _mm256_castsi256_si128(i);
        let hi = _mm256_extracti128_si256::<1>(i);
        _mm_packs_epi32(lo, hi)
    }

    #[inline(always)]
    fn ring_advance(idx: i32, len: i32) -> i32 {
        if idx.wrapping_sub(len) >= -1 {
            0
        } else {
            idx.wrapping_add(1)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn bcast_f32x4_to_256(ptr: *const f32) -> __m256 {
        unsafe {
            let v = _mm_loadu_ps(ptr);
            _mm256_set_m128(v, v)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn svf_triad_step(
        x_lo: [__m256; 3],
        x_hi: [__m256; 3],
        damp: [__m256; 3],
        freq: [__m256; 3],
        lp: &mut [__m256; 3],
        hp_out: &mut [__m256; 3],
        bp: &mut [__m256; 3],
    ) -> ([__m256; 3], [__m256; 3]) {
        let mut l0 = lp[0];
        let mut l1 = lp[1];
        let mut l2 = lp[2];
        let mut b0 = bp[0];
        let mut b1 = bp[1];
        let mut b2 = bp[2];

        for _ in 0..4 {
            l0 = _mm256_fmadd_ps(freq[0], b0, l0);
            l1 = _mm256_fmadd_ps(freq[1], b1, l1);
            l2 = _mm256_fmadd_ps(freq[2], b2, l2);
            let h0 = _mm256_fmadd_ps(damp[0], b0, _mm256_sub_ps(x_lo[0], l0));
            let h1 = _mm256_fmadd_ps(damp[1], b1, _mm256_sub_ps(x_lo[1], l1));
            let h2 = _mm256_fmadd_ps(damp[2], b2, _mm256_sub_ps(x_lo[2], l2));
            b0 = _mm256_fmadd_ps(h0, freq[0], b0);
            b1 = _mm256_fmadd_ps(h1, freq[1], b1);
            b2 = _mm256_fmadd_ps(h2, freq[2], b2);
        }
        let out_lo = [l0, l1, l2];

        let mut h0 = _mm256_setzero_ps();
        let mut h1 = _mm256_setzero_ps();
        let mut h2 = _mm256_setzero_ps();
        for _ in 0..4 {
            l0 = _mm256_fmadd_ps(freq[0], b0, l0);
            l1 = _mm256_fmadd_ps(freq[1], b1, l1);
            l2 = _mm256_fmadd_ps(freq[2], b2, l2);
            h0 = _mm256_fmadd_ps(damp[0], b0, _mm256_sub_ps(x_hi[0], l0));
            h1 = _mm256_fmadd_ps(damp[1], b1, _mm256_sub_ps(x_hi[1], l1));
            h2 = _mm256_fmadd_ps(damp[2], b2, _mm256_sub_ps(x_hi[2], l2));
            b0 = _mm256_fmadd_ps(h0, freq[0], b0);
            b1 = _mm256_fmadd_ps(h1, freq[1], b1);
            b2 = _mm256_fmadd_ps(h2, freq[2], b2);
        }
        let out_hi = [l0, l1, l2];

        *lp = [l0, l1, l2];
        *hp_out = [h0, h1, h2];
        *bp = [b0, b1, b2];
        (out_lo, out_hi)
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe extern "win64" fn fdn_reverb_svf_16(
        state: *mut u8,
        mut input: *const f32,
        mut output: *mut f32,
    ) {
        unsafe {
            let inv32768 = _mm256_set1_ps(f32::from_bits(0x3800_0000));
            let scale32768 = _mm256_set1_ps(f32::from_bits(0x4700_0000));
            let base = state as usize;

            if !disjoint(base, 0x700, output as usize, 512)
                || !disjoint(base, 0x700, input as usize, 512)
            {
                fdn_reverb_svf_16_unhoisted(state, input, output);
                return;
            }

            let g20 = bcast_f32x4_to_256(state.add(0x20) as *const f32);
            let g30 = bcast_f32x4_to_256(state.add(0x30) as *const f32);

            let mut ap_fb = [_mm256_setzero_ps(); 4];
            let mut ap_sc = [_mm256_setzero_ps(); 4];
            let mut ap_buf = [core::ptr::null_mut::<i16>(); 4];
            let mut ap_idx = [0i32; 4];
            let mut ap_len = [0i32; 4];
            for i in 0..4 {
                let off = 0x640 + i * 0x30;
                ap_fb[i] = bcast_f32x4_to_256(state.add(off) as *const f32);
                ap_sc[i] = _mm256_mul_ps(inv32768, bcast_f32x4_to_256(state.add(off + 0x10) as *const f32));
                ap_buf[i] = rd::<*mut i16>(base, off + 0x20);
                ap_idx[i] = rd::<i32>(base, off + 0x28);
                ap_len[i] = rd::<i32>(base, off + 0x2c);
            }

            let mut tap_sc = [[_mm256_setzero_ps(); 6]; 3];
            let mut tap_buf = [[core::ptr::null_mut::<i16>(); 6]; 3];
            let mut tap_idx = [[0i32; 6]; 3];
            let mut tap_len = [[0i32; 6]; 3];
            for b in 0..3 {
                let bank_off = 0x400 + b * 0xc0;
                for k in 0..6 {
                    let off = bank_off + k * 0x20;
                    tap_sc[b][k] = _mm256_mul_ps(inv32768, bcast_f32x4_to_256(state.add(off) as *const f32));
                    tap_buf[b][k] = rd::<*mut i16>(base, off + 0x10);
                    tap_idx[b][k] = rd::<i32>(base, off + 0x18);
                    tap_len[b][k] = rd::<i32>(base, off + 0x1c);
                }
            }

            let mut svf_damp = [[_mm256_setzero_ps(); 3]; 2];
            let mut svf_freq = [[_mm256_setzero_ps(); 3]; 2];
            let mut svf_lp = [[_mm256_setzero_ps(); 3]; 2];
            let mut svf_hp = [[_mm256_setzero_ps(); 3]; 2];
            let mut svf_bp = [[_mm256_setzero_ps(); 3]; 2];
            for g in 0..2 {
                for j in 0..3 {
                    let k = g * 3 + j;
                    let a = state.add(0x40 + k * 0x50) as *const f32;
                    let b = state.add(0x220 + k * 0x50) as *const f32;
                    svf_damp[g][j] = _mm256_set_m128(_mm_loadu_ps(b), _mm_loadu_ps(a));
                    svf_freq[g][j] = _mm256_set_m128(_mm_loadu_ps(b.add(4)), _mm_loadu_ps(a.add(4)));
                    svf_lp[g][j] = _mm256_set_m128(_mm_loadu_ps(b.add(8)), _mm_loadu_ps(a.add(8)));
                    svf_hp[g][j] = _mm256_set_m128(_mm_loadu_ps(b.add(12)), _mm_loadu_ps(a.add(12)));
                    svf_bp[g][j] = _mm256_set_m128(_mm_loadu_ps(b.add(16)), _mm_loadu_ps(a.add(16)));
                }
            }

            for _ in 0..16 {
                let mut x = _mm256_loadu_ps(input);
                input = input.add(8);

                for i in 0..4 {
                    let slot = ap_buf[i].offset((ap_idx[i] as isize) << 3);
                    let d = _mm256_mul_ps(ap_sc[i], load_i16x8_as_f32x8(slot));
                    let v = _mm256_fnmadd_ps(x, ap_fb[i], d);
                    let w = _mm256_fmadd_ps(v, ap_fb[i], x);
                    _mm_storeu_si128(slot as *mut __m128i, pack_f32x8_to_i16x8(w, scale32768));
                    ap_idx[i] = ring_advance(ap_idx[i], ap_len[i]);
                    x = v;
                }

                let d00 = load_i16x8_as_f32x8(tap_buf[0][0].offset((tap_idx[0][0] as isize) << 3));
                let mut s0 = _mm256_fmadd_ps(d00, tap_sc[0][0], x);
                let d10 = load_i16x8_as_f32x8(tap_buf[1][0].offset((tap_idx[1][0] as isize) << 3));
                let mut s1 = _mm256_mul_ps(tap_sc[1][0], d10);
                let d20 = load_i16x8_as_f32x8(tap_buf[2][0].offset((tap_idx[2][0] as isize) << 3));
                let mut s2 = _mm256_mul_ps(tap_sc[2][0], d20);

                for k in 1..6 {
                    let d0 = load_i16x8_as_f32x8(tap_buf[0][k].offset((tap_idx[0][k] as isize) << 3));
                    s0 = _mm256_fmadd_ps(d0, tap_sc[0][k], s0);
                    let d1 = load_i16x8_as_f32x8(tap_buf[1][k].offset((tap_idx[1][k] as isize) << 3));
                    s1 = _mm256_fmadd_ps(d1, tap_sc[1][k], s1);
                    let d2 = load_i16x8_as_f32x8(tap_buf[2][k].offset((tap_idx[2][k] as isize) << 3));
                    s2 = _mm256_fmadd_ps(d2, tap_sc[2][k], s2);
                }

                let fb0 = pack_f32x8_to_i16x8(_mm256_add_ps(s2, _mm256_add_ps(s1, x)), scale32768);
                let fb1 = pack_f32x8_to_i16x8(_mm256_add_ps(s2, s0), scale32768);
                let fb2 = pack_f32x8_to_i16x8(_mm256_add_ps(s0, s1), scale32768);

                let mut out = _mm256_setzero_ps();
                for g in 0..2 {
                    let mut f0_arr = [_mm256_setzero_ps(); 3];
                    let mut x_lo = [_mm256_setzero_ps(); 3];
                    let mut x_hi = [_mm256_setzero_ps(); 3];
                    for j in 0..3 {
                        let k = g * 3 + j;
                        let slot0 = tap_buf[0][k].offset((tap_idx[0][k] as isize) << 3);
                        let raw0 = _mm_loadu_si128(slot0 as *const __m128i);
                        _mm_storeu_si128(slot0 as *mut __m128i, fb0);
                        tap_idx[0][k] = ring_advance(tap_idx[0][k], tap_len[0][k]);

                        let slot1 = tap_buf[1][k].offset((tap_idx[1][k] as isize) << 3);
                        let raw1 = _mm_loadu_si128(slot1 as *const __m128i);
                        _mm_storeu_si128(slot1 as *mut __m128i, fb1);
                        tap_idx[1][k] = ring_advance(tap_idx[1][k], tap_len[1][k]);

                        let slot2 = tap_buf[2][k].offset((tap_idx[2][k] as isize) << 3);
                        let raw2 = _mm_loadu_si128(slot2 as *const __m128i);
                        _mm_storeu_si128(slot2 as *mut __m128i, fb2);
                        tap_idx[2][k] = ring_advance(tap_idx[2][k], tap_len[2][k]);

                        f0_arr[j] = _mm256_mul_ps(tap_sc[0][k], _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(raw0)));
                        let f1 = _mm256_mul_ps(tap_sc[1][k], _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(raw1)));
                        let f2 = _mm256_mul_ps(tap_sc[2][k], _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(raw2)));
                        x_lo[j] = _mm256_permute2f128_ps::<0x20>(f1, f2);
                        x_hi[j] = _mm256_permute2f128_ps::<0x31>(f1, f2);
                    }

                    let (out_lo, out_hi) = svf_triad_step(
                        x_lo,
                        x_hi,
                        svf_damp[g],
                        svf_freq[g],
                        &mut svf_lp[g],
                        &mut svf_hp[g],
                        &mut svf_bp[g],
                    );

                    for j in 0..3 {
                        let svf_a = _mm256_permute2f128_ps::<0x20>(out_lo[j], out_hi[j]);
                        let svf_b = _mm256_permute2f128_ps::<0x31>(out_lo[j], out_hi[j]);
                        let t = _mm256_fmadd_ps(svf_a, g20, _mm256_add_ps(f0_arr[j], out));
                        out = _mm256_fmadd_ps(svf_b, g30, t);
                    }
                }

                _mm256_storeu_ps(output, out);
                output = output.add(8);
            }

            for i in 0..4 {
                wr::<i32>(base, 0x640 + i * 0x30 + 0x28, ap_idx[i]);
            }
            for b in 0..3 {
                let bank_off = 0x400 + b * 0xc0;
                for k in 0..6 {
                    wr::<i32>(base, bank_off + k * 0x20 + 0x18, tap_idx[b][k]);
                }
            }
            for g in 0..2 {
                for j in 0..3 {
                    let k = g * 3 + j;
                    let a = state.add(0x40 + k * 0x50) as *mut f32;
                    let b = state.add(0x220 + k * 0x50) as *mut f32;
                    _mm_storeu_ps(a.add(8), _mm256_castps256_ps128(svf_lp[g][j]));
                    _mm_storeu_ps(b.add(8), _mm256_extractf128_ps::<1>(svf_lp[g][j]));
                    _mm_storeu_ps(a.add(12), _mm256_castps256_ps128(svf_hp[g][j]));
                    _mm_storeu_ps(b.add(12), _mm256_extractf128_ps::<1>(svf_hp[g][j]));
                    _mm_storeu_ps(a.add(16), _mm256_castps256_ps128(svf_bp[g][j]));
                    _mm_storeu_ps(b.add(16), _mm256_extractf128_ps::<1>(svf_bp[g][j]));
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    unsafe extern "win64" fn fdn_reverb_svf_16_unhoisted(
        state: *mut u8,
        mut input: *const f32,
        mut output: *mut f32,
    ) {
        unsafe {
            let inv32768 = _mm256_set1_ps(f32::from_bits(0x3800_0000));
            let scale32768 = _mm256_set1_ps(f32::from_bits(0x4700_0000));
            let base = state as usize;
            for _ in 0..16 {
                let mut x = _mm256_loadu_ps(input);
                input = input.add(8);
                for i in 0..4 {
                    let off = 0x640 + i * 0x30;
                    let fb = bcast_f32x4_to_256(state.add(off) as *const f32);
                    let sc = _mm256_mul_ps(inv32768, bcast_f32x4_to_256(state.add(off + 0x10) as *const f32));
                    let buf = rd::<*mut i16>(base, off + 0x20);
                    let idx = rd::<i32>(base, off + 0x28);
                    let len = rd::<i32>(base, off + 0x2c);
                    let slot = buf.offset((idx as isize) << 3);
                    let d = _mm256_mul_ps(sc, load_i16x8_as_f32x8(slot));
                    let v = _mm256_fnmadd_ps(x, fb, d);
                    let w = _mm256_fmadd_ps(v, fb, x);
                    _mm_storeu_si128(slot as *mut __m128i, pack_f32x8_to_i16x8(w, scale32768));
                    wr::<i32>(base, off + 0x28, ring_advance(idx, len));
                    x = v;
                }
                let mut s = [_mm256_setzero_ps(); 3];
                for k in 0..6 {
                    for b in 0..3 {
                        let off = 0x400 + b * 0xc0 + k * 0x20;
                        let sc = _mm256_mul_ps(inv32768, bcast_f32x4_to_256(state.add(off) as *const f32));
                        let buf = rd::<*mut i16>(base, off + 0x10);
                        let idx = rd::<i32>(base, off + 0x18);
                        let d = load_i16x8_as_f32x8(buf.offset((idx as isize) << 3));
                        if k == 0 {
                            s[b] = if b == 0 { _mm256_fmadd_ps(d, sc, x) } else { _mm256_mul_ps(sc, d) };
                        } else {
                            s[b] = _mm256_fmadd_ps(d, sc, s[b]);
                        }
                    }
                }
                let fb0 = pack_f32x8_to_i16x8(_mm256_add_ps(s[2], _mm256_add_ps(s[1], x)), scale32768);
                let fb1 = pack_f32x8_to_i16x8(_mm256_add_ps(s[2], s[0]), scale32768);
                let fb2 = pack_f32x8_to_i16x8(_mm256_add_ps(s[0], s[1]), scale32768);
                let mut out = _mm256_setzero_ps();
                for k in 0..6 {
                    let fbs = [fb0, fb1, fb2];
                    let mut raw = [_mm_setzero_si128(); 3];
                    let mut scs = [_mm256_setzero_ps(); 3];
                    for b in 0..3 {
                        let off = 0x400 + b * 0xc0 + k * 0x20;
                        scs[b] = _mm256_mul_ps(inv32768, bcast_f32x4_to_256(state.add(off) as *const f32));
                        let buf = rd::<*mut i16>(base, off + 0x10);
                        let idx = rd::<i32>(base, off + 0x18);
                        let len = rd::<i32>(base, off + 0x1c);
                        let slot = buf.offset((idx as isize) << 3);
                        raw[b] = _mm_loadu_si128(slot as *const __m128i);
                        _mm_storeu_si128(slot as *mut __m128i, fbs[b]);
                        wr::<i32>(base, off + 0x18, ring_advance(idx, len));
                    }
                    let f0 = _mm256_mul_ps(scs[0], _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(raw[0])));
                    let f1 = _mm256_mul_ps(scs[1], _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(raw[1])));
                    let f2 = _mm256_mul_ps(scs[2], _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(raw[2])));
                    let a = state.add(0x40 + k * 0x50) as *mut f32;
                    let b = state.add(0x220 + k * 0x50) as *mut f32;
                    let damp = _mm256_set_m128(_mm_loadu_ps(b), _mm_loadu_ps(a));
                    let freq = _mm256_set_m128(_mm_loadu_ps(b.add(4)), _mm_loadu_ps(a.add(4)));
                    let mut lp = _mm256_set_m128(_mm_loadu_ps(b.add(8)), _mm_loadu_ps(a.add(8)));
                    let mut bp = _mm256_set_m128(_mm_loadu_ps(b.add(16)), _mm_loadu_ps(a.add(16)));
                    let x_lo = _mm256_permute2f128_ps::<0x20>(f1, f2);
                    let x_hi = _mm256_permute2f128_ps::<0x31>(f1, f2);
                    for _ in 0..4 {
                        lp = _mm256_fmadd_ps(freq, bp, lp);
                        let hp = _mm256_fmadd_ps(damp, bp, _mm256_sub_ps(x_lo, lp));
                        bp = _mm256_fmadd_ps(hp, freq, bp);
                    }
                    let out_lo_ab = lp;
                    let mut hp_last = _mm256_setzero_ps();
                    for _ in 0..4 {
                        lp = _mm256_fmadd_ps(freq, bp, lp);
                        hp_last = _mm256_fmadd_ps(damp, bp, _mm256_sub_ps(x_hi, lp));
                        bp = _mm256_fmadd_ps(hp_last, freq, bp);
                    }
                    let out_hi_ab = lp;
                    _mm_storeu_ps(a.add(8), _mm256_castps256_ps128(lp));
                    _mm_storeu_ps(b.add(8), _mm256_extractf128_ps::<1>(lp));
                    _mm_storeu_ps(a.add(12), _mm256_castps256_ps128(hp_last));
                    _mm_storeu_ps(b.add(12), _mm256_extractf128_ps::<1>(hp_last));
                    _mm_storeu_ps(a.add(16), _mm256_castps256_ps128(bp));
                    _mm_storeu_ps(b.add(16), _mm256_extractf128_ps::<1>(bp));
                    let svf_a = _mm256_permute2f128_ps::<0x20>(out_lo_ab, out_hi_ab);
                    let svf_b = _mm256_permute2f128_ps::<0x31>(out_lo_ab, out_hi_ab);
                    let g20 = bcast_f32x4_to_256(state.add(0x20) as *const f32);
                    let g30 = bcast_f32x4_to_256(state.add(0x30) as *const f32);
                    out = _mm256_fmadd_ps(svf_b, g30, _mm256_fmadd_ps(svf_a, g20, _mm256_add_ps(f0, out)));
                }
                _mm256_storeu_ps(output, out);
                output = output.add(8);
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2. 0x55d2700: Transform array of 64-byte (v0, v1, v2) structs by 4x4 matrix
    // -------------------------------------------------------------------------

    #[cold]
    #[inline(never)]
    unsafe extern "win64" fn call_pn64_vfn(vfn: usize, obj: *mut u8, mtx: *const f32) -> i32 {
        unsafe {
            let f: unsafe extern "win64" fn(*mut u8, *const f32) -> i32 = transmute(vfn);
            f(obj, mtx)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe extern "win64" fn transform_points_normals_64(obj: *mut u8, mtx: *const f32) {
        unsafe {
            let vtable = rd::<usize>(obj as usize, 0);
            let vfn = rd::<usize>(vtable, 0x10);
            let n: i32 = if vfn == image_base().wrapping_add(RVA_PN64_DEVIRT_COUNT) {
                let sub = rd::<usize>(obj as usize, 0x68);
                rd::<i32>(sub, 0x14)
            } else {
                call_pn64_vfn(vfn, obj, mtx)
            };
            if n <= 0 {
                return;
            }
            let count = n as usize;
            let bytes = count << 6;
            let arr = rd::<usize>(obj as usize, 0x28);
            if !disjoint(arr, bytes, mtx as usize, 0x40)
                || !disjoint(arr, bytes, (obj as usize).wrapping_add(0x28), 8)
            {
                transform_points_normals_64_aliased(obj, mtx, count);
                return;
            }

            let m0 = _mm_loadu_ps(mtx);
            let m1 = _mm_loadu_ps(mtx.add(4));
            let m2 = _mm_loadu_ps(mtx.add(8));
            let m3 = _mm_loadu_ps(mtx.add(12));
            let m0_2 = _mm256_set_m128(m0, m0);
            let m1_2 = _mm256_set_m128(m1, m1);
            let m2_2 = _mm256_set_m128(m2, m2);
            let m3_2 = _mm256_set_m128(m3, m3);

            let mut p = arr as *mut f32;
            let mut rem = count;

            while rem >= 2 {
                let a01 = _mm256_loadu_ps(p);
                let ax = _mm256_permute_ps::<0x00>(a01);
                let ay = _mm256_permute_ps::<0x55>(a01);
                let az = _mm256_permute_ps::<0xaa>(a01);
                let r0 = _mm256_fmadd_ps(az, m2_2, _mm256_fmadd_ps(ay, m1_2, _mm256_fmadd_ps(ax, m0_2, m3_2)));
                _mm256_storeu_ps(p, _mm256_blend_ps::<0x88>(r0, a01));

                let p1 = p.add(16);
                let b01 = _mm256_loadu_ps(p1);
                let bx = _mm256_permute_ps::<0x00>(b01);
                let by = _mm256_permute_ps::<0x55>(b01);
                let bz = _mm256_permute_ps::<0xaa>(b01);
                let r1 = _mm256_fmadd_ps(bz, m2_2, _mm256_fmadd_ps(by, m1_2, _mm256_fmadd_ps(bx, m0_2, m3_2)));
                _mm256_storeu_ps(p1, _mm256_blend_ps::<0x88>(r1, b01));

                let n0 = _mm_loadu_ps(p.add(8));
                let n1 = _mm_loadu_ps(p1.add(8));
                let n01 = _mm256_set_m128(n1, n0);
                let nx = _mm256_permute_ps::<0x00>(n01);
                let ny = _mm256_permute_ps::<0x55>(n01);
                let nz = _mm256_permute_ps::<0xaa>(n01);
                let rn = _mm256_fmadd_ps(nz, m2_2, _mm256_fmadd_ps(ny, m1_2, _mm256_mul_ps(nx, m0_2)));
                let rn0 = _mm256_castps256_ps128(rn);
                let rn1 = _mm256_extractf128_ps::<1>(rn);
                _mm_storel_pd(p.add(8) as *mut f64, _mm_castps_pd(rn0));
                *(p.add(10) as *mut i32) = _mm_extract_ps::<2>(rn0);
                _mm_storel_pd(p1.add(8) as *mut f64, _mm_castps_pd(rn1));
                *(p1.add(10) as *mut i32) = _mm_extract_ps::<2>(rn1);

                p = p.add(32);
                rem -= 2;
            }

            if rem != 0 {
                let a01 = _mm256_loadu_ps(p);
                let ax = _mm256_permute_ps::<0x00>(a01);
                let ay = _mm256_permute_ps::<0x55>(a01);
                let az = _mm256_permute_ps::<0xaa>(a01);
                let r0 = _mm256_fmadd_ps(az, m2_2, _mm256_fmadd_ps(ay, m1_2, _mm256_fmadd_ps(ax, m0_2, m3_2)));
                _mm256_storeu_ps(p, _mm256_blend_ps::<0x88>(r0, a01));

                let n0 = _mm_loadu_ps(p.add(8));
                let nx = _mm_permute_ps::<0x00>(n0);
                let ny = _mm_permute_ps::<0x55>(n0);
                let nz = _mm_permute_ps::<0xaa>(n0);
                let rn0 = _mm_fmadd_ps(nz, m2, _mm_fmadd_ps(ny, m1, _mm_mul_ps(nx, m0)));
                _mm_storel_pd(p.add(8) as *mut f64, _mm_castps_pd(rn0));
                *(p.add(10) as *mut i32) = _mm_extract_ps::<2>(rn0);
            }
        }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    unsafe extern "win64" fn transform_points_normals_64_aliased(
        obj: *mut u8,
        mtx: *const f32,
        count: usize,
    ) {
        unsafe {
            for i in 0..count {
                let off = i << 6;
                for v_off in [0usize, 0x10usize] {
                    let p = (rd::<usize>(obj as usize, 0x28).wrapping_add(off).wrapping_add(v_off)) as *mut f32;
                    let m0 = _mm_loadu_ps(mtx);
                    let m1 = _mm_loadu_ps(mtx.add(4));
                    let m2 = _mm_loadu_ps(mtx.add(8));
                    let m3 = _mm_loadu_ps(mtx.add(12));
                    let v = _mm_loadu_ps(p);
                    let r = _mm_fmadd_ps(
                        _mm_broadcast_ss(&*p.add(2)),
                        m2,
                        _mm_fmadd_ps(_mm_broadcast_ss(&*p.add(1)), m1, _mm_fmadd_ps(_mm_broadcast_ss(&*p), m0, m3)),
                    );
                    _mm_storeu_ps(p, _mm_blend_ps::<0x8>(r, v));
                }
                let p = (rd::<usize>(obj as usize, 0x28).wrapping_add(off).wrapping_add(0x20)) as *mut f32;
                let m0 = _mm_loadu_ps(mtx);
                let m1 = _mm_loadu_ps(mtx.add(4));
                let m2 = _mm_loadu_ps(mtx.add(8));
                let r = _mm_fmadd_ps(
                    _mm_broadcast_ss(&*p.add(2)),
                    m2,
                    _mm_fmadd_ps(_mm_broadcast_ss(&*p.add(1)), m1, _mm_mul_ps(_mm_broadcast_ss(&*p), m0)),
                );
                _mm_storel_pd(p as *mut f64, _mm_castps_pd(r));
                *(p.add(2) as *mut i32) = _mm_extract_ps::<2>(r);
            }
        }
    }

    // -------------------------------------------------------------------------
    // 3. 0x4e38fb0: BVH next-hit iterator with loop-hoisted inline shape tests
    // -------------------------------------------------------------------------

    #[inline]
    unsafe fn bvh_push_children(
        iter: usize,
        node: usize,
        arr: &mut *mut usize,
        len: &mut u32,
        cap: &mut u32,
    ) {
        unsafe {
            let left = rd::<usize>(node, 0x30);
            let right = rd::<usize>(node, 0x38);
            if *len == *cap {
                bvh_grow(iter, arr, len, cap);
                let new_len = *len;
                *len = new_len.wrapping_add(1);
                wr::<u32>(iter, 0x94, *len);
                if !(*arr).is_null() {
                    *(*arr).add(new_len as usize) = left;
                }
            } else {
                let idx = *len;
                *(*arr).add(idx as usize) = left;
                *len = idx.wrapping_add(1);
            }
            if *len == *cap {
                bvh_grow(iter, arr, len, cap);
                *arr = rd::<*mut usize>(iter, 0x98);
            }
            let idx2 = *len;
            *len = idx2.wrapping_add(1);
            if !(*arr).is_null() {
                *(*arr).add(idx2 as usize) = right;
            }
        }
    }

    #[cold]
    #[inline(never)]
    unsafe extern "win64" fn bvh_grow(
        iter: usize,
        arr: *mut *mut usize,
        len: *mut u32,
        cap: *mut u32,
    ) {
        unsafe {
            let cur = *len;
            wr::<u32>(iter, 0x94, cur);
            let half = cur >> 1;
            let delta = if cur >= 2 { half } else { 1 };
            let grow: unsafe extern "win64" fn(usize, u32) =
                transmute(image_base().wrapping_add(RVA_BVH_STACK_GROW));
            grow(iter.wrapping_add(0x90), cur.wrapping_add(delta));
            *len = rd::<u32>(iter, 0x94);
            *cap = rd::<u32>(iter, 0x90);
            *arr = rd::<*mut usize>(iter, 0x98);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe extern "win64" fn bvh_next_hit(iter_ptr: *mut u8) -> usize {
        unsafe {
            let iter = iter_ptr as usize;
            let mut len = rd::<u32>(iter, 0x94);
            if len == 0 {
                return 0;
            }
            let half = _mm_set1_ps(0.5);
            let mut cap = rd::<u32>(iter, 0x90);
            let mut arr = rd::<*mut usize>(iter, 0x98);
            let shape_type = rd::<u32>(iter, 0x80);

            match shape_type {
                0 => {
                    let s_center = _mm_loadu_ps(iter_ptr as *const f32);
                    let s_rad = _mm_loadu_ps(iter_ptr.add(0x10) as *const f32);
                    let r2 = _mm_mul_ps(s_rad, s_rad);
                    let zero = _mm_setzero_ps();
                    while len != 0 {
                        len -= 1;
                        let node = *arr.add(len as usize);
                        let bmin = _mm_loadu_ps(node as *const f32);
                        let bmax = _mm_loadu_ps((node as *const f32).add(4));
                        let c = _mm_mul_ps(_mm_add_ps(bmin, bmax), half);
                        let e = _mm_mul_ps(_mm_sub_ps(bmax, bmin), half);
                        let hi = _mm_add_ps(c, e);
                        let lo = _mm_sub_ps(c, e);
                        let cl = _mm_min_ps(_mm_max_ps(s_center, lo), hi);
                        let d = _mm_sub_ps(cl, s_center);
                        let d2 = _mm_blend_ps::<0x8>(_mm_mul_ps(d, d), zero);
                        let h = _mm_hadd_ps(d2, d2);
                        let h = _mm_hadd_ps(h, h);
                        let cmp = _mm_cmp_ps::<_CMP_NLE_US>(h, r2);
                        if _mm_testz_ps(cmp, cmp) != 0 {
                            if rd::<usize>(node, 0x38) == 0 {
                                wr::<u32>(iter, 0x94, len);
                                return rd::<usize>(node, 0x30);
                            }
                            bvh_push_children(iter, node, &mut arr, &mut len, &mut cap);
                        }
                    }
                    wr::<u32>(iter, 0x94, 0);
                    0
                }
                2 => {
                    let s_center = _mm_loadu_ps(iter_ptr as *const f32);
                    let s_rad = _mm_loadu_ps(iter_ptr.add(0x10) as *const f32);
                    let r2 = _mm_mul_ps(s_rad, s_rad);
                    while len != 0 {
                        len -= 1;
                        let node = *arr.add(len as usize);
                        let bmin = _mm_loadu_ps(node as *const f32);
                        let bmax = _mm_loadu_ps((node as *const f32).add(4));
                        let c = _mm_mul_ps(_mm_add_ps(bmin, bmax), half);
                        let e = _mm_mul_ps(_mm_sub_ps(bmax, bmin), half);
                        let hi = _mm_add_ps(c, e);
                        let lo = _mm_sub_ps(c, e);
                        let cl = _mm_min_ps(_mm_max_ps(s_center, lo), hi);
                        let d = _mm_sub_ps(cl, s_center);
                        let d2 = _mm_mul_ps(d, d);
                        let h = _mm_hadd_ps(d2, d2);
                        let h = _mm_permute_ps::<0x00>(h);
                        let cmp = _mm_cmp_ps::<_CMP_NLE_US>(h, r2);
                        if _mm_testz_ps(cmp, cmp) != 0 {
                            if rd::<usize>(node, 0x38) == 0 {
                                wr::<u32>(iter, 0x94, len);
                                return rd::<usize>(node, 0x30);
                            }
                            bvh_push_children(iter, node, &mut arr, &mut len, &mut cap);
                        }
                    }
                    wr::<u32>(iter, 0x94, 0);
                    0
                }
                5 => {
                    let pt = _mm_loadu_ps(iter_ptr as *const f32);
                    while len != 0 {
                        len -= 1;
                        let node = *arr.add(len as usize);
                        let bmin = _mm_loadu_ps(node as *const f32);
                        let bmax = _mm_loadu_ps((node as *const f32).add(4));
                        let c = _mm_mul_ps(_mm_add_ps(bmin, bmax), half);
                        let e = _mm_mul_ps(_mm_sub_ps(bmax, bmin), half);
                        let hi = _mm_add_ps(c, e);
                        let lo = _mm_sub_ps(c, e);
                        let m = _mm_and_ps(_mm_cmple_ps(pt, hi), _mm_cmple_ps(lo, pt));
                        if ((!_mm_movemask_ps(m)) & 7) == 0 {
                            if rd::<usize>(node, 0x38) == 0 {
                                wr::<u32>(iter, 0x94, len);
                                return rd::<usize>(node, 0x30);
                            }
                            bvh_push_children(iter, node, &mut arr, &mut len, &mut cap);
                        }
                    }
                    wr::<u32>(iter, 0x94, 0);
                    0
                }
                6 => {
                    let q_center = _mm_loadu_ps(iter_ptr as *const f32);
                    let q_ext = _mm_loadu_ps(iter_ptr.add(0x10) as *const f32);
                    let abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
                    let eps = _mm_set1_ps(f32::from_bits(0x3b44_9ba6));
                    while len != 0 {
                        len -= 1;
                        let node = *arr.add(len as usize);
                        let bmin = _mm_loadu_ps(node as *const f32);
                        let bmax = _mm_loadu_ps((node as *const f32).add(4));
                        let c = _mm_mul_ps(_mm_add_ps(bmin, bmax), half);
                        let e = _mm_mul_ps(_mm_sub_ps(bmax, bmin), half);
                        let diff = _mm_and_ps(_mm_sub_ps(q_center, c), abs_mask);
                        let sum = _mm_add_ps(_mm_add_ps(eps, e), q_ext);
                        let cmp = _mm_cmple_ps(diff, sum);
                        if (_mm_movemask_ps(cmp) & 7) == 7 {
                            if rd::<usize>(node, 0x38) == 0 {
                                wr::<u32>(iter, 0x94, len);
                                return rd::<usize>(node, 0x30);
                            }
                            bvh_push_children(iter, node, &mut arr, &mut len, &mut cap);
                        }
                    }
                    wr::<u32>(iter, 0x94, 0);
                    0
                }
                8 => {
                    let abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
                    let one = _mm_set1_ps(1.0);
                    let r0 = _mm_loadu_ps(iter_ptr as *const f32);
                    let r1 = _mm_loadu_ps(iter_ptr.add(0x10) as *const f32);
                    let r2 = _mm_loadu_ps(iter_ptr.add(0x20) as *const f32);
                    let q_center = _mm_loadu_ps(iter_ptr.add(0x30) as *const f32);
                    let abs_r0 = _mm_and_ps(abs_mask, r0);
                    let abs_r12 = _mm_add_ps(_mm_and_ps(abs_mask, r1), _mm_and_ps(abs_mask, r2));
                    let p0 = _mm_loadu_ps(iter_ptr.add(0x40) as *const f32);
                    let p1 = _mm_loadu_ps(iter_ptr.add(0x50) as *const f32);
                    let p2 = _mm_loadu_ps(iter_ptr.add(0x60) as *const f32);
                    let p3 = _mm_loadu_ps(iter_ptr.add(0x70) as *const f32);
                    let ap0 = _mm_and_ps(p0, abs_mask);
                    let ap1 = _mm_and_ps(p1, abs_mask);
                    let ap2 = _mm_and_ps(p2, abs_mask);
                    while len != 0 {
                        len -= 1;
                        let node = *arr.add(len as usize);
                        let bmin = _mm_loadu_ps(node as *const f32);
                        let bmax = _mm_loadu_ps((node as *const f32).add(4));
                        let c = _mm_mul_ps(_mm_add_ps(bmin, bmax), half);
                        let e = _mm_mul_ps(_mm_sub_ps(bmax, bmin), half);
                        let lim = _mm_add_ps(_mm_add_ps(abs_r0, e), abs_r12);
                        let diff = _mm_and_ps(_mm_sub_ps(q_center, c), abs_mask);
                        if ((!_mm_movemask_ps(_mm_cmple_ps(diff, lim))) & 7) != 0 {
                            continue;
                        }
                        let ex = _mm_permute_ps::<0x00>(e);
                        let ey = _mm_permute_ps::<0x55>(e);
                        let ez = _mm_permute_ps::<0xaa>(e);
                        let rad = _mm_fmadd_ps(ap2, ez, _mm_fmadd_ps(ap1, ey, _mm_fmadd_ps(ap0, ex, one)));
                        let cx = _mm_permute_ps::<0x00>(c);
                        let cy = _mm_permute_ps::<0x55>(c);
                        let cz = _mm_permute_ps::<0xaa>(c);
                        let dist = _mm_fmadd_ps(p2, cz, _mm_fmadd_ps(p1, cy, _mm_fmadd_ps(p0, cx, p3)));
                        let ok = _mm_cmple_ps(_mm_and_ps(dist, abs_mask), rad);
                        if ((!_mm_movemask_ps(ok)) & 7) == 0 {
                            if rd::<usize>(node, 0x38) == 0 {
                                wr::<u32>(iter, 0x94, len);
                                return rd::<usize>(node, 0x30);
                            }
                            bvh_push_children(iter, node, &mut arr, &mut len, &mut cap);
                        }
                    }
                    wr::<u32>(iter, 0x94, 0);
                    0
                }
                t if t > 8 => {
                    while len != 0 {
                        len -= 1;
                        let node = *arr.add(len as usize);
                        if rd::<usize>(node, 0x38) == 0 {
                            wr::<u32>(iter, 0x94, len);
                            return rd::<usize>(node, 0x30);
                        }
                        bvh_push_children(iter, node, &mut arr, &mut len, &mut cap);
                    }
                    wr::<u32>(iter, 0x94, 0);
                    0
                }
                _ => bvh_next_hit_fallback(iter, arr, len, cap),
            }
        }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    unsafe extern "win64" fn bvh_next_hit_fallback(
        iter: usize,
        mut arr: *mut usize,
        mut len: u32,
        mut cap: u32,
    ) -> usize {
        unsafe {
            let half = _mm_set1_ps(0.5);
            let test_fn: unsafe extern "win64" fn(usize, *const __m128, *const __m128) -> u8 =
                transmute(image_base().wrapping_add(RVA_BVH_SHAPE_TEST));
            while len != 0 {
                len -= 1;
                wr::<u32>(iter, 0x94, len);
                let node = *arr.add(len as usize);
                let bmin = _mm_loadu_ps(node as *const f32);
                let bmax = _mm_loadu_ps((node as *const f32).add(4));
                let c = _mm_mul_ps(_mm_add_ps(bmin, bmax), half);
                let e = _mm_mul_ps(_mm_sub_ps(bmax, bmin), half);
                if test_fn(iter, &c, &e) != 0 {
                    if rd::<usize>(node, 0x38) == 0 {
                        return rd::<usize>(node, 0x30);
                    }
                    bvh_push_children(iter, node, &mut arr, &mut len, &mut cap);
                    wr::<u32>(iter, 0x94, len);
                }
            }
            0
        }
    }

    // -------------------------------------------------------------------------
    // 4. 0x4e4be50: Fused curve group evaluator (kills 3 nested stack frames!)
    // -------------------------------------------------------------------------

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    unsafe extern "win64" fn eval_keyframes_nonsplat(
        entry: usize,
        time_snap: *const __m128,
        out: *mut f32,
    ) {
        unsafe {
            let time_v = *time_snap;
            let kf_cnt = rd::<u16>(entry, 0x08) as usize;
            let kf_base = rd::<usize>(entry, 0x00);
            let mut k = 1usize;
            while k < kf_cnt {
                let t_k = _mm_broadcast_ss(&*(kf_base.wrapping_add(k << 5) as *const f32));
                let cmp = _mm_cmp_ps::<_CMP_NLT_US>(time_v, t_k);
                if _mm_testz_ps(cmp, cmp) != 0 {
                    let prev_off = (k - 1) << 5;
                    let cur_off = k << 5;
                    let t_prev = _mm_broadcast_ss(&*(kf_base.wrapping_add(prev_off) as *const f32));
                    let inv_dt = _mm_broadcast_ss(&*(kf_base.wrapping_add(cur_off + 4) as *const f32));
                    let v_prev = _mm_loadu_ps(kf_base.wrapping_add(prev_off + 0x10) as *const f32);
                    let v_cur = _mm_loadu_ps(kf_base.wrapping_add(cur_off + 0x10) as *const f32);
                    let frac = _mm_mul_ps(inv_dt, _mm_sub_ps(time_v, t_prev));
                    _mm_storeu_ps(out, _mm_fmadd_ps(_mm_sub_ps(v_cur, v_prev), frac, v_prev));
                    return;
                }
                k += 1;
            }
            _mm_storeu_ps(out, _mm_loadu_ps(kf_base.wrapping_add(((kf_cnt - 1) << 5) + 0x10) as *const f32));
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn eval_keyframes_splat(
        entry: usize,
        time_v: __m128,
        time_s: f32,
    ) -> __m128 {
        unsafe {
            let kf_cnt = rd::<u16>(entry, 0x08) as usize;
            if kf_cnt == 0 {
                let fb = rd::<usize>(entry, 0x18);
                return if fb != 0 {
                    _mm_loadu_ps(fb as *const f32)
                } else {
                    _mm_setzero_ps()
                };
            }
            let kf_base = rd::<usize>(entry, 0x00);
            if kf_cnt == 1 {
                return _mm_loadu_ps((kf_base + 0x10) as *const f32);
            }
            let mut k = 1usize;
            while k < kf_cnt {
                let t_k = rd::<f32>(kf_base, k << 5);
                if time_s < t_k {
                    let prev_off = (k - 1) << 5;
                    let cur_off = k << 5;
                    let t_prev = _mm_broadcast_ss(&*(kf_base.wrapping_add(prev_off) as *const f32));
                    let inv_dt = _mm_broadcast_ss(&*(kf_base.wrapping_add(cur_off + 4) as *const f32));
                    let v_prev = _mm_loadu_ps(kf_base.wrapping_add(prev_off + 0x10) as *const f32);
                    let v_cur = _mm_loadu_ps(kf_base.wrapping_add(cur_off + 0x10) as *const f32);
                    let frac = _mm_mul_ps(inv_dt, _mm_sub_ps(time_v, t_prev));
                    return _mm_fmadd_ps(_mm_sub_ps(v_cur, v_prev), frac, v_prev);
                }
                k += 1;
            }
            _mm_loadu_ps(kf_base.wrapping_add(((kf_cnt - 1) << 5) + 0x10) as *const f32)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn eval_keyframes(
        entry: usize,
        time_v: __m128,
        time_is_splat: bool,
        time_s: f32,
    ) -> __m128 {
        unsafe {
            if time_is_splat {
                return eval_keyframes_splat(entry, time_v, time_s);
            }
            let kf_cnt = rd::<u16>(entry, 0x08) as usize;
            if kf_cnt == 0 {
                let fb = rd::<usize>(entry, 0x18);
                return if fb != 0 {
                    _mm_loadu_ps(fb as *const f32)
                } else {
                    _mm_setzero_ps()
                };
            }
            let kf_base = rd::<usize>(entry, 0x00);
            if kf_cnt == 1 {
                return _mm_loadu_ps((kf_base + 0x10) as *const f32);
            }
            let time_snap = time_v;
            let mut tmp = [0.0f32; 4];
            eval_keyframes_nonsplat(entry, &time_snap, tmp.as_mut_ptr());
            _mm_loadu_ps(tmp.as_ptr())
        }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    unsafe extern "win64" fn curve_blend_mul_inplace(
        entries: usize,
        count: u16,
        out: *mut f32,
        time_snap: *const __m128,
        weights: *const u8,
    ) {
        unsafe {
            if count == 0 {
                return;
            }
            let inv255 = f32::from_bits(0x3b80_8081);
            let neg_one = _mm_set1_ps(-1.0);
            let time_v = *time_snap;
            let t0 = _mm_permute_ps::<0x00>(time_v);
            let time_is_splat = _mm_movemask_ps(_mm_cmpeq_ps(time_v, t0)) == 0xf;
            let time_s = _mm_cvtss_f32(time_v);
            let mut acc = _mm_loadu_ps(out);

            let mut i = count as usize;
            while i > 0 {
                i -= 1;
                let e = entries.wrapping_add(i * 0x30);
                if rd::<u8>(e, 0x26) != 1 {
                    continue;
                }
                let w_idx = rd::<i32>(e, 0x20);
                if (w_idx as u32) >= 10 {
                    continue;
                }
                let w_u8 = *weights.add(w_idx as u32 as usize);
                let w = _mm_set1_ps((w_u8 as f32) * inv255);
                let val = eval_keyframes(e, time_v, time_is_splat, time_s);
                let factor = _mm_fmsub_ps(_mm_add_ps(val, neg_one), w, neg_one);
                acc = _mm_mul_ps(factor, acc);
            }
            _mm_storeu_ps(out, acc);
        }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    unsafe extern "win64" fn curve_eval_mode1_nonsplat(
        entries: usize,
        count: u16,
        out: *mut f32,
        base_snap: *const __m128,
        time_snap: *const __m128,
        weights: *const u8,
        has_mul: u8,
    ) {
        unsafe {
            let base_v = *base_snap;
            let time_v = *time_snap;
            let inv255 = f32::from_bits(0x3b80_8081);
            let mut acc = base_v;
            let mut ov_idx: i32 = -1;
            let mut ov_val = _mm_setzero_ps();
            let mut i = count as usize;
            while i > 0 {
                i -= 1;
                let e = entries.wrapping_add(i * 0x30);
                if rd::<u8>(e, 0x26) != 0 {
                    continue;
                }
                let w_idx = rd::<i32>(e, 0x20);
                if (w_idx as u32) >= 10 {
                    continue;
                }
                let w_u8 = *weights.add(w_idx as u32 as usize);
                if w_u8 == 0 {
                    continue;
                }
                let val = eval_keyframes(e, time_v, false, 0.0);
                if rd::<u8>(e, 0x24) == 1 {
                    ov_val = val;
                    ov_idx = w_idx;
                } else {
                    let w = _mm_set1_ps((w_u8 as f32) * inv255);
                    acc = _mm_fmadd_ps(_mm_sub_ps(val, base_v), w, acc);
                }
            }
            if (ov_idx as u32) < 10 {
                let w_u8 = *weights.add(ov_idx as u32 as usize);
                let w = _mm_set1_ps((w_u8 as f32) * inv255);
                acc = _mm_fmadd_ps(_mm_sub_ps(ov_val, acc), w, acc);
            }
            _mm_storeu_ps(out, acc);
            if has_mul != 0 {
                curve_blend_mul_inplace(entries, count, out, time_snap, weights);
            }
        }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    unsafe extern "win64" fn curve_eval_other_mode(
        mode: u8,
        entries: usize,
        count: u16,
        out: *mut f32,
        base_snap: *const __m128,
        time_snap: *const __m128,
        weights: *const u8,
        has_mul: u8,
    ) {
        unsafe {
            let base_v = *base_snap;
            let time_v = *time_snap;
            match mode {
                2 => {
                    let inv255 = f32::from_bits(0x3b80_8081);
                    let t0 = _mm_permute_ps::<0x00>(time_v);
                    let time_is_splat = _mm_movemask_ps(_mm_cmpeq_ps(time_v, t0)) == 0xf;
                    let time_s = _mm_cvtss_f32(time_v);
                    let mut acc = base_v;
                    let mut ov_idx: i32 = -1;
                    let mut ov_val = _mm_setzero_ps();
                    let mut i = count as usize;
                    while i > 0 {
                        i -= 1;
                        let e = entries.wrapping_add(i * 0x30);
                        if rd::<u8>(e, 0x26) != 0 {
                            continue;
                        }
                        let w_idx = rd::<i32>(e, 0x20);
                        if (w_idx as u32) >= 10 {
                            continue;
                        }
                        let w_u8 = *weights.add(w_idx as u32 as usize);
                        if w_u8 == 0 {
                            continue;
                        }
                        let val = eval_keyframes(e, time_v, time_is_splat, time_s);
                        if rd::<u8>(e, 0x24) == 1 {
                            ov_val = val;
                            ov_idx = w_idx;
                        } else {
                            let w = _mm_set1_ps((w_u8 as f32) * inv255);
                            let blended = _mm_fmadd_ps(w, _mm_sub_ps(val, base_v), base_v);
                            acc = _mm_max_ps(acc, blended);
                        }
                    }
                    if (ov_idx as u32) < 10 {
                        let w_u8 = *weights.add(ov_idx as u32 as usize);
                        let w = _mm_set1_ps((w_u8 as f32) * inv255);
                        acc = _mm_fmadd_ps(_mm_sub_ps(ov_val, acc), w, acc);
                    }
                    _mm_storeu_ps(out, acc);
                }
                0 => {
                    let f: unsafe extern "win64" fn(
                        usize, u16, *mut f32, *const __m128, *const __m128, *const u8,
                    ) = transmute(image_base().wrapping_add(RVA_CURVE_MODE0));
                    f(entries, count, out, base_snap, time_snap, weights);
                }
                3 => {
                    let f: unsafe extern "win64" fn(
                        usize, u16, *mut f32, *const __m128, *const __m128, *const u8,
                    ) = transmute(image_base().wrapping_add(RVA_CURVE_MODE3));
                    f(entries, count, out, base_snap, time_snap, weights);
                }
                _ => {
                    _mm_storeu_ps(out, base_v);
                }
            }
            if has_mul != 0 {
                curve_blend_mul_inplace(entries, count, out, time_snap, weights);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe extern "win64" fn curve_eval_group(
        group: *const u8,
        out: *mut f32,
        base_val: *const f32,
        time_ptr: *const f32,
        weights_a: *const u8,
        weights_b: *const u8,
    ) {
        unsafe {
            let grp = group as usize;
            let count = rd::<u16>(grp, 0x08);
            let base_v = _mm_loadu_ps(base_val);
            let mode = rd::<u8>(grp, 0x14);
            if count == 0 {
                // Retail dispatches empty groups: modes 0 and 3 zero their accumulators and store +0.0.
                let empty_v = if mode == 0 || mode == 3 {
                    _mm_setzero_ps()
                } else {
                    base_v
                };
                _mm_storeu_ps(out, empty_v);
                return;
            }
            let entries = rd::<usize>(grp, 0x00);
            let mut local_w = [0u8; 10];
            let mut has_mul = 0u8;
            let mut has_add = 0u8;
            let mut any_nz_w = 0u8;

            let end = entries.wrapping_add((count as usize) * 0x30);
            let mut e = entries;
            while e != end {
                let idx = rd::<i32>(e, 0x20);
                // Retail's stack weight table is 10 bytes ([rsp+0x30..0x3a]); reject OOB indices without UB.
                if (idx as u32) >= 10 {
                    let fallback_v = if mode == 0 || mode == 3 {
                        _mm_setzero_ps()
                    } else {
                        base_v
                    };
                    _mm_storeu_ps(out, fallback_v);
                    return;
                }
                let idx = idx as u32 as usize;
                let f24 = rd::<u8>(e, 0x24);
                let f25 = rd::<u8>(e, 0x25);
                let f26 = rd::<u8>(e, 0x26);
                let use_a = f24.wrapping_add(0xfb) >= 0xfd || f25 != 0;
                let src = if use_a { weights_a } else { weights_b };
                let w = *src.add(idx);
                *local_w.as_mut_ptr().add(idx) = w;
                any_nz_w |= w;
                if f26 == 1 {
                    has_mul = 1;
                } else if f26 == 0 {
                    has_add = 1;
                }
                e = e.wrapping_add(0x30);
            }

            // Snapshot *time_ptr before any write to out (matches retail XMM6 snapshot at 0x4e4bec7/0x4e4bf39).
            if mode != 1 {
                let base_snap = base_v;
                let time_snap = _mm_loadu_ps(time_ptr);
                curve_eval_other_mode(mode, entries, count, out, &base_snap, &time_snap, local_w.as_ptr(), has_mul);
                return;
            }
            if has_add == 0 || any_nz_w == 0 {
                if has_mul != 0 {
                    let time_snap = _mm_loadu_ps(time_ptr);
                    _mm_storeu_ps(out, base_v);
                    curve_blend_mul_inplace(entries, count, out, &time_snap, local_w.as_ptr());
                } else {
                    _mm_storeu_ps(out, base_v);
                }
                return;
            }

            let time_v = _mm_loadu_ps(time_ptr);
            let t0 = _mm_permute_ps::<0x00>(time_v);
            if _mm_movemask_ps(_mm_cmpeq_ps(time_v, t0)) != 0xf {
                let base_snap = base_v;
                let time_snap = time_v;
                curve_eval_mode1_nonsplat(entries, count, out, &base_snap, &time_snap, local_w.as_ptr(), has_mul);
                return;
            }
            let mut time_snap = _mm_setzero_ps();
            if has_mul != 0 {
                time_snap = time_v;
            }

            let inv255 = f32::from_bits(0x3b80_8081);
            let time_s = _mm_cvtss_f32(time_v);
            let mut acc = base_v;
            let mut ov_idx: i32 = -1;
            let mut ov_val = _mm_setzero_ps();
            let mut cur = end;
            while cur != entries {
                cur = cur.wrapping_sub(0x30);
                if rd::<u8>(cur, 0x26) != 0 {
                    continue;
                }
                let w_idx = rd::<i32>(cur, 0x20);
                let w_u8 = if (w_idx as u32) < 10 {
                    *local_w.as_ptr().add(w_idx as u32 as usize)
                } else {
                    0
                };
                if w_u8 == 0 {
                    continue;
                }
                let val = eval_keyframes_splat(cur, time_v, time_s);
                if rd::<u8>(cur, 0x24) == 1 {
                    ov_val = val;
                    ov_idx = w_idx;
                } else {
                    let w = _mm_set1_ps((w_u8 as f32) * inv255);
                    acc = _mm_fmadd_ps(_mm_sub_ps(val, base_v), w, acc);
                }
            }
            if (ov_idx as u32) < 10 {
                let w_u8 = *local_w.as_ptr().add(ov_idx as u32 as usize);
                let w = _mm_set1_ps((w_u8 as f32) * inv255);
                acc = _mm_fmadd_ps(_mm_sub_ps(ov_val, acc), w, acc);
            }
            _mm_storeu_ps(out, acc);
            if has_mul != 0 {
                curve_blend_mul_inplace(entries, count, out, &time_snap, local_w.as_ptr());
            }
        }
    }

    fn host_supported() -> bool {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }

    fn build() -> Vec<W8bSpec> {
        if !host_supported() {
            return Vec::new();
        }
        vec![
            W8bSpec {
                rva: RVA_FDN_REVERB_SVF,
                func_key: "GAME+0x5337180",
                group: LIVE,
                name: "recomp_fdn_reverb_svf_16",
                func_ptr: fdn_reverb_svf_16 as *const () as usize,
                needs_image_base: false,
                return_abi: "void",
            },
            W8bSpec {
                rva: RVA_TRANSFORM_PN64,
                func_key: "GAME+0x55d2700",
                group: LIVE,
                name: "recomp_transform_points_normals_64",
                func_ptr: transform_points_normals_64 as *const () as usize,
                needs_image_base: true,
                return_abi: "void",
            },
            W8bSpec {
                rva: RVA_BVH_NEXT_HIT,
                func_key: "GAME+0x4e38fb0",
                group: LIVE,
                name: "recomp_bvh_next_hit",
                func_ptr: bvh_next_hit as *const () as usize,
                needs_image_base: true,
                return_abi: "u64",
            },
            W8bSpec {
                rva: RVA_CURVE_EVAL_GROUP,
                func_key: "GAME+0x4e4be50",
                group: LIVE,
                name: "recomp_curve_eval_group",
                func_ptr: curve_eval_group as *const () as usize,
                needs_image_base: true,
                return_abi: "void",
            },
        ]
    }

    static ENTRIES: LazyLock<Vec<W8bSpec>> = LazyLock::new(build);

    pub(super) fn entries() -> &'static [W8bSpec] {
        &ENTRIES
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::collections::HashSet;

        #[test]
        fn registry_invariants() {
            let list = build();
            let mut seen = HashSet::new();
            for e in &list {
                assert!(seen.insert(e.rva), "duplicate rva {:#x}", e.rva);
                assert_eq!(e.func_key, format!("GAME+{:#x}", e.rva));
                assert_eq!(e.group, LIVE);
                assert_ne!(e.func_ptr, 0);
                assert!(!e.name.is_empty());
                assert_eq!(e.needs_image_base, e.rva != RVA_FDN_REVERB_SVF);
            }
            assert_eq!(list.len(), if host_supported() { 4 } else { 0 });
            assert_eq!(entries().len(), list.len());
        }

        #[test]
        fn disjoint_and_ring_advance_boundaries() {
            assert!(disjoint(0x1000, 0x100, 0x1100, 0x100));
            assert!(disjoint(0x1100, 0x100, 0x1000, 0x100));
            assert!(!disjoint(0x1000, 0x101, 0x1100, 0x100));
            assert!(!disjoint(0x1000, 0x100, 0x10ff, 0x100));
            assert!(!disjoint(usize::MAX - 10, 20, 0x1000, 16));

            assert_eq!(ring_advance(0, 4), 1);
            assert_eq!(ring_advance(2, 4), 3);
            assert_eq!(ring_advance(3, 4), 0);
            assert_eq!(ring_advance(4, 4), 0);
            assert_eq!(ring_advance(0, 1), 0);
        }

        #[test]
        fn curve_eval_group_oob_weight_index_is_safe() {
            if !host_supported() {
                return;
            }
            #[repr(align(16))]
            struct Entry([u8; 0x30]);
            #[repr(align(16))]
            struct Aligned16([u8; 16]);
            #[repr(align(16))]
            struct Aligned32([u8; 32]);

            let base_f32 = [1.25f32, -2.5, 3.75, -0.0];
            let mut base_v = Aligned16([0u8; 16]);
            for i in 0..4 {
                base_v.0[i * 4..i * 4 + 4].copy_from_slice(&base_f32[i].to_le_bytes());
            }
            let time_v = Aligned16([0u8; 16]);
            let wa = [255u8; 10];
            let wb = [255u8; 10];

            for mode in [0u8, 1, 2, 3, 4] {
                for bad_idx in [-1i32, 10, i32::MIN, i32::MAX] {
                    // Single invalid entry with null weight pointers proves guard fires before any dereference.
                    let mut e0 = Entry([0u8; 0x30]);
                    e0.0[0x20..0x24].copy_from_slice(&bad_idx.to_le_bytes());
                    e0.0[0x24] = 0;
                    e0.0[0x25] = 0;
                    e0.0[0x26] = 0;

                    let mut grp = Aligned32([0u8; 32]);
                    grp.0[0..8].copy_from_slice(&(core::ptr::addr_of!(e0) as usize).to_le_bytes());
                    grp.0[8..10].copy_from_slice(&1u16.to_le_bytes());
                    grp.0[0x14] = mode;

                    let mut out = Aligned16([0xaa; 16]);
                    unsafe {
                        curve_eval_group(
                            grp.0.as_ptr(),
                            out.0.as_mut_ptr() as *mut f32,
                            base_v.0.as_ptr() as *const f32,
                            time_v.0.as_ptr() as *const f32,
                            core::ptr::null(),
                            core::ptr::null(),
                        );
                    }
                    let expected = if mode == 0 || mode == 3 { [0u8; 16] } else { base_v.0 };
                    assert_eq!(out.0, expected, "single OOB mode={mode} idx={bad_idx}");

                    // Valid entry followed by OOB entry with tight 10-byte weight buffers.
                    let mut pair = [Entry([0u8; 0x30]), Entry([0u8; 0x30])];
                    pair[0].0[0x20..0x24].copy_from_slice(&3i32.to_le_bytes());
                    pair[1].0[0x20..0x24].copy_from_slice(&bad_idx.to_le_bytes());
                    grp.0[0..8].copy_from_slice(&(pair.as_ptr() as usize).to_le_bytes());
                    grp.0[8..10].copy_from_slice(&2u16.to_le_bytes());

                    let mut out2 = Aligned16([0xbb; 16]);
                    unsafe {
                        curve_eval_group(
                            grp.0.as_ptr(),
                            out2.0.as_mut_ptr() as *mut f32,
                            base_v.0.as_ptr() as *const f32,
                            time_v.0.as_ptr() as *const f32,
                            wa.as_ptr(),
                            wb.as_ptr(),
                        );
                    }
                    assert_eq!(out2.0, expected, "pair OOB mode={mode} idx={bad_idx}");
                }
            }
        }

        #[cfg(target_os = "linux")]
        mod retail {
            use super::*;
            use std::sync::{Mutex, MutexGuard, OnceLock};

            unsafe extern "C" {
                fn mmap(addr: usize, len: usize, prot: i32, flags: i32, fd: i32, off: isize) -> usize;
            }

            const DEFAULT_PE: &str = "./fixtures/re-db/scarlett.exe";
            const FDN_PROLOGUE: &[u8] = &[0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0xa0, 0x00];
            const PN64_PROLOGUE: &[u8] = &[0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x8b];
            const BVH_PROLOGUE: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];
            const CURVE_PROLOGUE: &[u8] = &[0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83];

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
                u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]) as usize
            }

            fn load_image() -> Option<&'static Image> {
                IMAGE
                    .get_or_init(|| {
                        let data = std::fs::read(DEFAULT_PE).ok()?;
                        let pe = u32_at(&data, 0x3c);
                        let nsec = u16_at(&data, pe + 6);
                        let opt = u16_at(&data, pe + 20);
                        let image_size = u32_at(&data, pe + 24 + 56);
                        let hdr_size = u32_at(&data, pe + 24 + 60);
                        let base = unsafe { mmap(0, image_size, 7, 0x22, -1, 0) };
                        if base == usize::MAX {
                            return None;
                        }
                        unsafe {
                            core::ptr::copy_nonoverlapping(data.as_ptr(), base as *mut u8, hdr_size.min(data.len()));
                            let secs = pe + 24 + opt;
                            for i in 0..nsec {
                                let o = secs + i * 40;
                                let vrva = u32_at(&data, o + 12);
                                let rsz = u32_at(&data, o + 16);
                                let rptr = u32_at(&data, o + 20);
                                if rsz > 0 && rptr + rsz <= data.len() && vrva + rsz <= image_size {
                                    core::ptr::copy_nonoverlapping(
                                        data.as_ptr().add(rptr),
                                        (base + vrva) as *mut u8,
                                        rsz,
                                    );
                                }
                            }
                        }
                        Some(Image { base, len: image_size })
                    })
                    .as_ref()
            }

            struct Session {
                _guard: MutexGuard<'static, ()>,
                base: usize,
            }

            fn session(rva: u32, prologue: &[u8]) -> Option<Session> {
                if !host_supported() {
                    return None;
                }
                let img = load_image()?;
                let guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
                let slice = unsafe { core::slice::from_raw_parts((img.base + rva as usize) as *const u8, prologue.len()) };
                assert_eq!(slice, prologue, "unexpected retail prologue at {rva:#x}");
                assert!(rva as usize + prologue.len() <= img.len);
                Some(Session { _guard: guard, base: img.base })
            }

            unsafe fn retail<T: Copy>(base: usize, rva: u32) -> T {
                unsafe { core::mem::transmute_copy(&(base + rva as usize)) }
            }

            struct Rng(u64);
            impl Rng {
                fn next(&mut self) -> u64 {
                    self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    self.0 ^ (self.0 >> 32)
                }
                fn f32_signed(&mut self, scale: f32) -> f32 {
                    let u = (self.next() as u32) as f32 / (u32::MAX as f32);
                    (u * 2.0 - 1.0) * scale
                }
                fn range(&mut self, lo: usize, hi: usize) -> usize {
                    lo + (self.next() as usize) % (hi - lo)
                }
            }

            #[repr(align(32))]
            struct Aligned<const N: usize>([u8; N]);

            #[test]
            fn fdn_reverb_svf_16_matches_retail() {
                let Some(s) = session(RVA_FDN_REVERB_SVF, FDN_PROLOGUE) else {
                    return;
                };
                let stock: unsafe extern "win64" fn(*mut u8, *const f32, *mut f32) =
                    unsafe { retail(s.base, RVA_FDN_REVERB_SVF) };
                let mut rng = Rng(0x5337_1800_cafe_babe);

                for round in 0..40u32 {
                    let mut st_want = Box::new(Aligned([0u8; 0x740]));
                    let mut st_got = Box::new(Aligned([0u8; 0x740]));

                    // Randomize gains, SVF coefficients/states, allpass fb/gains
                    let f32_view = |buf: &mut [u8], off: usize, n: usize, sc: f32, r: &mut Rng| {
                        for k in 0..n {
                            let v = r.f32_signed(sc);
                            buf[off + k * 4..off + k * 4 + 4].copy_from_slice(&v.to_le_bytes());
                        }
                    };
                    f32_view(&mut st_want.0, 0x20, 8, 0.5, &mut rng);
                    for k in 0..12 {
                        let base_off = if k < 6 { 0x40 + k * 0x50 } else { 0x220 + (k - 6) * 0x50 };
                        f32_view(&mut st_want.0, base_off, 4, 0.8, &mut rng); // damp
                        f32_view(&mut st_want.0, base_off + 0x10, 4, 0.25, &mut rng); // freq
                        f32_view(&mut st_want.0, base_off + 0x20, 12, 0.5, &mut rng); // lp/hp/bp
                    }

                    let mut delay_want: Vec<Aligned<512>> = Vec::with_capacity(22);
                    let mut delay_got: Vec<Aligned<512>> = Vec::with_capacity(22);
                    for _ in 0..22 {
                        let mut b = Aligned([0u8; 512]);
                        for chunk in b.0.chunks_exact_mut(2) {
                            let v = ((rng.next() as i16) >> 2).to_le_bytes();
                            chunk.copy_from_slice(&v);
                        }
                        delay_got.push(Aligned(b.0));
                        delay_want.push(b);
                    }

                    st_got.0.copy_from_slice(&st_want.0);
                    // Wire 18 FDN taps (0x400..0x640, stride 0x20)
                    for idx_d in 0..18 {
                        let off = 0x400 + idx_d * 0x20;
                        let len = rng.range(1, 30) as i32;
                        let pos = rng.range(0, len as usize) as i32;
                        for k in 0..4 {
                            let g = rng.f32_signed(0.25).to_le_bytes();
                            st_want.0[off + k * 4..off + k * 4 + 4].copy_from_slice(&g);
                            st_got.0[off + k * 4..off + k * 4 + 4].copy_from_slice(&g);
                        }
                        let pw = delay_want[idx_d].0.as_mut_ptr() as usize;
                        let pg = delay_got[idx_d].0.as_mut_ptr() as usize;
                        st_want.0[off + 0x10..off + 0x18].copy_from_slice(&pw.to_le_bytes());
                        st_got.0[off + 0x10..off + 0x18].copy_from_slice(&pg.to_le_bytes());
                        st_want.0[off + 0x18..off + 0x1c].copy_from_slice(&pos.to_le_bytes());
                        st_got.0[off + 0x18..off + 0x1c].copy_from_slice(&pos.to_le_bytes());
                        st_want.0[off + 0x1c..off + 0x20].copy_from_slice(&len.to_le_bytes());
                        st_got.0[off + 0x1c..off + 0x20].copy_from_slice(&len.to_le_bytes());
                    }
                    // Wire 4 allpasses (0x640..0x700, stride 0x30)
                    for i in 0..4 {
                        let off = 0x640 + i * 0x30;
                        let len = rng.range(1, 30) as i32;
                        let pos = rng.range(0, len as usize) as i32;
                        for k in 0..8 {
                            let g = rng.f32_signed(0.4).to_le_bytes();
                            st_want.0[off + k * 4..off + k * 4 + 4].copy_from_slice(&g);
                            st_got.0[off + k * 4..off + k * 4 + 4].copy_from_slice(&g);
                        }
                        let pw = delay_want[18 + i].0.as_mut_ptr() as usize;
                        let pg = delay_got[18 + i].0.as_mut_ptr() as usize;
                        st_want.0[off + 0x20..off + 0x28].copy_from_slice(&pw.to_le_bytes());
                        st_got.0[off + 0x20..off + 0x28].copy_from_slice(&pg.to_le_bytes());
                        st_want.0[off + 0x28..off + 0x2c].copy_from_slice(&pos.to_le_bytes());
                        st_got.0[off + 0x28..off + 0x2c].copy_from_slice(&pos.to_le_bytes());
                        st_want.0[off + 0x2c..off + 0x30].copy_from_slice(&len.to_le_bytes());
                        st_got.0[off + 0x2c..off + 0x30].copy_from_slice(&len.to_le_bytes());
                    }

                    let mut inp = Aligned([0u8; 512]);
                    for k in 0..128 {
                        let v = rng.f32_signed(0.8).to_le_bytes();
                        inp.0[k * 4..k * 4 + 4].copy_from_slice(&v);
                    }
                    let mut out_want = Aligned([0u8; 512]);
                    let mut out_got = Aligned([0u8; 512]);

                    unsafe {
                        stock(st_want.0.as_mut_ptr(), inp.0.as_ptr() as *const f32, out_want.0.as_mut_ptr() as *mut f32);
                        fdn_reverb_svf_16(st_got.0.as_mut_ptr(), inp.0.as_ptr() as *const f32, out_got.0.as_mut_ptr() as *mut f32);
                    }
                    assert_eq!(out_want.0, out_got.0, "output mismatch round {round}");
                    for i in 0..22 {
                        assert_eq!(delay_want[i].0, delay_got[i].0, "delay {i} mismatch round {round}");
                    }
                    // Compare SVF states and ring indices (skip pointer fields)
                    assert_eq!(st_want.0[0x40..0x400], st_got.0[0x40..0x400], "svf state mismatch round {round}");
                    for idx_d in 0..18 {
                        let off = 0x400 + idx_d * 0x20 + 0x18;
                        assert_eq!(st_want.0[off..off + 4], st_got.0[off..off + 4]);
                    }
                    for i in 0..4 {
                        let off = 0x640 + i * 0x30 + 0x28;
                        assert_eq!(st_want.0[off..off + 4], st_got.0[off..off + 4]);
                    }
                }
            }

            #[test]
            fn transform_points_normals_64_matches_retail() {
                let Some(s) = session(RVA_TRANSFORM_PN64, PN64_PROLOGUE) else {
                    return;
                };
                TEST_IMAGE_BASE.store(s.base, core::sync::atomic::Ordering::Release);
                let stock: unsafe extern "win64" fn(*mut u8, *const f32) =
                    unsafe { retail(s.base, RVA_TRANSFORM_PN64) };
                let mut rng = Rng(0x55d2_7000_dead_beef);

                let vtable = [0usize, 0usize, s.base + RVA_PN64_DEVIRT_COUNT];
                for count in [0i32, -3, 1, 2, 3, 7, 16, 33] {
                    let mut sub = [0u8; 0x20];
                    sub[0x14..0x18].copy_from_slice(&count.to_le_bytes());

                    let n = count.max(0) as usize;
                    let mut arr_want = vec![0u32; n * 16 + 16];
                    for x in &mut arr_want {
                        *x = rng.f32_signed(50.0).to_bits();
                    }
                    // Put distinctive sentinel bit patterns in w lanes (+3, +7, +11) to verify lane-3 preservation!
                    for i in 0..n {
                        arr_want[i * 16 + 3] = 0xdead_0001u32.wrapping_add(i as u32);
                        arr_want[i * 16 + 7] = 0xbeef_0002u32.wrapping_add(i as u32);
                        arr_want[i * 16 + 11] = 0xcafe_0003u32.wrapping_add(i as u32);
                    }
                    let mut arr_got = arr_want.clone();

                    let mut mtx = Aligned([0u8; 64]);
                    for k in 0..16 {
                        let v = rng.f32_signed(2.0).to_le_bytes();
                        mtx.0[k * 4..k * 4 + 4].copy_from_slice(&v);
                    }

                    let mut obj_want = [0u8; 0x80];
                    let mut obj_got = [0u8; 0x80];
                    obj_want[0..8].copy_from_slice(&(vtable.as_ptr() as usize).to_le_bytes());
                    obj_got[0..8].copy_from_slice(&(vtable.as_ptr() as usize).to_le_bytes());
                    obj_want[0x68..0x70].copy_from_slice(&(sub.as_ptr() as usize).to_le_bytes());
                    obj_got[0x68..0x70].copy_from_slice(&(sub.as_ptr() as usize).to_le_bytes());
                    obj_want[0x28..0x30].copy_from_slice(&(arr_want.as_mut_ptr() as usize).to_le_bytes());
                    obj_got[0x28..0x30].copy_from_slice(&(arr_got.as_mut_ptr() as usize).to_le_bytes());

                    unsafe {
                        stock(obj_want.as_mut_ptr(), mtx.0.as_ptr() as *const f32);
                        transform_points_normals_64(obj_got.as_mut_ptr(), mtx.0.as_ptr() as *const f32);
                    }
                    assert_eq!(arr_want, arr_got, "mismatch for count={count}");
                }
                TEST_IMAGE_BASE.store(0, core::sync::atomic::Ordering::Release);
            }

            #[test]
            fn bvh_next_hit_matches_retail_across_all_shapes() {
                let Some(s) = session(RVA_BVH_NEXT_HIT, BVH_PROLOGUE) else {
                    return;
                };
                TEST_IMAGE_BASE.store(s.base, core::sync::atomic::Ordering::Release);
                let stock: unsafe extern "win64" fn(*mut u8) -> usize =
                    unsafe { retail(s.base, RVA_BVH_NEXT_HIT) };
                let mut rng = Rng(0x4e38_fb00_1234_5678);

                // Build a 15-node binary BVH tree (7 internal + 8 leaves)
                #[repr(align(16))]
                struct Node([u8; 0x40]);
                for shape in [0u32, 2, 5, 6, 8, 9] {
                    for round in 0..25u32 {
                        let mut nodes: Vec<Node> = (0..15).map(|_| Node([0u8; 0x40])).collect();
                        for i in 0..15 {
                            for axis in 0..3 {
                                let lo = rng.f32_signed(10.0);
                                let hi = lo + rng.f32_signed(5.0).abs() + 0.5;
                                nodes[i].0[axis * 4..axis * 4 + 4].copy_from_slice(&lo.to_le_bytes());
                                nodes[i].0[0x10 + axis * 4..0x10 + axis * 4 + 4].copy_from_slice(&hi.to_le_bytes());
                            }
                        }
                        for i in 0..7 {
                            let l = nodes[2 * i + 1].0.as_ptr() as usize;
                            let r = nodes[2 * i + 2].0.as_ptr() as usize;
                            nodes[i].0[0x30..0x38].copy_from_slice(&l.to_le_bytes());
                            nodes[i].0[0x38..0x40].copy_from_slice(&r.to_le_bytes());
                        }
                        for i in 7..15 {
                            let payload = 0x1000usize + i;
                            nodes[i].0[0x30..0x38].copy_from_slice(&payload.to_le_bytes());
                            nodes[i].0[0x38..0x40].copy_from_slice(&0usize.to_le_bytes());
                        }

                        let mut stack_want = [0usize; 64];
                        let mut stack_got = [0usize; 64];
                        stack_want[0] = nodes[0].0.as_ptr() as usize;
                        stack_got[0] = nodes[0].0.as_ptr() as usize;

                        let mut iter_want = Aligned([0u8; 0xb0]);
                        for k in 0..32 {
                            let v = rng.f32_signed(8.0).to_le_bytes();
                            iter_want.0[k * 4..k * 4 + 4].copy_from_slice(&v);
                        }
                        iter_want.0[0x80..0x84].copy_from_slice(&shape.to_le_bytes());
                        iter_want.0[0x90..0x94].copy_from_slice(&64u32.to_le_bytes());
                        iter_want.0[0x94..0x98].copy_from_slice(&1u32.to_le_bytes());
                        let mut iter_got = Aligned(iter_want.0);
                        iter_want.0[0x98..0xa0].copy_from_slice(&(stack_want.as_mut_ptr() as usize).to_le_bytes());
                        iter_got.0[0x98..0xa0].copy_from_slice(&(stack_got.as_mut_ptr() as usize).to_le_bytes());

                        loop {
                            let rw = unsafe { stock(iter_want.0.as_mut_ptr()) };
                            let rg = unsafe { bvh_next_hit(iter_got.0.as_mut_ptr()) };
                            assert_eq!(rw, rg, "shape {shape} round {round}");
                            assert_eq!(iter_want.0[0x94..0x98], iter_got.0[0x94..0x98]);
                            if rw == 0 {
                                break;
                            }
                        }
                    }
                }
                TEST_IMAGE_BASE.store(0, core::sync::atomic::Ordering::Release);
            }

            #[test]
            fn curve_eval_group_matches_retail() {
                let Some(s) = session(RVA_CURVE_EVAL_GROUP, CURVE_PROLOGUE) else {
                    return;
                };
                TEST_IMAGE_BASE.store(s.base, core::sync::atomic::Ordering::Release);
                let stock: unsafe extern "win64" fn(
                    *const u8, *mut f32, *const f32, *const f32, *const u8, *const u8,
                ) = unsafe { retail(s.base, RVA_CURVE_EVAL_GROUP) };
                let mut rng = Rng(0x4e4b_e500_feed_face);

                #[repr(align(16))]
                struct Kf([u8; 32]);
                #[repr(align(16))]
                struct Entry([u8; 0x30]);

                for mode in [0u8, 1, 2, 3, 4] {
                    for round in 0..40u32 {
                        let count = rng.range(0, 8);
                        let mut kfs: Vec<Vec<Kf>> = Vec::with_capacity(count);
                        let mut fallbacks: Vec<Aligned<16>> = Vec::with_capacity(count);
                        let mut entries: Vec<Entry> = Vec::with_capacity(count);
                        for _ in 0..count {
                            let kcnt = rng.range(0, 6);
                            let mut kv = Vec::with_capacity(kcnt);
                            let mut t = -1.0f32;
                            for j in 0..kcnt {
                                let dt = 0.2 + rng.f32_signed(0.5).abs();
                                if j > 0 {
                                    t += dt;
                                }
                                let mut kf = Kf([0u8; 32]);
                                kf.0[0..4].copy_from_slice(&t.to_le_bytes());
                                kf.0[4..8].copy_from_slice(&(1.0f32 / dt).to_le_bytes());
                                for lane in 0..4 {
                                    kf.0[0x10 + lane * 4..0x14 + lane * 4]
                                        .copy_from_slice(&rng.f32_signed(3.0).to_le_bytes());
                                }
                                kv.push(kf);
                            }
                            let mut fb = Aligned([0u8; 16]);
                            for lane in 0..4 {
                                fb.0[lane * 4..lane * 4 + 4].copy_from_slice(&rng.f32_signed(2.0).to_le_bytes());
                            }
                            kfs.push(kv);
                            fallbacks.push(fb);
                        }
                        for i in 0..count {
                            let mut e = Entry([0u8; 0x30]);
                            let kp = if kfs[i].is_empty() { 0usize } else { kfs[i].as_ptr() as usize };
                            let fp = if rng.range(0, 2) == 0 { 0usize } else { fallbacks[i].0.as_ptr() as usize };
                            e.0[0..8].copy_from_slice(&kp.to_le_bytes());
                            e.0[8..10].copy_from_slice(&(kfs[i].len() as u16).to_le_bytes());
                            e.0[0x18..0x20].copy_from_slice(&fp.to_le_bytes());
                            let w_idx = rng.range(0, 10) as i32;
                            e.0[0x20..0x24].copy_from_slice(&w_idx.to_le_bytes());
                            e.0[0x24] = rng.range(0, 6) as u8;
                            e.0[0x25] = rng.range(0, 2) as u8;
                            e.0[0x26] = rng.range(0, 3) as u8;
                            entries.push(e);
                        }

                        let mut grp = Aligned([0u8; 32]);
                        let ep = if entries.is_empty() { 0usize } else { entries.as_ptr() as usize };
                        grp.0[0..8].copy_from_slice(&ep.to_le_bytes());
                        grp.0[8..10].copy_from_slice(&(count as u16).to_le_bytes());
                        grp.0[0x14] = mode;

                        let mut wa = [0u8; 10];
                        let mut wb = [0u8; 10];
                        for j in 0..10 {
                            wa[j] = if rng.range(0, 3) == 0 { 0 } else { rng.next() as u8 };
                            wb[j] = if rng.range(0, 3) == 0 { 0 } else { rng.next() as u8 };
                        }
                        let mut base_v = Aligned([0u8; 16]);
                        let mut time_v = Aligned([0u8; 16]);
                        let t0 = rng.f32_signed(3.0);
                        let splat = round % 4 != 0;
                        for lane in 0..4 {
                            base_v.0[lane * 4..lane * 4 + 4].copy_from_slice(&rng.f32_signed(4.0).to_le_bytes());
                            let tv = if splat { t0 } else { rng.f32_signed(3.0) };
                            time_v.0[lane * 4..lane * 4 + 4].copy_from_slice(&tv.to_le_bytes());
                        }

                        let mut out_want = Aligned([0u8; 16]);
                        let mut out_got = Aligned([0u8; 16]);
                        unsafe {
                            stock(
                                grp.0.as_ptr(),
                                out_want.0.as_mut_ptr() as *mut f32,
                                base_v.0.as_ptr() as *const f32,
                                time_v.0.as_ptr() as *const f32,
                                wa.as_ptr(),
                                wb.as_ptr(),
                            );
                            curve_eval_group(
                                grp.0.as_ptr(),
                                out_got.0.as_mut_ptr() as *mut f32,
                                base_v.0.as_ptr() as *const f32,
                                time_v.0.as_ptr() as *const f32,
                                wa.as_ptr(),
                                wb.as_ptr(),
                            );
                        }
                        assert_eq!(out_want.0, out_got.0, "mode {mode} round {round} count {count} splat {splat}");
                    }
                }
                TEST_IMAGE_BASE.store(0, core::sync::atomic::Ordering::Release);
            }

            #[test]
            fn curve_eval_group_empty_modes_match_retail() {
                let Some(s) = session(RVA_CURVE_EVAL_GROUP, CURVE_PROLOGUE) else {
                    return;
                };
                TEST_IMAGE_BASE.store(s.base, core::sync::atomic::Ordering::Release);
                let stock: unsafe extern "win64" fn(
                    *const u8, *mut f32, *const f32, *const f32, *const u8, *const u8,
                ) = unsafe { retail(s.base, RVA_CURVE_EVAL_GROUP) };

                let wa = [0u8; 10];
                let wb = [0u8; 10];
                let time_v = Aligned([0u8; 16]);
                let bases: [([f32; 4], &str); 3] = [
                    ([1.0, 1.0, 1.0, 1.0], "ones"),
                    ([-0.0, -0.0, -0.0, -0.0], "neg_zero"),
                    ([1.0, -0.0, -3.5, 0.0], "mixed"),
                ];

                for mode in [0u8, 1, 2, 3, 4] {
                    let mut grp = Aligned([0u8; 32]);
                    grp.0[0x14] = mode;
                    for (vals, label) in bases {
                        let mut base_v = Aligned([0u8; 16]);
                        for lane in 0..4 {
                            base_v.0[lane * 4..lane * 4 + 4].copy_from_slice(&vals[lane].to_le_bytes());
                        }
                        let mut out_want = Aligned([0xcc; 16]);
                        let mut out_got = Aligned([0xdd; 16]);
                        unsafe {
                            stock(
                                grp.0.as_ptr(),
                                out_want.0.as_mut_ptr() as *mut f32,
                                base_v.0.as_ptr() as *const f32,
                                time_v.0.as_ptr() as *const f32,
                                wa.as_ptr(),
                                wb.as_ptr(),
                            );
                            curve_eval_group(
                                grp.0.as_ptr(),
                                out_got.0.as_mut_ptr() as *mut f32,
                                base_v.0.as_ptr() as *const f32,
                                time_v.0.as_ptr() as *const f32,
                                wa.as_ptr(),
                                wb.as_ptr(),
                            );
                        }
                        assert_eq!(out_want.0, out_got.0, "empty group mismatch mode={mode} base={label}");
                        if mode == 0 || mode == 3 {
                            assert_eq!(out_got.0, [0u8; 16], "mode={mode} empty group must store +0.0");
                        } else {
                            assert_eq!(out_got.0, base_v.0, "mode={mode} empty group must preserve base bits");
                        }
                    }
                }
                TEST_IMAGE_BASE.store(0, core::sync::atomic::Ordering::Release);
            }

            #[test]
            fn curve_eval_group_nan_timestamp_matches_retail() {
                let Some(s) = session(RVA_CURVE_EVAL_GROUP, CURVE_PROLOGUE) else {
                    return;
                };
                TEST_IMAGE_BASE.store(s.base, core::sync::atomic::Ordering::Release);
                let stock: unsafe extern "win64" fn(
                    *const u8, *mut f32, *const f32, *const f32, *const u8, *const u8,
                ) = unsafe { retail(s.base, RVA_CURVE_EVAL_GROUP) };

                #[repr(align(16))]
                struct Kf([u8; 32]);
                #[repr(align(16))]
                struct Entry([u8; 0x30]);

                let mut kfs = [Kf([0u8; 32]), Kf([0u8; 32])];
                // Keyframe 0: t = 0.0, inv_dt = 0.0, value = [1.0; 4]
                kfs[0].0[0..4].copy_from_slice(&0.0f32.to_le_bytes());
                for lane in 0..4 {
                    kfs[0].0[0x10 + lane * 4..0x14 + lane * 4].copy_from_slice(&1.0f32.to_le_bytes());
                }
                // Keyframe 1: t = NaN, inv_dt = 1.0, value = [2.0; 4]
                kfs[1].0[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
                kfs[1].0[4..8].copy_from_slice(&1.0f32.to_le_bytes());
                for lane in 0..4 {
                    kfs[1].0[0x10 + lane * 4..0x14 + lane * 4].copy_from_slice(&2.0f32.to_le_bytes());
                }

                let wa = [255u8; 10];
                let wb = [255u8; 10];
                let mut base_v = Aligned([0u8; 16]);
                let time_v = Aligned([0u8; 16]); // splat 0.0

                for (mode, f26, base_val_f, check_two) in [
                    (1u8, 0u8, 0.0f32, true),
                    (2u8, 0u8, 0.0f32, true),
                    (1u8, 1u8, 1.0f32, true),
                ] {
                    for lane in 0..4 {
                        base_v.0[lane * 4..lane * 4 + 4].copy_from_slice(&base_val_f.to_le_bytes());
                    }
                    let mut entry = Entry([0u8; 0x30]);
                    entry.0[0..8].copy_from_slice(&(kfs.as_ptr() as usize).to_le_bytes());
                    entry.0[8..10].copy_from_slice(&2u16.to_le_bytes());
                    entry.0[0x20..0x24].copy_from_slice(&0i32.to_le_bytes());
                    entry.0[0x24] = 0;
                    entry.0[0x25] = 0;
                    entry.0[0x26] = f26;

                    let mut grp = Aligned([0u8; 32]);
                    grp.0[0..8].copy_from_slice(&(core::ptr::addr_of!(entry) as usize).to_le_bytes());
                    grp.0[8..10].copy_from_slice(&1u16.to_le_bytes());
                    grp.0[0x14] = mode;

                    let mut out_want = Aligned([0u8; 16]);
                    let mut out_got = Aligned([0u8; 16]);
                    unsafe {
                        stock(
                            grp.0.as_ptr(),
                            out_want.0.as_mut_ptr() as *mut f32,
                            base_v.0.as_ptr() as *const f32,
                            time_v.0.as_ptr() as *const f32,
                            wa.as_ptr(),
                            wb.as_ptr(),
                        );
                        curve_eval_group(
                            grp.0.as_ptr(),
                            out_got.0.as_mut_ptr() as *mut f32,
                            base_v.0.as_ptr() as *const f32,
                            time_v.0.as_ptr() as *const f32,
                            wa.as_ptr(),
                            wb.as_ptr(),
                        );
                    }
                    assert_eq!(out_want.0, out_got.0, "NaN timestamp mismatch mode={mode} f26={f26}");
                    if check_two {
                        let mut two = [0u8; 16];
                        for lane in 0..4 {
                            two[lane * 4..lane * 4 + 4].copy_from_slice(&2.0f32.to_le_bytes());
                        }
                        assert_eq!(out_got.0, two, "expected 2.0 for NaN timestamp mode={mode} f26={f26}");
                    }
                }
                TEST_IMAGE_BASE.store(0, core::sync::atomic::Ordering::Release);
            }

            #[test]
            fn curve_eval_group_aliased_output_time_matches_retail() {
                let Some(s) = session(RVA_CURVE_EVAL_GROUP, CURVE_PROLOGUE) else {
                    return;
                };
                TEST_IMAGE_BASE.store(s.base, core::sync::atomic::Ordering::Release);
                let stock: unsafe extern "win64" fn(
                    *const u8, *mut f32, *const f32, *const f32, *const u8, *const u8,
                ) = unsafe { retail(s.base, RVA_CURVE_EVAL_GROUP) };

                #[repr(align(16))]
                struct Kf([u8; 32]);
                #[repr(align(16))]
                struct Entry([u8; 0x30]);

                // Pass 1 curve: returns [5.0; 4] at t = 0.25 (overwriting out == time from 0.25 to ~5.0)
                let mut kf_add = [Kf([0u8; 32])];
                kf_add[0].0[0..4].copy_from_slice(&0.0f32.to_le_bytes());
                for lane in 0..4 {
                    kf_add[0].0[0x10 + lane * 4..0x14 + lane * 4].copy_from_slice(&5.0f32.to_le_bytes());
                }

                // Pass 2 (multiply) curve: t=0.0 -> 2.0, t=1.0 -> 10.0
                // At original t=0.25 -> val=4.0; if overwritten t=5.0 were read -> val=10.0!
                let mut kf_mul = [Kf([0u8; 32]), Kf([0u8; 32])];
                kf_mul[0].0[0..4].copy_from_slice(&0.0f32.to_le_bytes());
                kf_mul[1].0[0..4].copy_from_slice(&1.0f32.to_le_bytes());
                kf_mul[1].0[4..8].copy_from_slice(&1.0f32.to_le_bytes());
                for lane in 0..4 {
                    kf_mul[0].0[0x10 + lane * 4..0x14 + lane * 4].copy_from_slice(&2.0f32.to_le_bytes());
                    kf_mul[1].0[0x10 + lane * 4..0x14 + lane * 4].copy_from_slice(&10.0f32.to_le_bytes());
                }

                let mut entries = [Entry([0u8; 0x30]), Entry([0u8; 0x30])];
                entries[0].0[0..8].copy_from_slice(&(kf_add.as_ptr() as usize).to_le_bytes());
                entries[0].0[8..10].copy_from_slice(&1u16.to_le_bytes());
                entries[0].0[0x20..0x24].copy_from_slice(&0i32.to_le_bytes());
                entries[0].0[0x26] = 0; // add/blend pass

                entries[1].0[0..8].copy_from_slice(&(kf_mul.as_ptr() as usize).to_le_bytes());
                entries[1].0[8..10].copy_from_slice(&2u16.to_le_bytes());
                entries[1].0[0x20..0x24].copy_from_slice(&1i32.to_le_bytes());
                entries[1].0[0x26] = 1; // multiply pass

                let wa = [255u8; 10];
                let wb = [255u8; 10];
                let mut base_v = Aligned([0u8; 16]);
                for lane in 0..4 {
                    base_v.0[lane * 4..lane * 4 + 4].copy_from_slice(&1.0f32.to_le_bytes());
                }

                for mode in [0u8, 1, 2, 3, 4] {
                    let mut grp = Aligned([0u8; 32]);
                    grp.0[0..8].copy_from_slice(&(entries.as_ptr() as usize).to_le_bytes());
                    grp.0[8..10].copy_from_slice(&2u16.to_le_bytes());
                    grp.0[0x14] = mode;

                    let mut alias_want = Aligned([0u8; 16]);
                    let mut alias_got = Aligned([0u8; 16]);
                    for lane in 0..4 {
                        let t_bytes = 0.25f32.to_le_bytes();
                        alias_want.0[lane * 4..lane * 4 + 4].copy_from_slice(&t_bytes);
                        alias_got.0[lane * 4..lane * 4 + 4].copy_from_slice(&t_bytes);
                    }
                    unsafe {
                        stock(
                            grp.0.as_ptr(),
                            alias_want.0.as_mut_ptr() as *mut f32,
                            base_v.0.as_ptr() as *const f32,
                            alias_want.0.as_ptr() as *const f32,
                            wa.as_ptr(),
                            wb.as_ptr(),
                        );
                        curve_eval_group(
                            grp.0.as_ptr(),
                            alias_got.0.as_mut_ptr() as *mut f32,
                            base_v.0.as_ptr() as *const f32,
                            alias_got.0.as_ptr() as *const f32,
                            wa.as_ptr(),
                            wb.as_ptr(),
                        );
                    }
                    assert_eq!(alias_want.0, alias_got.0, "aliased output==time mismatch mode={mode}");
                    if mode == 1 || mode == 2 {
                        // Pass 1 yields 5.0; pass 2 at snapshotted t=0.25 multiplies by 4.0 -> 20.0 (not 50.0!)
                        let got0 = f32::from_le_bytes(alias_got.0[0..4].try_into().unwrap());
                        assert!((got0 - 20.0).abs() < 1e-4, "mode={mode} expected ~20.0 from snapshotted time, got {got0}");
                    }
                }
                TEST_IMAGE_BASE.store(0, core::sync::atomic::Ordering::Release);
            }
        }
    }
}
