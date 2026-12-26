//! Wave 7b Xbox replacements screened against live snapshots.

use crate::xbox_rip::RipEntry;

pub(crate) fn entries() -> &'static [RipEntry] {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("bmi2")
    {
        return imp::entries();
    }
    &[]
}

#[cfg(target_arch = "x86_64")]
mod imp {
    use crate::xbox_rip::{ReturnAbi, RipEntry, image_base};
    use core::arch::x86_64::*;
    use core::ptr::{read_unaligned, write_unaligned};
    use std::sync::LazyLock;

    const CAPACITY: u32 = 0x1200;
    const BLOCK: u32 = 0x100;
    const TAP_COUNT: usize = 22;
    const TAP_INDICES: usize = 0x5b4;
    const RING_BASE: usize = 0x5e0;
    const CURSOR: usize = 0x5e8;
    const TAP_POINTERS_RVA: usize = 0x9aeb580;
    const PCM_SCALE: f32 = f32::from_bits(0x46ff_fe00);

    pub(super) fn entries() -> &'static [RipEntry] {
        static ENTRIES: LazyLock<[RipEntry; 2]> = LazyLock::new(|| {
            [
                RipEntry {
                    rva: 0x4dcd260,
                    func_key: "GAME+0x4dcd260",
                    group: "wave7b_live",
                    name: "publish_pcm_ring_taps",
                    func_ptr: publish_pcm_ring_taps as *const () as usize,
                    return_abi: ReturnAbi::Void,
                    needs_image_base: true,
                    live_verified_winner: false,
                },
                RipEntry {
                    rva: 0x5241d60,
                    func_key: "GAME+0x5241d60",
                    group: "wave7b_live",
                    name: "interior_segment_distance",
                    func_ptr: interior_segment_distance as *const () as usize,
                    return_abi: ReturnAbi::U8,
                    needs_image_base: false,
                    live_verified_winner: false,
                },
            ]
        });
        &*ENTRIES
    }

    fn overlaps(a: usize, a_len: usize, b: usize, b_len: usize) -> bool {
        b.wrapping_sub(a) < a_len || a.wrapping_sub(b) < b_len
    }

    #[inline]
    fn tap_address(ring: usize, cursor: u32, delay: u16) -> usize {
        let offset = cursor.wrapping_add(CAPACITY).wrapping_sub(u32::from(delay)) % CAPACITY;
        if delay != u16::MAX && offset <= CAPACITY - BLOCK {
            ring.wrapping_add(offset as usize * 2)
        } else {
            0
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_four_taps(dst: *mut usize, ring: usize, cursor: u32, indices: __m128i) {
        let delays = _mm256_cvtepu16_epi64(indices);
        let distance = _mm256_sub_epi32(
            _mm256_set1_epi64x(cursor.wrapping_add(CAPACITY) as i64),
            delays,
        );
        // Retail computes an unsigned 32-bit remainder by 4608 with this reciprocal.
        let product = _mm256_mul_epu32(distance, _mm256_set1_epi64x(0x38e3_8e39));
        let quotient = _mm256_srli_epi64::<42>(product);
        let offset = _mm256_sub_epi32(
            distance,
            _mm256_mullo_epi32(quotient, _mm256_set1_epi32(CAPACITY as i32)),
        );
        let out_of_range =
            _mm256_cmpgt_epi64(offset, _mm256_set1_epi64x((CAPACITY - BLOCK) as i64));
        let disabled = _mm256_cmpeq_epi64(delays, _mm256_set1_epi64x(i64::from(u16::MAX)));
        let addresses = _mm256_add_epi64(
            _mm256_set1_epi64x(ring as i64),
            _mm256_slli_epi64::<1>(offset),
        );
        unsafe {
            _mm256_storeu_si256(
                dst.cast(),
                _mm256_andnot_si256(_mm256_or_si256(out_of_range, disabled), addresses),
            )
        };
    }

    #[target_feature(enable = "avx2")]
    unsafe extern "win64" fn publish_pcm_ring_taps(ctx: *mut u8, samples: *const f32) {
        unsafe {
            publish(
                ctx,
                samples,
                (image_base() + TAP_POINTERS_RVA) as *mut usize,
            )
        };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn publish(ctx: *mut u8, samples: *const f32, taps: *mut usize) {
        unsafe {
            let indices = ctx.add(TAP_INDICES).cast::<u16>();
            let mut ring = read_unaligned(ctx.add(RING_BASE).cast::<usize>());
            let mut cursor = read_unaligned(ctx.add(CURSOR).cast::<u32>());
            let mut first_scalar = 0;
            if !overlaps(indices as usize, 20 * 2, taps as usize, 20 * 8) {
                let indices = indices.cast::<__m128i>();
                let first = _mm_loadu_si128(indices);
                let second = _mm_loadu_si128(indices.add(1));
                let last = _mm_loadl_epi64(indices.add(2));
                store_four_taps(taps, ring, cursor, first);
                store_four_taps(taps.add(4), ring, cursor, _mm_srli_si128::<8>(first));
                store_four_taps(taps.add(8), ring, cursor, second);
                store_four_taps(taps.add(12), ring, cursor, _mm_srli_si128::<8>(second));
                store_four_taps(taps.add(16), ring, cursor, last);
                first_scalar = 20;
            }
            for index in first_scalar..20 {
                write_unaligned(
                    taps.add(index),
                    tap_address(ring, cursor, read_unaligned(indices.add(index))),
                );
            }

            // Retail refreshes both fields after publishing the first twenty taps.
            ring = read_unaligned(ctx.add(RING_BASE).cast::<usize>());
            cursor = read_unaligned(ctx.add(CURSOR).cast::<u32>());
            for index in 20..TAP_COUNT {
                write_unaligned(
                    taps.add(index),
                    tap_address(ring, cursor, read_unaligned(indices.add(index))),
                );
            }
            let mut next = cursor.wrapping_add(BLOCK);
            ctx.add(0xa6).write(0);
            if next <= CAPACITY {
                let dst = (ring.wrapping_add(cursor as usize * 2)) as *mut i16;
                let gain = _mm256_set1_ps(PCM_SCALE);
                for i in (0..BLOCK as usize).step_by(8) {
                    let scaled = _mm256_mul_ps(gain, _mm256_loadu_ps(samples.add(i)));
                    let int = _mm256_cvtps_epi32(scaled);
                    let pcm = _mm_packs_epi32(
                        _mm256_castsi256_si128(int),
                        _mm256_extracti128_si256::<1>(int),
                    );
                    _mm_storeu_si128(dst.add(i).cast(), pcm);
                }
                next = read_unaligned(ctx.add(CURSOR).cast::<u32>()).wrapping_add(BLOCK);
            }
            write_unaligned(
                ctx.add(CURSOR).cast::<u32>(),
                if next < CAPACITY { next } else { 0 },
            );
        }
    }

    const SEGMENT_MIN_LEN_SQ: f32 = f32::from_bits(0x2b8c_bccc);
    const SEGMENT_MIN_T: f32 = f32::from_bits(0x3727_c5ac);
    const SEGMENT_MAX_T: f32 = f32::from_bits(0x3f7f_ff58);

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn interior_projection(direction: __m128, relative: __m128) -> __m128 {
        let zero = _mm_setzero_ps();
        let one = _mm_set1_ps(1.0);
        let len = _mm_dp_ps::<0x7f>(direction, direction);
        let dot = _mm_dp_ps::<0x7f>(relative, direction);
        let rcp = _mm_rcp_ps(len);
        let correction = _mm_fmsub_ps(rcp, len, one);
        let reciprocal = _mm_fnmadd_ps(correction, rcp, rcp);
        let t = _mm_min_ps(_mm_max_ps(_mm_mul_ps(reciprocal, dot), zero), one);
        _mm_and_ps(_mm_cmplt_ps(_mm_set1_ps(SEGMENT_MIN_LEN_SQ), len), t)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn interior(t: __m128) -> bool {
        let t = _mm_cvtss_f32(t);
        SEGMENT_MIN_T < t && t < SEGMENT_MAX_T
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn dot3_sum(parts: __m128) -> __m128 {
        let parts = _mm_blend_ps::<8>(parts, _mm_setzero_ps());
        let pair = _mm_hadd_ps(parts, parts);
        _mm_hadd_ps(pair, pair)
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe extern "win64" fn interior_segment_distance(
        endpoints: *const f32,
        query: *const f32,
        output: *mut f32,
    ) -> u8 {
        unsafe {
            let a = _mm_loadu_ps(endpoints);
            let ab = _mm_sub_ps(_mm_loadu_ps(endpoints.add(4)), a);
            let relative = _mm_sub_ps(_mm_loadu_ps(query), a);
            let len = _mm_dp_ps::<0x71>(ab, ab);
            let dot = _mm_dp_ps::<0x71>(relative, ab);
            // The refined reciprocal's relative error is below the distance
            // from 1 to SEGMENT_MAX_T. A zero approximation also rejects.
            // The sentinel store must precede the load for an overlapping query.
            if _mm_cvtss_f32(dot) >= _mm_cvtss_f32(len)
                && output.addr().wrapping_sub(query.addr()).wrapping_add(3) >= 19
            {
                write_unaligned(output, 10000.0);
                return 0;
            }
            interior_segment_distance_full(endpoints, query, output)
        }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    unsafe extern "win64" fn interior_segment_distance_full(
        endpoints: *const f32,
        query: *const f32,
        output: *mut f32,
    ) -> u8 {
        unsafe {
            let a = _mm_loadu_ps(endpoints);
            let b = _mm_loadu_ps(endpoints.add(4));
            let d = _mm_loadu_ps(endpoints.add(8));
            let c = _mm_loadu_ps(endpoints.add(12));
            write_unaligned(output, 10000.0);

            let p = _mm_loadu_ps(query);
            let ab = _mm_sub_ps(b, a);
            let ta = interior_projection(ab, _mm_sub_ps(p, a));
            if !interior(ta) {
                return 0;
            }
            let cd = _mm_sub_ps(d, c);
            let tc = interior_projection(cd, _mm_sub_ps(p, c));
            if !interior(tc) {
                return 0;
            }

            let near_a = _mm_fmadd_ps(ta, ab, a);
            let near_c = _mm_fmadd_ps(tc, cd, c);
            let bridge = _mm_sub_ps(near_c, near_a);
            let tb = interior_projection(bridge, _mm_sub_ps(p, near_a));
            if !interior(tb) {
                return 0;
            }
            let diff = _mm_sub_ps(_mm_fmadd_ps(tb, bridge, near_a), p);
            let len_sq = dot3_sum(_mm_mul_ps(diff, diff));
            let r = _mm_rsqrt_ss(len_sq);
            let r_squared_len = _mm_mul_ss(_mm_mul_ss(r, r), len_sq);
            let correction = _mm_fmadd_ss(_mm_set_ss(-0.5), r_squared_len, _mm_set_ss(0.5));
            let root = _mm_mul_ss(_mm_fmadd_ss(correction, r, r), len_sq);
            let min_len_sq = _mm_set_ss(f32::from_bits(0x00800000));
            let distance = _mm_and_ps(_mm_cmple_ss(min_len_sq, len_sq), root);
            write_unaligned(output, _mm_cvtss_f32(distance));

            // The retail normal check reloads both buffers after storing distance.
            let p = _mm_loadu_ps(query);
            let a = _mm_loadu_ps(endpoints);
            let b = _mm_loadu_ps(endpoints.add(4));
            let d = _mm_loadu_ps(endpoints.add(8));
            let ba = _mm_sub_ps(a, b);
            let db = _mm_sub_ps(b, d);
            let ba_yzx = _mm_shuffle_ps::<0xc9>(ba, ba);
            let ba_zxy = _mm_shuffle_ps::<0xd2>(ba, ba);
            let db_yzx = _mm_shuffle_ps::<0xc9>(db, db);
            let db_zxy = _mm_shuffle_ps::<0xd2>(db, db);
            let normal = _mm_fnmadd_ps(db_yzx, ba_zxy, _mm_mul_ps(db_zxy, ba_yzx));
            let side = _mm_cvtss_f32(dot3_sum(_mm_mul_ps(_mm_sub_ps(p, b), normal)));
            if side < 0.0 {
                write_unaligned(
                    output,
                    f32::from_bits(_mm_cvtss_f32(distance).to_bits() ^ 0x8000_0000),
                );
            }
            1
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        const CTX_BYTES: usize = 0x600;

        fn set_ring(ctx: &mut [u8; CTX_BYTES], ring: usize, cursor: u32) {
            ctx[0xa6] = 0x7f;
            ctx[RING_BASE..RING_BASE + 8].copy_from_slice(&ring.to_le_bytes());
            ctx[CURSOR..CURSOR + 4].copy_from_slice(&cursor.to_le_bytes());
        }

        fn cursor(ctx: &[u8; CTX_BYTES]) -> u32 {
            u32::from_le_bytes(ctx[CURSOR..CURSOR + 4].try_into().unwrap())
        }

        fn reference_slot(ring: usize, cursor: u32, delay: u16) -> usize {
            let delta = (i64::from(cursor) + 4608 - i64::from(delay)).rem_euclid(1 << 32);
            let index = delta % 4608;
            if delay == 65535 || index + 256 > 4608 {
                0
            } else {
                ring + index as usize * 2
            }
        }

        fn reference_sample(value: f32) -> i16 {
            let fixed = (value * 32767.0).round_ties_even();
            if fixed.is_nan() || !(-2147483648.0..2147483648.0).contains(&fixed) {
                i16::MIN
            } else {
                (fixed as i32).clamp(i16::MIN.into(), i16::MAX.into()) as i16
            }
        }

        #[test]
        fn tap_table_publishes_all_slots_and_suppresses_invalid_blocks() {
            if crate::xbox_rip_w7b::entries().is_empty() {
                return;
            }
            let mut ctx = [0; CTX_BYTES];
            let ring = 0x1234_5678_0000;
            let position = 0x1108;
            let indices = [
                65535u16, 0, 1, 8, 9, 0x11ff, 0x1200, 0x1251, 0x8009, 14, 15, 4096, 0x9000, 0x7199,
                100, 511, 13, 899, 912, 65535, 17, 0,
            ];
            set_ring(&mut ctx, ring, position);
            for (pair, delay) in ctx[TAP_INDICES..TAP_INDICES + 44]
                .chunks_exact_mut(2)
                .zip(indices)
            {
                pair.copy_from_slice(&delay.to_le_bytes());
            }
            let mut taps = [usize::MAX; 24];
            // No sample buffer is reachable when the block would cross the ring end.
            unsafe {
                publish(
                    ctx.as_mut_ptr(),
                    core::ptr::null(),
                    taps.as_mut_ptr().add(1),
                )
            };
            let expected = indices.map(|delay| reference_slot(ring, position, delay));
            assert_eq!(taps[1..23], expected);
            assert_eq!([taps[0], taps[23]], [usize::MAX; 2]);
            assert_eq!(ctx[0xa6], 0);
            assert_eq!(cursor(&ctx), 0);
        }

        #[test]
        fn pcm_conversion_rounds_saturates_and_wraps_at_ring_boundary() {
            if crate::xbox_rip_w7b::entries().is_empty() {
                return;
            }
            let mut ctx = [0; CTX_BYTES];
            let mut ring = [17i16; 4608];
            let mut taps = [0; TAP_COUNT];
            let pattern = [
                0.5 / 32767.0,
                1.5 / 32767.0,
                -2.5 / 32767.0,
                -3.5 / 32767.0,
                1.0,
                -1.0,
                2.0,
                -2.0,
                100000.0,
                -100000.0,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::from_bits(0x7f80_0001),
                f32::from_bits(0xffc0_1234),
                -0.0,
                0.125,
            ];
            let samples: [f32; 256] = core::array::from_fn(|i| pattern[i % pattern.len()]);
            for position in [0, 0x1100] {
                set_ring(&mut ctx, ring.as_mut_ptr().expose_provenance(), position);
                ring.fill(17);
                unsafe { publish(ctx.as_mut_ptr(), samples.as_ptr(), taps.as_mut_ptr()) };
                let start = position as usize;
                let end = start + 256;
                assert_eq!(ring[start..end], samples.map(reference_sample));
                assert!(
                    ring[..start]
                        .iter()
                        .chain(&ring[end..])
                        .all(|&sample| sample == 17)
                );
                assert_eq!(cursor(&ctx), if position == 0 { 256 } else { 0 });
                assert_eq!(taps, [ring.as_ptr().wrapping_add(start).addr(); TAP_COUNT]);
            }
        }

        #[test]
        fn overlapping_pcm_observes_each_eight_sample_store_before_the_next_load() {
            if crate::xbox_rip_w7b::entries().is_empty() {
                return;
            }
            let mut ctx = [0; CTX_BYTES];
            let mut work: [f32; 270] = core::array::from_fn(|i| i as f32 / 270.0);
            let mut expected = work.map(f32::to_bits);
            let mut taps = [0; TAP_COUNT];
            // The first store replaces half of the following source group.
            let dst = work.as_mut_ptr().wrapping_add(8);
            for i in (0..256).step_by(8) {
                let input: [u32; 8] = expected[i..i + 8].try_into().unwrap();
                let out = input.map(|value| reference_sample(f32::from_bits(value)) as u16);
                for lane in 0..4 {
                    expected[8 + i / 2 + lane] =
                        u32::from(out[lane * 2]) | (u32::from(out[lane * 2 + 1]) << 16);
                }
            }
            set_ring(&mut ctx, dst.expose_provenance(), 0);
            unsafe { publish(ctx.as_mut_ptr(), work.as_ptr(), taps.as_mut_ptr()) };
            assert_eq!(work.map(f32::to_bits), expected);
        }

        #[test]
        fn segment_distance_rejects_endpoints_and_round_trips_the_sign() {
            if crate::xbox_rip_w7b::entries().is_empty() {
                return;
            }
            let endpoints = [
                0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            ];
            for (x, z, expected_return, expected) in [
                (0.5, 2.0, 1, 2.0),
                (0.5, -2.0, 1, -2.0),
                (1.0, 2.0, 0, 10000.0),
                (3.0, 2.0, 0, 10000.0),
                (f32::NAN, 2.0, 0, 10000.0),
            ] {
                let point = [x, 0.5, z, f32::from_bits(0x7fc0_abcd)];
                let mut actual = 0.0;
                let hit = unsafe {
                    interior_segment_distance(endpoints.as_ptr(), point.as_ptr(), &mut actual)
                };
                assert_eq!(hit, expected_return);
                assert!(
                    (actual - expected).abs() < 0.000001,
                    "{actual} != {expected}"
                );
            }
        }

        #[test]
        fn segment_distance_reads_an_aliased_query_after_writing_the_sentinel() {
            if crate::xbox_rip_w7b::entries().is_empty() {
                return;
            }
            let endpoints = [
                0.0, 0.0, 9999.0, 0.0, 0.0, 0.0, 10001.0, 0.0, 0.0, 1.0, 10001.0, 0.0, 0.0, 1.0,
                9999.0, 0.0,
            ];
            let mut point = [2.0f32, 0.5, 10005.0, 0.0];
            let point_ptr = point.as_mut_ptr();
            let hit = unsafe {
                interior_segment_distance(endpoints.as_ptr(), point_ptr, point_ptr.add(2))
            };
            assert_eq!(hit, 1);
            assert!((point[2].abs() - 2.0).abs() < 0.000001);
        }
    }
}
