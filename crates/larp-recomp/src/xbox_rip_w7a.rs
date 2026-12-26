//! Wave 7a. Leave retail installed on CPUs without the required instructions.
//!
//! These Win64 entry points require valid title records and writable output
//! spans. In particular, packed tracks provide a lookahead word for metadata
//! and a lookahead vector for the lane streams, just as in the retail reader.
use crate::xbox_rip::{ReturnAbi, RipEntry};
use core::arch::x86_64::*;

pub(crate) fn entries() -> Vec<RipEntry> {
    if !(is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("bmi2"))
    {
        return Vec::new();
    }
    macro_rules! entry {
        ($rva:literal, $name:ident, $abi:ident, $base:literal) => {
            RipEntry {
                rva: $rva,
                func_key: concat!("GAME+", stringify!($rva)),
                group: "wave7a_live",
                name: stringify!($name),
                func_ptr: $name as *const () as usize,
                return_abi: ReturnAbi::$abi,
                needs_image_base: $base,
                live_verified_winner: false,
            }
        };
    }
    vec![
        entry!(0x4d9e570, dot_rows, Void, false),
        entry!(0x4ebef10, set_parameter, U8, false),
        entry!(0x4ebeeb0, set_unblocked_parameter, U8, true),
        entry!(0x4f3c8c0, sample_tracks, Void, false),
    ]
}

#[inline(always)]
unsafe fn read<T: Copy>(p: usize, offset: usize) -> T {
    unsafe { ((p + offset) as *const T).read_unaligned() }
}

// Each 160-byte record contributes nine float4s. The retail constructor zeros
// a scratch record before the conditional copy. Even a missing row must take
// the full arithmetic path (infinity * 0 and signed zeros are observable).
#[target_feature(enable = "avx2,fma")]
unsafe extern "win64" fn dot_rows(weights: *const f32, table: usize, result: usize) {
    unsafe {
        let rows: u32 = read(table, 0x64);
        if rows == 0 {
            return;
        }
        let available: u32 = read(table, 0x24);
        let out: *mut f32 = read(result, 8);
        let zero = [0.0f32; 36];
        for i in 0..rows {
            let row = if i < available {
                read::<*const f32>(table, 0x28).add(i as usize * 40)
            } else {
                zero.as_ptr()
            };
            let mut acc = _mm_mul_ps(_mm_loadu_ps(weights), _mm_loadu_ps(row));
            for j in 1..9 {
                acc = _mm_fmadd_ps(
                    _mm_loadu_ps(weights.add(4 * j)),
                    _mm_loadu_ps(row.add(4 * j)),
                    acc,
                );
            }
            let pairs = _mm_hadd_ps(acc, acc);
            _mm_store_ss(out.add(i as usize), _mm_hadd_ps(pairs, pairs));
        }
    }
}

// The page holds 16 interleaved (key, value) pairs. Ignore value lanes
// even if their bit pattern matches the key. Resolve duplicates in list order.
#[target_feature(enable = "avx2")]
unsafe extern "win64" fn set_parameter(mut page: usize, key: u32, value: f32) -> u8 {
    unsafe {
        let keys = _mm256_set1_epi32(key as i32);
        loop {
            let len = read::<u32>(page, 0x80) as usize;
            let mut i = 0;
            while i + 4 <= len {
                let block = _mm256_loadu_si256((page + 8 * i) as *const __m256i);
                let eq = _mm256_cmpeq_epi32(block, keys);
                let bits = _mm256_movemask_ps(_mm256_castsi256_ps(eq)) & 0x55;
                if bits != 0 {
                    i += bits.trailing_zeros() as usize / 2;
                    ((page + 8 * i + 4) as *mut f32).write_unaligned(value);
                    return 1;
                }
                i += 4;
            }
            while i < len && read::<u32>(page, 8 * i) != key {
                i += 1;
            }
            if i < len {
                ((page + 8 * i + 4) as *mut f32).write_unaligned(value);
                return 1;
            }
            page = read(page, 0x88);
            if page == 0 {
                return 0;
            }
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe extern "win64" fn set_unblocked_parameter(owner: usize, key: u32, value: f32) -> u8 {
    unsafe { set_allowed(owner, key, value, crate::xbox_rip::image_base() + 0x9eddf08) }
}

#[target_feature(enable = "avx2")]
unsafe fn set_allowed(owner: usize, key: u32, value: f32, pool: usize) -> u8 {
    unsafe {
        let count: u32 = read(owner, 0x5c);
        for i in 0..count {
            if read::<u32>(owner, 0x60 + 4 * i as usize) == key {
                return 0;
            }
        }
        let index: i16 = read(owner, 0xa2);
        if index < 0 {
            return 0;
        }
        let page = pool + 0x90 * index as usize;
        set_parameter(page, key, value);
        // The outer API reports acceptance, including a missing key.
        1
    }
}

#[inline(always)]
unsafe fn bits(p: usize, at: u32) -> u32 {
    unsafe { (read::<u64>(p, ((at >> 5) as usize) * 4) >> (at & 31)) as u32 }
}

// A group holds eight zigzag-coded second differences. Retail computes
// inclusive prefixes, carries lane 7 into the next group and sums the
// prefixes up to the requested sample. Equivalently delta i contributes
// max(sample-i, 0) times. All arithmetic here is modulo 2^32.
#[target_feature(enable = "avx2,bmi2")]
unsafe fn samples<const FIRST: bool>(
    p: usize,
    length: usize,
    block: u32,
    blocks: u32,
    sample: u32,
) -> __m128i {
    unsafe {
        // Each track starts with length in dwords, bit widths for block
        // offsets and bases, payload length in 32-byte chunks, scale, bias.
        // The bits after that header encode offsets, bases and unary widths.
        let header: u32 = read(p, 4);
        let offset_bits = header & 255;
        let base_bits = (header >> 8) & 255;
        let pos = 128u32.wrapping_add(block.wrapping_mul(offset_bits));
        let mut offset = _bzhi_u32(bits(p, pos), offset_bits);
        let next = _bzhi_u32(bits(p, pos.wrapping_add(offset_bits)), offset_bits);
        let base = _bzhi_u32(
            bits(
                p,
                128u32
                    .wrapping_add(blocks.wrapping_mul(offset_bits))
                    .wrapping_add(block.wrapping_mul(base_bits)),
            ),
            base_bits,
        ) as i32;
        if offset == next && block != blocks.wrapping_sub(1) {
            return _mm_set1_epi32(base);
        }
        let data = p + length - ((header >> 16) as usize) * 32;
        let mut widths = 128u32
            .wrapping_add(blocks.wrapping_mul(offset_bits + base_bits))
            .wrapping_add(block * 8)
            .wrapping_add(offset);
        let mut total = _mm256_setzero_si256();
        let mut slope = _mm256_setzero_si256();
        let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let mut weights = _mm256_sub_epi32(_mm256_set1_epi32(sample as i32), lanes);
        let groups = if FIRST { 1 } else { (sample >> 3) + 1 };
        for _ in 0..groups {
            let width = bits(p, widths).trailing_zeros();
            let addr = data + (offset & !31) as usize;
            let lo = _mm256_loadu_si256(addr as *const __m256i);
            let hi = _mm256_loadu_si256((addr + 32) as *const __m256i);
            let shift = (offset & 31) as i32;
            let packed = _mm256_or_si256(
                _mm256_srl_epi32(lo, _mm_cvtsi32_si128(shift)),
                _mm256_sll_epi32(hi, _mm_cvtsi32_si128(32 - shift)),
            );
            let raw = _mm256_and_si256(packed, _mm256_set1_epi32(_bzhi_u32(!0, width) as i32));
            let delta = _mm256_xor_si256(
                _mm256_srli_epi32::<1>(raw),
                _mm256_srai_epi32::<31>(_mm256_slli_epi32::<31>(raw)),
            );
            total = _mm256_add_epi32(
                total,
                _mm256_mullo_epi32(delta, _mm256_max_epi32(weights, _mm256_setzero_si256())),
            );
            slope = _mm256_add_epi32(
                slope,
                _mm256_andnot_si256(_mm256_srai_epi32::<31>(weights), delta),
            );
            weights = _mm256_sub_epi32(weights, _mm256_set1_epi32(8));
            offset = offset.wrapping_add(width);
            widths = widths.wrapping_add(width + 1);
        }
        let sums = _mm256_hadd_epi32(total, slope);
        let halves = _mm_add_epi32(
            _mm256_castsi256_si128(sums),
            _mm256_extracti128_si256::<1>(sums),
        );
        let pair = _mm_hadd_epi32(halves, halves);
        let x = _mm_add_epi32(_mm_set1_epi32(base), _mm_shuffle_epi32::<0>(pair));
        _mm_add_epi32(x, _mm_blend_epi32::<2>(_mm_setzero_si128(), pair))
    }
}

#[target_feature(enable = "avx2,bmi2,fma")]
unsafe extern "win64" fn sample_tracks(
    count: u32,
    p: usize,
    ids: *const u16,
    frame: u32,
    fraction: f32,
    out: *mut f32,
    map: *const u16,
    frames: u32,
    limit: u32,
) {
    unsafe {
        // Hoist the one-group path out of the track loop.
        if frame & 63 < 8 {
            sample_batch::<true>(count, p, ids, frame, fraction, out, map, frames, limit);
        } else {
            sample_batch::<false>(count, p, ids, frame, fraction, out, map, frames, limit);
        }
    }
}

#[target_feature(enable = "avx2,bmi2,fma")]
unsafe fn sample_batch<const FIRST: bool>(
    count: u32,
    mut p: usize,
    ids: *const u16,
    frame: u32,
    fraction: f32,
    out: *mut f32,
    map: *const u16,
    frames: u32,
    limit: u32,
) {
    unsafe {
        let blocks = frames.wrapping_add(63) >> 6;
        for i in 0..count {
            let id = ids.add(i as usize).read_unaligned() as usize;
            let dst = map.add(id >> 2).read_unaligned() as u32;
            let length = read::<u32>(p, 0) as usize * 4;
            if dst != limit.wrapping_sub(16) {
                let pair =
                    _mm_cvtepi32_ps(samples::<FIRST>(p, length, frame >> 6, blocks, frame & 63));
                let x = _mm_cvtss_f32(pair);
                let y = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(pair, pair));
                let value = (y - x).mul_add(fraction, x);
                // LLVM can commute the multiplicands and change which NaN
                // payload wins. Retail places scale in the second operand.
                let mut scaled = value;
                core::arch::asm!(
                    "vfmadd213ss {v}, {scale}, dword ptr [{record} + 12]",
                    v = inout(xmm_reg) scaled,
                    scale = in(xmm_reg) read::<f32>(p, 8),
                    record = in(reg) p,
                    options(nostack, readonly, preserves_flags),
                );
                out.add(dst as usize + (id & 3)).write_unaligned(scaled);
            }
            p += length;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enabled() -> bool {
        !entries().is_empty()
    }

    #[test]
    fn dot_stride_zero_extension_and_reduction_order() {
        if !enabled() {
            return;
        }
        let mut table = [0u32; 26];
        // Zero rows must not dereference the output descriptor.
        unsafe {
            dot_rows(core::ptr::null(), table.as_ptr() as usize, 0);
        }
        let mut weights = [1.0f32; 36];
        let mut data = [0.0f32; 120];
        data[..4].copy_from_slice(&[1e20, 1.0, -1e20, 1.0]);
        data[36..40].fill(f32::NAN);
        data[40] = -1.0;
        data[44] = f32::from_bits(0x3f7ffffe);
        weights[4] = f32::from_bits(0x3f800001);
        data[80 + 35] = f32::from_bits(0x7fc01234);
        table[9] = 3;
        table[25] = 4;
        unsafe {
            table
                .as_mut_ptr()
                .add(10)
                .cast::<*const f32>()
                .write_unaligned(data.as_ptr());
        }
        let mut out = [99f32; 5];
        let result = [0usize, out.as_mut_ptr() as usize];
        let run = |w: &[f32; 36]| unsafe {
            dot_rows(
                w.as_ptr(),
                table.as_ptr() as usize,
                result.as_ptr() as usize,
            )
        };
        run(&weights);
        assert_eq!(
            out.map(f32::to_bits),
            [0, 0xa8800000, 0x7fc01234, 0, 99f32.to_bits()]
        );
        weights[0] = f32::INFINITY;
        run(&weights);
        assert_eq!(out[3].to_bits(), 0xffc00000);
    }

    #[repr(C)]
    #[derive(Default)]
    struct Page {
        pairs: [[u32; 2]; 16],
        count: u32,
        pad: u32,
        next: usize,
    }
    #[test]
    fn lookup_matches_only_keys_and_stops_at_first_live_pair() {
        if !enabled() {
            return;
        }
        let mut pages = [Page::default(), Page::default(), Page::default()];
        let p = pages.as_mut_ptr() as usize;
        assert_eq!(size_of::<Page>(), 0x90);
        pages[0].next = p + 0x90;
        pages[1].next = p + 0x120;
        pages[1].count = 16;
        pages[2].count = 7;
        for page in &mut pages[1..] {
            for pair in &mut page.pairs {
                pair[1] = 0x1234;
            }
        }
        let nan = f32::from_bits(0xff812345);
        for i in 0..23 {
            let (node, slot) = (1 + i / 16, i % 16);
            pages[node].pairs[slot][0] = 0x1234;
            pages[2].pairs[7][0] = 0x1234;
            assert_eq!(unsafe { set_parameter(p, 0x1234, nan) }, 1);
            assert_eq!(pages[node].pairs[slot][1], nan.to_bits());
            assert_eq!(pages[2].pairs[7][1], 0x1234);
            pages[node].pairs[slot] = [0, 0x1234];
        }
        assert_eq!(unsafe { set_parameter(p, 0x1234, nan) }, 0);
        pages[1].pairs[3][0] = 9;
        pages[1].pairs[4][0] = 9;
        pages[2].pairs[0][0] = 9;
        assert_eq!(unsafe { set_parameter(p, 9, -0.0) }, 1);
        assert_eq!(pages[1].pairs[3][1], 0x80000000);
        assert_eq!(pages[1].pairs[4][1], 0x1234);
        assert_eq!(pages[2].pairs[0][1], 0x1234);
    }

    #[test]
    fn owner_rejects_blocked_or_negative_index_but_accepts_a_miss() {
        if !enabled() {
            return;
        }
        let mut pages = [Page::default(), Page::default()];
        pages[1].count = 1;
        pages[1].pairs[0] = [13, 0];
        let mut owner = [0u32; 41];
        owner[23] = 2;
        owner[24] = 11;
        owner[25] = 13;
        let addr = owner.as_mut_ptr() as usize;
        let pool = pages.as_mut_ptr() as usize;
        let call = |key| unsafe { set_allowed(addr, key, -1.0, pool) };
        owner[40] = 1 << 16;
        assert_eq!(call(13), 0);
        assert_eq!(pages[1].pairs[0][1], 0);
        owner[40] = 0xffff0000;
        assert_eq!(call(17), 0);
        owner[40] = 1 << 16;
        assert_eq!(call(17), 1);
        owner[23] = 1;
        assert_eq!(call(13), 1);
        assert_eq!(pages[1].pairs[0][1], (-1f32).to_bits());
        assert_eq!(owner[23], 1);
        assert_eq!(owner[40], 1 << 16);
    }

    #[test]
    fn all_track_positions_match_scalar_double_prefix_including_word_crossings() {
        if !enabled() {
            return;
        }
        // One 64-frame block. Widths are unary in the metadata, with
        // separate, interleaved bit streams for the eight data lanes.
        let mut record = [0u32; 64];
        record[0] = 64;
        record[1] = (6 << 16) | (8 << 8) | 8;
        record[2] = 0.75f32.to_bits();
        record[3] = (-1.25f32).to_bits();
        record[4] = 17 << 8;
        let mut samples = [17i32; 65];
        let mut slope = 0i32;
        let mut at = 0;
        for (g, width) in [4usize, 0, 5, 25, 3, 32, 8, 7].into_iter().enumerate() {
            let stop = 144 + at + g + width;
            record[stop / 32] |= 1 << (stop % 32);
            for lane in 0..8 {
                let i = g * 8 + lane;
                let raw = 0x9e3779b9u32.wrapping_mul(i as u32 + 1) & ((1u64 << width) - 1) as u32;
                let v = (raw as u64) << (at & 31);
                let word = 16 + 8 * (at / 32) + lane;
                record[word] |= v as u32;
                record[word + 8] |= (v >> 32) as u32;
                slope = slope.wrapping_add(((raw >> 1) as i32) ^ -((raw & 1) as i32));
                samples[i + 1] = samples[i].wrapping_add(slope);
            }
            at += width;
        }
        let mut out = [19.0f32; 4];
        let ids = [6u16];
        let map = [4u16, 1];
        for frame in 0..64 {
            unsafe {
                sample_tracks(
                    1,
                    record.as_ptr() as usize,
                    ids.as_ptr(),
                    frame as u32,
                    0.375,
                    out.as_mut_ptr(),
                    map.as_ptr(),
                    64,
                    20,
                );
            }
            let x = samples[frame] as f32;
            let y = samples[frame + 1] as f32;
            let expected = (y - x).mul_add(0.375, x).mul_add(0.75, -1.25);
            assert_eq!(
                out.map(f32::to_bits),
                [19.0, 19.0, 19.0, expected].map(f32::to_bits),
                "frame {frame}"
            );
        }
        // Equal successive offsets mean a constant non-final block.
        record[4] = 17 << 16;
        let sample = |r: &[u32; 64], fraction, limit, out: &mut [f32; 4]| unsafe {
            sample_tracks(
                1,
                r.as_ptr() as usize,
                ids.as_ptr(),
                0,
                fraction,
                out.as_mut_ptr(),
                map.as_ptr(),
                128,
                limit,
            );
            out[3].to_bits()
        };
        assert_eq!(sample(&record, 0.25, 20, &mut out), 11.5f32.to_bits());
        let nan = f32::from_bits(0x7fc07654);
        assert_eq!(sample(&record, nan, 20, &mut out), nan.to_bits());
        record[2] = 0x7fc04321;
        assert_eq!(sample(&record, nan, 20, &mut out), 0x7fc04321);
        record[2] = 1f32.to_bits();
        assert_eq!(sample(&record, 0.25, 17, &mut out), 0x7fc04321);
    }
}
