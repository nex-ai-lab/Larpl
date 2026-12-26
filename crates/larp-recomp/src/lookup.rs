//! Clean-room Rust surgical recompilation of hot compact lookup functions
//! (target title 1.0.2.1):
//!
//! - `vic_LookupShaderParamSet` (`+0x1d7580`, 94 B — #18 hottest self across
//!   both render and worker threads): inlines the 2-level call chain
//!   `+0x4f42210` → `+0x4f42240` directly into the entry loop and hoists the
//!   30-bit key mask once per call.
//! - `vic_OpenHashLookupU32` (`+0x47dc0`, 161 B — #29 hottest self): replaces
//!   convoluted pointer-subtraction linear probing with clean `(idx + 1) & mask`
//!   power-of-two probing.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use super::{FunctionTarget, RecompStatus};

pub const LOOKUP_SHADER_PARAM_RVA: usize = 0x1d_7580;
pub const OPEN_HASH_LOOKUP_U32_RVA: usize = 0x04_7dc0;
pub const FIND_NEXT_PRIME_RVA: usize = 0x00f_6200;
pub const LOOKUP_CHAINED_MAP_U32_RVA: usize = 0x50c_ef40;
pub const LOOKUP_GLOBAL_CHAINED_U64_RVA: usize = 0x165_d660;
pub const FIND_KEY_IN_CHAINED_TABLES_RVA: usize = 0x007_46e0;
pub const MURMUR3_LOOKUP_U16_RVA: usize = 0x08e_8930;
pub const MURMUR3_LOCKED_LOOKUP_PTR_RVA: usize = 0x4f6_1f30;

const MURMUR3_TABLE1_RVA: usize = 0x75c_7268;
const MURMUR3_TABLE2_RVA: usize = 0x75c_72a8;
const GLOBAL_CHAINED_U64_BUCKETS_RVA: usize = 0x800_2878;
const GLOBAL_CHAINED_U64_COUNT_RVA: usize = 0x800_2880;
const MURMUR3_PTR_CAP_RVA: usize = 0x98c_1840;
const MURMUR3_PTR_ENTRIES_RVA: usize = 0x98c_1848;
const MURMUR3_PTR_CS_RVA: usize = 0x98c_1878;

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

#[inline]
pub(crate) fn set_image_base(base: usize) {
    IMAGE_BASE.store(base, std::sync::atomic::Ordering::Release);
}

pub(crate) const LOOKUP_SHADER_PARAM_PROLOGUE: &[u8] = &[
    0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x66, 0x85, 0xd2,
    0x74, 0x44, 0x0f, 0xb7, 0xda, 0x44, 0x89, 0xc6, 0x48, 0x89, 0xcf, 0x45,
];

pub(crate) const OPEN_HASH_LOOKUP_U32_PROLOGUE: &[u8] = &[
    0x56, 0x83, 0x79, 0x1c, 0x00, 0x74, 0x6a, 0x83, 0xfa, 0xff, 0x0f, 0x84,
    0x84, 0x00, 0x00, 0x00, 0x44, 0x8b, 0x49, 0x18, 0x45, 0x85, 0xc9, 0x74,
];

pub(crate) const FIND_NEXT_PRIME_PROLOGUE: &[u8] = &[
    0x31, 0xd2, 0x4c, 0x8d, 0x05, 0xc7, 0x86, 0x20, 0x06, 0x48, 0x81, 0xfa,
    0xf4, 0x00, 0x00, 0x00, 0x74, 0x0d, 0x42, 0x8b, 0x04, 0x02, 0x48, 0x83,
];

pub(crate) const LOOKUP_CHAINED_MAP_U32_PROLOGUE: &[u8] = &[
    0x85, 0xd2, 0x74, 0x2a, 0x41, 0x89, 0xd2, 0x44, 0x89, 0xc0, 0x31, 0xd2,
    0x41, 0xf7, 0xf2, 0x48, 0x8b, 0x04, 0xd1, 0x48, 0x85, 0xc0, 0x74, 0x16,
];

pub(crate) const MURMUR3_LOOKUP_U16_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x53, 0x44, 0x0f, 0xb6, 0xc2, 0x41, 0xc1, 0xe0, 0x04, 0x85,
    0xc9, 0x0f, 0x84, 0xc2, 0x00, 0x00, 0x00, 0x48, 0x8d, 0x15, 0x1e, 0xe9,
];

pub(crate) const LOOKUP_GLOBAL_CHAINED_U64_PROLOGUE: &[u8] = &[
    0x44, 0x8b, 0x05, 0x19, 0x52, 0x9a, 0x06, 0x4d, 0x85, 0xc0, 0x74, 0x31,
    0x48, 0x89, 0xc8, 0x31,
];

pub(crate) const FIND_KEY_IN_CHAINED_TABLES_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x38,
];

pub(crate) const MURMUR3_LOCKED_LOOKUP_PTR_PROLOGUE: &[u8] = &[
    0x56, 0x48, 0x83, 0xec, 0x20, 0x85, 0xc9, 0x75, 0x08, 0x31, 0xc0, 0x48,
    0x83, 0xc4, 0x20, 0x5e,
];

/// Exact 61-element prime table at `DAT_1462fe8d0` (target title 1.0.2.1).
const HASH_PRIMES: [u32; 61] = [
    11, 29, 53, 103, 211, 409, 647, 821, 1031, 1291, 1627, 2053, 2591, 3251,
    4099, 5167, 6521, 8209, 10331, 13007, 16411, 20663, 26017, 32771, 41299,
    52021, 65537, 82571, 104033, 131101, 165161, 208067, 262147, 330287,
    416147, 524309, 660563, 832291, 1048583, 1321139, 1664543, 2097169,
    2417201, 2818513, 3235093, 3686087, 4137607, 4586297, 5135761, 5536877,
    6136327, 6736417, 7288063, 7938773, 8587351, 9188701, 9788423, 10588511,
    11088151, 11740151, 11740151,
];

/// Precomputed Lemire reciprocals `ceil(2^64 / p)` for each entry of [`HASH_PRIMES`].
const HASH_PRIME_RECIPS: [u64; 61] = {
    let mut out = [0u64; 61];
    let mut i = 0;
    while i < 61 {
        let p = HASH_PRIMES[i] as u64;
        out[i] = (u64::MAX / p) + 1;
        i += 1;
    }
    out
};

/// Precomputed floor-reciprocals `floor(2^64 / p)` for Barrett 64-bit modulo.
const HASH_PRIME_FLOOR_RECIPS: [u64; 61] = {
    let mut out = [0u64; 61];
    let mut i = 0;
    while i < 61 {
        let p = HASH_PRIMES[i] as u128;
        out[i] = ((1u128 << 64) / p) as u64;
        i += 1;
    }
    out
};

/// Fast exact `key % d` without hardware `DIV` for power-of-two sizes and all
/// Guest prime table sizes.
#[inline(always)]
pub(crate) fn fast_rem_u32(key: u32, d: u32) -> u32 {
    if d.is_power_of_two() {
        return key & d.wrapping_sub(1);
    }
    if let Ok(idx) = HASH_PRIMES.binary_search(&d) {
        let lowbits = HASH_PRIME_RECIPS[idx].wrapping_mul(u64::from(key));
        return ((u128::from(lowbits) * u128::from(d)) >> 64) as u32;
    }
    key % d
}

/// Fast exact `key % (d as u64)` for 64-bit keys using Barrett reduction
/// (zero hardware `DIV` for power-of-two sizes and all guest primes).
#[inline(always)]
pub(crate) fn fast_rem_u64_by_u32(key: u64, d: u32) -> u32 {
    if d.is_power_of_two() {
        return (key as u32) & d.wrapping_sub(1);
    }
    if let Ok(idx) = HASH_PRIMES.binary_search(&d) {
        let m = HASH_PRIME_FLOOR_RECIPS[idx];
        let q = ((u128::from(key) * u128::from(m)) >> 64) as u64;
        let d64 = u64::from(d);
        let mut r = key.wrapping_sub(q.wrapping_mul(d64));
        if r >= d64 {
            r -= d64;
        }
        return r as u32;
    }
    (key % u64::from(d)) as u32
}

#[inline(always)]
fn murmur3_fmix32(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^ (h >> 16)
}

/// Replaces `FUN_1401d7580` (inlining `FUN_144f42210` and `FUN_144f42240`).
///
/// Scans `count` entries in `array`; for each entry dereferences
/// `table = *(*array[i] + 0xc98) + 8`, searches `table`'s inline key/value
/// pairs `(packed_key, val)` for `(packed_key >> 2) == (key & 0x3fff_ffff)`,
/// and returns `1` as soon as a valid entry (`(packed_key & 3) == 0` and
/// `val != u32::MAX`) is found.
///
pub extern "win64" fn recomp_lookup_shader_param(
    array: *const *const *const u8,
    count: u16,
    key: u32,
) -> u8 {
    let needle = key & 0x3fff_ffff;
    // SAFETY: `array` holds `count` valid double-indirected parameter tables.
    unsafe {
        for i in 0..usize::from(count) {
            let obj = *(*array.add(i));
            let table = (obj.add(0xc98) as *const *const u8).read().add(8);
            let n = usize::from(table.add(3).read());
            if n == 0 {
                continue;
            }
            let off = usize::from((table.add(0x0e) as *const u16).read_unaligned());
            let pairs = table.add(off) as *const u32;
            for j in 0..n {
                let pair = pairs.add(j * 2);
                let packed = pair.read_unaligned();
                if packed >> 2 == needle {
                    if packed & 3 == 0 && pair.add(1).read_unaligned() != u32::MAX {
                        return 1;
                    }
                    break;
                }
            }
        }
    }
    0
}

#[cfg(target_arch = "x86_64")]
const PAGE_BYTES: usize = 4096;
#[cfg(target_arch = "x86_64")]
const SHADER_PARAM_PAIR_BYTES: usize = 8;
#[cfg(target_arch = "x86_64")]
const SHADER_PARAM_LANES: u32 = 8;
#[cfg(target_arch = "x86_64")]
const SHADER_PARAM_BLOCK_BYTES: usize = SHADER_PARAM_PAIR_BYTES * SHADER_PARAM_LANES as usize;

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn block_load_may_leave_array_page(pairs: usize, remaining: u32) -> bool {
    remaining < SHADER_PARAM_LANES && pairs % PAGE_BYTES > PAGE_BYTES - SHADER_PARAM_BLOCK_BYTES
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,bmi2")]
unsafe fn shader_param_matches(
    block: *const u8,
    key_bits: std::arch::x86_64::__m256i,
    needle: std::arch::x86_64::__m256i,
) -> u32 {
    use std::arch::x86_64::{
        _mm256_and_si256, _mm256_castps_si256, _mm256_castsi256_ps, _mm256_cmpeq_epi32,
        _mm256_loadu_ps, _mm256_movemask_ps, _mm256_permute4x64_epi64, _mm256_shuffle_ps,
    };

    unsafe {
        let low = _mm256_loadu_ps(block.cast());
        let high = _mm256_loadu_ps(block.add(SHADER_PARAM_BLOCK_BYTES / 2).cast());
        let keys = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(low, high));
        let keys = _mm256_and_si256(_mm256_permute4x64_epi64::<0xd8>(keys), key_bits);
        _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(keys, needle))) as u32
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
pub(crate) unsafe extern "win64" fn recomp_lookup_shader_param_avx2(
    array: *const *const *const u8,
    count: u16,
    key: u32,
) -> u8 {
    use std::arch::x86_64::{_bzhi_u32, _mm256_set1_epi32};

    unsafe {
        let key_bits = _mm256_set1_epi32(!3);
        let needle = _mm256_set1_epi32((key << 2) as i32);
        for i in 0..usize::from(count) {
            let table = array.add(i).read().read().add(0xc98).cast::<*const u8>().read().add(8);
            let mut remaining = u32::from(table.add(3).read());
            if remaining == 0 {
                continue;
            }
            let mut pairs = table.add(usize::from(table.add(0x0e).cast::<u16>().read_unaligned()));
            loop {
                let matches = if block_load_may_leave_array_page(pairs as usize, remaining) {
                    let before = SHADER_PARAM_LANES - remaining;
                    let block = pairs.sub(before as usize * SHADER_PARAM_PAIR_BYTES);
                    shader_param_matches(block, key_bits, needle) >> before
                } else {
                    _bzhi_u32(shader_param_matches(pairs, key_bits, needle), remaining)
                };
                if matches != 0 {
                    let pair = pairs.add(matches.trailing_zeros() as usize * SHADER_PARAM_PAIR_BYTES);
                    if pair.read() & 3 == 0 && pair.add(4).cast::<u32>().read_unaligned() != u32::MAX {
                        return 1;
                    }
                    break;
                }
                if remaining <= SHADER_PARAM_LANES {
                    break;
                }
                remaining -= SHADER_PARAM_LANES;
                pairs = pairs.add(SHADER_PARAM_BLOCK_BYTES);
            }
        }
    }
    0
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn shader_param_simd_supported() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi2")
}

pub(crate) fn lookup_shader_param_entry() -> usize {
    #[cfg(target_arch = "x86_64")]
    if shader_param_simd_supported() {
        return recomp_lookup_shader_param_avx2 as *const () as usize;
    }
    recomp_lookup_shader_param as *const () as usize
}

/// Replaces `FUN_140047dc0`: open-addressed power-of-two `u32 -> u32` lookup
/// with direct-index / single-element fast paths when `[map + 0x1c] == 0`.
///
/// Uses AVX-512 (8 buckets / 64 B) or AVX2 (4 buckets / 32 B) SIMD probing.
#[allow(clippy::incompatible_msrv)]
pub extern "win64" fn recomp_open_hash_lookup_u32(
    map: *const u8,
    key: u32,
    out_val: *mut u32,
) -> u8 {
    // SAFETY: `map` and `out_val` follow the title's `FUN_140047dc0` contract.
    unsafe {
        if (map.add(0x1c) as *const u32).read() != 0 {
            if key == u32::MAX {
                return 0;
            }
            let cap = (map.add(0x18) as *const u32).read();
            if cap == 0 {
                return 0;
            }
            let entries = (map.add(0x20) as *const *const u32).read();
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx512f") {
                    return open_hash_probe_avx512(entries, cap, key, out_val);
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    return open_hash_probe_avx2(entries, cap, key, out_val);
                }
            }
            return open_hash_probe_scalar(entries, cap, key, out_val);
        }

        // Direct-indexed / single-entry mode (`[map + 0x1c] == 0`).
        let count = (map.add(0x6c) as *const u16).read() as u32;
        if count == 1 {
            if key == 0 {
                out_val.write(0);
                return 1;
            }
            let inner = (map.add(0x28) as *const *const u8).read();
            if (inner.add(0x1c) as *const u32).read() == key {
                out_val.write(0);
                return 1;
            }
            return 0;
        }
        if count > key {
            out_val.write(key);
            return 1;
        }
        0
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::incompatible_msrv)]
unsafe fn open_hash_probe_avx512(
    entries: *const u32,
    cap: u32,
    key: u32,
    out_val: *mut u32,
) -> u8 {
    use std::arch::x86_64::{
        __m512i, _mm512_loadu_si512, _mm512_mask_cmpeq_epi32_mask, _mm512_maskz_loadu_epi32,
        _mm512_set1_epi32,
    };

    let mask = cap.wrapping_sub(1);
    let cap_usize = cap as usize;
    let key_vec = _mm512_set1_epi32(key as i32);
    let empty_vec = _mm512_set1_epi32(-1);
    let mut idx = key & mask;

    loop {
        let idx_usize = idx as usize;
        let base = unsafe { entries.add(idx_usize * 2) };
        if idx_usize + 8 <= cap_usize {
            let v = unsafe { _mm512_loadu_si512(base as *const __m512i) };
            let key_mask = _mm512_mask_cmpeq_epi32_mask(0x5555, v, key_vec);
            let empty_mask = _mm512_mask_cmpeq_epi32_mask(0x5555, v, empty_vec);
            if (key_mask | empty_mask) != 0 {
                if key_mask.trailing_zeros() < empty_mask.trailing_zeros() {
                    let lane = key_mask.trailing_zeros() as usize;
                    unsafe { out_val.write(base.add(lane + 1).read()) };
                    return 1;
                }
                return 0;
            }
            idx = idx.wrapping_add(8) & mask;
        } else {
            let rem = cap_usize - idx_usize;
            let elem_mask = ((1u32 << (rem * 2)) - 1) as u16;
            let key_lanes = elem_mask & 0x5555;
            let v = unsafe { _mm512_maskz_loadu_epi32(elem_mask, base as *const i32) };
            let key_mask = _mm512_mask_cmpeq_epi32_mask(key_lanes, v, key_vec);
            let empty_mask = _mm512_mask_cmpeq_epi32_mask(key_lanes, v, empty_vec);
            if (key_mask | empty_mask) != 0 {
                if key_mask.trailing_zeros() < empty_mask.trailing_zeros() {
                    let lane = key_mask.trailing_zeros() as usize;
                    unsafe { out_val.write(base.add(lane + 1).read()) };
                    return 1;
                }
                return 0;
            }
            idx = idx.wrapping_add(rem as u32) & mask;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn open_hash_probe_avx2(
    entries: *const u32,
    cap: u32,
    key: u32,
    out_val: *mut u32,
) -> u8 {
    use std::arch::x86_64::{
        __m256i, _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_loadu_si256,
        _mm256_movemask_ps, _mm256_set1_epi32,
    };

    let mask = cap.wrapping_sub(1);
    let cap_usize = cap as usize;
    let key_vec = _mm256_set1_epi32(key as i32);
    let empty_vec = _mm256_set1_epi32(-1);
    let mut idx = key & mask;

    loop {
        let idx_usize = idx as usize;
        let base = unsafe { entries.add(idx_usize * 2) };
        if idx_usize + 4 <= cap_usize {
            let v = unsafe { _mm256_loadu_si256(base as *const __m256i) };
            let key_mask = (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                v, key_vec,
            ))) as u32)
                & 0x55;
            let empty_mask = (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                v, empty_vec,
            ))) as u32)
                & 0x55;
            if (key_mask | empty_mask) != 0 {
                if key_mask.trailing_zeros() < empty_mask.trailing_zeros() {
                    let lane = key_mask.trailing_zeros() as usize;
                    unsafe { out_val.write(base.add(lane + 1).read()) };
                    return 1;
                }
                return 0;
            }
            idx = idx.wrapping_add(4) & mask;
        } else {
            let k = unsafe { base.read() };
            if k == u32::MAX {
                return 0;
            }
            if k == key {
                unsafe { out_val.write(base.add(1).read()) };
                return 1;
            }
            idx = idx.wrapping_add(1) & mask;
        }
    }
}

unsafe fn open_hash_probe_scalar(
    entries: *const u32,
    cap: u32,
    key: u32,
    out_val: *mut u32,
) -> u8 {
    let mask = cap.wrapping_sub(1);
    let mut idx = key & mask;
    loop {
        let k = unsafe { entries.add((idx as usize) * 2).read() };
        if k == u32::MAX {
            return 0;
        }
        if k == key {
            unsafe { out_val.write(entries.add((idx as usize) * 2 + 1).read()) };
            return 1;
        }
        idx = idx.wrapping_add(1) & mask;
    }
}

#[inline(always)]
unsafe fn chained_table_probe_u32(map: *const u8, key: u32) -> Option<u32> {
    unsafe {
        let table_desc = (map.add(0x18) as *const u64).read_unaligned();
        if table_desc >> 32 != 0 {
            let cap = table_desc as u32;
            if cap == 0 || key == u32::MAX {
                return None;
            }
            let entries = (map.add(0x20) as *const *const u64).read();
            let mask = cap - 1;
            let mut idx = key & mask;
            loop {
                let pair = entries.add(idx as usize).read_unaligned();
                let candidate = pair as u32;
                if candidate == key {
                    return Some((pair >> 32) as u32);
                }
                if candidate == u32::MAX {
                    return None;
                }
                idx = idx.wrapping_add(1) & mask;
            }
        }

        let count = u32::from((map.add(0x6c) as *const u16).read());
        if count == 1 {
            let matched = key == 0 || {
                let inner = (map.add(0x28) as *const *const u8).read();
                (inner.add(0x1c) as *const u32).read() == key
            };
            return matched.then_some(0);
        }
        (count > key).then_some(key)
    }
}

/// Replacement for `HASH_FindNextPrimeTableSize` (`+0x00f6200`, 840 xrefs).
/// Binary-searches the 61-element prime table instead of scanning linearly.
pub extern "win64" fn recomp_find_next_prime(min_size: u32) -> u32 {
    let idx = HASH_PRIMES.partition_point(|&p| p <= min_size);
    HASH_PRIMES.get(idx).copied().unwrap_or(0)
}

/// Replacement for `HASH_LookupChainedMapU32` (`+0x50cef40`, 1,326 xrefs).
/// Eliminates hardware `DIV` via Lemire reciprocal multiplication for guest
/// prime bucket counts and bitmask for power-of-two bucket counts.
pub extern "win64" fn recomp_lookup_chained_map_u32(
    buckets: *const *const u8,
    bucket_count: u32,
    key: u32,
    default_val: u32,
) -> u32 {
    if bucket_count == 0 {
        return default_val;
    }
    let idx = fast_rem_u32(key, bucket_count) as usize;
    // SAFETY: verified against `+0x50cef40`: node layout `{ key: u32, val: u32, next: *const Node }`.
    unsafe {
        let mut node = buckets.add(idx).read();
        while !node.is_null() {
            if (node as *const u32).read() == key {
                let val = (node.add(4) as *const u32).read();
                return if val == u32::MAX { default_val } else { val };
            }
            node = (node.add(8) as *const *const u8).read();
        }
    }
    default_val
}

#[inline(always)]
unsafe fn probe_murmur3_u16_table(table_desc: *const u8, key: u32, hash: u32) -> Option<u16> {
    // SAFETY: table descriptor layout `{ cap: u32, _pad: u32, entries: *const Entry8 }`.
    unsafe {
        let cap = (table_desc as *const u32).read();
        if cap == 0 {
            return None;
        }
        let entries = (table_desc.add(8) as *const *const u8).read();
        let mask = cap.wrapping_sub(1);
        let mut idx = hash & mask;
        loop {
            let slot = entries.add((idx as usize) * 8);
            let k = (slot as *const u32).read();
            if k == key {
                return Some((slot.add(4) as *const u16).read());
            }
            if k == 0 {
                return None;
            }
            idx = idx.wrapping_add(1) & mask;
        }
    }
}

/// Replacement for `HASH_Murmur3LookupU16` (`+0x08e8930`, 2,269 xrefs).
/// Computes the Murmur3 finalizer once instead of twice and probes both
/// open-addressed power-of-two tables cleanly via `(idx + 1) & mask`.
pub extern "win64" fn recomp_murmur3_lookup_u16(key: u32, table_idx: u8) -> u16 {
    if key == 0 {
        return 0;
    }
    let base = IMAGE_BASE.load(Relaxed);
    let off = usize::from(table_idx) * 16;
    let hash = murmur3_fmix32(key);
    // SAFETY: globals at `+0x75c7268` and `+0x75c72a8` verified against `+0x08e8930`.
    unsafe {
        if let Some(val) = probe_murmur3_u16_table((base + MURMUR3_TABLE1_RVA + off) as *const u8, key, hash) {
            return val;
        }
        probe_murmur3_u16_table((base + MURMUR3_TABLE2_RVA + off) as *const u8, key, hash).unwrap_or(0)
    }
}

/// Replacement for `HASH_LookupGlobalChainedMapU64` (`+0x165d660`, 376 xrefs):
/// replaces 64-bit hardware `DIV` with Barrett floor-reciprocal reduction.
pub extern "win64" fn recomp_lookup_global_chained_u64(key: u64) -> usize {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x165d660`.
    unsafe {
        let n = ((base + GLOBAL_CHAINED_U64_COUNT_RVA) as *const u32).read();
        if n == 0 {
            return 0;
        }
        let buckets = ((base + GLOBAL_CHAINED_U64_BUCKETS_RVA) as *const *const *const u8).read();
        let idx = fast_rem_u64_by_u32(key, n) as usize;
        let mut node = buckets.add(idx).read();
        while !node.is_null() {
            if (node as *const u64).read() == key {
                return (node.add(8) as *const usize).read();
            }
            node = (node.add(0x10) as *const *const u8).read();
        }
        0
    }
}

/// Replacement for `HASH_FindKeyInChainedTables` (`+0x00746e0`, 675 xrefs):
/// walks chained open-addressed sub-tables using the inlined probe.
pub extern "win64" fn recomp_find_key_in_chained_tables(
    container: *const u8,
    key: u32,
    out_idx: *mut u32,
) -> u8 {
    // SAFETY: verified instruction-by-instruction against `+0x00746e0`.
    unsafe {
        let count = (container.add(0x14) as *const i32).read();
        if count <= 0 {
            return 0;
        }
        let tables = container.add(0x18) as *const *const u8;
        let mut acc = 0u32;
        for i in 0..(count as usize) {
            let tbl = tables.add(i).read();
            if let Some(local) = chained_table_probe_u32(tbl, key) {
                out_idx.write(acc.wrapping_add(local));
                return 1;
            }
            acc = acc.wrapping_add(u32::from((tbl.add(0x6c) as *const u16).read()));
        }
        0
    }
}

/// Replacement for `HASH_Murmur3LockedLookupPtr` (`+0x4f61f30`, 959 xrefs):
/// uses the title's lock entry and probes the power-of-two
/// Murmur3 table cleanly via `(idx + 1) & mask`.
pub extern "win64" fn recomp_murmur3_locked_lookup_ptr(key: u32) -> usize {
    if key == 0 {
        return 0;
    }
    let base = IMAGE_BASE.load(Relaxed);
    let cs = (base + MURMUR3_PTR_CS_RVA) as *mut u8;
    // SAFETY: verified instruction-by-instruction against `+0x4f61f30`.
    unsafe {
        super::sync::title_critical_section_lock(base, cs);
        let cap = ((base + MURMUR3_PTR_CAP_RVA) as *const u32).read();
        let mut res = 0usize;
        if cap != 0 {
            let mask = cap.wrapping_sub(1);
            let entries = ((base + MURMUR3_PTR_ENTRIES_RVA) as *const *const u8).read();
            let mut idx = (murmur3_fmix32(key) & mask) as usize;
            loop {
                let entry = entries.add(idx << 4);
                let k = (entry as *const u32).read();
                if k == 0 {
                    break;
                }
                if k == key {
                    res = (entry.add(8) as *const usize).read();
                    break;
                }
                idx = (idx + 1) & (mask as usize);
            }
        }
        super::sync::recomp_critical_section_unlock(cs);
        res
    }
}

#[cfg(windows)]
pub(crate) unsafe fn apply(base: usize, size: usize, pool: &mut super::DetourPool) -> usize {
    IMAGE_BASE.store(base, Relaxed);
    let targets = [
        FunctionTarget {
            name: "vic_LookupShaderParamSet",
            offset: LOOKUP_SHADER_PARAM_RVA,
            prologue: LOOKUP_SHADER_PARAM_PROLOGUE,
            replacement: lookup_shader_param_entry(),
        },
        FunctionTarget {
            name: "vic_OpenHashLookupU32",
            offset: OPEN_HASH_LOOKUP_U32_RVA,
            prologue: OPEN_HASH_LOOKUP_U32_PROLOGUE,
            replacement: recomp_open_hash_lookup_u32 as *const () as usize,
        },
        FunctionTarget {
            name: "HASH_FindNextPrimeTableSize",
            offset: FIND_NEXT_PRIME_RVA,
            prologue: FIND_NEXT_PRIME_PROLOGUE,
            replacement: recomp_find_next_prime as *const () as usize,
        },
        FunctionTarget {
            name: "HASH_LookupChainedMapU32",
            offset: LOOKUP_CHAINED_MAP_U32_RVA,
            prologue: LOOKUP_CHAINED_MAP_U32_PROLOGUE,
            replacement: recomp_lookup_chained_map_u32 as *const () as usize,
        },
        FunctionTarget {
            name: "HASH_LookupGlobalChainedMapU64",
            offset: LOOKUP_GLOBAL_CHAINED_U64_RVA,
            prologue: LOOKUP_GLOBAL_CHAINED_U64_PROLOGUE,
            replacement: recomp_lookup_global_chained_u64 as *const () as usize,
        },
        FunctionTarget {
            name: "HASH_FindKeyInChainedTables",
            offset: FIND_KEY_IN_CHAINED_TABLES_RVA,
            prologue: FIND_KEY_IN_CHAINED_TABLES_PROLOGUE,
            replacement: recomp_find_key_in_chained_tables as *const () as usize,
        },
        FunctionTarget {
            name: "HASH_Murmur3LookupU16",
            offset: MURMUR3_LOOKUP_U16_RVA,
            prologue: MURMUR3_LOOKUP_U16_PROLOGUE,
            replacement: recomp_murmur3_lookup_u16 as *const () as usize,
        },
        FunctionTarget {
            name: "HASH_Murmur3LockedLookupPtr",
            offset: MURMUR3_LOCKED_LOOKUP_PTR_RVA,
            prologue: MURMUR3_LOCKED_LOOKUP_PTR_PROLOGUE,
            replacement: recomp_murmur3_locked_lookup_ptr as *const () as usize,
        },
    ];

    let mut replaced = 0usize;
    for t in &targets {
        let status = unsafe { super::install_detour(base, size, pool, t) };
        match status {
            RecompStatus::Done => {
                replaced += 1;
                tracing::info!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    "surgical recomp [lookup]: replaced"
                );
            }
            RecompStatus::Differs => {
                tracing::warn!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    "surgical recomp [lookup]: prologue differs, skipped"
                );
            }
            RecompStatus::Failed(why) => {
                tracing::warn!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    why,
                    "surgical recomp [lookup]: detour install failed"
                );
            }
        }
    }
    replaced
}

#[cfg(test)]
pub(crate) mod shader_param_fixture {
    const OBJECT_WORDS: usize = 0xca0 / 8;
    const HEADER_BYTES: usize = 0x18;

    pub(crate) type Pair = [u32; 2];

    pub(crate) fn next_random(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    pub(crate) unsafe fn write_table(header: usize, pairs_at: usize, pairs: &[Pair]) {
        unsafe {
            ((header + 0xb) as *mut u8).write(pairs.len().try_into().unwrap());
            ((header + 0x16) as *mut u16).write((pairs_at - header - 8).try_into().unwrap());
            for (slot, &pair) in pairs.iter().enumerate() {
                (pairs_at as *mut Pair).add(slot).write_unaligned(pair);
            }
        }
    }

    pub(crate) struct ParamTables {
        entries: Vec<*const *const u8>,
        _objects: Vec<Box<*const u8>>,
        _storage: Vec<Vec<u64>>,
    }

    impl ParamTables {
        pub(crate) fn at_headers(headers: &[usize]) -> Self {
            let mut tables = Self { entries: Vec::new(), _objects: Vec::new(), _storage: Vec::new() };
            for &header in headers {
                tables.push(header);
            }
            tables
        }

        pub(crate) fn new(contents: &[Vec<Pair>], skew: usize) -> Self {
            let mut tables = Self::at_headers(&[]);
            for pairs in contents {
                let mut block = vec![0u64; (HEADER_BYTES + skew + pairs.len() * 8).div_ceil(8)];
                let header = block.as_mut_ptr() as usize;
                unsafe { write_table(header, header + HEADER_BYTES + skew, pairs) };
                tables._storage.push(block);
                tables.push(header);
            }
            tables
        }

        fn push(&mut self, header: usize) {
            let mut object = vec![0u64; OBJECT_WORDS];
            object[0xc98 / 8] = header as u64;
            let object_ptr = Box::new(object.as_ptr().cast::<u8>());
            self.entries.push(&*object_ptr);
            self._objects.push(object_ptr);
            self._storage.push(object);
        }

        pub(crate) fn array(&self) -> *const *const *const u8 {
            self.entries.as_ptr()
        }

        pub(crate) fn count(&self) -> u16 {
            self.entries.len().try_into().unwrap()
        }
    }

    pub(crate) fn random_case(random: &mut u64) -> (Vec<Vec<Pair>>, usize, u32) {
        let mut below = |n: u64| next_random(random) % n;
        let key = below(1 << 32) as u32;
        let near_keys = below(3) == 0;
        let tables = (0..below(6))
            .map(|_| {
                (0..[below(34), below(9), 255 - below(3)][[0, 0, 0, 1, 1, 1, 1, 2][below(8) as usize]])
                    .map(|_| {
                        let stored = match below(if near_keys { 6 } else { 40 }) {
                            0 => key << 2,
                            1 => key << 2 | below(4) as u32,
                            _ => below(1 << 32) as u32,
                        };
                        [stored, if below(4) == 0 { u32::MAX } else { below(1 << 32) as u32 }]
                    })
                    .collect()
            })
            .collect();
        (tables, below(9) as usize, key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "x86_64")]
    use super::shader_param_fixture::{Pair, ParamTables, random_case};

    #[cfg(target_arch = "x86_64")]
    fn expected_presence(tables: &[Vec<Pair>], key: u32) -> u8 {
        tables
            .iter()
            .filter_map(|pairs| pairs.iter().find(|pair| pair[0] >> 2 == key & 0x3fff_ffff))
            .any(|pair| pair[0] & 3 == 0 && pair[1] != u32::MAX)
            .into()
    }

    #[cfg(target_arch = "x86_64")]
    fn check_lookup(tables: &ParamTables, key: u32, expected: u8, case: &dyn Fn() -> String) {
        assert_eq!(recomp_lookup_shader_param(tables.array(), tables.count(), key), expected, "scalar {}", case());
        if shader_param_simd_supported() {
            let found = unsafe { recomp_lookup_shader_param_avx2(tables.array(), tables.count(), key) };
            assert_eq!(found, expected, "avx2 {}", case());
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn lookup_shader_param_entry_is_the_simd_body_on_capable_hosts() {
        let simd = recomp_lookup_shader_param_avx2 as *const () as usize;
        assert_eq!(lookup_shader_param_entry() == simd, shader_param_simd_supported());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn lookup_shader_param_simd_never_reads_the_array_for_zero_tables() {
        if shader_param_simd_supported() {
            assert_eq!(unsafe { recomp_lookup_shader_param_avx2(std::ptr::null(), 0, 7) }, 0);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn lookup_shader_param_bodies_agree_on_random_tables() {
        let mut random = 0x9e37_79b9_7f4a_7c15;
        let mut outcomes = [0usize; 2];
        for trial in 0..200_000 {
            let (contents, skew, key) = random_case(&mut random);
            let expected = expected_presence(&contents, key);
            outcomes[usize::from(expected)] += 1;
            check_lookup(&ParamTables::new(&contents, skew), key, expected, &|| format!("trial {trial} key {key:#x} {contents:x?}"));
        }
        assert!(outcomes.iter().all(|&n| n > 10_000), "{outcomes:?}");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn lookup_shader_param_stops_at_the_first_duplicate_in_every_lane() {
        const KEY: u32 = 0x1234_5678;
        for count in 1..=33usize {
            for first in 0..count {
                for (flags, value) in [(0, 5), (0, u32::MAX), (1, 5), (2, 5), (3, 5)] {
                    let mut pairs: Vec<Pair> = (0..count as u32).map(|j| [(KEY + 1 + j) << 2, j]).collect();
                    for pair in &mut pairs[first..] {
                        *pair = [KEY << 2, 9];
                    }
                    pairs[first] = [KEY << 2 | flags, value];
                    let expected = u8::from(flags == 0 && value != u32::MAX);
                    let case = || format!("count {count} first {first} flags {flags} value {value:#x}");
                    check_lookup(&ParamTables::new(&[pairs.clone()], 0), KEY, expected, &case);
                    check_lookup(&ParamTables::new(&[pairs, vec![[KEY << 2, 1]]], 0), KEY | 0xc000_0000, 1, &case);
                }
            }
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    mod guarded {
        use super::*;
        use crate::lookup::shader_param_fixture::write_table;

        unsafe extern "C" {
            fn mmap(addr: usize, len: usize, prot: i32, flags: i32, fd: i32, off: isize) -> usize;
            fn mprotect(addr: usize, len: usize, prot: i32) -> i32;
            fn munmap(addr: usize, len: usize) -> i32;
            fn fork() -> i32;
            fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
            fn _exit(status: i32) -> !;
        }

        const PAGES: usize = 5;
        const SIGSEGV: i32 = 11;

        struct GuardedPairs {
            base: usize,
        }

        impl GuardedPairs {
            fn new() -> Self {
                let base = unsafe { mmap(0, PAGES * PAGE_BYTES, 3, 0x22, -1, 0) };
                assert_ne!(base as isize, -1);
                let pairs = Self { base };
                for guard in [pairs.first() - PAGE_BYTES, pairs.end()] {
                    assert_eq!(unsafe { mprotect(guard, PAGE_BYTES, 0) }, 0);
                }
                pairs
            }

            fn first(&self) -> usize {
                self.base + 2 * PAGE_BYTES
            }

            fn end(&self) -> usize {
                self.first() + 2 * PAGE_BYTES
            }
        }

        impl Drop for GuardedPairs {
            fn drop(&mut self) {
                unsafe { munmap(self.base, PAGES * PAGE_BYTES) };
            }
        }

        fn signal_from_block_load(at: usize) -> i32 {
            unsafe {
                let child = fork();
                assert!(child >= 0);
                if child == 0 {
                    let zero = std::arch::x86_64::_mm256_setzero_si256();
                    std::hint::black_box(shader_param_matches(at as *const u8, zero, zero));
                    _exit(0);
                }
                let mut status = 0;
                assert_eq!(waitpid(child, &mut status, 0), child);
                status & 0x7f
            }
        }

        #[test]
        fn a_block_load_past_either_end_faults() {
            if !shader_param_simd_supported() {
                return;
            }
            let memory = GuardedPairs::new();
            assert_eq!(signal_from_block_load(memory.end() - 64), 0);
            assert_eq!(signal_from_block_load(memory.first()), 0);
            for overrun in 1..=64 {
                assert_eq!(signal_from_block_load(memory.end() - 64 + overrun), SIGSEGV, "{overrun}");
                assert_eq!(signal_from_block_load(memory.first() - overrun), SIGSEGV, "{overrun}");
            }
        }

        #[test]
        fn lookup_shader_param_stays_on_the_pages_its_pairs_reach() {
            const KEY: u32 = 0x0abc_def1;
            let memory = GuardedPairs::new();
            let middle = memory.first() + PAGE_BYTES;
            for count in 0..=33usize {
                let bytes = count * 8;
                let mut placements: Vec<usize> = (0..=80).map(|offset| memory.first() + offset).collect();
                placements.extend((0..=80).map(|slack| memory.end() - bytes - slack));
                placements.extend((0..=bytes + 72).map(|k| middle - k));
                for pairs_at in placements {
                    let misses: Vec<Pair> = (0..count as u32).map(|j| [(KEY + 1 + j) << 2 | j & 3, j]).collect();
                    unsafe { write_table(memory.base, pairs_at, &misses) };
                    let tables = ParamTables::at_headers(&[memory.base]);
                    let place = pairs_at - memory.first();
                    check_lookup(&tables, KEY, 0, &|| format!("miss count {count} at {place:#x}"));
                    for lane in 0..count {
                        let slot = unsafe { (pairs_at as *mut Pair).add(lane) };
                        for (pair, expected) in [([KEY << 2, 3], 1), ([KEY << 2 | 1, 3], 0), ([KEY << 2, u32::MAX], 0)] {
                            unsafe { slot.write_unaligned(pair) };
                            check_lookup(&tables, KEY, expected, &|| format!("{pair:x?} lane {lane} count {count} at {place:#x}"));
                        }
                        unsafe { slot.write_unaligned(misses[lane]) };
                    }
                }
            }
        }

        #[test]
        fn lookup_shader_param_ignores_matches_outside_its_pairs() {
            const KEY: u32 = 0x2863_ee2e;
            let memory = GuardedPairs::new();
            for bytes_at in (memory.first()..memory.end()).step_by(8) {
                unsafe { (bytes_at as *mut Pair).write([KEY << 2, 1]) };
            }
            for count in 0..=33usize {
                for k in 0..=count * 8 + 72 {
                    let pairs_at = memory.first() + PAGE_BYTES - (k & !7);
                    let saved: Vec<Pair> = vec![[KEY << 2, 1]; count];
                    let misses: Vec<Pair> = (0..count as u32).map(|j| [(KEY ^ (j + 1)) << 2, j]).collect();
                    unsafe { write_table(memory.base, pairs_at, &misses) };
                    check_lookup(&ParamTables::at_headers(&[memory.base]), KEY, 0, &|| format!("count {count} k {k}"));
                    unsafe { write_table(memory.base, pairs_at, &saved) };
                }
            }
        }
    }

    #[test]
    fn lookup_shader_param_matches_inlined_table_semantics() {
        let mut table_mem = vec![0u8; 64];
        // table starts at +8; header has count at +3 and pairs offset at +0x0e.
        let t = unsafe { table_mem.as_mut_ptr().add(8) };
        unsafe {
            t.add(3).write(3); // 3 entries
            (t.add(0x0e) as *mut u16).write(0x10);
            let pairs = t.add(0x10) as *mut u32;
            // Entry 0: key=10, flags=1 (ignored), val=7
            pairs.add(0).write((10 << 2) | 1);
            pairs.add(1).write(7);
            // Entry 1: key=20, flags=0, val=u32::MAX (missing)
            pairs.add(2).write(20 << 2);
            pairs.add(3).write(u32::MAX);
            // Entry 2: key=30, flags=0, val=99 (hit)
            pairs.add(4).write(30 << 2);
            pairs.add(5).write(99);
        }

        let mut obj = vec![0u8; 0xd00];
        unsafe {
            (obj.as_mut_ptr().add(0xc98) as *mut *mut u8).write(table_mem.as_mut_ptr());
        }
        let obj_ptr: *const u8 = obj.as_ptr();
        let entry_ptr: *const *const u8 = &obj_ptr;
        let arr = [entry_ptr];

        assert_eq!(recomp_lookup_shader_param(arr.as_ptr(), 0, 30), 0);
        assert_eq!(recomp_lookup_shader_param(arr.as_ptr(), 1, 10), 0);
        assert_eq!(recomp_lookup_shader_param(arr.as_ptr(), 1, 20), 0);
        assert_eq!(recomp_lookup_shader_param(arr.as_ptr(), 1, 30 | 0xc000_0000), 1);
        assert_eq!(recomp_lookup_shader_param(arr.as_ptr(), 1, 40), 0);
    }

    #[test]
    fn open_hash_lookup_covers_hash_probe_wraparound_and_direct_modes() {
        let mut entries = [u32::MAX; 8]; // cap = 4 pairs
        // key=3 hashes to 3, key=7 collides and wraps to 0.
        entries[3 * 2] = 3;
        entries[3 * 2 + 1] = 300;
        entries[0] = 7;
        entries[1] = 700;

        let mut map_words = [0u64; 16];
        let map = map_words.as_mut_ptr() as *mut u8;
        unsafe {
            (map.add(0x1c) as *mut u32).write(1); // hash mode
            (map.add(0x18) as *mut u32).write(4); // cap
            (map.add(0x20) as *mut *const u32).write(entries.as_ptr());
        }
        let mut out = 0u32;
        assert_eq!(recomp_open_hash_lookup_u32(map, 7, &mut out), 1);
        assert_eq!(out, 700);
        assert_eq!(recomp_open_hash_lookup_u32(map, 11, &mut out), 0);
        assert_eq!(recomp_open_hash_lookup_u32(map, u32::MAX, &mut out), 0);

        // Direct-indexed mode (`[map + 0x1c] == 0`, count = 5).
        unsafe {
            (map.add(0x1c) as *mut u32).write(0);
            (map.add(0x6c) as *mut u16).write(5);
        }
        assert_eq!(recomp_open_hash_lookup_u32(map, 4, &mut out), 1);
        assert_eq!(out, 4);
        assert_eq!(recomp_open_hash_lookup_u32(map, 5, &mut out), 0);

        // Single-element mode (count = 1).
        let mut inner_words = [0u64; 4];
        let inner = inner_words.as_mut_ptr() as *mut u8;
        unsafe {
            (inner.add(0x1c) as *mut u32).write(0xabc);
            (map.add(0x6c) as *mut u16).write(1);
            (map.add(0x28) as *mut *const u8).write(inner);
        }
        out = 999;
        assert_eq!(recomp_open_hash_lookup_u32(map, 0, &mut out), 1);
        assert_eq!(out, 0);
        out = 999;
        assert_eq!(recomp_open_hash_lookup_u32(map, 0xabc, &mut out), 1);
        assert_eq!(out, 0);
        assert_eq!(recomp_open_hash_lookup_u32(map, 0xdef, &mut out), 0);
    }

    #[test]
    fn fast_rem_and_next_prime_match_reference() {
        for &p in &HASH_PRIMES {
            for &k in &[0u32, 1, 2, p - 1, p, p + 1, 0x1234_5678, u32::MAX - 1, u32::MAX] {
                assert_eq!(fast_rem_u32(k, p), k % p, "fast_rem_u32({k}, {p})");
            }
            let p64 = u64::from(p);
            for &k in &[
                0u64,
                1,
                p64 - 1,
                p64,
                p64 + 1,
                u64::from(u32::MAX),
                1u64 << 32,
                0x1234_5678_9abc_def0,
                u64::MAX - 1,
                u64::MAX,
            ] {
                assert_eq!(
                    u64::from(fast_rem_u64_by_u32(k, p)),
                    k % p64,
                    "fast_rem_u64_by_u32({k}, {p})"
                );
            }
        }
        assert_eq!(recomp_find_next_prime(0), 11);
        assert_eq!(recomp_find_next_prime(11), 29);
        assert_eq!(recomp_find_next_prime(102), 103);
        assert_eq!(recomp_find_next_prime(11_740_150), 11_740_151);
        assert_eq!(recomp_find_next_prime(11_740_151), 0);
    }

    #[test]
    fn chained_map_u32_handles_collisions_and_sentinel_default() {
        #[repr(C)]
        struct Node {
            key: u32,
            val: u32,
            next: *const Node,
        }
        let n2 = Node { key: 53 + 7, val: u32::MAX, next: std::ptr::null() };
        let n1 = Node { key: 7, val: 42, next: &n2 };
        let mut buckets = [std::ptr::null::<u8>(); 53];
        buckets[7] = (&n1 as *const Node).cast::<u8>();

        assert_eq!(recomp_lookup_chained_map_u32(buckets.as_ptr(), 53, 7, 99), 42);
        assert_eq!(recomp_lookup_chained_map_u32(buckets.as_ptr(), 53, 60, 99), 99);
        assert_eq!(recomp_lookup_chained_map_u32(buckets.as_ptr(), 53, 12, 99), 99);
        assert_eq!(recomp_lookup_chained_map_u32(buckets.as_ptr(), 0, 7, 99), 99);
    }
}
