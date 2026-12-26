//! Cut 10c. Validate a complete vector and pristine image before publishing.
use crate::abi::{E_INVALIDARG, HResult, S_OK};
use std::sync::OnceLock;

const TABLE: usize = 1216;
const SIZE: usize = TABLE + 65535 * 8;
const SCHEMA: [(&str, u64, u64); 35] = [
    ("hud", 0x0, 0xffffffffffffffff),
    ("output", 0x0, 0xffffffffffffffff),
    ("display", 0x0, 0x1),
    ("scale", 0x3f2aaaab, 0x3f800000),
    ("pool_s", 0x5200000, 0xffffffff),
    ("pool_x", 0x4000000, 0xffffffff),
    ("relax_pool", 0x0, 0x1),
    ("hud_bounds", 0x0, 0x1),
    ("alias_s", 0x1290, 0xffff),
    ("alias_x", 0x2c60, 0xffff),
    ("pieces", 0x0, 0x1),
    ("letterbox", 0x0, 0x1),
    ("audio", 0x0, 0x1),
    ("weather", 0x0, 0x1),
    ("pause", 0x0, 0x1),
    ("compaction", 0x0, 0x1),
    ("threads", 0x5, 0x8),
    ("mask", 0x1f, 0xff),
    ("rank", 0x4, 0x9),
    ("async_compute", 0x1, 0x1),
    ("expanded", 0x0, 0x1),
    ("radio", 0x0, 0x1),
    ("route", 0x2, 0x6),
    ("speaker", 0x0, 0x1),
    ("prefetch", 0x0, 0x1),
    ("guard", 0x1, 0x1),
    ("size_73c0", 0x73c0, 0x11510),
    ("size_9960", 0x9960, 0xc290),
    ("size_2be0", 0x2be0, 0xc2a0),
    ("size_2b90", 0x2b90, 0xc260),
    ("size_860", 0x860, 0x910),
    ("size_2b7b0", 0x2b7b0, 0x2b8a0),
    ("particle0", 0x295e8, 0x2b7b0),
    ("particle1", 0x295fc, 0x2b818),
    ("particle2", 0x29610, 0x2b880),
];
static PUBLISHED: OnceLock<usize> = OnceLock::new();

fn valid(v: &[u64; 35]) -> bool {
    let pair = |x: u64| x as u32 != 0 && x >> 32 != 0;
    let grown = v[20] == 1;
    let threads = v[16];
    SCHEMA.iter().zip(v).all(|((_, _, max), x)| x <= max)
        && pair(v[0])
        && pair(v[1])
        && matches!(v[3], 0x3f2aaaab | 0x3f800000)
        && v[4..6].iter().all(|x| *x > 0 && x.is_multiple_of(0x200000))
        && matches!((v[8], v[9]), (0x1290, 0x2c60) | (65535, 65535))
        && threads > 0
        && v[17] == (1 << threads) - 1
        && (if grown {
            v[18] == 9 && v[19] == 0
        } else {
            threads <= 5 && v[18] == 4
        })
        && matches!(v[22], 2 | 6)
        && SCHEMA[26..]
            .iter()
            .zip(&v[26..])
            .all(|((_, stock, max), x)| x == if grown { max } else { stock })
}

fn template() -> Vec<u8> {
    let mut b = vec![0; SIZE];
    b[..8].copy_from_slice(b"NVIBC001");
    for (i, val) in [1, SIZE as u32, 64, 32, 35, TABLE as u32, 65535, 8]
        .into_iter()
        .enumerate()
    {
        b[8 + 4 * i..12 + 4 * i].copy_from_slice(&val.to_le_bytes());
    }
    for (i, (name, value, max)) in SCHEMA.iter().enumerate() {
        let pos = 64 + 32 * i;
        b[pos..pos + name.len()].copy_from_slice(name.as_bytes());
        b[pos + 16..pos + 24].copy_from_slice(&value.to_le_bytes());
        b[pos + 24..pos + 32].copy_from_slice(&max.to_le_bytes());
    }
    b
}

fn populate(b: &mut [u8], values: &[u64; 35]) -> bool {
    if !valid(values) || b != template() {
        return false;
    }
    for (i, val) in values.iter().enumerate() {
        b[80 + i * 32..88 + i * 32].copy_from_slice(&val.to_le_bytes());
    }
    b[40..44].copy_from_slice(&1u32.to_le_bytes());
    true
}

/// # Safety
/// Before any title code runs, supply exclusive access to the verified
/// image's mapped .nvbc section and 35 readable, non-aliasing u64s.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn nvi_hal_configure_boot_v1(
    section: *mut u8,
    size: usize,
    values: *const u64,
    count: usize,
) -> HResult {
    if section.is_null()
        || !(section as usize).is_multiple_of(64)
        || size != SIZE
        || values.is_null()
        || !values.is_aligned()
        || count != SCHEMA.len()
        || PUBLISHED.get().is_some()
    {
        return E_INVALIDARG;
    }
    let mut ok = false;
    PUBLISHED.get_or_init(|| {
        // Safety contract covers both complete ranges, before publication.
        let data = unsafe { core::slice::from_raw_parts_mut(section, SIZE) };
        let input = unsafe { &*values.cast::<[u64; 35]>() };
        ok = populate(data, input);
        if ok { section as usize } else { 0 }
    });
    if ok { S_OK } else { E_INVALIDARG }
}

#[cfg(all(windows, feature = "full-sga157"))]
pub fn ready(base: usize, size: usize) -> bool {
    const RVA: usize = 0xb06d000;
    size >= RVA + SIZE
        && base
            .checked_add(RVA)
            .is_some_and(|addr| PUBLISHED.get() == Some(&addr))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validate_all_boot_cells_before_writing() {
        let mut b = template();
        let mut v = SCHEMA.map(|(_, stock, _)| stock);
        assert!(!populate(&mut b, &v));
        v[0] = (1080 << 32) | 1920;
        v[1] = (2160 << 32) | 3840;
        assert!(valid(&v));
        for i in [0, 8, 12, 24, 28, 32, 40, 64, 80, 88, SIZE - 1] {
            b[i] ^= 1;
            assert!(!populate(&mut b, &v));
            b[i] ^= 1;
        }
        v[20] = 1;
        assert!(!populate(&mut b, &v));
        v[16..20].copy_from_slice(&[8, 255, 9, 0]);
        for (i, (_, _, cap)) in SCHEMA.iter().enumerate().skip(26) {
            v[i] = *cap;
        }
        for i in 2..35 {
            let mut bad = v;
            bad[i] = SCHEMA[i].2 + 1;
            assert!(!populate(&mut b, &bad));
        }
        assert_eq!(b, template());
        assert!(populate(&mut b, &v));
        assert_eq!(b[40], 1);
        assert!(!populate(&mut b, &v));
    }
}
