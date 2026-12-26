//! The frame task graph's pool of parallel-for batch contexts
//! (`larp_game::hooks::JobPool`): how many the title's config gives it,
//! how many are in use, and, opt-in, more of them.
//!
//! Each batch of a parallel-for takes one context (0x9660 bytes) from a
//! lock-free free list made once at boot; the last of the batch's jobs to
//! finish gives it back. When every context is taken the next batch
//! asserts (`int3` at title+0x8F67E7, head index 0x1FFFE): run
//! play-20261205-204425 died so a few seconds into a screen share, with the
//! job workers short of CPU while batches kept being started.
//!
//! - `LARP_JOBPOOL_LOG` (on when unset or `1`; `0` turns it off): at boot,
//!   the count the title's pool-size lookup gives the pool and whether its
//!   config has an entry; every 5 s, the contexts in use and the peak seen
//!   since the last line (sampled every 2 ms, so a lower bound).
//! - `LARP_JOBPOOL_SCALE=<n>` (2 to 64; unset: [`DEFAULT_SCALE`], 4; `1`,
//!   `0`, `off` or empty: as the title has it): the pool is made with n
//!   times the count the lookup gives, at most [`MAX_COUNT`]. Each context
//!   is 38.5 KB (0x9660 bytes), made once at boot and kept. The default of
//!   4 is what our play setup ran with after a run whose pool ran out.
//!
//! The lookup (`sub_1450CEF40`) is the title's for every pool's size (1,326
//! calls) and its entry is a short `jz`, so it is not detoured: the pool's
//! maker's one call of it is retargeted ([`larp_loader::call_site`]), and
//! no other pool's size changes. With neither switch on, nothing is placed.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

/// Bytes of one batch context (the maker's `mov r8d, 9660h`).
const ELEMENT_BYTES: u64 = 0x9660;
/// The most contexts a scaled pool gets: 4,096 (154 MiB). The title's
/// limits are far above it: a 17-bit index (0x1FFFE is the empty mark) and
/// the pool's u32 byte size (`count * 0x9660`, under 111,569 contexts).
const MAX_COUNT: u32 = 4096;
/// The largest scale taken.
const MAX_SCALE: u32 = 64;
/// The scale when `LARP_JOBPOOL_SCALE` is unset.
const DEFAULT_SCALE: u32 = 4;

/// The title's lookup, the pool's hash, and the scale (1: unchanged).
pub(crate) static LOOKUP: AtomicUsize = AtomicUsize::new(0);
pub(crate) static HASH: AtomicU32 = AtomicU32::new(0);
pub(crate) static SCALE: AtomicU32 = AtomicU32::new(1);

/// The scale `LARP_JOBPOOL_SCALE` asks for: [`DEFAULT_SCALE`] when unset,
/// `Ok(None)` (the title's count) for empty, `0`, `1`, `off`, `false` or
/// `no`, `Ok(Some(n))` for 2 to [`MAX_SCALE`] (more is taken as
/// [`MAX_SCALE`]), `Err` for anything else (then unchanged).
pub(crate) fn parse_scale(value: Option<&str>) -> Result<Option<u32>, String> {
    let Some(v) = value.map(str::trim) else {
        return Ok(Some(DEFAULT_SCALE));
    };
    if matches!(v.to_ascii_lowercase().as_str(), "" | "off" | "false" | "no") {
        return Ok(None);
    }
    match v.parse::<u32>() {
        Err(_) => Err(format!("LARP_JOBPOOL_SCALE={v} is not a whole number from 0 to {MAX_SCALE}")),
        Ok(0 | 1) => Ok(None),
        Ok(n) => Ok(Some(n.min(MAX_SCALE))),
    }
}

/// The count the pool is made with: `count` times `scale`, at most
/// [`MAX_COUNT`], never fewer than `count`.
fn scaled(count: u32, scale: u32) -> u32 {
    count.saturating_mul(scale).min(MAX_COUNT).max(count)
}

/// MiB of `count` contexts.
fn mib(count: u32) -> f64 {
    (u64::from(count) * ELEMENT_BYTES) as f64 / f64::from(1u32 << 20)
}

/// An entry of the title's pool-size config, a chained hash table as the
/// lookup walks it: `buckets` pointers at `table`, the bucket `hash %
/// buckets`; a node is `{u32 hash, u32 value, node* next}`.
#[repr(C)]
struct Node {
    hash: u32,
    value: u32,
    next: *const Node,
}

/// The raw value of `hash`'s entry (-1 is "the default"), or `None` with
/// no entry: what the lookup reads, for the log.
///
/// # Safety
/// `table` holds `buckets` node pointers (null-ended chains), as the
/// title's lookup takes them.
unsafe fn config_entry(table: *const *const Node, buckets: u32, hash: u32) -> Option<u32> {
    if buckets == 0 || table.is_null() {
        return None;
    }
    // SAFETY: by contract.
    let mut node = unsafe { table.add((hash % buckets) as usize).read() };
    while !node.is_null() {
        // SAFETY: a node of the chain, by contract.
        let n = unsafe { &*node };
        if n.hash == hash {
            return Some(n.value);
        }
        node = n.next;
    }
    None
}

/// In place of the pool maker's call of `sub_1450CEF40(table, buckets,
/// hash, default) -> count`: the lookup as it is, then, for the pool's
/// hash, the scale, and the count said once.
pub(crate) extern "system" fn size_looked_up(table: usize, buckets: u32, hash: u32, default: u32) -> u32 {
    // SAFETY: the title's lookup, with its own arguments.
    let lookup: extern "system" fn(usize, u32, u32, u32) -> u32 = unsafe { std::mem::transmute(LOOKUP.load(Ordering::Acquire)) };
    let count = lookup(table, buckets, hash, default);
    if hash != HASH.load(Ordering::Relaxed) {
        return count;
    }
    // SAFETY: the table the lookup just walked.
    let entry = unsafe { config_entry(table as *const *const Node, buckets, hash) };
    let entry = match entry {
        None => "no entry: the default".to_owned(),
        Some(u32::MAX) => "an entry of -1: the default".to_owned(),
        Some(v) => format!("an entry of {v}"),
    };
    let scale = SCALE.load(Ordering::Relaxed);
    let made = if scale > 1 { scaled(count, scale) } else { count };
    tracing::info!(
        "job pool: the title's config gives the frame task graph's batch contexts (pool {hash:#010x}, title+0x99aad38) \
         {count} ({entry}, default {default}; {:.1} MiB); made with {made} ({:.1} MiB){}",
        mib(count),
        mib(made),
        if scale > 1 { format!(", LARP_JOBPOOL_SCALE={scale}") } else { String::new() },
    );
    made
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_parses() {
        // Unset: the default scale, 4.
        assert_eq!(parse_scale(None), Ok(Some(DEFAULT_SCALE)));
        assert_eq!(DEFAULT_SCALE, 4);
        // 0, 1 and the off words: the title's own count.
        assert_eq!(parse_scale(Some("")), Ok(None));
        assert_eq!(parse_scale(Some("0")), Ok(None));
        assert_eq!(parse_scale(Some("0 ")), Ok(None));
        assert_eq!(parse_scale(Some("1")), Ok(None));
        assert_eq!(parse_scale(Some("off")), Ok(None));
        assert_eq!(parse_scale(Some("4")), Ok(Some(4)));
        assert_eq!(parse_scale(Some(" 8 ")), Ok(Some(8)));
        assert_eq!(parse_scale(Some("1000")), Ok(Some(MAX_SCALE)));
        assert!(parse_scale(Some("on")).is_err());
        assert!(parse_scale(Some("-2")).is_err());
        assert!(parse_scale(Some("2.5")).is_err());
    }

    #[test]
    fn scaled_is_capped_and_never_fewer() {
        assert_eq!(scaled(1, 4), 4);
        assert_eq!(scaled(64, 4), 256);
        assert_eq!(scaled(2000, 4), MAX_COUNT);
        assert_eq!(scaled(u32::MAX, 64), u32::MAX);
        assert_eq!(scaled(5000, 2), 5000);
        // The title's own limits: the byte size in a u32, the index in 17 bits.
        assert!(u64::from(MAX_COUNT) * ELEMENT_BYTES <= u64::from(u32::MAX));
        assert!(MAX_COUNT < 0x1_FFFE);
    }

    #[test]
    fn mib_of_contexts() {
        assert!((mib(4) - 4.0 * 38496.0 / 1048576.0).abs() < 1e-9);
        assert!((mib(MAX_COUNT) - 150.375).abs() < 1e-9);
    }

    #[test]
    fn config_entry_walks_the_chain() {
        let c = Node { hash: 0x2B86_8553, value: 48, next: std::ptr::null() };
        let b = Node { hash: 0x1234_5678, value: u32::MAX, next: &c };
        let a = Node { hash: 7, value: 3, next: &b };
        let mut table = [std::ptr::null::<Node>(); 4];
        // All three in one bucket, the pool's last.
        table[(0x2B86_8553u32 % 4) as usize] = &a;
        // SAFETY: the table and nodes above.
        unsafe {
            assert_eq!(config_entry(table.as_ptr(), 4, 0x2B86_8553), Some(48));
            assert_eq!(config_entry(table.as_ptr(), 0, 0x2B86_8553), None);
            assert_eq!(config_entry(table.as_ptr(), 4, 0x2B86_8557), None);
            assert_eq!(config_entry(table.as_ptr(), 4, 99), None);
        }
        let mut other = [std::ptr::null::<Node>(); 4];
        other[(0x1234_5678u32 % 4) as usize] = &b;
        // SAFETY: as above.
        assert_eq!(unsafe { config_entry(other.as_ptr(), 4, 0x1234_5678) }, Some(u32::MAX));
    }

}
