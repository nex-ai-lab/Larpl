//! Boot-time expansion of the title's 48-byte render record pool
//! (`g_heap_events_pool` in GPU slab R3) and 32-byte GPU record pool
//! (`DAT_148f23608[9]`, stride 32, hash `0x037D22C8` in GPU slab R4).
//!
//! Fixes repeatable `0xC0000005` write `+0x10` crashes at `title+0x4F3FC13`
//! (`FUN_144f3fad0` dereferencing NULL after hitting the `0x1FFFF` empty
//! free-list sentinel when all 20,000 stock 48-byte render records or the
//! 32-byte GPU record pool are simultaneously live near dense NPC scenes).
//!
//! Configuration (`LARP_RECORD_POOL`):
//! - Unset / `1` / `on` / `true` / `auto`: enabled (default). Grows the 48-byte
//!   render record pool to 40,000 entries (2x stock, matching the 40,000-slot
//!   per-frame BSS deferred-free ring at `title+0x8F71F58`) and grows the
//!   32-byte GPU record pool (`pool[9]`, cap 40,000).
//! - `0` / `off` / `false` / `no`: disabled (leave stock capacities untouched).
//! - Explicit integer (e.g. `32000`): target count for both pools, clamped to
//!   `20_000..=40_000` (bounded by the 40,000-slot static BSS per-frame
//!   deferred-free ring, as well as strictly below `u16::MAX`, `0x1FFFF`, and
//!   `0x600000 / 48` checked in `FUN_140cc0f80`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use larp_game::hooks::RecordPools;

/// Extra bytes added to GPU slabs R3 and R4 before `FUN_145c5ff00` allocates
/// them (4 MiB each, rounded to 64 KiB by the title).
const R3_EXTRA_BYTES: u64 = 4 * 1024 * 1024;
const R4_EXTRA_BYTES: u64 = 4 * 1024 * 1024;
/// Alignment and safety headroom reserved inside each extra slab allocation.
const SLAB_HEADROOM_BYTES: u64 = 1024 * 1024;

const KIB: u64 = 1024;
const MIB: u64 = 1024 * KIB;
const STOCK_MATERIAL_MIB: u64 = 18;
const DEFAULT_MATERIAL_MIB: u64 = 64;
const MAX_MATERIAL_MIB: u64 = 256;
const SLICE_ALIGNMENT: u64 = 128;
const SLAB_PAGE_BYTES: u64 = 64 * KIB;

const RECORD48_STRIDE: u64 = 48;
const RECORD32_STRIDE: u64 = 32;

/// Stock 48-byte record pool count (20,000); we never shrink below stock.
const MIN_RECORD_COUNT: u32 = 20_000;
/// Default expanded count: 2x stock and equal to the 40,000-slot static BSS
/// per-frame deferred-free ring capacity (`0x27108 = 40_000 * 4 + 8`).
const DEFAULT_RECORD_COUNT: u32 = 40_000;
/// Hard ceiling matching the 40,000-slot static BSS per-frame deferred-free
/// ring (strictly below `u16::MAX`, `0x1FFFF` sentinel, and `0x60_0000 / 48`).
const MAX_RECORD_COUNT: u32 = 40_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PoolConfig {
    Default,
    Explicit(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MaterialBudget {
    bytes: u64,
}

impl MaterialBudget {
    pub(crate) const DEFAULT: Self = Self::from_mib(DEFAULT_MATERIAL_MIB);

    const fn from_mib(mib: u64) -> Self {
        let mib = if mib < STOCK_MATERIAL_MIB {
            STOCK_MATERIAL_MIB
        } else if mib > MAX_MATERIAL_MIB {
            MAX_MATERIAL_MIB
        } else {
            mib
        };
        Self { bytes: mib * MIB }
    }

    const fn reservation(self) -> u64 {
        match self.bytes - STOCK_MATERIAL_MIB * MIB {
            0 => 0,
            growth => growth + SLAB_PAGE_BYTES,
        }
    }

    const fn kib(self) -> u32 {
        (self.bytes / KIB) as u32
    }
}

pub(crate) struct At {
    pub(crate) rp: RecordPools,
    pub(crate) base: usize,
    pub(crate) records: Option<PoolConfig>,
    pub(crate) material: Option<MaterialBudget>,
}

pub(crate) static AT: OnceLock<At> = OnceLock::new();
static RECORDS_GROWN: AtomicBool = AtomicBool::new(false);
static MATERIAL_GROWN: AtomicBool = AtomicBool::new(false);
static LOGGED_RECORD32: AtomicBool = AtomicBool::new(false);

pub(crate) static ORIG_GPU_SLABS_INIT: AtomicUsize = AtomicUsize::new(0);
pub(crate) static ORIG_FRAMEHEAP_LAYOUT_INIT: AtomicUsize = AtomicUsize::new(0);
pub(crate) static ORIG_GPUPOOL_COUNT_LOOKUP: AtomicUsize = AtomicUsize::new(0);

fn at() -> &'static At {
    AT.get().expect("poolfix hooks installed before title runs")
}

/// Parses `LARP_RECORD_POOL`: unset/`1`/`on`/`true`/`auto` -> `Default`,
/// `0`/`off`/`false`/`no` -> `None`, integer -> clamped `Explicit(n)`.
pub(crate) fn parse_config(value: Option<&str>) -> Result<Option<PoolConfig>, String> {
    let Some(raw) = value else {
        return Ok(Some(PoolConfig::Default));
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Some(PoolConfig::Default));
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => Ok(None),
        "1" | "on" | "true" | "auto" | "yes" => Ok(Some(PoolConfig::Default)),
        _ => match trimmed.parse::<u32>() {
            Ok(0) => Ok(None),
            Ok(n) => Ok(Some(PoolConfig::Explicit(n.clamp(MIN_RECORD_COUNT, MAX_RECORD_COUNT)))),
            Err(_) => Err(format!("invalid LARP_RECORD_POOL={raw:?}")),
        },
    }
}

pub(crate) fn parse_material_budget(value: Option<&str>) -> Result<Option<MaterialBudget>, String> {
    let trimmed = value.unwrap_or_default().trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "" | "on" | "true" | "auto" | "yes" => Ok(Some(MaterialBudget::DEFAULT)),
        "0" | "off" | "false" | "no" => Ok(None),
        _ => trimmed
            .parse()
            .map(|mib| Some(MaterialBudget::from_mib(mib)))
            .map_err(|_| format!("invalid LARP_MATERIAL_POOL_MIB={trimmed:?}")),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SlabGrowth {
    records: bool,
    material_bytes: u64,
}

impl SlabGrowth {
    fn attempts(records: bool, material: Option<MaterialBudget>) -> impl Iterator<Item = Self> {
        let material_bytes = material.map_or(0, MaterialBudget::reservation);
        let stock = Self { records: false, material_bytes: 0 };
        let without_material = Self { records, material_bytes: 0 };
        [
            (material_bytes != 0).then_some(Self { records, material_bytes }),
            records.then_some(without_material),
            Some(stock),
        ]
        .into_iter()
        .flatten()
    }

    fn sizes(self, stock_r3: u64, stock_r4: u64) -> Option<(u64, u64)> {
        let (record_r3, record_r4) = if self.records { (R3_EXTRA_BYTES, R4_EXTRA_BYTES) } else { (0, 0) };
        Some((stock_r3.checked_add(record_r3)?.checked_add(self.material_bytes)?, stock_r4.checked_add(record_r4)?))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct R3Layout {
    material_start: u64,
    material_end: u64,
    records_start: u64,
    end: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct R3Slab {
    capacity: u64,
    heap_offset: u64,
    frame_kib: [u32; 2],
}

impl R3Slab {
    fn layout(self, material_kib: u32, records: u32) -> Option<R3Layout> {
        let frame_bytes = |kib: u32| u32::try_from(u64::from(kib) * KIB).ok().map(u64::from);
        let material_bytes = i32::try_from(u64::from(material_kib) * KIB).ok()? as u64;
        let material_start = frame_bytes(self.frame_kib[0])? + 2 * frame_bytes(self.frame_kib[1])?;
        let material_end = material_start + material_bytes;
        let records_start = (self.heap_offset + material_end).next_multiple_of(RECORD48_STRIDE) - self.heap_offset;
        let record_bytes = u64::from(records) * RECORD48_STRIDE;
        let end = if records == 0 { material_end } else { (records_start + record_bytes).next_multiple_of(SLICE_ALIGNMENT) };
        Some(R3Layout { material_start, material_end, records_start, end })
    }

    fn fits(self, material_kib: u32, records: u32) -> bool {
        self.layout(material_kib, records).is_some_and(|layout| layout.end <= self.capacity)
    }

    fn plan(self, stock: Slices, wanted: Slices) -> Slices {
        let records = if self.fits(stock.material_kib, wanted.records) { wanted.records } else { stock.records };
        let spare = self
            .layout(stock.material_kib, records)
            .and_then(|layout| self.capacity.checked_sub(layout.end))
            .map_or(0, |bytes| bytes / KIB);
        let wanted_kib = wanted.material_kib.max(stock.material_kib);
        let growth = u64::from(wanted_kib - stock.material_kib).min(spare) as u32;
        let grown = stock.material_kib + growth;
        let material_kib =
            [grown, grown.saturating_sub(1)].into_iter().find(|&kib| kib > stock.material_kib && self.fits(kib, records));
        Slices { material_kib: material_kib.unwrap_or(stock.material_kib), records }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Slices {
    material_kib: u32,
    records: u32,
}

/// Computes a safe grown count strictly bounded by `MAX_RECORD_COUNT` and the
/// extra slab bytes available for `stride`-byte entries. Never shrinks `stock`
/// and leaves `stock == 0` untouched.
fn bounded_target(stock: u32, desired: u32, stride: u64, extra_slab_bytes: u64) -> u32 {
    if stock == 0 {
        return 0;
    }
    let usable = extra_slab_bytes.saturating_sub(SLAB_HEADROOM_BYTES);
    let max_delta = (usable / stride).min(u64::from(u32::MAX)) as u32;
    let budget_cap = stock.saturating_add(max_delta).min(MAX_RECORD_COUNT);
    desired.min(budget_cap).max(stock)
}

fn record48_target_count(stock: u32, cfg: PoolConfig) -> u32 {
    let desired = match cfg {
        PoolConfig::Default => DEFAULT_RECORD_COUNT,
        PoolConfig::Explicit(n) => n,
    };
    bounded_target(stock, desired, RECORD48_STRIDE, R3_EXTRA_BYTES)
}

fn record32_target_count(stock: u32, cfg: PoolConfig) -> u32 {
    let desired = match cfg {
        // Double stock (floor 40,000) so `pool[9]` always gains real headroom even
        // if gameconfig already configured >20,000 entries.
        PoolConfig::Default => DEFAULT_RECORD_COUNT.max(stock.saturating_mul(2)),
        PoolConfig::Explicit(n) => n,
    };
    bounded_target(stock, desired, RECORD32_STRIDE, R4_EXTRA_BYTES)
}

pub(crate) extern "system" fn hook_gpu_slabs_init() -> u64 {
    let t = at();
    let orig: extern "system" fn() -> u64 =
        unsafe { std::mem::transmute(ORIG_GPU_SLABS_INIT.load(Ordering::Acquire)) };
    let r3_ptr = (t.base + t.rp.r3_slab_size) as *mut u64;
    let r4_ptr = (t.base + t.rp.r4_slab_size) as *mut u64;

    // SAFETY: `r3_slab_size` and `r4_slab_size` are the title's own u64 slab size
    // globals read exclusively by `FUN_145c5ff00` once during boot.
    let (old_r3, old_r4) = unsafe { (r3_ptr.read_unaligned(), r4_ptr.read_unaligned()) };
    if old_r3 == 0 || old_r4 == 0 {
        return orig();
    }

    let mut ret = 0;
    for growth in SlabGrowth::attempts(t.records.is_some(), t.material) {
        let Some((new_r3, new_r4)) = growth.sizes(old_r3, old_r4) else {
            continue;
        };
        unsafe {
            r3_ptr.write_unaligned(new_r3);
            r4_ptr.write_unaligned(new_r4);
        }
        ret = orig();
        if (ret as u8) != 0 {
            RECORDS_GROWN.store(growth.records, Ordering::Release);
            MATERIAL_GROWN.store(growth.material_bytes != 0, Ordering::Release);
            tracing::info!(
                "poolfix: GPU slabs R3 {} -> {} MiB ({} MiB for materials), R4 {} -> {} MiB",
                old_r3 >> 20,
                new_r3 >> 20,
                growth.material_bytes >> 20,
                old_r4 >> 20,
                new_r4 >> 20
            );
            return ret;
        }
        tracing::warn!(?growth, "poolfix: R3/R4 slab allocation failed");
    }
    ret
}

unsafe fn r3_slab(t: &At, cfg_ptr: usize) -> R3Slab {
    unsafe {
        let global = |rva: usize| ((t.base + rva) as *const u64).read_unaligned();
        R3Slab {
            capacity: global(t.rp.r3_slice_capacity),
            heap_offset: global(t.rp.r3_slice_base).wrapping_sub(global(t.rp.gpu_heap_base)),
            frame_kib: ((cfg_ptr + t.rp.r3_frame_kib_offset) as *const [u32; 2]).read_unaligned(),
        }
    }
}

unsafe fn deepen_slices(t: &At, cfg_ptr: usize) {
    let records_ptr = (cfg_ptr + t.rp.record48_count_offset) as *mut u32;
    let material_ptr = (cfg_ptr + t.rp.material_kib_offset) as *mut u32;
    let (slab, stock) = unsafe {
        let stock = Slices { material_kib: material_ptr.read_unaligned(), records: records_ptr.read_unaligned() };
        (r3_slab(t, cfg_ptr), stock)
    };
    let records = t.records.filter(|_| RECORDS_GROWN.load(Ordering::Acquire));
    let material = t.material.filter(|_| MATERIAL_GROWN.load(Ordering::Acquire) && stock.material_kib != 0);
    let wanted = Slices {
        material_kib: material.map_or(stock.material_kib, MaterialBudget::kib),
        records: records.map_or(stock.records, |cfg| record48_target_count(stock.records, cfg)),
    };
    let planned = slab.plan(stock, wanted);
    unsafe {
        records_ptr.write_unaligned(planned.records);
        material_ptr.write_unaligned(planned.material_kib);
    }
    if planned.records < wanted.records || planned.material_kib < wanted.material_kib {
        tracing::warn!(?slab, ?wanted, ?planned, "poolfix: R3 has no room for the wanted slices");
    }
    tracing::info!(
        "poolfix: R3 material slice {} -> {} KiB, 48-byte render record pool {} -> {}, {:?} of {:#x} bytes",
        stock.material_kib,
        planned.material_kib,
        stock.records,
        planned.records,
        slab.layout(planned.material_kib, planned.records),
        slab.capacity
    );
}

pub(crate) extern "system" fn hook_frameheap_layout_init(cfg_ptr: usize, r4_bytes: usize, param_3: i32) {
    let orig: extern "system" fn(usize, usize, i32) =
        unsafe { std::mem::transmute(ORIG_FRAMEHEAP_LAYOUT_INIT.load(Ordering::Acquire)) };
    let grown = RECORDS_GROWN.load(Ordering::Acquire) || MATERIAL_GROWN.load(Ordering::Acquire);
    if grown && cfg_ptr != 0 {
        unsafe { deepen_slices(at(), cfg_ptr) };
    }
    orig(cfg_ptr, r4_bytes, param_3);
    crate::heap_events::frame_heap_reset();
}

/// Hook 3 (`0x50CEF10`): deepens the 32-byte GPU record pool (`pool[9]`) across
/// all four title consumers (R4 sizing, `atMemoryPool` setup, and gfx/compute
/// SRV binds).
pub(crate) extern "system" fn hook_gpupool_count_lookup(pool_idx: u32) -> u32 {
    let t = at();
    let orig: extern "system" fn(u32) -> u32 =
        unsafe { std::mem::transmute(ORIG_GPUPOOL_COUNT_LOOKUP.load(Ordering::Acquire)) };
    let stock = orig(pool_idx);

    if pool_idx == t.rp.record32_pool_index
        && RECORDS_GROWN.load(Ordering::Acquire)
        && let Some(cfg) = t.records
    {
        let grown = record32_target_count(stock, cfg);
        if grown > stock && !LOGGED_RECORD32.swap(true, Ordering::AcqRel) {
            let extra_kib = (u64::from(grown - stock) * RECORD32_STRIDE) >> 10;
            tracing::info!(
                "poolfix: 32-byte GPU record pool[{pool_idx}] {stock} -> {grown} (+{extra_kib} KiB in R4)"
            );
        }
        return grown;
    }

    stock
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_config_parses_default_disable_and_clamped_explicit() {
        assert_eq!(parse_config(None), Ok(Some(PoolConfig::Default)));
        assert_eq!(parse_config(Some("")), Ok(Some(PoolConfig::Default)));
        assert_eq!(parse_config(Some("1")), Ok(Some(PoolConfig::Default)));
        assert_eq!(parse_config(Some("auto")), Ok(Some(PoolConfig::Default)));
        assert_eq!(parse_config(Some("0")), Ok(None));
        assert_eq!(parse_config(Some("off")), Ok(None));
        assert_eq!(parse_config(Some("FALSE")), Ok(None));
        assert_eq!(parse_config(Some("32000")), Ok(Some(PoolConfig::Explicit(32_000))));
        assert_eq!(parse_config(Some("50000")), Ok(Some(PoolConfig::Explicit(40_000))));
        assert_eq!(parse_config(Some("500")), Ok(Some(PoolConfig::Explicit(MIN_RECORD_COUNT))));
        assert_eq!(parse_config(Some("999999")), Ok(Some(PoolConfig::Explicit(MAX_RECORD_COUNT))));
        assert!(parse_config(Some("bogus")).is_err());
    }

    #[test]
    fn targets_respect_u16_sentinel_and_slab_budgets() {
        // Hard invariants from the target title image:
        // 1. Sub-pool indices stored in u16 by gpupool_record48_rebuild_q (< 65,535).
        assert!(MAX_RECORD_COUNT < u32::from(u16::MAX));
        // 2. Free-list empty sentinel is 0x1FFFF.
        assert!(MAX_RECORD_COUNT < 0x1_FFFF);
        // 3. FUN_140cc0f80 checks byte_size < 0x60_0000 for g_heap_events_pool.
        assert!(u64::from(MAX_RECORD_COUNT) * RECORD48_STRIDE < 0x60_0000);

        // Zero stock stays zero.
        assert_eq!(record48_target_count(0, PoolConfig::Default), 0);
        assert_eq!(record32_target_count(0, PoolConfig::Default), 0);

        // Default expansion grows 20,000 -> 40,000 (matching the 40,000-slot BSS free ring).
        assert_eq!(MAX_RECORD_COUNT, 40_000);
        assert_eq!(record48_target_count(20_000, PoolConfig::Default), 40_000);
        assert_eq!(record32_target_count(20_000, PoolConfig::Default), 40_000);
        // Cap stays strictly at 40,000 (matching the 40,000-slot per-frame deferred-free ring).
        assert_eq!(record32_target_count(40_000, PoolConfig::Default), 40_000);
        // Never shrinks if stock already exceeds target.
        assert_eq!(record48_target_count(50_000, PoolConfig::Default), 50_000);
        // Explicit counts above 40,000 clamp to 40,000 and fit inside the 4 MiB R3/R4 slab growth budget.
        let r48 = record48_target_count(20_000, PoolConfig::Explicit(60_000));
        assert_eq!(r48, 40_000);
        assert!(u64::from(r48 - 20_000) * RECORD48_STRIDE <= R3_EXTRA_BYTES - SLAB_HEADROOM_BYTES);
        let r32 = record32_target_count(16_384, PoolConfig::Explicit(65_000));
        assert_eq!(r32, 40_000);
        assert!(u64::from(r32 - 16_384) * RECORD32_STRIDE <= R4_EXTRA_BYTES - SLAB_HEADROOM_BYTES);
    }

    const STOCK: Slices = Slices { material_kib: 18 * 1024, records: 20_000 };
    const WANTED: Slices = Slices { material_kib: (DEFAULT_MATERIAL_MIB * 1024) as u32, records: 40_000 };

    fn slab_of(growth: SlabGrowth, heap_offset: u64) -> R3Slab {
        let frame_kib = [4096, 12_416];
        let stock = R3Slab { capacity: 0, heap_offset, frame_kib }.layout(STOCK.material_kib, STOCK.records).unwrap();
        let (capacity, _) = growth.sizes(stock.end.next_multiple_of(SLAB_PAGE_BYTES), MIB).unwrap();
        R3Slab { capacity, heap_offset, frame_kib }
    }

    #[test]
    fn material_budget_parses_default_disable_and_clamped_explicit() {
        let mib = |n: u64| Ok(Some(MaterialBudget { bytes: n * MIB }));
        for unset in [None, Some(""), Some(" "), Some("auto"), Some("ON")] {
            assert_eq!(parse_material_budget(unset), mib(64));
        }
        for off in ["0", "off", "False", "no"] {
            assert_eq!(parse_material_budget(Some(off)), Ok(None));
        }
        assert_eq!(parse_material_budget(Some(" 96 ")), mib(96));
        assert_eq!(parse_material_budget(Some("1")), mib(18));
        assert_eq!(parse_material_budget(Some("4096")), mib(256));
        assert!(parse_material_budget(Some("-1")).is_err());
        assert!(parse_material_budget(Some("64MiB")).is_err());
    }

    #[test]
    fn slab_growth_gives_up_materials_before_records_and_ends_at_stock() {
        let growth = |records, mib: u64| SlabGrowth {
            records,
            material_bytes: if mib == 0 { 0 } else { mib * MIB + SLAB_PAGE_BYTES },
        };
        let attempts = |records, material| SlabGrowth::attempts(records, material).collect::<Vec<_>>();
        let budget = Some(MaterialBudget::DEFAULT);
        assert_eq!(attempts(true, budget), [growth(true, 46), growth(true, 0), growth(false, 0)]);
        assert_eq!(attempts(false, budget), [growth(false, 46), growth(false, 0)]);
        assert_eq!(attempts(true, None), [growth(true, 0), growth(false, 0)]);
        assert_eq!(attempts(true, Some(MaterialBudget::from_mib(18))), [growth(true, 0), growth(false, 0)]);
        assert_eq!(growth(true, 46).sizes(47 * MIB, 100 * MIB), Some((97 * MIB + SLAB_PAGE_BYTES, 104 * MIB)));
        assert_eq!(growth(false, 46).sizes(47 * MIB, 100 * MIB), Some((93 * MIB + SLAB_PAGE_BYTES, 100 * MIB)));
        assert_eq!(growth(true, 46).sizes(u64::MAX - MIB, 0), None);
    }

    #[test]
    fn a_64_mib_material_slice_and_the_grown_records_fit_without_overlap_at_any_heap_offset() {
        let growth = SlabGrowth { records: true, material_bytes: MaterialBudget::DEFAULT.reservation() };
        for heap_offset in (0..48).map(|page| page * SLAB_PAGE_BYTES) {
            let slab = slab_of(growth, heap_offset);
            assert_eq!(slab.plan(STOCK, WANTED), WANTED);
            let layout = slab.layout(WANTED.material_kib, WANTED.records).unwrap();
            assert_eq!(layout.material_start, (4096 + 2 * 12_416) * KIB);
            assert_eq!(layout.material_end - layout.material_start, 64 * MIB);
            assert!(layout.records_start >= layout.material_end);
            assert!(layout.records_start < layout.material_end + RECORD48_STRIDE);
            assert_eq!((heap_offset + layout.records_start) % RECORD48_STRIDE, 0);
            assert!(layout.records_start + 40_000 * RECORD48_STRIDE <= layout.end);
            assert_eq!(layout.end % SLICE_ALIGNMENT, 0);
            assert!(layout.end <= slab.capacity);
        }
    }

    #[test]
    fn every_material_budget_fits_the_slab_reserved_from_it() {
        for mib in STOCK_MATERIAL_MIB..=MAX_MATERIAL_MIB {
            let budget = MaterialBudget::from_mib(mib);
            for records in [STOCK.records, WANTED.records] {
                let growth = SlabGrowth { records: records != STOCK.records, material_bytes: budget.reservation() };
                let wanted = Slices { material_kib: budget.kib(), records };
                assert_eq!(slab_of(growth, 0x47_0000).plan(STOCK, wanted), wanted);
            }
        }
    }

    #[test]
    fn slices_never_outgrow_the_slab_or_shrink_below_stock() {
        let stock_slab = slab_of(SlabGrowth { records: false, material_bytes: 0 }, 0x47_0000);
        let least = stock_slab.layout(STOCK.material_kib, STOCK.records).unwrap().end;
        for extra in (0..60 * MIB).step_by(777_777) {
            let slab = R3Slab { capacity: least + extra, ..stock_slab };
            let planned = slab.plan(STOCK, WANTED);
            assert!(slab.fits(planned.material_kib, planned.records));
            assert!((STOCK.material_kib..=WANTED.material_kib).contains(&planned.material_kib));
            assert!([STOCK.records, WANTED.records].contains(&planned.records));
            if planned.material_kib < WANTED.material_kib {
                assert!(!slab.fits(planned.material_kib + 2, planned.records));
            }
        }
        assert_eq!(R3Slab { capacity: least, ..stock_slab }.plan(STOCK, WANTED), STOCK);
        let larger = Slices { material_kib: 80 * 1024, ..STOCK };
        let roomy = R3Slab { capacity: 512 * MIB, ..stock_slab };
        assert_eq!(roomy.plan(larger, WANTED), Slices { material_kib: 80 * 1024, records: 40_000 });
        assert_eq!(roomy.layout(2 * 1024 * 1024, 0), None);
    }
}
