//! Direct guest engine CPU micro-architectural optimizations.
//!
//! All experimental guest engine hooks default **OFF** (`0`) so the base binary
//! preserves exact `MT5-morning` semantics until solo-screened:
//!
//! - LARP_RT_COLLECTOR_PREFETCH=1: Four-record lookahead in the RT
//!   collector's current 24-byte record segment. Defaults off.
//!
//! - LARP_FAST_SCAN_4D9D9F0=1: Native priority-ordered queue scan. Defaults off.
//!
//! - `LARP_PSO_CACHE=0|1` (default `0`): Per-thread 2-way 256-entry L1 cache
//!   over `0xb5a5d0` (`gfxPsoCache::Lookup`) paired with teardown generation
//!   tracking on `0x2482c70`, keyed on the exact 64-bit content hashes with
//!   proven Scarlett state-table slot bounds (`blend < 512`, `ds < 270`, `rs < 78`).

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};


#[path = "title_opt/priority_scan.rs"]
pub(crate) mod priority_scan;



/// Global PSO hash table capacity (`u32`) and entries pointer (`usize`).
const PSO_TABLE_CAP_RVA: usize = 0x075d_5ad8;
const PSO_TABLE_PTR_RVA: usize = 0x075d_5ae0;
/// Inline pointer arrays for Blend (`u16`), Depth-Stencil (`u16`), and Rasterizer (`u8`) states.
const BLEND_TBL_RVA: usize = 0x075a_7ee0;
const DS_TBL_RVA: usize = 0x075a_58d0;
const RS_TBL_RVA: usize = 0x075a_5080;
/// Global fallback Depth-Stencil `u16` slot read when `desc[0x1f] == 0`.
const DS_FALLBACK_RVA: usize = 0x09dd_6f40;

/// Exact Scarlett state-table slot capacities proven from disposal loops
/// `0x2475ac0` (`-0x400 / 2`), `0x2475b00` (`-0x21c / 2`), `0x2475b40` (`-0x9c / 2`).
const BLEND_TBL_CAP: usize = 512;
const DS_TBL_CAP: usize = 270;
const RS_TBL_CAP: usize = 78;

const PSO_SETS: usize = 128;
const PSO_GEN_MASK: u64 = (1u64 << 40) - 1;

pub(crate) static TITLE_BASE: AtomicUsize = AtomicUsize::new(0);
pub(crate) static ORIG_PSO_LOOKUP: AtomicUsize = AtomicUsize::new(0);
pub(crate) static ORIG_PSO_TEARDOWN: AtomicUsize = AtomicUsize::new(0);
pub(crate) static ORIG_TANF: AtomicUsize = AtomicUsize::new(0);

/// Monotonic generation bumped on `0x2482c70` entry/exit (and non-empty -> empty transitions).
/// Always mapped to a non-zero 40-bit tag in `PsoEntry::tail_lo_gen`.
static PSO_GEN: AtomicU64 = AtomicU64::new(1);
static TABLE_WAS_NONEMPTY: AtomicBool = AtomicBool::new(false);
pub(crate) static PSO_CACHE_VERIFY: AtomicBool = AtomicBool::new(false);
static PSO_PARITY_OK: AtomicU64 = AtomicU64::new(0);
static PSO_PARITY_MISMATCH: AtomicU64 = AtomicU64::new(0);

/// Opt-in env parser (default OFF when unset).
pub(crate) fn env_opt_in(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().as_deref().map(str::trim),
        Some("1" | "true" | "TRUE" | "on" | "ON" | "yes" | "YES")
    )
}

fn parse_env_bool(name: &str) -> Option<bool> {
    let v = std::env::var(name).ok()?;
    match v.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "off" | "no" => Some(false),
        "1" | "true" | "on" | "yes" => Some(true),
        _ => None,
    }
}

pub(crate) fn env_default_on(name: &str) -> bool {
    parse_env_bool(name).unwrap_or(true)
}

#[inline(always)]
fn bump_pso_gen(counter: &AtomicU64) -> u64 {
    loop {
        let cur = counter.load(Ordering::Acquire);
        let mut next = (cur.wrapping_add(1)) & PSO_GEN_MASK;
        if next == 0 {
            next = 1;
        }
        if counter
            .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return next;
        }
    }
}

#[inline(always)]
fn load_pso_gen(counter: &AtomicU64) -> u64 {
    let g = counter.load(Ordering::Acquire) & PSO_GEN_MASK;
    if g == 0 { 1 } else { g }
}

/// 64-byte cache-line-aligned content-keyed PSO cache entry.
#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct PsoEntry {
    prog_hash: u64,   // *(u64*)(prog + 0x68)
    blend_hash: u64,  // *(u64*)(BLEND_TBL[u16@(desc+0x10)] + 8)
    ds_hash: u64,     // *(u64*)(DS_TBL[eff_ds_u16] + 8)
    rs_hash: u64,     // *(u64*)(RS_TBL[u8@(desc+0x14)] + 8)
    tail_hi: u64,     // *(u64*)(desc + 0x18) [bytes 0x18..0x20, incl. 0x1f DSVFormat]
    tail_lo_gen: u64, // low 24b = (desc[0x15]&0x7f) | (desc[0x16]<<8) | (desc[0x17]<<16); high 40b = pso_gen (nonzero)
    pso: usize,
    _pad: usize,
}

const _: () = {
    assert!(std::mem::size_of::<PsoEntry>() == 64);
    assert!(std::mem::align_of::<PsoEntry>() == 64);
};

#[derive(Clone, Copy, PartialEq, Eq)]
struct PsoKey {
    prog_hash: u64,
    blend_hash: u64,
    ds_hash: u64,
    rs_hash: u64,
    tail_hi: u64,
    tail_lo_gen: u64,
}

impl PsoKey {
    #[inline(always)]
    fn set_index(&self) -> usize {
        let mut h = self.prog_hash
            ^ self.blend_hash.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ self.ds_hash.wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ self.rs_hash.wrapping_mul(0x94d0_49bb_1331_11eb)
            ^ self.tail_hi.wrapping_mul(0x517c_c1b7_2722_0a95)
            ^ (self.tail_lo_gen & 0x00FF_FFFF).wrapping_mul(0x2545_f491_4f6c_dd1d);
        h ^= h >> 32;
        h ^= h >> 16;
        (h as usize) & (PSO_SETS - 1)
    }

    #[inline(always)]
    fn matches(&self, e: &PsoEntry) -> bool {
        e.tail_lo_gen == self.tail_lo_gen
            && e.prog_hash == self.prog_hash
            && e.blend_hash == self.blend_hash
            && e.ds_hash == self.ds_hash
            && e.rs_hash == self.rs_hash
            && e.tail_hi == self.tail_hi
    }
}

struct PsoCache {
    sets: [[PsoEntry; 2]; PSO_SETS],
    lru: [u8; PSO_SETS],
}

impl PsoCache {
    fn new() -> Self {
        Self {
            sets: [[PsoEntry::default(); 2]; PSO_SETS],
            lru: [0; PSO_SETS],
        }
    }

    #[inline(always)]
    fn lookup(&mut self, key: &PsoKey) -> usize {
        let set_idx = key.set_index();
        let set = &self.sets[set_idx];
        if key.matches(&set[0]) {
            self.lru[set_idx] = 1;
            return set[0].pso;
        }
        if key.matches(&set[1]) {
            self.lru[set_idx] = 0;
            return set[1].pso;
        }
        0
    }

    #[inline(always)]
    fn insert(&mut self, key: &PsoKey, pso: usize) {
        let set_idx = key.set_index();
        let way = if key.matches(&self.sets[set_idx][0]) {
            0
        } else if key.matches(&self.sets[set_idx][1]) {
            1
        } else {
            (self.lru[set_idx] & 1) as usize
        };
        self.sets[set_idx][way] = PsoEntry {
            prog_hash: key.prog_hash,
            blend_hash: key.blend_hash,
            ds_hash: key.ds_hash,
            rs_hash: key.rs_hash,
            tail_hi: key.tail_hi,
            tail_lo_gen: key.tail_lo_gen,
            pso,
            _pad: 0,
        };
        self.lru[set_idx] = (way ^ 1) as u8;
    }
}

thread_local! {
    /// Heap-allocated per-thread PSO L1 cache (`Box` keeps the 16 KiB array off the
    /// guest thread's stack, and `RefCell::try_borrow_mut` makes nested/re-entrant
    /// lookups cleanly bypass the cache instead of panicking or aliasing).
    static TL_PSO_CACHE: RefCell<Option<Box<PsoCache>>> = const { RefCell::new(None) };
}

#[derive(Clone, Copy)]
struct GuestPsoTables {
    table_cap: *const u32,
    table_ptr: *const usize,
    blend_tbl: *const *const u8,
    ds_tbl: *const *const u8,
    rs_tbl: *const *const u8,
    ds_fallback: *const u16,
}

impl GuestPsoTables {
    #[inline(always)]
    fn from_base(base: usize) -> Self {
        Self {
            table_cap: (base + PSO_TABLE_CAP_RVA) as *const u32,
            table_ptr: (base + PSO_TABLE_PTR_RVA) as *const usize,
            blend_tbl: (base + BLEND_TBL_RVA) as *const *const u8,
            ds_tbl: (base + DS_TBL_RVA) as *const *const u8,
            rs_tbl: (base + RS_TBL_RVA) as *const *const u8,
            ds_fallback: (base + DS_FALLBACK_RVA) as *const u16,
        }
    }

    #[inline(always)]
    unsafe fn table_live(&self) -> bool {
        // SAFETY: caller guarantees mapped title globals for the live process.
        let cap = unsafe { self.table_cap.read_volatile() };
        let ptr = unsafe { self.table_ptr.read_volatile() };
        cap != 0 && ptr != 0
    }

    /// Computes the content-hash `PsoKey` matching `0xb5a5d0` (`0xb5a5e0..0xb5a694`),
    /// enforcing exact Scarlett state-table slot bounds (`blend < 512`, `ds < 270`,
    /// `rs < 78`, including the effective DS fallback slot) before any table read.
    /// Returns `None` on out-of-bounds slots, null pointers, or custom `VtxDecl`.
    #[inline(always)]
    unsafe fn extract_key(&self, desc: *const u8, pso_gen: u64) -> Option<PsoKey> {
        if desc.is_null() {
            return None;
        }
        // SAFETY: valid 32-byte guest PSO descriptor from `0xb5a5d0` caller.
        let prog = unsafe { (desc as *const *const u8).read() };
        if prog.is_null() {
            return None;
        }
        // Match `0xb5a5fc..0xb5ad06`: fast path iff `desc[+8] == null` OR
        // `prog[+8] == null` OR `(prog[+8][+0x56] & 0x10) != 0`.
        let extra = unsafe { (desc.add(8) as *const *const u8).read() };
        if !extra.is_null() {
            let prog8 = unsafe { (prog.add(8) as *const *const u8).read() };
            if !prog8.is_null() && unsafe { (*prog8.add(0x56) & 0x10) == 0 } {
                return None;
            }
        }

        let blend_slot = usize::from(unsafe { (desc.add(0x10) as *const u16).read_unaligned() });
        if blend_slot >= BLEND_TBL_CAP {
            return None;
        }
        let tail_hi = unsafe { (desc.add(0x18) as *const u64).read_unaligned() };
        let dsv_format = (tail_hi >> 56) as u8;
        let ds_slot = if dsv_format == 0 {
            usize::from(unsafe { self.ds_fallback.read_volatile() })
        } else {
            usize::from(unsafe { (desc.add(0x12) as *const u16).read_unaligned() })
        };
        if ds_slot >= DS_TBL_CAP {
            return None;
        }
        let rs_slot = usize::from(unsafe { *desc.add(0x14) });
        if rs_slot >= RS_TBL_CAP {
            return None;
        }

        let blend_ptr = unsafe { self.blend_tbl.add(blend_slot).read_volatile() };
        if blend_ptr.is_null() {
            return None;
        }
        let ds_ptr = unsafe { self.ds_tbl.add(ds_slot).read_volatile() };
        if ds_ptr.is_null() {
            return None;
        }
        let rs_ptr = unsafe { self.rs_tbl.add(rs_slot).read_volatile() };
        if rs_ptr.is_null() {
            return None;
        }

        let prog_hash = unsafe { (prog.add(0x68) as *const u64).read() };
        let blend_hash = unsafe { (blend_ptr.add(8) as *const u64).read() };
        let ds_hash = unsafe { (ds_ptr.add(8) as *const u64).read() };
        let rs_hash = unsafe { (rs_ptr.add(8) as *const u64).read() };

        let b15 = u64::from(unsafe { *desc.add(0x15) & 0x7f });
        let b16 = u64::from(unsafe { *desc.add(0x16) });
        let b17 = u64::from(unsafe { *desc.add(0x17) });
        let tail_lo_gen = b15 | (b16 << 8) | (b17 << 16) | (pso_gen << 24);

        Some(PsoKey {
            prog_hash,
            blend_hash,
            ds_hash,
            rs_hash,
            tail_hi,
            tail_lo_gen,
        })
    }
}

trait PsoCacheAccess {
    fn try_with_cache<R>(&mut self, f: impl FnOnce(&mut PsoCache) -> R) -> Option<R>;
}

struct TlsPsoCache;

impl PsoCacheAccess for TlsPsoCache {
    #[inline(always)]
    fn try_with_cache<R>(&mut self, f: impl FnOnce(&mut PsoCache) -> R) -> Option<R> {
        TL_PSO_CACHE
            .try_with(|cell| {
                let mut guard = cell.try_borrow_mut().ok()?;
                let cache = guard.get_or_insert_with(|| Box::new(PsoCache::new()));
                Some(f(cache))
            })
            .ok()
            .flatten()
    }
}

#[cfg(test)]
impl PsoCacheAccess for &mut PsoCache {
    #[inline(always)]
    fn try_with_cache<R>(&mut self, f: impl FnOnce(&mut PsoCache) -> R) -> Option<R> {
        Some(f(self))
    }
}

/// Single production PSO lookup decision function shared by `hook_pso_lookup`
/// and unit tests (keeps the cache borrow strictly outside `orig`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pso_lookup_with<C, FO>(
    tables: &GuestPsoTables,
    pso_gen: &AtomicU64,
    was_nonempty: &AtomicBool,
    verify_parity: bool,
    cache: &mut C,
    desc: *const u8,
    sync_compile: u8,
    orig: FO,
) -> usize
where
    C: PsoCacheAccess,
    FO: FnOnce(*const u8, u8) -> usize,
{
    if !unsafe { tables.table_live() } {
        if was_nonempty.swap(false, Ordering::AcqRel) {
            bump_pso_gen(pso_gen);
        }
        return orig(desc, sync_compile);
    }
    // P1-2 + N1: Synchronous compilation callers must NEVER receive an async-cached PSO
    // or insert into the async L1 cache — always delegate directly to `orig`. Checked
    // AFTER `!table_live()` so a non-empty -> empty transition still bumps `pso_gen`.
    if sync_compile != 0 {
        return orig(desc, sync_compile);
    }
    // Avoid an unconditional shared cache-line write on every draw across 8 workers.
    if !was_nonempty.load(Ordering::Relaxed) {
        was_nonempty.store(true, Ordering::Relaxed);
    }

    let gen_before = load_pso_gen(pso_gen);
    let Some(key) = (unsafe { tables.extract_key(desc, gen_before) }) else {
        return orig(desc, sync_compile);
    };

    let hit = cache.try_with_cache(|c| c.lookup(&key)).unwrap_or(0);
    if hit != 0 {
        // Recheck generation after hit so a concurrent teardown entry invalidates before return.
        if load_pso_gen(pso_gen) == gen_before {
            if !verify_parity {
                return hit;
            }
            let actual = orig(desc, sync_compile);
            if actual == hit {
                PSO_PARITY_OK.fetch_add(1, Ordering::Relaxed);
            } else {
                let n = PSO_PARITY_MISMATCH.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 16 {
                    tracing::warn!(
                        cached = format_args!("{hit:#x}"),
                        actual = format_args!("{actual:#x}"),
                        mismatches = n,
                        "larp::title_opt: LARP_PSO_CACHE_VERIFY mismatch!"
                    );
                }
            }
            return actual;
        }
    }

    let pso = orig(desc, sync_compile);
    if pso != 0 && unsafe { tables.table_live() } {
        let gen_after = load_pso_gen(pso_gen);
        if gen_after == gen_before
            && let Some(key_after) = (unsafe { tables.extract_key(desc, gen_after) })
            && key_after == key
        {
            let _ = cache.try_with_cache(|c| c.insert(&key, pso));
        }
    }
    pso
}

pub(crate) unsafe extern "C" fn hook_pso_lookup(desc: *const u8, sync_compile: u8) -> usize {
    // SAFETY: detour trampoline for `0xb5a5d0`.
    let orig: unsafe extern "C" fn(*const u8, u8) -> usize =
        unsafe { std::mem::transmute(ORIG_PSO_LOOKUP.load(Ordering::Acquire)) };
    let base = TITLE_BASE.load(Ordering::Relaxed);
    let tables = GuestPsoTables::from_base(base);

    unsafe {
        pso_lookup_with(
            &tables,
            &PSO_GEN,
            &TABLE_WAS_NONEMPTY,
            PSO_CACHE_VERIFY.load(Ordering::Relaxed),
            &mut TlsPsoCache,
            desc,
            sync_compile,
            |d, sc| orig(d, sc),
        )
    }
}

pub(crate) unsafe extern "C" fn hook_pso_teardown() {
    bump_pso_gen(&PSO_GEN);
    TABLE_WAS_NONEMPTY.store(false, Ordering::Release);
    // SAFETY: detour trampoline for `0x2482c70` (`FUN_000142482c70`). Verified in
    // `re-db/scarlett.sqlite` as `void FUN_142482c70(void)` (0 args, void return;
    // sole caller `0x248b570` at call site `0x248b697`).
    let orig: unsafe extern "C" fn() =
        unsafe { std::mem::transmute(ORIG_PSO_TEARDOWN.load(Ordering::Acquire)) };
    unsafe { orig() };
    bump_pso_gen(&PSO_GEN);
}

const SCAN_4DA9EC0_SETUP_RVA: usize = 0x04e8_aa10;
const SCAN_4DA9EC0_CB_RVA: usize = 0x04da_9f50;
pub(crate) static ORIG_SCAN_4DA9EC0: AtomicUsize = AtomicUsize::new(0);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_sparse_qwords_avx2(
    gctx: *mut u8,
    cb: unsafe extern "system" fn(*mut u8, usize),
) {
    use std::arch::x86_64::*;
    // Exact byte range `[0xdb40 .. 0x12180)` = 17,984 bytes = 2,248 qwords.
    // 17,984 = 140 * 128 + 64 (140 full 128B chunks + 2 final 32B chunks).
    let mut ptr = unsafe { gctx.add(0xdb40) as *mut usize };
    let end128 = unsafe { gctx.add(0xdb40 + 140 * 128) as *mut usize };
    while ptr < end128 {
        let v0 = unsafe { _mm256_loadu_si256(ptr as *const __m256i) };
        let v1 = unsafe { _mm256_loadu_si256(ptr.add(4) as *const __m256i) };
        let v2 = unsafe { _mm256_loadu_si256(ptr.add(8) as *const __m256i) };
        let v3 = unsafe { _mm256_loadu_si256(ptr.add(12) as *const __m256i) };
        let any = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
        if _mm256_testz_si256(any, any) == 0 {
            for k in 0..16usize {
                let slot = unsafe { ptr.add(k) };
                let val = unsafe { slot.read_unaligned() };
                if val != 0 {
                    unsafe {
                        cb(gctx, val);
                        slot.write_unaligned(0);
                    }
                }
            }
        }
        ptr = unsafe { ptr.add(16) };
    }
    let v0 = unsafe { _mm256_loadu_si256(ptr as *const __m256i) };
    let v1 = unsafe { _mm256_loadu_si256(ptr.add(4) as *const __m256i) };
    let any = _mm256_or_si256(v0, v1);
    if _mm256_testz_si256(any, any) == 0 {
        for k in 0..8usize {
            let slot = unsafe { ptr.add(k) };
            let val = unsafe { slot.read_unaligned() };
            if val != 0 {
                unsafe {
                    cb(gctx, val);
                    slot.write_unaligned(0);
                }
            }
        }
    }
}

pub(crate) unsafe extern "system" fn hook_scan_4da9ec0(gctx: *mut u8) {
    let base = TITLE_BASE.load(Ordering::Acquire);
    let setup: unsafe extern "system" fn(*mut u8) =
        unsafe { std::mem::transmute(base + SCAN_4DA9EC0_SETUP_RVA) };
    let cb: unsafe extern "system" fn(*mut u8, usize) =
        unsafe { std::mem::transmute(base + SCAN_4DA9EC0_CB_RVA) };
    unsafe {
        setup(gctx);
        #[cfg(target_arch = "x86_64")]
        scan_sparse_qwords_avx2(gctx, cb);
    }
}

#[inline(always)]
fn fast_tanf_core(x: f32) -> f32 {
    const INV_HALF_PI: f64 = 0.636_619_772_367_581_4;
    const HALF_PI_HI: f64 = 1.570_796_326_734_125_6;
    const HALF_PI_LO: f64 = 6.077_100_506_506_192e-11;

    let xd = x as f64;
    let kf = (xd * INV_HALF_PI).round();
    let k = kf as i64;
    let r = (xd - kf * HALF_PI_HI) - kf * HALF_PI_LO;
    let r2 = r * r;
    // Padé [7/6] rational for tan(r) on [-pi/4, pi/4]: max rel error < 2e-12 (< 0.5 ULP f32).
    let num = r * (135_135.0 + r2 * (-17_325.0 + r2 * (378.0 - r2)));
    let den = 135_135.0 + r2 * (-62_370.0 + r2 * (3_150.0 - 28.0 * r2));
    if (k & 1) == 0 {
        (num / den) as f32
    } else {
        (-den / num) as f32
    }
}

pub(crate) extern "C" fn hook_fast_tanf(x: f32) -> f32 {
    if x.is_finite() && x.abs() <= 1.0e5 {
        fast_tanf_core(x)
    } else {
        let orig: extern "C" fn(f32) -> f32 =
            unsafe { std::mem::transmute(ORIG_TANF.load(Ordering::Acquire)) };
        orig(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::sync::atomic::{AtomicPtr, AtomicU16, AtomicU32};

    #[repr(C)]
    struct MockProg {
        _pad0: u64,
        prog8: *const u8,
        _pad1: [u8; 0x58],
        hash: u64,
    }

    #[repr(C)]
    struct MockState {
        _hdr: u64,
        content_hash: u64,
    }

    #[repr(C)]
    struct MockDesc {
        prog: *const u8,
        extra: *const u8,
        blend_slot: u16,
        ds_slot: u16,
        rs_slot: u8,
        b15: u8,
        b16: u8,
        b17: u8,
        rtv_and_dsv: [u8; 8],
    }

    const _: () = {
        assert!(std::mem::offset_of!(MockProg, prog8) == 0x08);
        assert!(std::mem::offset_of!(MockProg, hash) == 0x68);
        assert!(std::mem::offset_of!(MockState, content_hash) == 0x08);
        assert!(std::mem::offset_of!(MockDesc, blend_slot) == 0x10);
        assert!(std::mem::offset_of!(MockDesc, ds_slot) == 0x12);
        assert!(std::mem::offset_of!(MockDesc, rs_slot) == 0x14);
        assert!(std::mem::offset_of!(MockDesc, rtv_and_dsv) == 0x18);
        assert!(std::mem::size_of::<MockDesc>() == 0x20);
    };

    fn run_prod_lookup(
        tables: &GuestPsoTables,
        pso_gen: &AtomicU64,
        was_nonempty: &AtomicBool,
        cache: &mut PsoCache,
        desc: &MockDesc,
        orig: impl FnOnce(*const u8, u8) -> usize,
    ) -> usize {
        run_prod_lookup_opts(tables, pso_gen, was_nonempty, false, cache, desc, 0, orig)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prod_lookup_opts(
        tables: &GuestPsoTables,
        pso_gen: &AtomicU64,
        was_nonempty: &AtomicBool,
        verify_parity: bool,
        cache: &mut PsoCache,
        desc: &MockDesc,
        sync_compile: u8,
        orig: impl FnOnce(*const u8, u8) -> usize,
    ) -> usize {
        let desc_ptr = (desc as *const MockDesc).cast::<u8>();
        let mut access = cache;
        unsafe {
            pso_lookup_with(
                tables,
                pso_gen,
                was_nonempty,
                verify_parity,
                &mut access,
                desc_ptr,
                sync_compile,
                orig,
            )
        }
    }

    #[test]
    fn lifo_state_slot_recycle_misses_and_returns_new_pso() {
        let table_cap = AtomicU32::new(1024);
        let table_ptr = AtomicUsize::new(0xDEAD_BEE0);
        let ds_fallback = AtomicU16::new(0);

        let blend_a = MockState { _hdr: 0, content_hash: 0x1111_2222_3333_4444 };
        let blend_b = MockState { _hdr: 0, content_hash: 0xAAAA_BBBB_CCCC_DDDD };
        let ds_a = MockState { _hdr: 0, content_hash: 0x5555_6666_7777_8888 };
        let rs_a = MockState { _hdr: 0, content_hash: 0x9999_0000_1111_2222 };
        let rs_b = MockState { _hdr: 0, content_hash: 0xCAFE_BABE_DEAD_F00D };

        let blend_tbl: [AtomicPtr<u8>; 4] = [const { AtomicPtr::new(std::ptr::null_mut()) }; 4];
        let ds_tbl: [AtomicPtr<u8>; 4] = [const { AtomicPtr::new(std::ptr::null_mut()) }; 4];
        let rs_tbl: [AtomicPtr<u8>; 4] = [const { AtomicPtr::new(std::ptr::null_mut()) }; 4];
        blend_tbl[1].store((&blend_a as *const MockState).cast::<u8>().cast_mut(), Ordering::Relaxed);
        ds_tbl[2].store((&ds_a as *const MockState).cast::<u8>().cast_mut(), Ordering::Relaxed);
        rs_tbl[3].store((&rs_a as *const MockState).cast::<u8>().cast_mut(), Ordering::Relaxed);

        let prog = MockProg { _pad0: 0, prog8: std::ptr::null(), _pad1: [0; 0x58], hash: 0x7777_8888_9999_AAAA };
        let desc = MockDesc {
            prog: (&prog as *const MockProg).cast(),
            extra: std::ptr::null(),
            blend_slot: 1,
            ds_slot: 2,
            rs_slot: 3,
            b15: 0x12,
            b16: 0x34,
            b17: 0x56,
            rtv_and_dsv: [1, 2, 3, 4, 5, 6, 7, 1],
        };

        let tables = GuestPsoTables {
            table_cap: table_cap.as_ptr(),
            table_ptr: table_ptr.as_ptr(),
            blend_tbl: blend_tbl.as_ptr().cast(),
            ds_tbl: ds_tbl.as_ptr().cast(),
            rs_tbl: rs_tbl.as_ptr().cast(),
            ds_fallback: ds_fallback.as_ptr(),
        };
        let pso_gen = AtomicU64::new(1);
        let was_nonempty = AtomicBool::new(false);
        let mut cache = PsoCache::new();
        let calls = Cell::new(0usize);

        let p1 = run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| {
            calls.set(calls.get() + 1);
            0x1000
        });
        assert_eq!(p1, 0x1000);
        assert_eq!(calls.get(), 1);

        let p2 = run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| {
            calls.set(calls.get() + 1);
            0x9999
        });
        assert_eq!(p2, 0x1000);
        assert_eq!(calls.get(), 1);

        blend_tbl[1].store((&blend_b as *const MockState).cast::<u8>().cast_mut(), Ordering::Relaxed);
        let p3 = run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| {
            calls.set(calls.get() + 1);
            0x2000
        });
        assert_eq!(p3, 0x2000, "LIFO blend slot reuse must NOT return stale PSO_A");
        assert_eq!(calls.get(), 2);

        rs_tbl[3].store((&rs_b as *const MockState).cast::<u8>().cast_mut(), Ordering::Relaxed);
        let p4 = run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| {
            calls.set(calls.get() + 1);
            0x3000
        });
        assert_eq!(p4, 0x3000, "LIFO rasterizer slot reuse must NOT return stale PSO");
        assert_eq!(calls.get(), 3);
    }

    #[test]
    fn exact_scarlett_state_slot_bounds_delegate_without_oob_read() {
        let table_cap = AtomicU32::new(1024);
        let table_ptr = AtomicUsize::new(0x1111_0000);
        let ds_fallback = AtomicU16::new((DS_TBL_CAP - 1) as u16);

        let blend = MockState { _hdr: 0, content_hash: 0x10 };
        let ds = MockState { _hdr: 0, content_hash: 0x20 };
        let rs = MockState { _hdr: 0, content_hash: 0x30 };
        let mut blend_tbl = vec![std::ptr::null::<u8>(); BLEND_TBL_CAP];
        let mut ds_tbl = vec![std::ptr::null::<u8>(); DS_TBL_CAP];
        let mut rs_tbl = vec![std::ptr::null::<u8>(); RS_TBL_CAP];
        blend_tbl[BLEND_TBL_CAP - 1] = (&blend as *const MockState).cast();
        ds_tbl[DS_TBL_CAP - 1] = (&ds as *const MockState).cast();
        rs_tbl[RS_TBL_CAP - 1] = (&rs as *const MockState).cast();

        let prog = MockProg { _pad0: 0, prog8: std::ptr::null(), _pad1: [0; 0x58], hash: 0x40 };
        let tables = GuestPsoTables {
            table_cap: table_cap.as_ptr(),
            table_ptr: table_ptr.as_ptr(),
            blend_tbl: blend_tbl.as_ptr(),
            ds_tbl: ds_tbl.as_ptr(),
            rs_tbl: rs_tbl.as_ptr(),
            ds_fallback: ds_fallback.as_ptr(),
        };
        let pso_gen = AtomicU64::new(1);
        let was_nonempty = AtomicBool::new(false);
        let mut cache = PsoCache::new();

        // Exact max valid indices (511, 269, 77) cache cleanly.
        let max_valid = MockDesc {
            prog: (&prog as *const MockProg).cast(),
            extra: std::ptr::null(),
            blend_slot: (BLEND_TBL_CAP - 1) as u16,
            ds_slot: (DS_TBL_CAP - 1) as u16,
            rs_slot: (RS_TBL_CAP - 1) as u8,
            b15: 0, b16: 0, b17: 0,
            rtv_and_dsv: [0, 0, 0, 0, 0, 0, 0, 1],
        };
        assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &max_valid, |_, _| 0x4200), 0x4200);
        assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &max_valid, |_, _| 0x9999), 0x4200);

        // Out-of-bounds indices (512, 270, 78, and fallback == 270) MUST return None from extract_key
        // and delegate directly to orig without touching OOB memory.
        let oob_blend = MockDesc { blend_slot: BLEND_TBL_CAP as u16, ..max_valid };
        let oob_ds = MockDesc { ds_slot: DS_TBL_CAP as u16, ..max_valid };
        let oob_rs = MockDesc { rs_slot: RS_TBL_CAP as u8, ..max_valid };
        for (i, d) in [&oob_blend, &oob_ds, &oob_rs].into_iter().enumerate() {
            assert!(unsafe { tables.extract_key((d as *const MockDesc).cast(), 1) }.is_none(), "case {i}");
            assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, d, |_, _| 0x5000 + i), 0x5000 + i);
        }
        // Effective DS fallback slot == 270 (when desc[0x1f] == 0) must also be rejected before read!
        ds_fallback.store(DS_TBL_CAP as u16, Ordering::Relaxed);
        let oob_fb = MockDesc { rtv_and_dsv: [0; 8], ..max_valid };
        assert!(unsafe { tables.extract_key((&oob_fb as *const MockDesc).cast(), 1) }.is_none());
        assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &oob_fb, |_, _| 0x6000), 0x6000);
    }

    #[test]
    fn teardown_generation_invalidates_even_under_table_address_aba_and_concurrent_miss() {
        let table_cap = AtomicU32::new(1024);
        let table_ptr = AtomicUsize::new(0xABCD_0000);
        let ds_fallback = AtomicU16::new(0);

        let blend = MockState { _hdr: 0, content_hash: 0x101 };
        let ds = MockState { _hdr: 0, content_hash: 0x202 };
        let rs = MockState { _hdr: 0, content_hash: 0x303 };
        let blend_tbl = [(&blend as *const MockState).cast::<u8>()];
        let ds_tbl = [(&ds as *const MockState).cast::<u8>()];
        let rs_tbl = [(&rs as *const MockState).cast::<u8>()];

        let prog = MockProg { _pad0: 0, prog8: std::ptr::null(), _pad1: [0; 0x58], hash: 0x404 };
        let desc = MockDesc {
            prog: (&prog as *const MockProg).cast(),
            extra: std::ptr::null(),
            blend_slot: 0, ds_slot: 0, rs_slot: 0,
            b15: 0x05, b16: 0x06, b17: 0x07,
            rtv_and_dsv: [0; 8],
        };
        let tables = GuestPsoTables {
            table_cap: table_cap.as_ptr(),
            table_ptr: table_ptr.as_ptr(),
            blend_tbl: blend_tbl.as_ptr(),
            ds_tbl: ds_tbl.as_ptr(),
            rs_tbl: rs_tbl.as_ptr(),
            ds_fallback: ds_fallback.as_ptr(),
        };
        let pso_gen = AtomicU64::new(1);
        let was_nonempty = AtomicBool::new(false);
        let mut cache = PsoCache::new();

        assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| 0xA001), 0xA001);

        bump_pso_gen(&pso_gen);
        bump_pso_gen(&pso_gen);
        assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| 0xB002), 0xB002);

        bump_pso_gen(&pso_gen);
        let p3 = run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| {
            bump_pso_gen(&pso_gen);
            0xDEAD_F001
        });
        assert_eq!(p3, 0xDEAD_F001);
        assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| 0xC003), 0xC003);

        table_cap.store(0, Ordering::Relaxed);
        assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| 0), 0);
        table_cap.store(1024, Ordering::Relaxed);
        assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| 0xD004), 0xD004);
    }

    #[test]
    fn custom_vtx_decl_and_null_state_entries_delegate_without_caching() {
        let table_cap = AtomicU32::new(1024);
        let table_ptr = AtomicUsize::new(0x1234_0000);
        let ds_fallback = AtomicU16::new(0);

        let blend = MockState { _hdr: 0, content_hash: 0x11 };
        let ds = MockState { _hdr: 0, content_hash: 0x22 };
        let rs = MockState { _hdr: 0, content_hash: 0x33 };
        let blend_tbl = [AtomicPtr::new((&blend as *const MockState).cast::<u8>().cast_mut())];
        let ds_tbl = [(&ds as *const MockState).cast::<u8>()];
        let rs_tbl = [(&rs as *const MockState).cast::<u8>()];

        let mut prog8_buf = [0u8; 0x60];
        prog8_buf[0x56] = 0x00;
        let prog = MockProg { _pad0: 0, prog8: prog8_buf.as_ptr(), _pad1: [0; 0x58], hash: 0x44 };
        let extra_dummy: u64 = 1;
        let mut desc = MockDesc {
            prog: (&prog as *const MockProg).cast(),
            extra: (&extra_dummy as *const u64).cast(),
            blend_slot: 0, ds_slot: 0, rs_slot: 0,
            b15: 0x81, b16: 0x02, b17: 0x03,
            rtv_and_dsv: [0, 0, 0, 0, 0, 0, 0, 1],
        };
        let tables = GuestPsoTables {
            table_cap: table_cap.as_ptr(),
            table_ptr: table_ptr.as_ptr(),
            blend_tbl: blend_tbl.as_ptr().cast(),
            ds_tbl: ds_tbl.as_ptr(),
            rs_tbl: rs_tbl.as_ptr(),
            ds_fallback: ds_fallback.as_ptr(),
        };
        let pso_gen = AtomicU64::new(1);
        let was_nonempty = AtomicBool::new(false);
        let mut cache = PsoCache::new();
        let calls = Cell::new(0usize);

        for expected in [0x5001, 0x5002] {
            let p = run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| {
                calls.set(calls.get() + 1);
                expected
            });
            assert_eq!(p, expected);
        }
        assert_eq!(calls.get(), 2);

        desc.extra = std::ptr::null();
        blend_tbl[0].store(std::ptr::null_mut(), Ordering::Relaxed);
        assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| {
            calls.set(calls.get() + 1);
            0x6001
        }), 0x6001);
        assert_eq!(calls.get(), 3);

        blend_tbl[0].store((&blend as *const MockState).cast::<u8>().cast_mut(), Ordering::Relaxed);
        assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| {
            calls.set(calls.get() + 1);
            0x7001
        }), 0x7001);
        assert_eq!(calls.get(), 4);
        desc.b15 = 0x01;
        assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| {
            calls.set(calls.get() + 1);
            0x9999
        }), 0x7001);
        assert_eq!(calls.get(), 4);
    }

    #[test]
    fn sync_compile_bypasses_pso_cache_and_verify_mode_detects_parity() {
        let table_cap = AtomicU32::new(64);
        let table_ptr = AtomicUsize::new(0x1000_0000);
        let ds_fallback = AtomicU16::new(0);
        let blend = MockState { _hdr: 0, content_hash: 0xAA };
        let ds = MockState { _hdr: 0, content_hash: 0xBB };
        let rs = MockState { _hdr: 0, content_hash: 0xCC };
        let blend_tbl = [(&blend as *const MockState).cast::<u8>()];
        let ds_tbl = [(&ds as *const MockState).cast::<u8>()];
        let rs_tbl = [(&rs as *const MockState).cast::<u8>()];
        let prog = MockProg { _pad0: 0, prog8: std::ptr::null(), _pad1: [0; 0x58], hash: 0xDD };
        let desc = MockDesc {
            prog: (&prog as *const MockProg).cast(),
            extra: std::ptr::null(),
            blend_slot: 0,
            ds_slot: 0,
            rs_slot: 0,
            b15: 0,
            b16: 0,
            b17: 0,
            rtv_and_dsv: [0; 8],
        };
        let tables = GuestPsoTables {
            table_cap: table_cap.as_ptr(),
            table_ptr: table_ptr.as_ptr(),
            blend_tbl: blend_tbl.as_ptr(),
            ds_tbl: ds_tbl.as_ptr(),
            rs_tbl: rs_tbl.as_ptr(),
            ds_fallback: ds_fallback.as_ptr(),
        };
        let pso_gen = AtomicU64::new(1);
        let was_nonempty = AtomicBool::new(false);
        let mut cache = PsoCache::new();
        let calls = Cell::new(0usize);

        // sync_compile == 1 must NEVER insert into cache.
        let s1 = run_prod_lookup_opts(&tables, &pso_gen, &was_nonempty, false, &mut cache, &desc, 1, |_, sc| {
            assert_eq!(sc, 1);
            calls.set(calls.get() + 1);
            0x5501
        });
        assert_eq!(s1, 0x5501);
        assert_eq!(calls.get(), 1);

        // Async miss caches 0x4401.
        let a1 = run_prod_lookup_opts(&tables, &pso_gen, &was_nonempty, false, &mut cache, &desc, 0, |_, sc| {
            assert_eq!(sc, 0);
            calls.set(calls.get() + 1);
            0x4401
        });
        assert_eq!(a1, 0x4401);
        assert_eq!(calls.get(), 2);

        // sync_compile == 1 must NEVER hit the cached async entry 0x4401.
        let s2 = run_prod_lookup_opts(&tables, &pso_gen, &was_nonempty, false, &mut cache, &desc, 1, |_, sc| {
            assert_eq!(sc, 1);
            calls.set(calls.get() + 1);
            0x5502
        });
        assert_eq!(s2, 0x5502);
        assert_eq!(calls.get(), 3);

        // verify_parity=true calls orig on hit and tracks matches & mismatches.
        let ok_before = PSO_PARITY_OK.load(Ordering::Relaxed);
        let mis_before = PSO_PARITY_MISMATCH.load(Ordering::Relaxed);
        let v_ok = run_prod_lookup_opts(&tables, &pso_gen, &was_nonempty, true, &mut cache, &desc, 0, |_, _| 0x4401);
        assert_eq!(v_ok, 0x4401);
        assert_eq!(PSO_PARITY_OK.load(Ordering::Relaxed), ok_before + 1);

        let v_mis = run_prod_lookup_opts(&tables, &pso_gen, &was_nonempty, true, &mut cache, &desc, 0, |_, _| 0x9999);
        assert_eq!(v_mis, 0x9999);
        assert_eq!(PSO_PARITY_MISMATCH.load(Ordering::Relaxed), mis_before + 1);

        // N1: If the table becomes empty and the first lookup is sync_compile == 1,
        // `pso_gen` must still bump and clear `was_nonempty`, invalidating the prior
        // cached entry (`0x4401`) when the table is later recreated.
        let gen_before_empty = load_pso_gen(&pso_gen);
        table_cap.store(0, Ordering::Release);
        let s_empty = run_prod_lookup_opts(&tables, &pso_gen, &was_nonempty, false, &mut cache, &desc, 1, |_, sc| {
            assert_eq!(sc, 1);
            0x5503
        });
        assert_eq!(s_empty, 0x5503);
        assert!(!was_nonempty.load(Ordering::Acquire));
        assert!(load_pso_gen(&pso_gen) > gen_before_empty);

        // Recreate table at the same address: async lookup must MISS stale `0x4401`.
        table_cap.store(64, Ordering::Release);
        let a_after = run_prod_lookup_opts(&tables, &pso_gen, &was_nonempty, false, &mut cache, &desc, 0, |_, sc| {
            assert_eq!(sc, 0);
            0x6601
        });
        assert_eq!(a_after, 0x6601);
    }

    #[test]
    fn nested_lookup_and_concurrent_teardown_never_panic_or_return_stale() {
        let table_cap = AtomicU32::new(128);
        let table_ptr = AtomicUsize::new(0x2000_0000);
        let ds_fallback = AtomicU16::new(0);
        let blend = MockState { _hdr: 0, content_hash: 0x101 };
        let ds = MockState { _hdr: 0, content_hash: 0x202 };
        let rs = MockState { _hdr: 0, content_hash: 0x303 };
        let blend_tbl = [(&blend as *const MockState).cast::<u8>()];
        let ds_tbl = [(&ds as *const MockState).cast::<u8>()];
        let rs_tbl = [(&rs as *const MockState).cast::<u8>()];
        let prog = MockProg { _pad0: 0, prog8: std::ptr::null(), _pad1: [0; 0x58], hash: 0x404 };
        let desc = MockDesc {
            prog: (&prog as *const MockProg).cast(),
            extra: std::ptr::null(),
            blend_slot: 0,
            ds_slot: 0,
            rs_slot: 0,
            b15: 0,
            b16: 0,
            b17: 0,
            rtv_and_dsv: [0; 8],
        };
        let tables = GuestPsoTables {
            table_cap: table_cap.as_ptr(),
            table_ptr: table_ptr.as_ptr(),
            blend_tbl: blend_tbl.as_ptr(),
            ds_tbl: ds_tbl.as_ptr(),
            rs_tbl: rs_tbl.as_ptr(),
            ds_fallback: ds_fallback.as_ptr(),
        };
        let pso_gen = AtomicU64::new(1);
        let was_nonempty = AtomicBool::new(false);
        let desc_ptr = (&desc as *const MockDesc).cast::<u8>();

        // 1. Nested/re-entrant lookup via TlsPsoCache inside `orig` must never panic.
        let outer = unsafe {
            pso_lookup_with(&tables, &pso_gen, &was_nonempty, false, &mut TlsPsoCache, desc_ptr, 0, |d, sc| {
                let inner = pso_lookup_with(&tables, &pso_gen, &was_nonempty, false, &mut TlsPsoCache, d, sc, |_, _| 0x7777);
                assert_eq!(inner, 0x7777);
                0x8888
            })
        };
        assert_eq!(outer, 0x8888);

        // 2. Concurrent teardown bumping PSO_GEN while workers hammer pso_lookup_with.
        struct SyncPtr<T>(*const T);
        unsafe impl<T> Send for SyncPtr<T> {}
        unsafe impl<T> Sync for SyncPtr<T> {}
        let t_ptr = SyncPtr(&tables);
        let d_ptr = SyncPtr(desc_ptr);
        let g_ptr = SyncPtr(&pso_gen);
        let w_ptr = SyncPtr(&was_nonempty);
        let stop = AtomicBool::new(false);
        let s_ptr = SyncPtr(&stop);

        let start_barrier = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            for _ in 0..3 {
                let (t_ref, d_ref, g_ref, w_ref, s_ref, bar) =
                    (&t_ptr, &d_ptr, &g_ptr, &w_ptr, &s_ptr, &start_barrier);
                scope.spawn(move || {
                    let tables = unsafe { &*t_ref.0 };
                    let pso_gen = unsafe { &*g_ref.0 };
                    let was_nonempty = unsafe { &*w_ref.0 };
                    let stop = unsafe { &*s_ref.0 };
                    bar.wait();
                    let mut iters = 0usize;
                    while iters == 0 || !stop.load(Ordering::Acquire) {
                        let gen_before = load_pso_gen(pso_gen);
                        let got = unsafe {
                            pso_lookup_with(tables, pso_gen, was_nonempty, false, &mut TlsPsoCache, d_ref.0, 0, |_, _| {
                                (load_pso_gen(pso_gen) as usize) | 0x1_0000
                            })
                        };
                        let returned_gen = (got & !0x1_0000) as u64;
                        assert!(
                            returned_gen >= gen_before,
                            "stale cached generation returned under concurrent teardown: returned={returned_gen} < before={gen_before}"
                        );
                        iters += 1;
                    }
                    assert!(iters > 0);
                });
            }
            start_barrier.wait();
            for _ in 0..500 {
                bump_pso_gen(&pso_gen);
                std::thread::yield_now();
            }
            stop.store(true, Ordering::Release);
        });
        // After teardown quiesces, a lookup must observe the final generation (never a stale entry).
        let final_gen = load_pso_gen(&pso_gen);
        let post = unsafe {
            pso_lookup_with(&tables, &pso_gen, &was_nonempty, false, &mut TlsPsoCache, desc_ptr, 0, |_, _| {
                (load_pso_gen(&pso_gen) as usize) | 0x1_0000
            })
        };
        assert_eq!((post & !0x1_0000) as u64, final_gen);
    }

    #[test]
    fn fast_tanf_matches_f32_tan_within_1_ulp() {
        let mut max_ulp: u32 = 0;
        let mut samples: Vec<f32> = Vec::with_capacity(200_000);
        for i in -100_000i32..=100_000 {
            samples.push((i as f32) * 0.000_137);
        }
        for k in [-3i32, -1, 1, 3, 101, 50_001] {
            let pole = (k as f64 * std::f64::consts::FRAC_PI_2) as f32;
            let base_bits = pole.to_bits();
            for d in -20i32..=20 {
                samples.push(f32::from_bits(base_bits.wrapping_add(d as u32)));
            }
        }
        samples.extend([0.0f32, -0.0, 1e-30, -1e-30, f32::MIN_POSITIVE, -f32::MIN_POSITIVE, 99_999.5, -99_999.5]);
        for x in samples {
            let got = fast_tanf_core(x);
            let want = x.tan();
            if want == 0.0 && got == 0.0 {
                continue;
            }
            assert_eq!(got.is_sign_negative(), want.is_sign_negative(), "sign mismatch at x={x}");
            let ulp = got.to_bits().abs_diff(want.to_bits());
            if ulp > max_ulp {
                max_ulp = ulp;
            }
            assert!(ulp <= 1, "x={x}: got={got} ({:#x}) want={want} ({:#x}) ulp={ulp}", got.to_bits(), want.to_bits());
        }
        assert!(max_ulp <= 1);
    }
}
