//! Bit-exact `=check` parity: the title's function runs and its output is
//! kept, the Rust replacement's output is compared byte for byte.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};

pub const CHECK_TABLES: u8 = 1;
pub const CHECK_RENDER: u8 = 2;
pub const CHECK_RING: u8 = 4;

/// The checked entry points, by site index.
pub const SITES: [(&str, usize); 13] = [
    ("tables.gfx_fill", 0x4d9_efd0),
    ("tables.cmp_fill", 0x4ee_c8e0),
    ("tables.copy_srv", 0x4fd_2b50),
    ("tables.copy_cbv", 0x4fd_2bf0),
    ("tables.copy_uav", 0x4fd_2c60),
    ("render.bind_material", 0x4da_8bd0),
    ("render.clear_slots", 0x4da_9ec0),
    ("render.bind_gfx_tables", 0x248_c2a0),
    ("render.bind_cmp_tables", 0x248_c6b0),
    ("ring.bump_fast", 0x4d9_d9a0),
    ("ring.inc_users", 0x4d9_f420),
    ("ring.alloc_gfx", 0x4d9_f3e0),
    ("ring.alloc_cmp", 0x4e3_2420),
];

pub const GFX_FILL: usize = 0;
pub const CMP_FILL: usize = 1;
pub const COPY_SRV: usize = 2;
pub const COPY_CBV: usize = 3;
pub const COPY_UAV: usize = 4;
pub const BIND_MATERIAL: usize = 5;
pub const CLEAR_SLOTS: usize = 6;
pub const BIND_GFX_TABLES: usize = 7;
pub const BIND_CMP_TABLES: usize = 8;
pub const BUMP_FAST: usize = 9;
pub const INC_USERS: usize = 10;
pub const ALLOC_GFX: usize = 11;
pub const ALLOC_CMP: usize = 12;

/// The field offset reported for a return value.
pub const RETURN: usize = 0xffff_ffff;

const LOGGED_FIRST: u64 = 16;
const SUMMARY_FROM: u64 = 4096;
const HEX_WINDOW: usize = 16;

struct Counters {
    calls: AtomicU64,
    exact: AtomicU64,
    mismatches: AtomicU64,
    unverified: AtomicU64,
    logged: AtomicU64,
}

impl Counters {
    #[allow(clippy::declare_interior_mutable_const)]
    const ZERO: Self = Self {
        calls: AtomicU64::new(0),
        exact: AtomicU64::new(0),
        mismatches: AtomicU64::new(0),
        unverified: AtomicU64::new(0),
        logged: AtomicU64::new(0),
    };
}

static COUNTERS: [Counters; SITES.len()] = [Counters::ZERO; SITES.len()];
static LAST_SITE: AtomicUsize = AtomicUsize::new(usize::MAX);
static LAST_OFFSET: AtomicUsize = AtomicUsize::new(usize::MAX);
static TRAMPS: [AtomicUsize; SITES.len()] = [const { AtomicUsize::new(0) }; SITES.len()];
static IMAGE: AtomicUsize = AtomicUsize::new(0);

fn called(site: usize) {
    let n = COUNTERS[site].calls.fetch_add(1, Relaxed) + 1;
    if n >= SUMMARY_FROM && n.is_power_of_two() {
        log_summary();
    }
}

/// One site's counters at a point in time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SiteCounts {
    pub calls: u64,
    pub exact: u64,
    pub mismatches: u64,
    pub unverified: u64,
}

/// The counters of `site`.
pub fn counts(site: usize) -> SiteCounts {
    let c = &COUNTERS[site];
    SiteCounts {
        calls: c.calls.load(Relaxed),
        exact: c.exact.load(Relaxed),
        mismatches: c.mismatches.load(Relaxed),
        unverified: c.unverified.load(Relaxed),
    }
}

/// The site and field offset of the most recent mismatch.
pub fn last_mismatch() -> Option<(usize, usize)> {
    let site = LAST_SITE.load(Relaxed);
    (site != usize::MAX).then(|| (site, LAST_OFFSET.load(Relaxed)))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn mismatch(site: usize, field_offset: usize, expected: &[u8], got: &[u8]) {
    let c = &COUNTERS[site];
    let n = c.mismatches.fetch_add(1, Relaxed) + 1;
    LAST_SITE.store(site, Relaxed);
    LAST_OFFSET.store(field_offset, Relaxed);
    if n <= LOGGED_FIRST || n.is_power_of_two() {
        let logged = c.logged.fetch_add(1, Relaxed) + 1;
        tracing::warn!(
            site = SITES[site].0,
            rva = format_args!("{:#x}", SITES[site].1),
            field_offset = format_args!("{field_offset:#x}"),
            expected_hex = %hex(expected),
            got_hex = %hex(got),
            rate_limited = n - logged,
            "recomp check: mismatch"
        );
    }
}

/// Counts a call of `site` whose output the check could not compare.
pub fn unverified(site: usize) {
    called(site);
    COUNTERS[site].unverified.fetch_add(1, Relaxed);
}

/// Counts a call of `site` and compares the title's bytes `expected` with the
/// replacement's `got` (same length); returns the first differing offset.
pub fn bytes(site: usize, expected: &[u8], got: &[u8]) -> Option<usize> {
    called(site);
    let at = first_difference(expected, got);
    match at {
        None => {
            COUNTERS[site].exact.fetch_add(1, Relaxed);
        }
        Some(at) => {
            let end = (at + HEX_WINDOW).min(expected.len()).min(got.len());
            mismatch(site, at, &expected[at.min(end)..end], &got[at.min(end)..end]);
        }
    }
    at
}

/// As [`bytes`] for several fields of one call: each `(field_offset,
/// expected, got)`; the call is exact when every field is.
pub fn fields(site: usize, list: &[(usize, u64, u64)]) -> Option<usize> {
    called(site);
    let bad = list.iter().find(|(_, e, g)| e != g);
    match bad {
        None => {
            COUNTERS[site].exact.fetch_add(1, Relaxed);
            None
        }
        Some(&(at, e, g)) => {
            mismatch(site, at, &e.to_le_bytes(), &g.to_le_bytes());
            Some(at)
        }
    }
}

fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    if a.len() != b.len() {
        return Some(a.iter().zip(b).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len())));
    }
    if a == b {
        return None;
    }
    a.iter().zip(b).position(|(x, y)| x != y)
}

/// Logs one line per checked site that ran.
pub fn log_summary() {
    for (i, (name, rva)) in SITES.iter().enumerate() {
        let c = counts(i);
        if c.calls == 0 {
            continue;
        }
        tracing::info!(
            site = name,
            rva = format_args!("{rva:#x}"),
            calls = c.calls,
            exact = c.exact,
            mismatches = c.mismatches,
            unverified = c.unverified,
            "recomp check summary"
        );
    }
}

/// Whether any checked site ran.
pub fn any_ran() -> bool {
    (0..SITES.len()).any(|i| counts(i).calls != 0)
}

fn module_of(site: usize) -> u8 {
    match site {
        GFX_FILL..=COPY_UAV => CHECK_TABLES,
        BIND_MATERIAL..=BIND_CMP_TABLES => CHECK_RENDER,
        _ => CHECK_RING,
    }
}

fn original(site: usize) -> usize {
    super::bridge::host_original(SITES[site].1).unwrap_or_else(|| TRAMPS[site].load(Acquire))
}

fn image() -> usize {
    IMAGE.load(Relaxed)
}

type CtxFn = unsafe extern "win64" fn(*mut u8);

unsafe extern "win64" fn run_gfx_fill(ctx: *mut u8, layout: *const u8, dst: *mut u8) {
    unsafe { super::tables::check_fill_with(GFX_FILL, ctx, layout, dst, image(), true, original(GFX_FILL)) }
}

unsafe extern "win64" fn run_cmp_fill(ctx: *mut u8, layout: *const u8, dst: *mut u8) {
    unsafe { super::tables::check_fill_with(CMP_FILL, ctx, layout, dst, image(), false, original(CMP_FILL)) }
}

unsafe extern "win64" fn run_copy_srv(table: *mut u8, entry: usize, obj: *const u8) {
    unsafe { super::tables::check_copy(COPY_SRV, table, entry, obj, image(), original(COPY_SRV)) }
}

unsafe extern "win64" fn run_copy_cbv(table: *mut u8, entry: u32, obj: *const u8) {
    unsafe { super::tables::check_copy(COPY_CBV, table, entry as usize, obj, image(), original(COPY_CBV)) }
}

unsafe extern "win64" fn run_copy_uav(table: *mut u8, entry: usize, obj: *const u8) {
    unsafe { super::tables::check_copy(COPY_UAV, table, entry, obj, image(), original(COPY_UAV)) }
}

unsafe extern "win64" fn run_bind_material(mat: usize, ctx: usize, bc: usize) -> u64 {
    unsafe { super::render::check_bind_material(mat, ctx, bc, image(), original(BIND_MATERIAL)) }
}

unsafe extern "win64" fn run_clear_slots(ctx: *mut u8) {
    unsafe { super::render::check_clear_slots(ctx, std::mem::transmute::<usize, CtxFn>(original(CLEAR_SLOTS))) }
}

unsafe extern "win64" fn run_bind_gfx_tables(ctx: *mut u8) {
    unsafe { std::mem::transmute::<usize, CtxFn>(original(BIND_GFX_TABLES))(ctx) };
    unverified(BIND_GFX_TABLES);
}

unsafe extern "win64" fn run_bind_cmp_tables(ctx: *mut u8) {
    unsafe { std::mem::transmute::<usize, CtxFn>(original(BIND_CMP_TABLES))(ctx) };
    unverified(BIND_CMP_TABLES);
}

unsafe extern "win64" fn run_bump_fast(ctx_ring: *mut u8, size: u32, align: u32) -> *mut u8 {
    unsafe { super::ring::check_bump_fast(ctx_ring, size, align, image(), original(BUMP_FAST)) }
}

unsafe extern "win64" fn run_inc_users(ptr: *mut u8) {
    unsafe { super::ring::check_inc_users(ptr, image(), original(INC_USERS)) }
}

unsafe extern "win64" fn run_alloc_gfx(base_ctx: *mut u8, size: u32, align: u32) -> *mut u8 {
    unsafe { super::ring::check_alloc(ALLOC_GFX, base_ctx, size, align, true, image(), original(ALLOC_GFX)) }
}

unsafe extern "win64" fn run_alloc_cmp(base_ctx: *mut u8, size: u32, align: u32) -> *mut u8 {
    unsafe { super::ring::check_alloc(ALLOC_CMP, base_ctx, size, align, false, image(), original(ALLOC_CMP)) }
}

const PROLOGUES: [&[u8]; SITES.len()] = [
    super::tables::GFX_PROLOGUE,
    super::tables::CMP_PROLOGUE,
    super::tables::COPY_SRV_PROLOGUE,
    super::tables::COPY_CBV_PROLOGUE,
    super::tables::COPY_UAV_PROLOGUE,
    super::render::BIND_SHADER_PARAMS_PROLOGUE,
    super::render::CLEAR_BOUND_SLOTS_PROLOGUE,
    super::render::BIND_GFX_TABLES_PROLOGUE,
    super::render::BIND_CMP_TABLES_PROLOGUE,
    super::ring::BUMP_FAST_PROLOGUE,
    super::ring::INC_USERS_PROLOGUE,
    super::ring::ALLOC_GFX_PROLOGUE,
    super::ring::ALLOC_CMP_PROLOGUE,
];

const PATCH_MAX: usize = 24;

#[cfg(windows)]
pub(crate) unsafe fn install(base: usize, size: usize, modules: u8) -> usize {
    IMAGE.store(base, Release);
    let runners: [usize; SITES.len()] = [
        run_gfx_fill as *const () as usize,
        run_cmp_fill as *const () as usize,
        run_copy_srv as *const () as usize,
        run_copy_cbv as *const () as usize,
        run_copy_uav as *const () as usize,
        run_bind_material as *const () as usize,
        run_clear_slots as *const () as usize,
        run_bind_gfx_tables as *const () as usize,
        run_bind_cmp_tables as *const () as usize,
        run_bump_fast as *const () as usize,
        run_inc_users as *const () as usize,
        run_alloc_gfx as *const () as usize,
        run_alloc_cmp as *const () as usize,
    ];
    let starts = SITES.map(|(_, rva)| rva as u32);
    let ends = unsafe { larp_loader::function_ends(base, &starts) };
    let mut placed = 0;
    for (site, &(name, rva)) in SITES.iter().enumerate() {
        if modules & module_of(site) == 0 {
            continue;
        }
        if super::bridge::recomp_owns(rva) {
            tracing::info!(site = name, rva = format_args!("{rva:#x}"), "recomp check: entry owned by sga record, left to it");
            continue;
        }
        if super::bridge::publish(rva, runners[site]) {
            placed += 1;
            tracing::info!(site = name, rva = format_args!("{rva:#x}"), "recomp check: runs inside the host detour");
            continue;
        }
        let target = super::FunctionTarget { name, offset: rva, prologue: PROLOGUES[site], replacement: runners[site] };
        let verified = unsafe { super::verify_target(base, size, &target) };
        let Some(end) = ends[site].filter(|_| verified == super::RecompStatus::Done) else {
            tracing::warn!(site = name, ?verified, "recomp check: entry left as it was");
            continue;
        };
        let at = base + rva;
        let len = PATCH_MAX.min(end as usize - rva);
        let mut before = [0u8; PATCH_MAX];
        unsafe { std::ptr::copy_nonoverlapping(at as *const u8, before.as_mut_ptr(), len) };
        match unsafe { larp_loader::detour_found(at, base + end as usize, runners[site], &TRAMPS[site]) } {
            Ok(()) => {
                let live = unsafe { std::slice::from_raw_parts(at as *const u8, len) };
                let patched = live.iter().zip(&before).rposition(|(a, b)| a != b).map_or(5, |i| (i + 1).max(5));
                super::bridge::record_owned(rva, &before[..patched], runners[site]);
                placed += 1;
                tracing::info!(site = name, rva = format_args!("{rva:#x}"), "recomp check: title and Rust run side by side");
            }
            Err(e) => tracing::warn!(site = name, error = %e, "recomp check: detour refused"),
        }
    }
    placed
}

pub(crate) trait Mem {
    unsafe fn rd<T: Copy>(&mut self, addr: usize) -> T;
    unsafe fn wr<T: Copy>(&mut self, addr: usize, v: T);
    fn runs_calls(&mut self) -> bool;
}

pub(crate) struct Direct;

impl Mem for Direct {
    #[inline(always)]
    unsafe fn rd<T: Copy>(&mut self, addr: usize) -> T {
        unsafe { (addr as *const T).read_unaligned() }
    }
    #[inline(always)]
    unsafe fn wr<T: Copy>(&mut self, addr: usize, v: T) {
        unsafe { (addr as *mut T).write_unaligned(v) }
    }
    #[inline(always)]
    fn runs_calls(&mut self) -> bool {
        true
    }
}

const JOURNAL_LEN: usize = 256;

pub(crate) struct Journal {
    writes: [(usize, u64, u8); JOURNAL_LEN],
    len: usize,
    pub(crate) overflow: bool,
    pub(crate) calls: u32,
}

impl Journal {
    pub(crate) fn new() -> Self {
        Self { writes: [(0, 0, 0); JOURNAL_LEN], len: 0, overflow: false, calls: 0 }
    }

    pub(crate) fn writes(&self) -> &[(usize, u64, u8)] {
        &self.writes[..self.len]
    }

    pub(crate) unsafe fn verify(&self, site: usize, anchor: usize) -> Option<usize> {
        let mut list = [(0usize, 0u64, 0u64); JOURNAL_LEN];
        for (i, (slot, &(addr, val, size))) in list.iter_mut().zip(self.writes()).enumerate() {
            let size = usize::from(size);
            let mut now = [0u8; 8];
            unsafe { std::ptr::copy_nonoverlapping(addr as *const u8, now.as_mut_ptr(), size) };
            let mut want = val.to_le_bytes();
            want[size..].fill(0);
            for &(later, lval, lsize) in &self.writes()[i + 1..] {
                for (k, b) in lval.to_le_bytes().iter().enumerate().take(usize::from(lsize)) {
                    let p = later + k;
                    if p >= addr && p < addr + size {
                        want[p - addr] = *b;
                    }
                }
            }
            let at = want.iter().zip(&now).position(|(w, n)| w != n).unwrap_or(0);
            *slot = ((addr + at).wrapping_sub(anchor), u64::from_le_bytes(want), u64::from_le_bytes(now));
        }
        fields(site, &list[..self.len])
    }
}

impl Mem for Journal {
    unsafe fn rd<T: Copy>(&mut self, addr: usize) -> T {
        let size = std::mem::size_of::<T>();
        let mut buf = [0u8; 16];
        unsafe { std::ptr::copy_nonoverlapping(addr as *const u8, buf.as_mut_ptr(), size) };
        for &(at, val, len) in self.writes() {
            let bytes = val.to_le_bytes();
            for (k, b) in bytes.iter().enumerate().take(usize::from(len)) {
                let p = at + k;
                if p >= addr && p < addr + size {
                    buf[p - addr] = *b;
                }
            }
        }
        unsafe { (buf.as_ptr() as *const T).read_unaligned() }
    }

    unsafe fn wr<T: Copy>(&mut self, addr: usize, v: T) {
        let size = std::mem::size_of::<T>();
        if size > 8 || self.len == JOURNAL_LEN {
            self.overflow = true;
            return;
        }
        let mut word = [0u8; 8];
        unsafe { std::ptr::copy_nonoverlapping(&v as *const T as *const u8, word.as_mut_ptr(), size) };
        self.writes[self.len] = (addr, u64::from_le_bytes(word), size as u8);
        self.len += 1;
    }

    fn runs_calls(&mut self) -> bool {
        self.calls += 1;
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_bytes_count_exact_and_a_flipped_byte_reports_its_offset() {
        let site = BUMP_FAST;
        let before = counts(site);
        let a = [7u8; 64];
        let mut b = a;
        assert_eq!(bytes(site, &a, &b), None);
        b[37] ^= 0x80;
        assert_eq!(bytes(site, &a, &b), Some(37));
        assert_eq!(last_mismatch(), Some((site, 37)));
        let after = counts(site);
        assert_eq!(after.calls - before.calls, 2);
        assert_eq!(after.exact - before.exact, 1);
        assert_eq!(after.mismatches - before.mismatches, 1);
    }

    #[test]
    fn a_journal_holds_writes_back_and_reads_through_them() {
        let mut mem = [0u8; 32];
        let base = mem.as_mut_ptr() as usize;
        let mut j = Journal::new();
        unsafe {
            j.wr::<u32>(base + 4, 0xdead_beef);
            j.wr::<u8>(base + 5, 0x11);
            assert_eq!(j.rd::<u32>(base + 4), 0xdead_11ef);
            assert_eq!(j.rd::<u64>(base), 0xdead_11ef_0000_0000);
        }
        assert_eq!(unsafe { std::slice::from_raw_parts(base as *const u8, 32) }, [0u8; 32]);
        assert!(!j.runs_calls());
        assert_eq!(j.calls, 1);
        unsafe { ((base + 4) as *mut u32).write_unaligned(0xdead_11ef) };
        let site = INC_USERS;
        assert_eq!(unsafe { j.verify(site, base) }, None);
        unsafe { *((base + 5) as *mut u8) = 0x12 };
        assert_eq!(unsafe { j.verify(site, base) }, Some(5));
    }
}
