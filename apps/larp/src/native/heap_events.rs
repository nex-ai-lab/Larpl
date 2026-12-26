//! The title's statements that a range of its graphics heap is written,
//! heard for the heap as a card buffer (`larp_gpu::heapfeed`):
//! each detour turns its function's
//! arguments into byte ranges of title memory and tells the feed. The table
//! for the build is `larp_game::hooks::HeapEvents`. What the feed does
//! with a range is its own.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};

use larp_game::hooks::{FrameHeapGlobals, HeapEvents, ViewItems};
use larp_hle::heapfeed::{self, Event, WritebackPath};
use larp_recomp::sga_step5_b2::material_create::{MaterialCreateFailure, create_material_instances};

#[path = "heap_events/view_guard.rs"]
pub(crate) mod view_guard;

/// The build's table and the image's base, set before the first detour is
/// placed.
pub(crate) static TABLE: OnceLock<(HeapEvents, usize)> = OnceLock::new();

/// The functions as they were, one per hook, by the indices below.
pub(crate) static ORIGINALS: [AtomicUsize; 18] = [const { AtomicUsize::new(0) }; 18];
pub(crate) const WRITEBACK: usize = 0;
pub(crate) const FLIP: usize = 1;
pub(crate) const ENQUEUE_LISTS: usize = 2;
pub(crate) const ENQUEUE_BATCH: usize = 3;
pub(crate) const KICK: usize = 4;
pub(crate) const KICK_ASYNC: usize = 5;
pub(crate) const END_PHASE_SUBMIT: usize = 6;
pub(crate) const MATERIAL_CREATE: usize = 7;
pub(crate) const MATERIAL_SET_PARAM: usize = 8;
pub(crate) const MATERIAL_SET_TEXTURE: usize = 9;
pub(crate) const MATERIAL_REBUILD_TEXTURES: usize = 10;
pub(crate) const MATERIAL_BIND: usize = 11;
pub(crate) const RECORD_REBUILD: usize = 12;
pub(crate) const DRAWPACKET_BUILD: usize = 13;
pub(crate) const DISCARD_BATCH: usize = 14;
pub(crate) const VIEW_FINISH: usize = 15;
pub(crate) const MATERIAL_COPY_PARAM: usize = 16;
#[cfg(feature = "diagnostics")]
pub(crate) const HIT_RECORD: usize = 17;

/// # Safety
/// Slot `row` of [`ORIGINALS`] holds the function as it was, of type `F`
/// (stored by the detour before the hook could be reached).
unsafe fn original<F: Copy>(row: usize) -> F {
    let at = ORIGINALS[row].load(Ordering::Acquire);
    // SAFETY: by the contract, a function pointer of type `F`.
    unsafe { std::mem::transmute_copy(&at) }
}

/// A field of a title structure.
///
/// # Safety
/// `address` is readable for a `T`.
unsafe fn load<T: Copy>(address: usize) -> T {
    // SAFETY: by the contract.
    unsafe { (address as *const T).read_unaligned() }
}

/// A title global, which other threads may store meanwhile (a single
/// aligned load).
///
/// # Safety
/// `address` is a global of the title's image, aligned for a `T`.
unsafe fn global<T: Copy>(address: usize) -> T {
    // SAFETY: by the contract.
    unsafe { (address as *const T).read_volatile() }
}

/// What the detours saw that the reading of the title's code says does not
/// happen, since the start, by the indices below: a walk of a page chain longer than the
/// pool has pages (stopped there); a page or a kept cursor outside the
/// transient pool or its page (not marked); a page's mark below its
/// cursor, so of an earlier lifetime of the page (ignored); the bytes by
/// which a context's cursor at the nested enqueue of a kick and of an end
/// of phase stood below its cursor at the outer entry less the trim; the
/// transient bytes allocated inside an async kick. And how often a
/// material's bind ended while a setter of material instances ran on
/// another thread, and of those how often the setter was of the bound
/// material, so that the bind waited for it ([`setters_done`]).
static SEEN: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const WALK_STOPPED: usize = 0;
const OUTSIDE: usize = 1;
const STALE_MARK: usize = 2;
const KICK_BELOW_TRIM: usize = 3;
const END_PHASE_BELOW_TRIM: usize = 4;
const ASYNC_KICK_ALLOCATED: usize = 5;
const BIND_WHILE_SETTING: usize = 6;
const BIND_WAITED: usize = 7;

fn seen(what: usize, n: u64) {
    SEEN[what].fetch_add(n, Ordering::Relaxed);
}

/// The flips between two lines of [`SEEN`].
const FLIPS_PER_LINE: u64 = 300;
static FLIPS: AtomicU64 = AtomicU64::new(0);

/// A walk's bound where the title gives none (the entries of a batch, and
/// the pages before the pool is known): a guard against a wrong offset on a
/// title thread, far above what a batch holds.
const WALK_GUARD: usize = 1 << 16;

/// The transient pool as `transient_pool_init` made it, and per page the
/// cursor its holder had at its last kick (0: none since its last release).
struct Pool {
    base: usize,
    page: usize,
    marks: Box<[AtomicUsize]>,
}

impl Pool {
    /// The mark of the page at `memory`, if it is a page of the pool.
    fn mark(&self, memory: usize) -> Option<&AtomicUsize> {
        let offset = memory.wrapping_sub(self.base);
        if offset % self.page != 0 {
            return None;
        }
        self.marks.get(offset / self.page)
    }
}

/// The detours' own state: how far each frame heap's write-back job went
/// (per heap of `FrameHeapGlobals::written_back`, the base it wrote back
/// from and the end of its range; (0, 0) none since the last flip), and the
/// transient pages' marks. The job writes on its thread and the flip reads
/// on the update thread; a page's mark is set by its context's thread at a
/// kick and taken by the enqueuing or discarding thread at its release,
/// which follows the page's retirement. The enqueues and the discard are
/// the only releases of a page to the free list.
struct Marks {
    heaps: Mutex<[(usize, usize); 3]>,
    pool: OnceLock<Pool>,
}

static MARKS: Marks = Marks { heaps: Mutex::new([(0, 0); 3]), pool: OnceLock::new() };

impl Marks {
    /// The write-back job wrote heap `i` back from its base to `end`.
    fn job_wrote(&self, i: usize, base: usize, end: usize) {
        self.heaps.lock().unwrap_or_else(PoisonError::into_inner)[i] = (base, end);
    }

    /// Where the job's range of heap `i` ended, if it was of the buffer at
    /// `base`; forgotten either way (the flip moves the heap on).
    fn job_end(&self, i: usize, base: usize) -> Option<usize> {
        let (of, end) = std::mem::take(&mut self.heaps.lock().unwrap_or_else(PoisonError::into_inner)[i]);
        (of == base && base != 0).then_some(end)
    }

    /// The transient pool, once the title has made it.
    fn pool(&self, t: &HeapEvents, image: usize) -> Option<&Pool> {
        if let Some(pool) = self.pool.get() {
            return Some(pool);
        }
        let tp = &t.transient;
        // SAFETY: the title's globals, aligned, in its mapped image; written
        // once by `transient_pool_init` before any page is handed out.
        let (base, page, count) = unsafe {
            (
                global::<usize>(image + tp.pool_base),
                global::<u32>(image + tp.page_size) as usize,
                global::<u32>(image + tp.page_count) as usize,
            )
        };
        if base == 0 || page == 0 || count == 0 {
            return None;
        }
        let marks = (0..count).map(|_| AtomicUsize::new(0)).collect();
        let _ = self.pool.set(Pool { base, page, marks });
        self.pool.get()
    }
}

/// In place of `xmem_cache_writeback_range(address, len)`: the range is
/// final; a range from the current base of a heap the job writes back is
/// the job's (no other writer starts there), and its end is that heap's
/// mark. Then the function.
pub(crate) extern "system" fn written_back(address: usize, len: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize) -> u64 = unsafe { original(WRITEBACK) };
    if larp_gpu::uma_harvest::on() {
        larp_gpu::uma_harvest::ranges_published(&[(address, len)]);
    }
    if !heapfeed::on() {
        return original(address, len);
    }
    if let Some((t, image)) = TABLE.get() {
        if len > 0 {
            let bytes = len + larp_recomp::frame_tails::tail_past(address, len);
            for (from, count) in crate::constant_slab::written_parts(address, bytes) {
                if count != 0 {
                    heapfeed::written(from, count, Event::WriteBack);
                }
            }
        }
        let f = &t.frame_heaps;
        for (i, &heap) in f.written_back.iter().enumerate() {
            // SAFETY: the title's global, eight bytes per heap.
            let base: usize = unsafe { global(image + f.base + size_of::<u64>() * heap) };
            if base != 0 && base == address {
                MARKS.job_wrote(i, base, address + len);
            }
        }
    }
    // On Xbox UMA, `xmem_cache_writeback_range` (`0x4e4b670`) only runs a
    // `clwb` cache-line writeback loop so the console GPU sees CPU writes in
    // unified DRAM. On PC with `heapfeed::on()`, the host GPU never reads
    // title memory directly (Larp already copied the range to upload memory
    // via CPU), so skipping `clwb` avoids evicting hot CPU cache lines.
    0
}

fn parse_opt_in_env(value: Option<&str>) -> bool {
    matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "true" | "on" | "yes")
    )
}

/// Opt-in per-pool timing telemetry for `0x2678250` (`LARP_WRITEBACK_TIMING=1`,
/// default OFF; zero cost when off).
pub(crate) fn writeback_timing_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if heapfeed::safecopy_sites_engaged() {
            larp_hle::modules::lifecycle::log_at_exit(heapfeed::report_safecopy_sites_on_exit);
        }
        if heapfeed::p3::mode() == heapfeed::p3::Mode::Audit {
            larp_hle::modules::lifecycle::log_at_exit(heapfeed::p3::report_audit_on_exit);
        }
        parse_opt_in_env(std::env::var("LARP_WRITEBACK_TIMING").ok().as_deref())
    })
}

/// Batched, chunk-parallel, non-temporal ReBAR write-back for `0x2678250`.
/// Enabled by default. Set `LARP_WRITEBACK_FAST=0` for serial write-back.
pub(crate) fn writeback_fast_on() -> bool {
    configured_fast_writeback() || heapfeed::writeback_override() || heapfeed::p3::mode() == heapfeed::p3::Mode::Audit
}

fn configured_fast_writeback() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("LARP_WRITEBACK_FAST") {
        Ok(value) => parse_opt_in_env(Some(&value)),
        Err(std::env::VarError::NotPresent) => true,
        Err(std::env::VarError::NotUnicode(_)) => false,
    })
}

const WRITEBACK_POOL_NAMES: [&str; 4] = ["p0(fh1)", "p1(fh2)", "p2(fh3)", "p3(gpupool)"];
const WRITEBACK_LOG_INTERVAL_MS: u64 = 10_000;

struct PoolTiming {
    calls: AtomicU64,
    total_bytes: AtomicU64,
    min_len: AtomicU64,
    max_len: AtomicU64,
    in_range: AtomicU64,
    fast: AtomicU64,
    fast_parallel: AtomicU64,
    fallback: AtomicU64,
    out_of_range: AtomicU64,
    zero_len: AtomicU64,
    total_ns: AtomicU64,
    max_ns: AtomicU64,
}

impl PoolTiming {
    const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            total_bytes: AtomicU64::new(0),
            min_len: AtomicU64::new(u64::MAX),
            max_len: AtomicU64::new(0),
            in_range: AtomicU64::new(0),
            fast: AtomicU64::new(0),
            fast_parallel: AtomicU64::new(0),
            fallback: AtomicU64::new(0),
            out_of_range: AtomicU64::new(0),
            zero_len: AtomicU64::new(0),
            total_ns: AtomicU64::new(0),
            max_ns: AtomicU64::new(0),
        }
    }

    fn record(&self, len: u64, in_range: bool, path: WritebackPath, ns: u64) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.total_bytes.fetch_add(len, Ordering::Relaxed);
        self.min_len.fetch_min(len, Ordering::Relaxed);
        self.max_len.fetch_max(len, Ordering::Relaxed);
        if in_range {
            self.in_range.fetch_add(1, Ordering::Relaxed);
        }
        match path {
            WritebackPath::ZeroLen => {
                self.zero_len.fetch_add(1, Ordering::Relaxed);
            }
            WritebackPath::OutOfRange => {
                self.out_of_range.fetch_add(1, Ordering::Relaxed);
            }
            WritebackPath::FastRebar => {
                self.fast.fetch_add(1, Ordering::Relaxed);
            }
            WritebackPath::FastRebarParallel => {
                self.fast_parallel.fetch_add(1, Ordering::Relaxed);
            }
            WritebackPath::Fallback => {
                self.fallback.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.total_ns.fetch_add(ns, Ordering::Relaxed);
        self.max_ns.fetch_max(ns, Ordering::Relaxed);
    }

    fn format(&self, name: &str) -> String {
        let calls = self.calls.load(Ordering::Relaxed);
        if calls == 0 {
            return format!("{name}: calls=0");
        }
        let bytes = self.total_bytes.load(Ordering::Relaxed);
        let avg_kb = (bytes as f64 / calls as f64) / 1024.0;
        let min_b = self.min_len.load(Ordering::Relaxed);
        let min_kb = if min_b == u64::MAX { 0.0 } else { min_b as f64 / 1024.0 };
        let max_kb = self.max_len.load(Ordering::Relaxed) as f64 / 1024.0;
        let avg_us = (self.total_ns.load(Ordering::Relaxed) as f64 / calls as f64) / 1000.0;
        let max_us = self.max_ns.load(Ordering::Relaxed) as f64 / 1000.0;
        format!(
            "{name}: avg_kb={avg_kb:.1} min_kb={min_kb:.1} max_kb={max_kb:.1} in_range={} fast={} fast_par={} fallback={} oor={} zero={} avg_us={avg_us:.1} max_us={max_us:.1}",
            self.in_range.load(Ordering::Relaxed),
            self.fast.load(Ordering::Relaxed),
            self.fast_parallel.load(Ordering::Relaxed),
            self.fallback.load(Ordering::Relaxed),
            self.out_of_range.load(Ordering::Relaxed),
            self.zero_len.load(Ordering::Relaxed),
        )
    }
}

struct WritebackTiming {
    calls: AtomicU64,
    parallel_calls: AtomicU64,
    total_ns: AtomicU64,
    max_ns: AtomicU64,
    batch_copy_ns: AtomicU64,
    batch_copy_max_ns: AtomicU64,
    finish_ns: AtomicU64,
    finish_max_ns: AtomicU64,
    last_log_ms: AtomicU64,
    pools: [PoolTiming; 4],
}

impl WritebackTiming {
    const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            parallel_calls: AtomicU64::new(0),
            total_ns: AtomicU64::new(0),
            max_ns: AtomicU64::new(0),
            batch_copy_ns: AtomicU64::new(0),
            batch_copy_max_ns: AtomicU64::new(0),
            finish_ns: AtomicU64::new(0),
            finish_max_ns: AtomicU64::new(0),
            last_log_ms: AtomicU64::new(0),
            pools: [const { PoolTiming::new() }; 4],
        }
    }

    fn format_summary(&self, mode: &str, final_report: bool) -> Option<String> {
        let calls = self.calls.load(Ordering::Relaxed);
        if calls == 0 {
            return None;
        }
        let total_us = self.total_ns.load(Ordering::Relaxed) as f64 / 1000.0;
        let avg_us = total_us / calls as f64;
        let max_us = self.max_ns.load(Ordering::Relaxed) as f64 / 1000.0;
        let batch_avg_us = (self.batch_copy_ns.load(Ordering::Relaxed) as f64 / calls as f64) / 1000.0;
        let batch_max_us = self.batch_copy_max_ns.load(Ordering::Relaxed) as f64 / 1000.0;
        let fin_avg_us = (self.finish_ns.load(Ordering::Relaxed) as f64 / calls as f64) / 1000.0;
        let fin_max_us = self.finish_max_ns.load(Ordering::Relaxed) as f64 / 1000.0;
        let par = self.parallel_calls.load(Ordering::Relaxed);
        let tag = if final_report { "final" } else { "periodic" };
        Some(format!(
            "writeback_2678250 ({tag}): mode={mode} calls={calls} par_calls={par} total_us={total_us:.0} avg_us={avg_us:.1} max_us={max_us:.1} batch_copy_avg_us={batch_avg_us:.1} batch_copy_max_us={batch_max_us:.1} finish_avg_us={fin_avg_us:.2} finish_max_us={fin_max_us:.1} | {} | {} | {} | {}",
            self.pools[0].format(WRITEBACK_POOL_NAMES[0]),
            self.pools[1].format(WRITEBACK_POOL_NAMES[1]),
            self.pools[2].format(WRITEBACK_POOL_NAMES[2]),
            self.pools[3].format(WRITEBACK_POOL_NAMES[3]),
        ))
    }

    fn maybe_log_periodic(&self, mode: &str) {
        static START: OnceLock<std::time::Instant> = OnceLock::new();
        let now_ms = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
        let last = self.last_log_ms.load(Ordering::Relaxed);
        if now_ms.saturating_sub(last) >= WRITEBACK_LOG_INTERVAL_MS
            && self
                .last_log_ms
                .compare_exchange(last, now_ms, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            && let Some(line) = self.format_summary(mode, false)
        {
            tracing::info!("{line}");
        }
    }
}

static WRITEBACK_TIMING: WritebackTiming = WritebackTiming::new();

/// Logs cumulative `0x2678250` per-pool timing stats on exit (registered only
/// when `LARP_WRITEBACK_TIMING=1`).
pub(crate) fn log_writeback_timing_summary() {
    let mode = if writeback_fast_on() { "fast" } else { "serial" };
    if let Some(line) = WRITEBACK_TIMING.format_summary(mode, true) {
        tracing::info!("{line}");
    }
}

/// Host hook for `0x2678250` (`nvi_sga_xmem_cache_writeback_gpu_pools_2678250`),
/// wired when fast write-back or write-back timing is enabled.
///
/// Preserves `MARKS.job_wrote`, `COALESCE_PENDING`,
/// `cards_own`, epoch fencing, and `0x44b6a0` (`gpu_pool_flush_finish`) ordering.
pub(crate) unsafe extern "system" fn writeback_gpu_pools_2678250(
    pools: *const (u64, u64),
    count: usize,
    fallback_writeback: unsafe extern "win64" fn(u64, u64),
    finish: unsafe extern "win64" fn(),
) {
    let timing = writeback_timing_on();
    let mode = heapfeed::p3::mode();
    let sparse = mode.is_sparse();
    let fast = configured_fast_writeback() || (heapfeed::writeback_override() && !sparse);
    let n = count.min(4);
    let slice = if pools.is_null() || n == 0 {
        &[]
    } else {
        // SAFETY: `sga_step5_b4::run_xmem_cache_writeback_gpu_pools` passes a
        // valid stack array of 4 `(ptr, len)` pairs.
        unsafe { std::slice::from_raw_parts(pools, n) }
    };
    if mode == heapfeed::p3::Mode::Audit
        && let Some(&(ptr, len)) = slice.get(3)
        && let Some((t, image)) = TABLE.get()
        && heapfeed::on()
        && t.record_pool.pool == P3_RECORD_POOL
    {
        let (ptr, len) = (ptr as usize, len as usize);
        heapfeed::p3::audit(ptr, len, || p3_layout(*image, ptr, len));
    }
    let t_total = timing.then(std::time::Instant::now);

    let sparse_p3 = |idx: usize, ptr: u64, len: u64| {
        let (t, image) = TABLE.get()?;
        (idx == 3 && sparse && heapfeed::on() && t.record_pool.pool == P3_RECORD_POOL)
            .then(|| heapfeed::p3::writeback(ptr as usize, len as usize, || p3_layout(*image, ptr as usize, len as usize)))
    };
    if !fast {
        for (idx, &(ptr, len)) in slice.iter().enumerate() {
            let (in_range, path) = if timing {
                heapfeed::classify_writeback(ptr as usize, len as usize)
            } else {
                (false, WritebackPath::Fallback)
            };
            let t_pool = timing.then(std::time::Instant::now);
            let path = sparse_p3(idx, ptr, len).unwrap_or_else(|| {
                // SAFETY: delegates to title 0x4e4b670 (baked HAL detour).
                unsafe { fallback_writeback(ptr, len) };
                path
            });
            if let Some(tp) = t_pool {
                WRITEBACK_TIMING.pools[idx].record(len, in_range, path, tp.elapsed().as_nanos() as u64);
            }
        }
        let t_fin = timing.then(std::time::Instant::now);
        // SAFETY: title `0x44b6a0` (`gpu_pool_flush_finish`).
        unsafe { finish() };
        if let Some(tt) = t_total {
            let fin_ns = t_fin.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let total_ns = tt.elapsed().as_nanos() as u64;
            WRITEBACK_TIMING.calls.fetch_add(1, Ordering::Relaxed);
            WRITEBACK_TIMING.total_ns.fetch_add(total_ns, Ordering::Relaxed);
            WRITEBACK_TIMING.max_ns.fetch_max(total_ns, Ordering::Relaxed);
            WRITEBACK_TIMING.finish_ns.fetch_add(fin_ns, Ordering::Relaxed);
            WRITEBACK_TIMING.finish_max_ns.fetch_max(fin_ns, Ordering::Relaxed);
            WRITEBACK_TIMING.maybe_log_periodic("serial");
        }
        return;
    }

    let mut paths = [WritebackPath::ZeroLen; 4];
    let mut in_ranges = [false; 4];

    let mut batch_copy_ns = 0u64;
    let mut parallel = false;

    // If `heapfeed` is active and `TABLE` is set, execute one coalesced,
    // chunk-parallel NT ReBAR batch, then record `MARKS.job_wrote` identically.
    if !slice.is_empty() {
        if !heapfeed::on() {
            for (idx, &(ptr, len)) in slice.iter().enumerate() {
                let t_p = timing.then(std::time::Instant::now);
                unsafe { fallback_writeback(ptr, len) };
                paths[idx] = if len == 0 { WritebackPath::ZeroLen } else { WritebackPath::Fallback };
                if let Some(tp) = t_p {
                    let ns = tp.elapsed().as_nanos() as u64;
                    WRITEBACK_TIMING.pools[idx].record(len, false, paths[idx], ns);
                }
            }
        } else if let Some((t, image)) = TABLE.get() {
            let mut batch = [(0usize, 0usize); 5];
            let mut batch_rest = (0usize, 0usize);
            let trimmed = sparse && t.record_pool.pool == P3_RECORD_POOL && slice.len() == 4;
            let whole = if trimmed { 3 } else { slice.len() };
            for (range, &(ptr, len)) in batch.iter_mut().zip(&slice[..whole]) {
                let [used, rest] = crate::constant_slab::written_parts(ptr as usize, len as usize);
                *range = used;
                if rest.1 != 0 {
                    batch_rest = rest;
                }
            }
            batch[whole] = batch_rest;
            let t_copy = timing.then(std::time::Instant::now);
            let (mut batch_paths, used_parallel) =
                heapfeed::written_writeback_batch(&batch[..=whole]);
            if trimmed {
                let (ptr, len) = slice[3];
                batch_paths[3] = sparse_p3(3, ptr, len).expect("the p3 bridge is active");
            }
            batch_copy_ns = t_copy.map_or(0, |tc| tc.elapsed().as_nanos() as u64);
            parallel = used_parallel;
            for (idx, &path) in batch_paths.iter().take(slice.len()).enumerate() {
                paths[idx] = path;
                in_ranges[idx] = matches!(
                    path,
                    WritebackPath::FastRebar | WritebackPath::FastRebarParallel | WritebackPath::Fallback
                );
            }
            let f = &t.frame_heaps;
            let bases: [usize; 3] = std::array::from_fn(|i| {
                // SAFETY: the title's global, eight bytes per heap.
                unsafe { global(image + f.base + size_of::<u64>() * f.written_back[i]) }
            });
            for (ptr, len) in slice.iter().map(|&(ptr, len)| (ptr as usize, len as usize)) {
                for (i, &base) in bases.iter().enumerate() {
                    if base != 0 && base == ptr {
                        MARKS.job_wrote(i, base, ptr + len);
                    }
                }
            }
            if timing {
                for (idx, &(_, len_u64)) in slice.iter().enumerate() {
                    WRITEBACK_TIMING.pools[idx].record(len_u64, in_ranges[idx], paths[idx], 0);
                }
            }
        } else {
            for (idx, &(ptr, len)) in slice.iter().enumerate() {
                let t_p = timing.then(std::time::Instant::now);
                unsafe { fallback_writeback(ptr, len) };
                paths[idx] = if len == 0 { WritebackPath::ZeroLen } else { WritebackPath::Fallback };
                if let Some(tp) = t_p {
                    let ns = tp.elapsed().as_nanos() as u64;
                    WRITEBACK_TIMING.pools[idx].record(len, false, paths[idx], ns);
                }
            }
        }
    }

    // Signal `0x44b6a0` (`gpu_pool_flush_finish`) strictly after all copies,
    //    `_mm_sfence()`, and `MARKS` updates have completed.
    let t_fin = timing.then(std::time::Instant::now);
    unsafe { finish() };
    if let Some(tt) = t_total {
        let fin_ns = t_fin.map_or(0, |t| t.elapsed().as_nanos() as u64);
        let total_ns = tt.elapsed().as_nanos() as u64;
        WRITEBACK_TIMING.calls.fetch_add(1, Ordering::Relaxed);
        if parallel {
            WRITEBACK_TIMING.parallel_calls.fetch_add(1, Ordering::Relaxed);
        }
        WRITEBACK_TIMING.total_ns.fetch_add(total_ns, Ordering::Relaxed);
        WRITEBACK_TIMING.max_ns.fetch_max(total_ns, Ordering::Relaxed);
        WRITEBACK_TIMING.batch_copy_ns.fetch_add(batch_copy_ns, Ordering::Relaxed);
        WRITEBACK_TIMING.batch_copy_max_ns.fetch_max(batch_copy_ns, Ordering::Relaxed);
        WRITEBACK_TIMING.finish_ns.fetch_add(fin_ns, Ordering::Relaxed);
        WRITEBACK_TIMING.finish_max_ns.fetch_max(fin_ns, Ordering::Relaxed);
        WRITEBACK_TIMING.maybe_log_periodic("fast");
    }
}

pub(crate) fn frame_heap_reset() {
    let Some((t, image)) = TABLE.get() else { return };
    let f = &t.frame_heaps;
    for heap in 0..6 {
        unsafe {
            let base = global::<u64>(image + f.base + heap * 8);
            let state = (&*((image + f.state + heap * 8) as *const AtomicU64)).load(Ordering::Acquire);
            let size = global::<u32>(image + f.sizes + heap * 4);
            larp_recomp::alloc::pressure::reset(heap, base, state, size);
        }
    }
    if heapfeed::on() && larp_recomp::dynslots::on() && !larp_recomp::dynslots::checked_reads() {
        unsafe { certify_frame_heaps(f, *image) };
    }
}

const CERTIFIED_HEAPS: [usize; 2] = [1, 2];

/// # Safety
/// `f` names the globals of the image at `image`, whose frame heaps are laid out.
unsafe fn certify_frame_heaps(f: &FrameHeapGlobals, image: usize) {
    use larp_recomp::frame_lists::{CARD_HEAP, CARD_TURNS, CPU_HEAP, CardTurns};
    use larp_recomp::frame_tails::{FrameSpan, FrameUse, moved_on, spoil};
    let current_of = |heap: usize| unsafe { global::<u64>(image + f.base + size_of::<u64>() * heap) };
    let mut spans = [FrameSpan { base: 0, bytes: 0, used: FrameUse::Lists }; 11];
    let mut laid = 0;
    let heaps = CERTIFIED_HEAPS.map(|heap| (heap, FrameUse::Certified));
    for (heap, used) in heaps.into_iter().chain([(CPU_HEAP, FrameUse::Lists)]) {
        let (count, bytes) = unsafe {
            (global::<u32>(image + f.counts + size_of::<u32>() * heap), global::<u32>(image + f.sizes + size_of::<u32>() * heap))
        };
        for slot in 0..(count as usize).min(f.buffer_slots) {
            let base = unsafe { global::<u64>(image + f.buffers + f.buffer_stride * heap + size_of::<u64>() * slot) };
            if base != 0 && bytes != 0 {
                spans[laid] = FrameSpan { base, bytes, used };
                laid += 1;
            }
        }
    }
    let mut current = [current_of(1), current_of(2), current_of(CPU_HEAP), 0];
    let (card, size, count) = unsafe {
        (current_of(CARD_HEAP), global::<u32>(image + f.sizes + size_of::<u32>() * CARD_HEAP),
            global::<u32>(image + f.counts + size_of::<u32>() * CARD_HEAP))
    };
    let half = CardTurns::half_of(size);
    if card == 0 || half == 0 || count != 1 {
        moved_on(&spans[..laid], &current[..3]);
        return;
    }
    let halves = [card, card + u64::from(half)];
    for base in halves {
        spans[laid] = FrameSpan { base, bytes: half, used: FrameUse::CardLists };
        laid += 1;
    }
    let state = unsafe { &*((image + f.state + size_of::<u64>() * CARD_HEAP) as *const AtomicU64) };
    let turn = CARD_TURNS.turn(state, size);
    let spoiled = match turn {
        Some(turn) if turn.untouched => {
            current[3] = halves[turn.half];
            &[][..]
        }
        Some(turn) => &halves[turn.half..=turn.half],
        None => &halves,
    };
    for &base in spoiled {
        spoil(base);
    }
    moved_on(&spans[..laid], &current);
    if turn.is_some() {
        larp_recomp::alloc::pressure::reset(CARD_HEAP, card, state.load(Ordering::Acquire), size);
    }
}

/// In place of `frameheap_flip()`: before the function, the bottom-up
/// ranges of heaps 1 to 3 that the job did not write back (from its mark,
/// or from the base without one, to the bottom cursor), the buffers of
/// heaps 4 and 5 as the card's own, the transient pool, and the flip.
pub(crate) extern "system" fn flipping() -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn() -> u64 = unsafe { original(FLIP) };
    // Simulation-to-render handoff before RAGE's T_render wait: closes Reflex
    // SimulationEnd (1) early and publishes the tick's frame number to T_render.
    larp_hle::reflex::frame_built();
    view_guard::flipped();
    let slab = crate::constant_slab::retire();
    if let Some((t, image)) = TABLE.get() {
        if heapfeed::on() {
            unsafe { flip_ranges(t, *image, slab) };
        }
        let flips = FLIPS.fetch_add(1, Ordering::Relaxed) + 1;
        if flips % FLIPS_PER_LINE == 0 && heapfeed::on() {
            print_seen();
        }
        if flips % 64 == 1 {
            unsafe { larp_recomp::sga_step5_b2::sample_material_pool(*image) };
        }
    }
    let result = original();
    if heapfeed::on()
        && let Some((t, image)) = TABLE.get()
    {
        unsafe { crate::constant_slab::after_flip(&t.frame_heaps, *image) };
    }
    frame_heap_reset();
    result
}

/// The names of the frame heaps' buffers, by heap and buffer slot, for the
/// check's report.
const FRAME_HEAP_BUFFERS: [[&str; 3]; 6] = [
    ["frame heap 0, buffer 0", "frame heap 0, buffer 1", "frame heap 0, buffer 2"],
    ["frame heap 1, buffer 0", "frame heap 1, buffer 1", "frame heap 1, buffer 2"],
    ["frame heap 2, buffer 0", "frame heap 2, buffer 1", "frame heap 2, buffer 2"],
    ["frame heap 3, buffer 0", "frame heap 3, buffer 1", "frame heap 3, buffer 2"],
    ["frame heap 4, buffer 0", "frame heap 4, buffer 1", "frame heap 4, buffer 2"],
    ["frame heap 5, buffer 0", "frame heap 5, buffer 1", "frame heap 5, buffer 2"],
];

/// # Safety
/// `t` is the table of the image at `image`, whose frame heaps and pool are
/// laid out.
unsafe fn flip_ranges(t: &HeapEvents, image: usize, slab: Option<crate::constant_slab::Retired>) {
    let f = &t.frame_heaps;
    for (i, &heap) in f.written_back.iter().enumerate() {
        // SAFETY: by the contract, eight bytes per heap each; the state's
        // low dword is the bottom cursor.
        let (base, state) = unsafe {
            (
                global::<usize>(image + f.base + size_of::<u64>() * heap),
                global::<u64>(image + f.state + size_of::<u64>() * heap),
            )
        };
        let start = MARKS.job_end(i, base).unwrap_or(base);
        let end = base + (state as u32) as usize;
        if base == 0 {
            continue;
        }
        for (from, to) in crate::constant_slab::flipped_parts(heap, base, slab, (start, end)) {
            heapfeed::written(from, to.saturating_sub(from), Event::Flip);
        }
    }
    let mut cards = Vec::with_capacity(f.cards.len() * f.buffer_slots);
    for &heap in &f.cards {
        // SAFETY: by the contract, a u32 per heap each and the heap's
        // buffer slots.
        unsafe {
            let count = (global::<u32>(image + f.counts + size_of::<u32>() * heap) as usize).min(f.buffer_slots);
            let size = global::<u32>(image + f.sizes + size_of::<u32>() * heap) as usize;
            for slot in 0..count {
                let buffer: usize = global(image + f.buffers + f.buffer_stride * heap + size_of::<u64>() * slot);
                if buffer != 0 && size != 0 {
                    cards.push((buffer, buffer + size));
                }
            }
        }
    }
    heapfeed::cards_own(&cards);
    // The heap's parts by name, for the check's report: every buffer of
    // frame heaps 1 to 5 and the gpupool region.
    let mut parts = Vec::with_capacity(FRAME_HEAP_BUFFERS.len() * f.buffer_slots + 1);
    let mut census_heaps = [[(0, 0); 3]; 6];
    for (heap, names) in FRAME_HEAP_BUFFERS.iter().enumerate() {
        // SAFETY: by the contract, as above.
        unsafe {
            let count = (global::<u32>(image + f.counts + size_of::<u32>() * heap) as usize).min(f.buffer_slots);
            let size = global::<u32>(image + f.sizes + size_of::<u32>() * heap) as usize;
            for (slot, &name) in names.iter().enumerate().take(count) {
                let buffer: usize = global(image + f.buffers + f.buffer_stride * heap + size_of::<u64>() * slot);
                if buffer != 0 && size != 0 {
                    census_heaps[heap][slot] = (buffer as u64, (buffer + size) as u64);
                    if heap != 0 {
                        parts.push(heapfeed::Region { name, from: buffer, to: buffer + size });
                    }
                }
            }
        }
    }
    // SAFETY: by the contract: the gpupool region's address and size.
    let (pool, bytes) = unsafe { (global::<usize>(image + f.gpupool), global::<u64>(image + f.gpupool_size) as usize) };
    if pool != 0 && bytes != 0 {
        parts.push(heapfeed::Region { name: "the gpupool region", from: pool, to: pool + bytes });
    }
    heapfeed::publish_cbv_regions(census_heaps, (pool as u64, (pool + bytes) as u64));
    heapfeed::regions(&parts);
    let tp = &t.transient;
    // SAFETY: by the contract.
    let (pool, bytes) = unsafe { (global::<usize>(image + tp.pool_base), global::<u64>(image + tp.pool_size) as usize) };
    heapfeed::transient_pool((pool, pool + bytes));
    heapfeed::publish_transient_cpu_constants(pool, bytes);
    if let Some(range) = unsafe { larp_recomp::sga_step5_b2::material_pool(image) } {
        heapfeed::publish_material_cpu_constants(range);
    }
    heapfeed::flipped();
}

/// The line of what the detours saw ([`SEEN`]).
fn print_seen() {
    let n = |i: usize| SEEN[i].load(Ordering::Relaxed);
    tracing::debug!(
        "heap events: since the start: page walks stopped at the pool's length {}, pages or cursors outside the \
         pool {}, marks of a page's earlier lifetime {}; bytes below the trimmed cursor at the nested enqueue: \
         kicks {}, ends of phase {}; transient bytes allocated inside an async kick {}; material binds ended while a \
         material setter ran {}, waiting for a setter of the bound material {}",
        n(WALK_STOPPED),
        n(OUTSIDE),
        n(STALE_MARK),
        n(KICK_BELOW_TRIM),
        n(END_PHASE_BELOW_TRIM),
        n(ASYNC_KICK_ALLOCATED),
        n(BIND_WHILE_SETTING),
        n(BIND_WAITED),
    );
}

/// Each page on the freed chains of a batch's entries, the pages the title
/// releases with the batch: `each(pool, memory, page size)`.
///
/// # Safety
/// `batch` is a submit batch the title passed to an enqueue or a discard,
/// alive for the call, laid out as the table says; `t` is the table of the
/// image at `image`.
unsafe fn walk_freed(t: &HeapEvents, image: usize, batch: usize, each: impl FnMut(Option<&Pool>, usize, usize)) {
    let tp = &t.transient;
    // SAFETY: by the contract.
    unsafe { walk_pages(t, image, batch, tp.entry_freed_at, tp.page_next_at, each) };
}

/// Each page on one chain of a batch's entries: the chain whose head is at
/// `head_at` of an entry and whose link is at `next_at` of a page record.
///
/// # Safety
/// As [`walk_freed`]; the two offsets are those of one of an entry's page
/// chains.
unsafe fn walk_pages(
    t: &HeapEvents,
    image: usize,
    batch: usize,
    head_at: usize,
    next_at: usize,
    mut each: impl FnMut(Option<&Pool>, usize, usize),
) {
    let tp = &t.transient;
    let pool = MARKS.pool(t, image);
    // SAFETY: by the contract, the title's global.
    let page = pool.map_or_else(|| unsafe { global::<u32>(image + tp.page_size) } as usize, |p| p.page);
    if batch == 0 || page == 0 {
        return;
    }
    // A page is on one chain at a time.
    let most = pool.map_or(WALK_GUARD, |p| p.marks.len());
    let (mut entries, mut pages) = (0, 0);
    // SAFETY: by the contract: the batch's entries and their freed page
    // chains, each ending at 0, every link read only when not 0.
    unsafe {
        let mut entry: usize = load(batch + tp.batch_entries_at);
        while entry != 0 {
            entries += 1;
            if entries > WALK_GUARD {
                seen(WALK_STOPPED, 1);
                return;
            }
            let mut record: usize = load(entry + head_at);
            while record != 0 {
                pages += 1;
                if pages > most {
                    seen(WALK_STOPPED, 1);
                    return;
                }
                each(pool, load(record + tp.page_memory_at), page);
                record = load(record + next_at);
            }
            entry = load(entry + tp.entry_next_at);
        }
    }
}

/// The pages on the freed chains of a batch's entries are final: each goes
/// up whole, or below its mark if it was kicked (the bytes above went up
/// at the kicks), and its mark is forgotten.
///
/// # Safety
/// As [`walk_freed`].
unsafe fn release_freed(t: &HeapEvents, image: usize, batch: usize) {
    // SAFETY: by the contract.
    unsafe { walk_freed(t, image, batch, release_page) };
}

/// What a keep-enqueue's context holds at its nested enqueue: its kept
/// page's memory (0: none), and the page it kept at its keep-enqueue
/// before with the cursor it had there, if it has left that page since.
#[derive(Clone, Copy, Default)]
struct Held {
    kept: usize,
    left: Option<(usize, usize)>,
}

/// Per context (its page state's address): the page it kept at its last
/// keep-enqueue of the graphics queue and its cursor there, which is that
/// page's mark until the page is released.
static LAST_KEPT: Mutex<BTreeMap<usize, (usize, usize)>> = Mutex::new(BTreeMap::new());

/// The pages a batch of the graphics queue names, at its enqueue. Its freed
/// pages are final ([`release_freed`]). So are the pages its context
/// retired and still holds: a context changes page when the current one is
/// full and drops only its own reference to the old one
/// (`transient_alloc_new_page`), while every constants block bound from it
/// keeps one until its slot is bound again or the context closes
/// (`gctx_release_slot_page_refs`, which no kick calls). Such a page is on
/// no freed chain and is not the kept page, and the lists a kick enqueues
/// read it: with the map on screen the post-processing chain's constants
/// lie at the top of a task's first page, the map's draws fill the pages
/// after it, and the kick that follows posts the chain's lists, whose
/// constants the card then read as the page's earlier lifetime had left
/// them (one run: in 174 of 299 map frames, the title's bytes right at
/// the bind and at the submission). The title names those pages at the
/// enqueue: every page first taken since the context's enqueue before is
/// on a chain of the batch's entries (`transient_page_take`), and the one
/// other page written since then is the page kept there, which the layer
/// knows by its mark. Each that is neither freed nor kept goes up, whole,
/// or below its mark: nothing but the CPU writes a page of the pool, and
/// below a retired page's last cursor lie bytes no list of this lifetime
/// reads. Its release later sends it again.
///
/// # Safety
/// As [`walk_freed`].
unsafe fn enqueue_pages(t: &HeapEvents, image: usize, batch: usize, held: Held) {
    let tp = &t.transient;
    let mut freed = Vec::new();
    let mut sends = Sends::new(heapfeed::direct_batch_on(), heapfeed::written, heapfeed::written_all);
    // SAFETY: by the contract.
    unsafe {
        walk_freed(t, image, batch, |pool, memory, page| {
            freed.push(memory);
            if let Some((from, len)) = released(pool, memory, page) {
                sends.send(from, len, Event::TransientRelease);
            }
        });
        walk_pages(t, image, batch, tp.entry_taken_at, tp.page_next_taken_at, |_, memory, page| {
            if memory != 0 && memory != held.kept && !freed.contains(&memory) {
                sends.send(memory, page, Event::TransientRetired);
            }
        });
    }
    // The page kept at the keep-enqueue before, left since and not released
    // with this batch (its mark is still that cursor).
    if let Some((memory, cursor)) = held.left
        && cursor > memory
        && let Some(mark) = MARKS.pool(t, image).and_then(|p| p.mark(memory))
        && mark.load(Ordering::Acquire) == cursor
    {
        sends.send(memory, cursor - memory, Event::TransientRetired);
    }
    sends.finish();
}

struct Sends {
    batched: Option<Vec<(usize, usize, Event)>>,
    write: fn(usize, usize, Event),
    write_all: fn(&[(usize, usize, Event)]),
}

impl Sends {
    fn new(batch: bool, write: fn(usize, usize, Event), write_all: fn(&[(usize, usize, Event)])) -> Self {
        Sends { batched: batch.then(Vec::new), write, write_all }
    }

    fn send(&mut self, address: usize, len: usize, event: Event) {
        match &mut self.batched {
            Some(all) => all.push((address, len, event)),
            None => (self.write)(address, len, event),
        }
    }

    fn finish(self) {
        if let Some(all) = self.batched
            && !all.is_empty()
        {
            (self.write_all)(&all);
        }
    }
}

/// One released page at `memory`, `page` bytes.
fn release_page(pool: Option<&Pool>, memory: usize, page: usize) {
    if let Some((from, len)) = released(pool, memory, page) {
        heapfeed::written(from, len, Event::TransientRelease);
    }
}

fn released(pool: Option<&Pool>, memory: usize, page: usize) -> Option<(usize, usize)> {
    if memory == 0 {
        seen(OUTSIDE, 1);
        return None;
    }
    let end = memory + page;
    let mark = match pool.and_then(|p| p.mark(memory)) {
        Some(mark) => mark.swap(0, Ordering::AcqRel),
        None => {
            seen(OUTSIDE, 1);
            0
        }
    };
    let top = match mark {
        0 => end,
        m if (memory..=end).contains(&m) => m,
        _ => {
            seen(STALE_MARK, 1);
            end
        }
    };
    (top > memory).then(|| (memory, top - memory))
}

/// A context's page state as it stands.
#[derive(Clone, Copy)]
struct PageState {
    /// The page record (0: no page), the page's memory and the cursor.
    record: usize,
    memory: usize,
    cursor: usize,
    /// The bytes left below the cursor.
    left: usize,
}

/// # Safety
/// `cmdbuf` is a context's page state, laid out as `t` says.
unsafe fn page_state(t: &HeapEvents, cmdbuf: usize) -> PageState {
    let tp = &t.transient;
    // SAFETY: by the contract; the record's memory read only when there is
    // a record.
    unsafe {
        let record: usize = load(cmdbuf + tp.page_at);
        PageState {
            record,
            memory: if record == 0 { 0 } else { load(record + tp.page_memory_at) },
            cursor: load(cmdbuf + tp.cursor_at),
            left: load::<u32>(cmdbuf + tp.left_at) as usize,
        }
    }
}

/// Where a cursor stands after the trim before a keep-enqueue.
fn trimmed(t: &HeapEvents, state: PageState) -> usize {
    state.cursor - (state.cursor % t.transient.trim).min(state.left)
}

/// The kept page of `cmdbuf` as it stands: from its cursor up to its mark,
/// or to its end without one, is final, and the mark moves to the cursor.
/// The state read, if the context has a page in the pool.
///
/// # Safety
/// As [`page_state`]; `t` is the table of the image at `image`.
unsafe fn kept(t: &HeapEvents, image: usize, cmdbuf: usize) -> Option<PageState> {
    // SAFETY: by the contract.
    let state = unsafe { page_state(t, cmdbuf) };
    if state.record == 0 {
        return None;
    }
    let pool = MARKS.pool(t, image)?;
    let end = state.memory + pool.page;
    if state.memory == 0 || !(state.memory..=end).contains(&state.cursor) {
        seen(OUTSIDE, 1);
        return None;
    }
    // A page outside the pool has no mark: its kicks and its release each
    // tell it whole.
    let previous = match pool.mark(state.memory) {
        Some(mark) => mark.swap(state.cursor, Ordering::AcqRel),
        None => {
            seen(OUTSIDE, 1);
            0
        }
    };
    let top = match previous {
        0 => end,
        m if (state.cursor..=end).contains(&m) => m,
        _ => {
            seen(STALE_MARK, 1);
            end
        }
    };
    if top > state.cursor {
        heapfeed::written(state.cursor, top - state.cursor, Event::TransientKick);
    }
    Some(state)
}

/// A keep-enqueue of the graphics queue running on this thread: its
/// context's page state, that state at the outer function's entry, and the
/// count of [`SEEN`] for the cursor's fall beyond the trim.
#[derive(Clone, Copy)]
struct Keeping {
    cmdbuf: usize,
    entry: PageState,
    below_trim: usize,
}

thread_local! {
    /// The keep-enqueue this thread is in, until the nested enqueue takes
    /// it or the outer function returns.
    static KEEPING: Cell<Option<Keeping>> = const { Cell::new(None) };
}

/// The note of a keep-enqueue, cleared when the outer function returns.
struct KeepNote(Option<Keeping>);

impl KeepNote {
    fn new(keeping: Keeping) -> Self {
        KeepNote(KEEPING.replace(Some(keeping)))
    }
}

impl Drop for KeepNote {
    fn drop(&mut self) {
        KEEPING.set(self.0);
    }
}

/// The note for a keep-enqueue of `cmdbuf` at the outer function's entry.
///
/// # Safety
/// As [`page_state`].
unsafe fn keep_note(t: &HeapEvents, cmdbuf: usize, below_trim: usize) -> KeepNote {
    // SAFETY: by the contract.
    KeepNote::new(Keeping { cmdbuf, entry: unsafe { page_state(t, cmdbuf) }, below_trim })
}

/// At the nested enqueue of a keep-enqueue on this thread (after the list
/// close and the trim, before anything is posted): the kept page from the
/// cursor as it stands now, and how far the cursor fell beyond the trim
/// since the outer entry, on the same page. What the context holds, for
/// [`enqueue_pages`].
///
/// # Safety
/// As [`kept`]; the note's page state is the title's, alive while the
/// outer function runs.
unsafe fn kept_at_enqueue(t: &HeapEvents, image: usize, keeping: Keeping) -> Held {
    // SAFETY: by the contract.
    let now = unsafe { kept(t, image, keeping.cmdbuf) };
    let mut last = LAST_KEPT.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(now) = now else {
        last.remove(&keeping.cmdbuf);
        return Held::default();
    };
    let before = last.insert(keeping.cmdbuf, (now.memory, now.cursor));
    drop(last);
    if now.record == keeping.entry.record {
        let expected = trimmed(t, keeping.entry);
        if now.cursor < expected {
            seen(keeping.below_trim, (expected - now.cursor) as u64);
        }
    }
    Held { kept: now.memory, left: before.filter(|b| b.0 != now.memory) }
}

/// In place of `frame_gpuqueue_enqueue_lists(batch, ...)`: a keep-enqueue
/// this thread is in reports its context's kept page; the batch's freed
/// pages are final, and the pages its context retired and still holds
/// ([`enqueue_pages`]); then the function.
pub(crate) extern "system" fn enqueueing_lists(batch: usize, b: usize, c: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize) -> u64 = unsafe { original(ENQUEUE_LISTS) };
    if !heapfeed::on() {
        return original(batch, b, c);
    }
    if let Some((t, image)) = TABLE.get() {
        // SAFETY: the context of the keep-enqueue this call is nested in,
        // on this thread.
        let held = KEEPING.take().map_or_else(Held::default, |keeping| unsafe { kept_at_enqueue(t, *image, keeping) });
        // SAFETY: the batch the title passed, alive for this call.
        unsafe { enqueue_pages(t, *image, batch, held) };
    }
    original(batch, b, c)
}

/// In place of `frame_gpuqueue_enqueue_batch(queue, batch, ...)`: the
/// batch's freed pages are final; then the function.
pub(crate) extern "system" fn enqueueing_batch(queue: usize, batch: usize, c: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize) -> u64 = unsafe { original(ENQUEUE_BATCH) };
    if !heapfeed::on() {
        return original(queue, batch, c);
    }
    if let Some((t, image)) = TABLE.get() {
        // SAFETY: the batch the title passed, alive for this call.
        unsafe { release_freed(t, *image, batch) };
    }
    original(queue, batch, c)
}

/// In place of `frame_gpuqueue_discard_batch_items_q(queue, batch)`: the
/// pages on the batch's freed chains go back to the free list unexecuted;
/// nothing goes up (no list reads them), and their marks are forgotten so
/// that none outlives the release. Then the function.
pub(crate) extern "system" fn discarding(queue: usize, batch: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize) -> u64 = unsafe { original(DISCARD_BATCH) };
    if !heapfeed::on() {
        return original(queue, batch);
    }
    if let Some((t, image)) = TABLE.get() {
        // SAFETY: the batch the title passed, alive for this call.
        unsafe {
            walk_freed(t, *image, batch, |pool, memory, _| {
                if let Some(mark) = pool.and_then(|p| p.mark(memory)) {
                    mark.store(0, Ordering::Release);
                }
            })
        };
    }
    original(queue, batch)
}

/// In place of `gctx_kick_q(cmdbuf, &token, ctx)`: the kick is noted on
/// this thread for the nested `frame_gpuqueue_enqueue_lists`, which
/// reports the kept page after the close and the trim; then the function.
pub(crate) extern "system" fn kicking(cmdbuf: usize, token: usize, ctx: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize) -> u64 = unsafe { original(KICK) };
    if !heapfeed::on() {
        return original(cmdbuf, token, ctx);
    }
    // SAFETY: the context's page state the title passed, alive for this
    // call.
    let _note = TABLE.get().map(|(t, _)| unsafe { keep_note(t, cmdbuf, KICK_BELOW_TRIM) });
    original(cmdbuf, token, ctx)
}

/// In place of `gctx_end_phase_submit(ctx)`: when the context's flag says
/// it enqueues, as [`kicking`] for its page state; then the function.
pub(crate) extern "system" fn phase_submitting(ctx: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize) -> u64 = unsafe { original(END_PHASE_SUBMIT) };
    if !heapfeed::on() {
        return original(ctx);
    }
    let _note = TABLE.get().and_then(|(t, _)| {
        let tp = &t.transient;
        // SAFETY: the context the title passed, alive for this call: its
        // flag byte and its page state.
        unsafe {
            (load::<u8>(ctx + tp.submit_flag_at) == tp.submit_flag)
                .then(|| keep_note(t, ctx + tp.context_cmdbuf_at, END_PHASE_BELOW_TRIM))
        }
    });
    original(ctx)
}

/// In place of `cctx_kick_async_q(cmdbuf, &token, cctx)`: the kept page
/// from its cursor at entry is final (the batch may be enqueued on another
/// thread before the function returns); then the function, and if the
/// cursor fell beyond the trim meanwhile on the same page, those bytes too,
/// counted, with the mark lowered to the cursor.
pub(crate) extern "system" fn kicking_async(cmdbuf: usize, token: usize, cctx: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize) -> u64 = unsafe { original(KICK_ASYNC) };
    if !heapfeed::on() {
        return original(cmdbuf, token, cctx);
    }
    let Some((t, image)) = TABLE.get() else {
        return original(cmdbuf, token, cctx);
    };
    // SAFETY: the context's page state the title passed, alive for this
    // call and after it (its context's).
    let entry = unsafe { kept(t, *image, cmdbuf) };
    let result = original(cmdbuf, token, cctx);
    if let Some(entry) = entry {
        // SAFETY: as above.
        let now = unsafe { page_state(t, cmdbuf) };
        let expected = trimmed(t, entry);
        if now.record == entry.record && now.cursor < expected {
            heapfeed::written(now.cursor, entry.cursor - now.cursor, Event::TransientKick);
            if let Some(mark) = MARKS.pool(t, *image).and_then(|p| p.mark(entry.memory)) {
                mark.store(now.cursor, Ordering::Release);
            }
            seen(ASYNC_KICK_ALLOCATED, (expected - now.cursor) as u64);
        }
    }
    result
}

/// A material's instances as its structures hold them now.
struct Instances {
    /// S, the handles H (0: none), the blocks n and the table's slots t.
    shader: usize,
    handles: usize,
    blocks: usize,
    slots: usize,
}

/// # Safety
/// `material` is 0 or a material the title passed, alive for the call, laid
/// out as `t` says.
unsafe fn instances(t: &HeapEvents, material: usize) -> Option<Instances> {
    let m = &t.materials;
    if material == 0 {
        return None;
    }
    // SAFETY: by the contract: P at +0, S at P+0, each read only when not 0.
    unsafe {
        let p: usize = load(material);
        if p == 0 {
            return None;
        }
        let shader: usize = load(p);
        if shader == 0 {
            return None;
        }
        Some(Instances {
            shader,
            handles: load(material + m.handles_at),
            blocks: usize::from(load::<u8>(shader + m.block_count_at)),
            slots: usize::from(load::<u8>(p + m.table_slots_at)),
        })
    }
}

/// Handle `i` of the instances (its pointer at +0).
fn handle(t: &HeapEvents, of: &Instances, i: usize) -> usize {
    of.handles + t.materials.handle * i
}

/// # Safety
/// `of` was read by [`instances`] with handles; handle `i` exists.
unsafe fn stamp(t: &HeapEvents, of: &Instances, i: usize) -> u64 {
    // SAFETY: by the contract.
    unsafe { load(handle(t, of, i) + t.materials.stamp_at) }
}

/// Block `k`'s instance is final.
///
/// # Safety
/// `of` was read by [`instances`] with handles.
unsafe fn block_written(t: &HeapEvents, of: &Instances, k: usize) {
    if k >= of.blocks {
        return;
    }
    // SAFETY: by the contract: handle k of n, and the shader's sizes (u16
    // each), read only when not 0.
    unsafe {
        let sizes: usize = load(of.shader + t.materials.block_sizes_at);
        if sizes == 0 {
            return;
        }
        let size = usize::from(load::<u16>(sizes + size_of::<u16>() * k));
        let ptr: usize = load(handle(t, of, k));
        if ptr != 0 && size != 0 {
            heapfeed::written(ptr, size, Event::Material);
        }
    }
}

/// The texture-index table's instance is final.
///
/// # Safety
/// `of` was read by [`instances`] with handles.
unsafe fn table_written(t: &HeapEvents, of: &Instances) {
    if of.slots == 0 {
        return;
    }
    // SAFETY: by the contract: with slots, the handles are n + 1 and the
    // table's is H[n].
    let ptr: usize = unsafe { load(handle(t, of, of.blocks)) };
    if ptr != 0 {
        heapfeed::written(ptr, t.materials.table_slot * of.slots, Event::Material);
    }
}

/// The setters of a material's instances in flight, which can be inside
/// their function while another thread binds that material
/// (`gbuf_material_set_cb_param_q`, `gbuf_material_set_texture_index_q`,
/// `gbuf_material_rebuild_texture_indices_q`), by the material each was
/// passed, one entry per setter. A setter that replaces a stamped instance
/// stores the new handle before it fills the new instance
/// (set_texture_index: handle @0x144F66A7D, copy of the old table
/// @0x144F66A8E, the slot @0x144F66A2D; rebuild: handle @0x14249A909, the
/// table @0x14249A929; set_cb_param: handle @0x144F969E6, the block
/// @0x144F96A0A), and one that finds the instance unstamped writes it in
/// place; neither holds anything against a bind. A bind in between binds
/// and stamps the handle as it then stands, and the bytes the bind's detour
/// took are of an instance still being written. The card reads them when
/// the list that bound them executes, which can come before the setter's
/// own announcement at its return; on the console the card reads memory at
/// that moment, long after the setter is done. So a bind whose material has
/// a setter in flight ends only when that setter's announcement is queued
/// ([`setters_done`]): what was queued for the bind is then complete, the
/// setter's copy taken after the bind's and applied after it. The setters
/// take only the pool's free-list lock (`xmem_matcb_pool_free_deferred`,
/// held by it and the deferred-free tick for a few stores, never across a
/// wait) and the current thread's allocator, and their detours the feed's
/// lock (never held across a wait); none of them waits for a recording
/// thread, and none calls a bind, so a waiting bind cannot hold up what it
/// waits for. The other two writers of the pool are not among them: every
/// caller found of the instances' creation
/// (`gbuf_material_cb_instances_create_q`) and of the copy of a parameter
/// (`gbuf_material_copy_param_q`, which takes texture slot references
/// before it runs the texture-index setter, itself counted) passes a
/// material placed, cloned or made in the same call.
#[repr(align(64))]
struct Setters {
    materials: Mutex<Vec<usize>>,
    done: Condvar,
    mask: AtomicU64,
    waiters: AtomicUsize,
}

impl Setters {
    const fn new() -> Self {
        Self { materials: Mutex::new(Vec::new()), done: Condvar::new(), mask: AtomicU64::new(0), waiters: AtomicUsize::new(0) }
    }
}

const SETTER_SHARDS: usize = 32;

static SETTERS: [Setters; SETTER_SHARDS] = [const { Setters::new() }; SETTER_SHARDS];

fn setters(material: usize) -> &'static Setters {
    &SETTERS[(material >> 4) & (SETTER_SHARDS - 1)]
}

#[inline]
fn material_bit(material: usize) -> u64 {
    1u64 << ((material >> 4).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58)
}

/// A setter of the material's instances in flight on this thread, from
/// before its function to after its announcement.
struct Setting(usize);

impl Setting {
    /// Entered before the title's function: setting the material's bit is a
    /// locked instruction, so it is visible before any store or load of
    /// the function (the handle's store, the stamp's test).
    fn new(material: usize) -> Self {
        let shard = setters(material);
        let mut materials = shard.materials.lock().unwrap_or_else(PoisonError::into_inner);
        materials.push(material);
        shard.mask.fetch_or(material_bit(material), Ordering::SeqCst);
        Setting(material)
    }
}

impl Drop for Setting {
    /// Left after the setter's announcement is queued.
    fn drop(&mut self) {
        let shard = setters(self.0);
        let wake = {
            let mut materials = shard.materials.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(i) = materials.iter().position(|&m| m == self.0) {
                materials.swap_remove(i);
            }
            let mut mask = 0u64;
            for &m in materials.iter() {
                mask |= material_bit(m);
            }
            shard.mask.store(mask, Ordering::SeqCst);
            shard.waiters.load(Ordering::Relaxed) != 0
        };
        if wake {
            shard.done.notify_all();
        }
    }
}

/// At the end of a bind of `material`, with a matching setter bit in flight:
/// waits until no setter of `material` is (its announcement is queued).
fn setters_done(material: usize) -> bool {
    seen(BIND_WHILE_SETTING, 1);
    let shard = setters(material);
    let mut materials = shard.materials.lock().unwrap_or_else(PoisonError::into_inner);
    if !materials.contains(&material) {
        return false;
    }
    seen(BIND_WAITED, 1);
    shard.waiters.fetch_add(1, Ordering::Relaxed);
    while materials.contains(&material) {
        materials = shard.done.wait(materials).unwrap_or_else(PoisonError::into_inner);
    }
    shard.waiters.fetch_sub(1, Ordering::Relaxed);
    true
}

/// The instances of the material at `material`, as its writer left them.
fn material_written(material: usize, blocks: bool, table: bool) {
    let Some((t, _)) = TABLE.get() else {
        return;
    };
    // SAFETY: the material the title passed to the writer, alive at its
    // return; the handles read only when not 0.
    unsafe {
        let Some(of) = instances(t, material).filter(|of| of.handles != 0) else {
            return;
        };
        if blocks {
            for k in 0..of.blocks {
                block_written(t, &of, k);
            }
        }
        if table {
            table_written(t, &of);
        }
    }
}

#[cold]
fn material_not_created(material: usize, failure: MaterialCreateFailure) -> ! {
    tracing::error!(?failure, "material {material:#x} got no instances and its loader takes no failure; stopping");
    larp_core::logging::flush(larp_core::logging::FLUSH_LIMIT);
    std::process::abort()
}

pub(crate) extern "system" fn material_created(material: usize) -> u64 {
    let (_, image) = TABLE.get().expect("heap events table set before the title runs");
    if let Err(failure) = unsafe { create_material_instances(*image, material) } {
        material_not_created(material, failure);
    }
    if heapfeed::on() {
        material_written(material, true, true);
    }
    0
}

/// In place of `gbuf_material_set_cb_param_q(material, param, source,
/// size)`: the function, then the parameter's block (its handle read after
/// the function, which may have replaced it); parameter 0 writes nothing.
/// A setter in flight ([`Setting`]) from before the function to after the
/// block.
pub(crate) extern "system" fn material_param_set(material: usize, param: usize, source: usize, size: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { original(MATERIAL_SET_PARAM) };
    if !heapfeed::on() {
        return original(material, param, source, size);
    }
    let _setting = Setting::new(material);
    let result = original(material, param, source, size);
    // A byte, in the low byte of its register.
    let param = param & 0xff;
    if param != 0
        && let Some((t, _)) = TABLE.get()
    {
        let m = &t.materials;
        // SAFETY: the material the title passed, alive at the return: its
        // shader's parameter table (read only when not 0) and the block it
        // names.
        unsafe {
            if let Some(of) = instances(t, material).filter(|of| of.handles != 0) {
                let params: usize = load(of.shader + m.params_at);
                if params != 0 {
                    let k = load::<u16>(params + m.param_stride * (param - 1) + m.param_block_at);
                    block_written(t, &of, usize::from(k));
                }
            }
        }
    }
    result
}

/// In place of `gbuf_material_copy_param_q(material, param, source, source
/// param)`: the function, then, for a constant parameter, its block, which
/// the function wrote whole in place whatever the instance's stamp.
pub(crate) extern "system" fn material_param_copied(material: usize, param: usize, source: usize, source_param: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { original(MATERIAL_COPY_PARAM) };
    if !heapfeed::on() {
        return original(material, param, source, source_param);
    }
    let result = original(material, param, source, source_param);
    // A byte, in the low byte of its register.
    let param = param & 0xff;
    if param != 0
        && let Some((t, _)) = TABLE.get()
    {
        let m = &t.materials;
        // SAFETY: the material the title passed, alive at the return: its
        // shader's parameter table (read only when not 0), the parameter's
        // kind and the block it names.
        unsafe {
            if let Some(of) = instances(t, material).filter(|of| of.handles != 0) {
                let params: usize = load(of.shader + m.params_at);
                if params != 0 {
                    let record = params + m.param_stride * (param - 1);
                    if load::<u8>(record + m.param_kind_at) == m.param_constant {
                        block_written(t, &of, usize::from(load::<u16>(record + m.param_block_at)));
                    }
                }
            }
        }
    }
    result
}

/// In place of `gbuf_material_set_texture_index_q(material, slot)`: the
/// function, then the table; its value passed back. A setter in flight
/// ([`Setting`]) from before the function to after the table.
pub(crate) extern "system" fn material_texture_set(material: usize, slot: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize) -> u64 = unsafe { original(MATERIAL_SET_TEXTURE) };
    if !heapfeed::on() {
        return original(material, slot);
    }
    let setting = Setting::new(material);
    let result = original(material, slot);
    material_written(material, false, true);
    drop(setting);
    result
}

/// In place of `gbuf_material_rebuild_texture_indices_q(material)`: the
/// function, then the table. A setter in flight ([`Setting`]) from before
/// the function to after the table.
pub(crate) extern "system" fn material_textures_rebuilt(material: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize) -> u64 = unsafe { original(MATERIAL_REBUILD_TEXTURES) };
    if !heapfeed::on() {
        return original(material);
    }
    let setting = Setting::new(material);
    let result = original(material);
    material_written(material, false, true);
    drop(setting);
    result
}

/// In place of `gbuf_material_bind_instances_q(material, ctx, descriptor)`:
/// each handle the descriptor names whose stamp is 0 (bound for the first
/// time since it was written; a later writer of a stamped handle replaces
/// it) is final; then the function, which reads the handles again, binds
/// and stamps them all; then, while a setter of the material is in flight,
/// the wait for its announcement ([`setters_done`]). The function's stamps
/// and the load of [`SETTING`] are kept in order by a full fence: a setter
/// that the load does not see had not entered when the stamps were stored,
/// so its stamp test finds them and it writes a new instance this bind did
/// not name; one that published a handle this bind read had entered before
/// (the title's stores and loads keep their order on x86-64, and the entry
/// is a locked instruction). Once per draw: a load per named handle when
/// there is nothing to copy, the fence, and a load of the count.
pub(crate) extern "system" fn material_binding(material: usize, ctx: usize, descriptor: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize) -> u64 = unsafe { original(MATERIAL_BIND) };
    if !heapfeed::on() || descriptor == 0 {
        return original(material, ctx, descriptor);
    }
    if let Some((t, _)) = TABLE.get() {
        let m = &t.materials;
        // SAFETY: the material and the descriptor the title passed, alive
        // for this call: the descriptor's bytes as the table lays them out,
        // the handles it names (which the function stamps).
        unsafe {
            if let Some(of) = instances(t, material).filter(|of| of.handles != 0) {
                let root: u8 = load(descriptor + m.bind_root_at);
                let view: u8 = load(descriptor + m.bind_view_at);
                if (root != m.no_root_constant || view != 0) && of.slots != 0 {
                    #[cfg(feature = "diagnostics")]
                    table_looked(larp_hle::tableslots::BIND, material, &of);
                    if stamp(t, &of, of.blocks) == 0 {
                        table_written(t, &of);
                    }
                }
                let textures = usize::from(load::<u8>(descriptor + m.bind_textures_at));
                let blocks_at = descriptor + m.bind_textures_at + 1 + textures;
                let named = usize::from(load::<u8>(blocks_at));
                for j in 0..named {
                    let k = usize::from(load::<u8>(blocks_at + 1 + j));
                    if k < of.blocks && stamp(t, &of, k) == 0 {
                        block_written(t, &of, k);
                    }
                }
            }
        }
    }
    bound_then_waited(material, ctx, descriptor, original)
}

/// The bind body (the title's function, or the Rust body recomp published
/// into its slot), then the fence and the wait for a setter in flight.
#[inline(always)]
fn bound_then_waited(
    material: usize,
    ctx: usize,
    descriptor: usize,
    body: extern "system" fn(usize, usize, usize) -> u64,
) -> u64 {
    let result = body(material, ctx, descriptor);
    bind_settled(material);
    result
}

pub(crate) fn bind_settled(material: usize) -> bool {
    fence(Ordering::SeqCst);
    setters(material).mask.load(Ordering::Relaxed) & material_bit(material) != 0
        && setters_done(material)
}

/// Diagnostics: the title names the texture-index table of `material` for
/// the card at `place`; its slots as they stand are counted by what each
/// names (`larp_gpu` `tableslots`).
///
/// # Safety
/// `of` was read by [`instances`] of `material` with handles.
#[cfg(feature = "diagnostics")]
unsafe fn table_looked(place: usize, material: usize, of: &Instances) {
    let Some((t, image)) = TABLE.get() else {
        return;
    };
    if of.slots == 0 {
        return;
    }
    // SAFETY: by the contract: with slots the table's handle is H[n], and
    // its instance holds that many slots; the title's global.
    unsafe {
        let ptr: usize = load(handle(t, of, of.blocks));
        if ptr == 0 {
            return;
        }
        let base: u64 = global(image + t.materials.view_index_base);
        let mut slots = [0u32; 256];
        for (i, slot) in slots[..of.slots].iter_mut().enumerate() {
            *slot = load(ptr + t.materials.table_slot * i);
        }
        larp_hle::tableslots::table(place, material, ptr, base, &slots[..of.slots]);
    }
}

/// Diagnostics, in place of the hit records' builder `sub_144EE0570`: the
/// function, then the material's table when the record names it.
#[cfg(feature = "diagnostics")]
pub(crate) extern "system" fn hit_record_built(geometry: usize, record: usize, a3: usize, a4: usize, a5: usize, a6: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize, usize, usize, usize) -> u64 = unsafe { original(HIT_RECORD) };
    let result = original(geometry, record, a3, a4, a5, a6);
    if let Some((t, _)) = TABLE.get()
        && geometry != 0
        && record != 0
    {
        // SAFETY: the geometry and the record the title passed, alive for
        // this call; the material at the geometry's +0, as the function
        // read it.
        unsafe {
            if load::<u32>(record + t.hit_table_at) != 0 {
                let material: usize = load(geometry);
                if let Some(of) = instances(t, material).filter(|of| of.handles != 0) {
                    table_looked(larp_hle::tableslots::HIT, material, &of);
                }
            }
        }
    }
    result
}

// The native 0x4f3f640 / 0x2678250 ABI. The existing R3 global
// identifies the title table for which these RVAs were audited.
const P3_RECORD_POOL: usize = 0x8f2_37c8;
const P3_DESCRIPTORS: usize = 0x8f2_3608;
const P3_AUX_STARTS: usize = 0x8f2_36d0;
const P3_STRIDES: [usize; 24] = [
    8, 8, 8, 8, 8, 96, 8, 64, 20, 32, 256, 8, 24, 772, 12, 20, 912, 172, 416, 28, 76, 1580, 8, 12,
];

fn p3_read_bytes(address: usize, dst: &mut [u8]) -> bool {
    heapfeed::p3::read_checked(address, dst)
}

fn p3_read_array<const N: usize>(base: usize, offset: usize) -> Option<[u8; N]> {
    let mut buf = [0u8; N];
    p3_read_bytes(base.checked_add(offset)?, &mut buf).then_some(buf)
}

fn p3_read_u8(base: usize, offset: usize) -> Option<u8> {
    p3_read_array(base, offset).map(u8::from_ne_bytes)
}

fn p3_read_u32(base: usize, offset: usize) -> Option<u32> {
    p3_read_array(base, offset).map(u32::from_ne_bytes)
}

fn p3_read_usize(base: usize, offset: usize) -> Option<usize> {
    p3_read_array(base, offset).map(usize::from_ne_bytes)
}

/// The descriptor's allocation base (+0x10), slot stride and count.
/// Uses checked address arithmetic and fallible protected reads throughout.
type P3Result<T> = Result<T, &'static str>;

fn p3_pool(image: usize, kind: usize) -> P3Result<heapfeed::p3::Pool> {
    let expected = *P3_STRIDES.get(kind).ok_or("pool_kind")?;
    let descriptor = p3_read_usize(image, P3_DESCRIPTORS + kind * 8).ok_or("pool_descriptor_read")?;
    if descriptor == 0 {
        return Err("pool_descriptor_null");
    }
    let mut raw = [0u8; 0x18];
    let address = descriptor.checked_add(0x10).ok_or("pool_descriptor_overflow")?;
    if !p3_read_bytes(address, &mut raw) {
        return Err("pool_fields_read");
    }
    let start = usize::from_ne_bytes(raw[0..8].try_into().unwrap());
    let stride = u32::from_ne_bytes(raw[0x10..0x14].try_into().unwrap()) as usize;
    let slots = u32::from_ne_bytes(raw[0x14..0x18].try_into().unwrap()) as usize;
    (start != 0 && stride == expected && (1..0x20000).contains(&slots))
        .then_some(heapfeed::p3::Pool { descriptor, start, stride, slots })
        .ok_or("pool_geometry")
}

fn p3_layout(image: usize, start: usize, len: usize) -> P3Result<heapfeed::p3::Layout> {
    let end = start.checked_add(len).ok_or("layout_extent_overflow")?;
    let initialized = p3_read_u8(image, 0x8fc_017c).ok_or("layout_init_read")?;
    let graphics_base = p3_read_usize(image, 0x75d_f140).ok_or("layout_base_read")?;
    if initialized != 1 || graphics_base == 0 || start < graphics_base {
        return Err("layout_uninitialized_or_base");
    }
    let size_3 = p3_read_usize(image, 0x8f0_2da0).ok_or("layout_aux0_size_read")?;
    let size_6_a = p3_read_usize(image, 0x8f0_5d88).ok_or("layout_aux1_a_size_read")?;
    let size_6_b = p3_read_usize(image, 0x8f0_5da0).ok_or("layout_aux1_b_size_read")?;
    let size_10 = p3_read_usize(image, 0x8f0_2d90).ok_or("layout_aux2_size_read")?;
    let size_18 = p3_read_usize(image, 0x8f0_2d80).ok_or("layout_aux3_size_read")?;
    let mut pools = [heapfeed::p3::Pool::default(); 24];
    let mut aux = [(0, 0); 4];
    let mut cursor = start;
    for (kind, pool) in pools.iter_mut().enumerate() {
        *pool = p3_pool(image, kind)?;
        // 0xcc0f80 advances the unaligned cursor by (count + 1)*stride.
        // The descriptor itself points at the stride-aligned slot zero.
        let rem = (cursor - graphics_base) % pool.stride;
        let base = cursor.checked_add((pool.stride - rem) % pool.stride).ok_or("layout_pool_align_overflow")?;
        if pool.start != base {
            return Err("layout_pool_base");
        }
        // Both factors are bounded by the validated descriptor.
        let span = (pool.slots + 1) * pool.stride;
        cursor = cursor.checked_add(span).ok_or("layout_pool_extent_overflow")?;
        if cursor > end {
            return Err("layout_pool_extent");
        }
        let arena = p3_read_usize(image, P3_AUX_STARTS + kind * 8).ok_or("layout_aux_pointer_read")?;
        let (i, bytes) = match kind {
            3 => (0, size_3),
            6 => (1, size_6_a.checked_add(size_6_b).and_then(|sum| sum.checked_mul(2))
                .ok_or("layout_aux1_size_overflow")?),
            10 => (2, size_10),
            18 => (3, size_18),
            _ if arena == 0 => continue,
            _ => return Err("layout_unexpected_aux"),
        };
        if arena != cursor || bytes == 0 {
            return Err("layout_aux_geometry");
        }
        cursor = cursor.checked_add(bytes).ok_or("layout_aux_extent_overflow")?;
        if cursor > end {
            return Err("layout_aux_extent");
        }
        aux[i] = (arena, cursor);
    }
    (len % 128 == 0 && end - cursor < 128)
        .then_some(heapfeed::p3::Layout { pools, aux })
        .ok_or("layout_tail")
}

#[derive(Clone, Copy)]
struct P3Child {
    item: usize,
    kind: usize,
    slot: i32,
    dirty: bool,
    vtable: usize,
}

fn p3_children(set: usize) -> P3Result<(usize, usize)> {
    if set == 0 {
        return Err("children_set_null");
    }
    let count = p3_read_u32(set, 4).ok_or("children_count_read")? as usize;
    let array = p3_read_usize(set, 8).ok_or("children_array_read")?;
    (count <= WALK_GUARD && (count == 0 || array != 0)).then_some((array, count)).ok_or("children_geometry")
}

fn p3_child_ptr(array: usize, i: usize) -> P3Result<usize> {
    let item = p3_read_usize(array, i * 8).ok_or("child_pointer_read")?;
    (item != 0).then_some(item).ok_or("child_pointer_null")
}

fn p3_child_fields(item: usize) -> P3Result<P3Child> {
    let mut hdr = [0u8; 0x19];
    if !p3_read_bytes(item, &mut hdr) {
        return Err("child_fields_read");
    }
    let vtable = usize::from_ne_bytes(hdr[0..8].try_into().unwrap());
    let kind = u32::from_ne_bytes(hdr[0x10..0x14].try_into().unwrap()) as usize;
    let slot = i32::from_ne_bytes(hdr[0x14..0x18].try_into().unwrap());
    let dirty = hdr[0x18] & 2 != 0;
    Ok(P3Child { item, kind, slot, dirty, vtable })
}

fn p3_snapshot(set: usize, image: usize) -> P3Result<(usize, Vec<P3Child>)> {
    let (array, count) = p3_children(set)?;
    let mut children = Vec::with_capacity(count);
    for i in 0..count {
        let item = p3_child_ptr(array, i)?;
        let child = p3_child_fields(item)?;
        if child.dirty {
            if child.vtable == 0 {
                return Err("snapshot_vtable_null");
            }
            let prepare = p3_read_usize(child.vtable, 0x18).ok_or("snapshot_prepare_read")?;
            if !matches!(prepare.checked_sub(image), Some(0x4f3f8c0 | 0x5955790 | 0x4f3fc40)) {
                tracing::debug!(prepare_rva = ?prepare.checked_sub(image), kind = child.kind, "p3 unknown prepare");
                return Err("snapshot_prepare_unknown");
            }
        }
        children.push(child);
    }
    Ok((array, children))
}

fn p3_rebuilt_with(
    set: usize,
    image: usize,
    snapshot: (usize, Vec<P3Child>),
    mut mark: impl FnMut(usize, heapfeed::p3::Pool, usize) -> bool,
) -> P3Result<()> {
    let (array, before) = snapshot;
    if p3_children(set)? != (array, before.len()) {
        return Err("rebuilt_children_changed");
    }
    for (i, old) in before.into_iter().enumerate() {
        // Validate pointer identity BEFORE dereferencing any field of the child.
        let item = p3_child_ptr(array, i)?;
        if item != old.item {
            return Err("rebuilt_pointer_changed");
        }
        let new = p3_child_fields(item)?;
        if (old.kind, old.vtable) != (new.kind, new.vtable) {
            return Err("rebuilt_type_changed");
        }
        if new.dirty {
            return Err("rebuilt_still_dirty");
        }
        if !old.dirty && old.slot != new.slot {
            return Err("rebuilt_clean_slot_changed");
        }
        if old.dirty {
            let pool = p3_pool(image, new.kind)?;
            let slot = usize::try_from(new.slot).map_err(|_| "rebuilt_negative_slot")?;
            if !mark(new.kind, pool, slot) {
                return Err("rebuilt_slot_outside_layout");
            }
        }
    }
    Ok(())
}

/// In place of `gpupool_record48_rebuild_q(set)`: whether it writes a
/// record is read at entry; then the function, and the record it wrote, by
/// the index it returns (passed back).
pub(crate) extern "system" fn record_rebuilt(set: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize) -> u64 = unsafe { original(RECORD_REBUILD) };
    if !heapfeed::on() {
        return original(set);
    }
    let Some((t, image)) = TABLE.get() else {
        return original(set);
    };
    let r = &t.record_pool;
    // Match the title's rebuild flag at entry, under the same producer lease
    // as the original call and the post-call dirty marks.
    let will_write = || {
        // SAFETY: the set the title passed is alive for this call.
        set != 0 && unsafe { load::<i64>(set + r.rebuild_at) } < 0
    };
    let (writes, result) = if r.pool == P3_RECORD_POOL {
        heapfeed::p3::producing(|tracker| {
            let writes = will_write();
            let before = tracker.filter(|_| writes).map(|tracker| (tracker, p3_snapshot(set, *image)));
            let result = original(set);
            if let Some((tracker, before)) = before {
                let rebuilt = before.map_err(|key| ("snapshot", key)).and_then(|snapshot| {
                    p3_rebuilt_with(set, *image, snapshot, |kind, pool, slot| tracker.mark(kind, pool, slot))
                        .map_err(|key| ("rebuilt", key))
                });
                if let Err((stage, key)) = rebuilt {
                    heapfeed::p3::unknown(stage, key);
                }
            }
            (writes, result)
        })
    } else {
        (will_write(), original(set))
    };
    if writes {
        // SAFETY: the title's global, the pool's descriptor (read only when
        // not 0): its records' base and stride.
        unsafe {
            let pool: usize = global(image + r.pool);
            if pool != 0 {
                let records: usize = load(pool + r.records_at);
                let stride = load::<u32>(pool + r.stride_at) as usize;
                let index = (result & r.index_mask) as usize;
                if records != 0 {
                    heapfeed::written(records + index * stride, r.record, Event::RecordPool);
                }
            }
        }
    }
    result
}

/// In place of `drawpacket_build(item, model, a, b, e)` (the fifth on the
/// stack, passed on there): the function, then the item's 92-byte draw
/// record, which it writes on every path after its write-backs.
pub(crate) extern "system" fn drawpacket_built(item: usize, model: usize, a: u64, b: u64, e: u64) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, u64, u64, u64) -> u64 = unsafe { original(DRAWPACKET_BUILD) };
    if !heapfeed::on() {
        return original(item, model, a, b, e);
    }
    let slices = larp_recomp::frame_lists::slices_of(b as u32);
    let (result, lists) = larp_recomp::frame_lists::building(slices, || original(item, model, a, b, e));
    if item != 0
        && let Some((t, _)) = TABLE.get()
    {
        // SAFETY: the item the title passed; its caller uses it after the
        // call, so it is alive at the return.
        let record: usize = unsafe { load(item + t.draw_record_at) };
        if record != 0 {
            if let Some(taken) = lists {
                let v = &t.view_items;
                unsafe {
                    larp_recomp::frame_lists::separate(
                        (item + v.lod_lists_at) as *mut _, (record + v.record_lists_at) as *mut _,
                        (record + v.record_count_at) as *mut _, taken,
                    );
                }
            }
            heapfeed::written(record, t.draw_record, Event::WriteBack);
        }
    }
    result
}

/// The drawpacket item of `entity` for `view` with sub-item 0, as the
/// title's `pass_entity_view_item_find(entity, view, 0)` finds it; 0 if it
/// has none.
///
/// # Safety
/// `entity` is an entity the title's list for the view names, alive while
/// the view's finish job runs, laid out as `t` says.
unsafe fn view_item(t: &HeapEvents, entity: usize, view: u32) -> usize {
    let v = &t.view_items;
    // SAFETY: by the contract: the entity's count of items and their
    // addresses, each item's key read only when the address is not 0.
    unsafe {
        let count = (load::<u32>(entity + v.item_count_at) as usize).min(v.items_most);
        for i in 0..count {
            let item: usize = load(entity + v.items_at + size_of::<u64>() * i);
            if item == 0 {
                continue;
            }
            let key: u32 = load(item + v.item_key_at);
            if key >> v.view_shift == view && (key >> v.sub_shift) & v.sub_mask == 0 {
                return item;
            }
        }
    }
    0
}

/// The key of `object` in the frame's instance map as the finish job forms
/// it, with the pool index `pool` (the object's own, or another for the
/// test below); `None` when the pool has no descriptor (the job would fault
/// there, it does not turn).
///
/// # Safety
/// `object` is 0 or an object the view's list names, laid out as `v` says,
/// in an image at `image`.
unsafe fn instance_key(v: &ViewItems, image: usize, object: usize, pool: usize) -> Option<u32> {
    if object == 0 {
        return Some(0x1FFFF);
    }
    // SAFETY: by the contract: the pools' table is the title's, each
    // descriptor's fields read only when it is not 0.
    unsafe {
        let descriptor: usize = global(image + v.pools + size_of::<u64>() * (pool & 0x1F));
        if descriptor == 0 {
            return None;
        }
        let base: usize = load(descriptor);
        let stride = load::<u32>(descriptor + v.pool_stride_at) as usize;
        let generations: usize = load(descriptor + v.pool_generations_at);
        if stride == 0 || generations == 0 || object < base {
            return None;
        }
        let index = ((object - base) / stride) as u32 & 0x1FFFF;
        let generation: u32 = load(generations + size_of::<u32>() * index as usize);
        Some(index | (pool as u32 & 0x1F) << 17 | (generation << 5) & 0xFFC0_0000)
    }
}

/// Whether the frame's instance map holds `key`, probed as its inserter
/// probes it (a group with an empty control byte ends the search).
///
/// # Safety
/// The map's globals are the title's, as `v` says, in an image at `image`.
unsafe fn map_holds(v: &ViewItems, image: usize, key: u32) -> bool {
    // SAFETY: by the contract: the map's count and groups, each group read
    // only inside the count.
    unsafe {
        let groups_n = global::<u32>(image + v.map);
        let groups: usize = global(image + v.map + size_of::<u64>());
        if groups_n == 0 || groups == 0 || !groups_n.is_power_of_two() {
            return false;
        }
        let mut h = key ^ key >> 16;
        h = h.wrapping_mul(0x85EB_CA6B);
        h ^= h >> 13;
        h = h.wrapping_mul(0xC2B2_AE35);
        h ^= h >> 16;
        let tag = (h & 0x7F) as u8;
        let mut group = (h >> 7) & (groups_n - 1);
        for _ in 0..groups_n {
            let at = groups + v.map_group * group as usize;
            let mut empty = false;
            for i in 0..16 {
                let control: u8 = load(at + i);
                if control == tag && load::<u32>(at + 16 + 8 * i) == key {
                    return true;
                }
                empty |= control == 0x80;
            }
            if empty {
                return false;
            }
            group = (group + 1) & (groups_n - 1);
        }
        false
    }
}

/// How often the finish job was spared an object its map does not hold.
static UNHELD: AtomicU64 = AtomicU64::new(0);

/// Calls the finish job `original` for `vis`, but first asks the frame's
/// instance map for every object of the view's list as the job will: the
/// job's own probe has no end, so one object the map does not hold keeps it
/// turning and the frame never begins (the stall reporter's "no frame
/// begun", then the title's watchdog). Such entries are left out of the
/// list the job reads (a list of our own, the title's put back at the
/// return), so their objects are not drawn in this view this frame, and
/// each case is told with what the map and the object say. Costs a hash
/// probe per entry; the list is untouched when every object is held.
///
/// # Safety
/// `vis` is the view the title passed to its finish job, at the job's entry.
unsafe fn without_unheld(vis: usize, original: extern "system" fn(usize) -> u64) -> u64 {
    let Some(&(ref t, image)) = TABLE.get() else {
        return original(vis);
    };
    let v = &t.view_items;
    if vis == 0 || v.map == 0 {
        return original(vis);
    }
    // SAFETY: the view the title passed and its list, which only its job
    // reads while it runs; each entry, object and entity as the job reads
    // them; the list's globals written back before the return.
    unsafe {
        let view = load::<i32>(vis + v.view_at);
        if view < 0 {
            return original(vis);
        }
        let list = image + v.lists + v.list_stride * view as usize;
        let count = global::<u32>(list + v.count_at) as usize;
        let entries: usize = global(list + v.entries_at);
        if entries == 0 || count == 0 || count > WALK_GUARD {
            return original(vis);
        }
        let unheld = |i: usize| -> Option<(usize, u32, usize)> {
            let entry = entries + v.entry * i;
            let entity: usize = load(entry + v.entry_entity_at);
            if entity != 0 && load::<u8>(entity + v.skip_at) & v.skip_bit != 0 {
                return None;
            }
            let object: usize = load(entry + v.entry_object_at);
            let pool = if object == 0 { 0 } else { load::<u8>(object + v.pool_at) as usize };
            let key = instance_key(v, image, object, pool)?;
            (!map_holds(v, image, key)).then_some((object, key, pool))
        };
        let Some(first) = (0..count).find(|&i| unheld(i).is_some()) else {
            return original(vis);
        };
        // Eight-byte words, as aligned as the title's entries.
        let words = v.entry / size_of::<u64>();
        let mut kept: Vec<u64> = Vec::with_capacity(count * words);
        let mut left = 0;
        for i in 0..count {
            let entry = entries + v.entry * i;
            if i >= first
                && let Some((object, key, pool)) = unheld(i)
            {
                left += 1;
                let n = UNHELD.fetch_add(1, Ordering::Relaxed);
                if n < 32 || n.is_power_of_two() {
                    let entity: usize = load(entry + v.entry_entity_at);
                    // The test of the bulk inserter, which takes the pool's
                    // index from a 4-bit field: does the map hold the object
                    // under the index's low four bits?
                    let low = instance_key(v, image, object, pool & 0xF).is_some_and(|k| map_holds(v, image, k));
                    tracing::warn!(
                        "view finish: the frame's instance map does not hold the object of entry {i} of view \
                         {view}'s {count} (object {object:#x}, pool {pool}, key {key:#010x}, entity \
                         {entity:#x}, has an item: {}); held under pool {}: {low}; map {} groups, {} entries; \
                         left out so the finish job does not turn for ever (case {})",
                        view_item(t, entity, view as u32) != 0,
                        pool & 0xF,
                        global::<u32>(image + v.map),
                        global::<u32>(image + v.map + 4),
                        n + 1,
                    );
                }
                continue;
            }
            kept.extend_from_slice(std::slice::from_raw_parts(entry as *const u64, words));
        }
        let entries_at = (list + v.entries_at) as *mut usize;
        let count_at = (list + v.count_at) as *mut u32;
        entries_at.write_volatile(kept.as_ptr() as usize);
        count_at.write_volatile((count - left) as u32);
        let result = original(vis);
        entries_at.write_volatile(entries);
        count_at.write_volatile(count as u32);
        result
    }
}

/// In place of `frameheap_view_finish_fill_items(vis)`: the function, then
/// the per-LOD instance lists of the items it filled, final now: the items
/// of the view's CPU-path entities, each list whole (as many entries as the
/// item's draw record says; the function fills a part).
pub(crate) extern "system" fn view_finished(vis: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize) -> u64 = unsafe { original(VIEW_FINISH) };
    // SAFETY: the view the title passed, at the entry of its finish job.
    let result = unsafe { without_unheld(vis, original) };
    if !heapfeed::on() {
        return result;
    }
    let Some((t, image)) = TABLE.get() else {
        return result;
    };
    if vis == 0 {
        return result;
    }
    let v = &t.view_items;
    // SAFETY: the view the title passed, alive at the return (its finish
    // job goes on with it); the view's list of CPU-path instances, which the
    // function has just walked and no other thread changes while the view's
    // job runs; each entity and item as the function read them.
    unsafe {
        let view = load::<i32>(vis + v.view_at);
        if view < 0 {
            return result;
        }
        let list = image + v.lists + v.list_stride * view as usize;
        let count = global::<u32>(list + v.count_at) as usize;
        let entries: usize = global(list + v.entries_at);
        if entries == 0 {
            return result;
        }
        // Consecutive entries of one entity are the rule: its item is told
        // once.
        let (mut last, mut told) = (0, 0);
        for i in 0..count.min(WALK_GUARD) {
            let entity: usize = load(entries + v.entry * i + v.entry_entity_at);
            if entity == 0 || entity == last || load::<u8>(entity + v.skip_at) & v.skip_bit != 0 {
                continue;
            }
            last = entity;
            let item = view_item(t, entity, view as u32);
            if item == 0 || item == told {
                continue;
            }
            told = item;
            let record: usize = load(item + t.draw_record_at);
            if record == 0 {
                continue;
            }
            let bytes = load::<u32>(record + v.record_count_at) as usize * v.list_entry;
            for lod in 0..v.lods {
                let lod_list: usize = load(item + v.lod_lists_at + size_of::<u64>() * lod);
                if lod_list != 0 && bytes != 0 {
                    heapfeed::written(lod_list, bytes, Event::InstanceLists);
                }
            }
        }
        if count > WALK_GUARD {
            seen(WALK_STOPPED, 1);
        }
    }
    result
}

#[cfg(test)]
mod frame_tail_tests {
    use super::*;

    #[test]
    fn frame_heap_ends_live_until_their_buffer_comes_round_again() {
        use crate::hooks::frameheap_take;
        use larp_recomp::frame_tails::{buffer_at, tail_generation, tail_past};
        const BYTES: usize = 4096;
        let build = larp_game::KNOWN_BUILDS[0].canonical_blake3;
        let f = &larp_game::hooks::hooks(build).unwrap().heap_events.as_ref().unwrap().frame_heaps;
        let low = f.buffers;
        let globals = vec![0u64; 0x400].leak();
        let image = (globals.as_mut_ptr() as usize).wrapping_sub(low);
        let put = |at: usize, value: u64, wide: bool| unsafe {
            if wide { ((image + at) as *mut u64).write(value) } else { ((image + at) as *mut u32).write(value as u32) }
        };
        let blocks = vec![0xeeee_eeee_eeee_eeeeu64; 12 * BYTES / 8].leak().as_mut_ptr() as u64;
        let of = |heap: usize, slot: usize| blocks.next_multiple_of(64) + (match heap { 1 => slot, 2 => 2 + slot, 4 => 5, _ => 6 + slot } * (BYTES + 64)) as u64;
        for (heap, count) in [(1, 2), (2, 3), (4, 1), (5, 2)] {
            put(f.counts + 4 * heap, count as u64, false);
            put(f.sizes + 4 * heap, BYTES as u64, false);
            for slot in 0..count {
                put(f.buffers + f.buffer_stride * heap + 8 * slot, of(heap, slot), true);
            }
        }
        let flip = |frame: usize| {
            put(f.base + 8, of(1, frame % 2), true);
            put(f.base + 16, of(2, frame % 3), true);
            unsafe { certify_frame_heaps(f, image) };
        };
        let take = |heap: usize, base: u64, size| {
            let state = AtomicU64::new((BYTES as u64) << 32);
            frameheap_take(&state, size, false, 0, 16, heap, base).unwrap()
        };
        flip(0);
        assert_eq!(take(1, of(1, 1), 20), of(1, 1));
        assert_eq!(tail_generation(of(1, 1), 20), None);
        for frame in 1..8 {
            let (one, two) = (of(1, frame % 2), of(2, frame % 3));
            let stale = tail_generation(two, 24);
            flip(frame);
            assert_eq!(tail_generation(two, 24), None, "{stale:?}");
            assert_eq!((take(1, one, 20), take(2, two, 24)), (one, two));
            let live = [tail_generation(one, 20), tail_generation(two, 24)];
            assert!(live.iter().all(Option::is_some) && live[0] != live[1]);
            if frame > 1 {
                assert!(tail_generation(of(2, (frame - 1) % 3), 24).is_some(), "the last frame's array is still bound");
                assert!(tail_generation(of(1, (frame - 1) % 2), 20).is_some());
            }
            assert_eq!((tail_past(one as usize, 20), tail_past(one as usize, 16), tail_past(one as usize, 36)), (16, 0, 0));
        }
        assert!(buffer_at(of(4, 0)).is_none() && buffer_at(of(5, 0)).is_none());
    }

    #[test]
    fn concurrent_frame_heap_takes_own_their_tails_and_a_full_heap_falls_back_to_the_titles_layout() {
        use crate::hooks::frameheap_take;
        use larp_recomp::frame_tails::{FrameSpan, FrameUse, buffer_at, tail_generation};
        const BYTES: u32 = 1 << 20;
        if std::env::var_os("LARP_TEST_FRAME_TAILS").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap()])
                .env("LARP_TEST_FRAME_TAILS", "1").output().unwrap();
            assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{out:?}");
            return;
        }
        let words = vec![u64::MAX; BYTES as usize / 8 + 8].leak();
        let base = (words.as_mut_ptr() as u64).next_multiple_of(64);
        let start = u64::from(BYTES) << 32;
        let plain = AtomicU64::new(start);
        assert_eq!(frameheap_take(&plain, 40, false, 0, 16, 1, base), Some(base));
        assert_eq!(plain.load(Ordering::Relaxed) as u32, 40);
        larp_recomp::frame_tails::moved_on(&[FrameSpan { base, bytes: BYTES, used: FrameUse::Certified }], &[base]);
        let state = AtomicU64::new(start);
        let mut taken: Vec<(u64, u32)> = std::thread::scope(|scope| {
            let state = &state;
            let jobs: Vec<_> = (0..8u32).map(|job| scope.spawn(move || {
                (0..500u32).map(|n| {
                    let size = 4 * (1 + (job * 7 + n) % 40);
                    let at = frameheap_take(state, size, false, 0, 16, 1, base).unwrap();
                    unsafe { (at as *mut u8).write_bytes(0xd7, size as usize) };
                    (at, size)
                }).collect::<Vec<_>>()
            })).collect();
            jobs.into_iter().flat_map(|job| job.join().unwrap()).collect()
        });
        taken.sort_unstable();
        assert_eq!(taken.len(), 4000);
        for (i, &(at, size)) in taken.iter().enumerate() {
            let end = at + u64::from(size);
            assert!(taken.get(i + 1).is_none_or(|next| end + 16 <= next.0));
            assert!(tail_generation(at, size).is_some());
            assert_eq!(unsafe { (end as *const [u8; 16]).read() }, [0; 16]);
            assert_eq!(tail_generation(at, size + 16), None);
        }

        let top = AtomicU64::new(start);
        let twin = AtomicU64::new(start);
        let reversed = frameheap_take(&top, 40, true, 0, 16, 1, base).unwrap();
        assert_eq!(Some(reversed), frameheap_take(&twin, 40, true, 0, 16, 1, 0).map(|at| at + base));
        assert_eq!(top.load(Ordering::Relaxed), twin.load(Ordering::Relaxed));
        assert_eq!(tail_generation(reversed, 40), None);

        let tight = AtomicU64::new(u64::from(BYTES) << 32 | u64::from(BYTES - 48));
        let last = frameheap_take(&tight, 40, false, 0, 16, 1, base).unwrap();
        assert_eq!((last, tight.load(Ordering::Relaxed) as u32), (base + u64::from(BYTES - 48), BYTES - 8));
        assert_eq!(frameheap_take(&tight, 40, false, 0, 16, 1, base), None);
        assert!(buffer_at(base + 16).is_none());
    }

    #[test]
    fn list_tails_stay_zero_beside_live_neighbours_while_the_card_still_writes_the_last_frames_lists() {
        use crate::hooks::frameheap_take;
        use larp_recomp::frame_lists::{CARD_HEAP, CPU_HEAP, LISTS, building, separate};
        use larp_recomp::frame_tails::tail_generation;
        const BYTES: usize = 1 << 16;
        const TAIL: usize = 16;
        if std::env::var_os("LARP_TEST_FRAME_TAILS").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap()])
                .env("LARP_TEST_FRAME_TAILS", "1").output().unwrap();
            assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{out:?}");
            return;
        }
        let build = larp_game::KNOWN_BUILDS[0].canonical_blake3;
        let t = larp_game::hooks::hooks(build).unwrap().heap_events.as_ref().unwrap();
        let (f, v) = (&t.frame_heaps, &t.view_items);
        assert_eq!(v.lods + 1, LISTS);
        assert_eq!((v.lod_lists_at, v.record_lists_at), (0x28, 0xC));
        let globals = vec![0u64; 0x400].leak();
        let image = (globals.as_mut_ptr() as usize).wrapping_sub(f.buffers);
        let put = |at: usize, value: u64, wide: bool| unsafe {
            if wide { ((image + at) as *mut u64).write(value) } else { ((image + at) as *mut u32).write(value as u32) }
        };
        let title = (vec![0xeeee_eeee_eeee_eeeeu64; 8 * BYTES / 8 + 16].leak().as_mut_ptr() as u64).next_multiple_of(128);
        let of = |heap: usize, slot: usize| title + (match heap { 1 => slot, 2 => 2 + slot, CARD_HEAP => 5, _ => 6 + slot } * BYTES) as u64;
        for (heap, count) in [(1, 2), (2, 3), (CARD_HEAP, 1), (CPU_HEAP, 2)] {
            put(f.counts + 4 * heap, count as u64, false);
            put(f.sizes + 4 * heap, BYTES as u64, false);
            for slot in 0..count {
                put(f.buffers + f.buffer_stride * heap + 8 * slot, of(heap, slot), true);
            }
        }
        let state = |heap: usize| unsafe { &*((image + f.state + 8 * heap) as *const AtomicU64) };
        let flip = |frame: usize, early: bool| {
            for (heap, slots) in [(1, 2), (2, 3), (CARD_HEAP, 1), (CPU_HEAP, 2)] {
                put(f.base + 8 * heap, of(heap, frame % slots), true);
                state(heap).store((BYTES as u64) << 32, Ordering::Relaxed);
            }
            if early {
                assert!(frameheap_take(state(CARD_HEAP), 64, true, 0, 16, CARD_HEAP, of(CARD_HEAP, 0)).is_some());
            }
            unsafe { certify_frame_heaps(f, image) };
        };

        #[derive(Clone, Copy, Debug)]
        struct List { address: u64, slice: usize, slices: usize, pitch: usize }
        let make = |heap: usize, frame: usize, present: u32, count: usize, slices: usize| -> Vec<List> {
            let base = of(heap, if heap == CPU_HEAP { frame % 2 } else { 0 });
            let bytes = count * slices * 4;
            let mut item = [u64::MAX; 0x50 / 8];
            let mut record = [0xdddd_ddddu32; 23];
            let entries = v.record_count_at / 4;
            record[entries] = (count * slices) as u32;
            let ((), taken) = building(slices as u32, || {
                let size = present.count_ones() * bytes as u32;
                let mut at = frameheap_take(state(heap), size, true, 0, 16, heap, base).unwrap();
                for i in 0..LISTS {
                    let there = present >> i & 1 != 0;
                    item[v.lod_lists_at / 8 + i] = if there { at } else { 0 };
                    record[v.record_lists_at / 4 + i] = if there { (at - base) as u32 } else { u32::MAX };
                    at += if there { bytes as u64 } else { 0 };
                }
            });
            if let Some(taken) = taken {
                let lists = (item.as_mut_ptr() as usize + v.lod_lists_at) as *mut _;
                let offsets = (record.as_mut_ptr() as usize + v.record_lists_at) as *mut _;
                assert!(unsafe { separate(lists, offsets, &mut record[entries], taken) });
            }
            let pitch = if slices == 4 { record[entries] as usize } else { count * 4 };
            assert!(item[..5].iter().all(|&word| word == u64::MAX));
            assert!(record[..3].iter().chain(&record[9..]).all(|&word| word == 0xdddd_dddd));
            assert_eq!(record[entries] as usize * 4, if slices == 4 { pitch * 4 } else { count * 4 });
            (0..LISTS).filter(|i| present >> i & 1 != 0).map(|i| {
                assert_eq!(item[5 + i], base + u64::from(record[3 + i]));
                List { address: item[5 + i], slice: count * 4, slices, pitch }
            }).collect()
        };

        let mut card = vec![0xeeu8; 8 * BYTES];
        let at = |address: u64| (address - title) as usize;
        let mut last: Vec<List> = Vec::new();
        let write = |card: &mut [u8], lists: &[List]| for list in lists {
            for slice in 0..list.slices {
                card[at(list.address) + slice * list.pitch..][..list.slice].fill(0xa1);
            }
        };
        let (mut proven, mut unproven) = (0, 0);
        for frame in 0..48usize {
            let (crowded, early) = (frame % 16 == 7, frame % 16 == 12);
            flip(frame, early);
            let mut lists = Vec::new();
            for n in 0..if crowded { 200 } else { 18 } {
                let present = 1 + (n * 7 + frame as u32) % 31;
                let slices = if n % 3 == 0 { 4 } else { 1 };
                let heap = if n % 5 == 4 { CPU_HEAP } else { CARD_HEAP };
                lists.extend(make(heap, frame, present, 1 + (n as usize * 5 + frame) % 11, slices));
            }
            let end = |l: &List| l.address + ((l.slices - 1) * l.pitch + l.slice) as u64;
            let mut spans: Vec<_> = lists.iter().map(|l| (l.address, end(l))).collect();
            spans.sort_unstable();
            assert!(spans.windows(2).all(|pair| pair[0].1 <= pair[1].0), "frame {frame} shares bytes between lists");

            if crowded {
                let card_lists = last.iter().filter(|list| list.address < of(CPU_HEAP, 0));
                for list in card_lists {
                    assert_eq!(tail_generation(end(list) - 4, 4), None, "the spill took the last frame's half");
                }
            }
            let mut tails = Vec::new();
            for list in &lists {
                for slice in 0..list.slices {
                    let from = list.address + (slice * list.pitch) as u64;
                    if tail_generation(from, list.slice as u32).is_some() {
                        let end = at(from) + list.slice;
                        card[end..end + TAIL].fill(0);
                        tails.push(end);
                    }
                }
            }
            write(&mut card, &last);
            write(&mut card, &lists);
            for &end in &tails {
                assert_eq!(card[end..end + TAIL], [0; TAIL], "frame {frame}");
            }
            let whole = tails.len() == lists.iter().map(|list| list.slices).sum::<usize>();
            proven += usize::from(whole);
            unproven += usize::from(!whole);
            assert_eq!(whole, frame != 0 && !matches!(frame % 16, 7 | 8 | 12 | 13), "frame {frame}");
            last = lists;
        }
        assert_eq!((proven, unproven), (35, 13));
    }
}

#[cfg(test)]
mod owner_tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::sync::Mutex as StdMutex;

    #[test]
    fn the_material_bind_slot_is_owned_once_and_recomp_publishes_into_it() {
        static SLOT: AtomicUsize = AtomicUsize::new(0);
        let rva = 0x7e00_8bd0;
        SLOT.store(0x1000, Ordering::Release);
        assert!(larp_recomp::bridge::host_owns(rva, &SLOT));
        assert!(larp_recomp::bridge::host_owns(rva, &SLOT));
        assert!(larp_recomp::bridge::host_claimed(rva));
        assert_eq!(larp_recomp::bridge::host_original(rva), Some(0x1000));
        assert!(!larp_recomp::bridge::recomp_owns(rva));
    }

    static LOG: StdMutex<Vec<&'static str>> = StdMutex::new(Vec::new());
    static BODY_RAN: AtomicBool = AtomicBool::new(false);

    extern "system" fn logged_body(_: usize, _: usize, _: usize) -> u64 {
        LOG.lock().unwrap().push("body");
        BODY_RAN.store(true, Ordering::SeqCst);
        0x5a
    }

    #[test]
    fn the_bind_body_runs_before_the_wait_for_a_setter_in_flight() {
        let material = 0x3_0000_0b70usize;
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let setter = std::thread::spawn(move || {
            let setting = Setting::new(material);
            entered_tx.send(()).unwrap();
            while !BODY_RAN.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
            std::thread::sleep(std::time::Duration::from_millis(30));
            LOG.lock().unwrap().push("setter announced");
            drop(setting);
        });
        entered_rx.recv().unwrap();
        let result = bound_then_waited(material, 0, 0, logged_body);
        LOG.lock().unwrap().push("bind returned");
        setter.join().unwrap();
        assert_eq!(result, 0x5a);
        assert_eq!(*LOG.lock().unwrap(), ["body", "setter announced", "bind returned"]);
    }
}

#[cfg(test)]
mod setter_shard_tests {
    use super::*;

    #[test]
    fn mesh_producer_material_settled_waits_for_the_published_handles_bytes() {
        use larp_recomp::mesh_producer::contract::MeshSink;
        use std::sync::atomic::AtomicBool;

        let material = 0x4_0000_07c0usize;
        let handle = AtomicBool::new(false);
        let finished = AtomicBool::new(false);
        let bytes = AtomicU64::new(0);
        let expected = 0x1234_5678u64;
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let setting = Setting::new(material);
                handle.store(true, Ordering::Release);
                while !finished.load(Ordering::Acquire)
                    && setters(material).waiters.load(Ordering::Relaxed) == 0
                {
                    std::thread::yield_now();
                }
                bytes.store(expected, Ordering::Relaxed);
                drop(setting);
            });
            while !handle.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            let sink = super::super::mesh_producer::HostSink;
            sink.material_settled(material);
            let observed = bytes.load(Ordering::Relaxed);
            finished.store(true, Ordering::Release);
            assert_eq!(observed, expected);
        });
    }

    #[test]
    fn a_setter_marks_only_its_own_shard_and_its_drop_clears_it() {
        let a = 0x1000_0010usize;
        let b = a + 0x10;
        assert!(!std::ptr::eq(setters(a), setters(b)));
        assert!(std::ptr::eq(setters(a), setters(a + (SETTER_SHARDS << 4))));
        assert_eq!(std::mem::align_of::<Setters>(), 64);
        let outer = Setting::new(a);
        let inner = Setting::new(a);
        assert_ne!(setters(a).mask.load(Ordering::SeqCst) & material_bit(a), 0);
        assert_eq!(setters(b).mask.load(Ordering::SeqCst), 0);
        drop(inner);
        assert_ne!(setters(a).mask.load(Ordering::SeqCst) & material_bit(a), 0);
        drop(outer);
        assert_eq!(setters(a).mask.load(Ordering::SeqCst), 0);
        assert!(setters(a).materials.lock().unwrap().is_empty());
    }

    #[test]
    fn a_bind_waits_for_its_materials_setter_and_not_for_another_shards() {
        let a = 0x2000_0040usize;
        let b = a + 0x10;
        let setting = Setting::new(a);
        let started = std::time::Instant::now();
        setters_done(b);
        assert!(started.elapsed() < std::time::Duration::from_secs(1));
        let waiter = std::thread::spawn(move || {
            setters_done(a);
            std::time::Instant::now()
        });
        while setters(a).waiters.load(Ordering::SeqCst) == 0 {
            std::thread::yield_now();
        }
        let released = std::time::Instant::now();
        drop(setting);
        let woke = waiter.join().unwrap();
        assert!(woke >= released);
        assert_eq!(setters(a).waiters.load(Ordering::SeqCst), 0);
    }
}

#[cfg(test)]
mod enqueue_sends_tests {
    use super::*;
    use std::cell::RefCell;

    thread_local! {
        static LOG: RefCell<Vec<(&'static str, Vec<(usize, usize, Event)>)>> = const { RefCell::new(Vec::new()) };
    }

    fn one(address: usize, len: usize, event: Event) {
        LOG.with(|l| l.borrow_mut().push(("one", vec![(address, len, event)])));
    }

    fn all(ranges: &[(usize, usize, Event)]) {
        LOG.with(|l| l.borrow_mut().push(("all", ranges.to_vec())));
    }

    fn taken() -> Vec<(&'static str, Vec<(usize, usize, Event)>)> {
        LOG.with(|l| std::mem::take(&mut *l.borrow_mut()))
    }

    const SENT: [(usize, usize, Event); 4] = [
        (0x1000, 0x400, Event::TransientRelease),
        (0x3000, 0x1000, Event::TransientRetired),
        (0x1000, 0x400, Event::TransientRetired),
        (0x8000, 0x80, Event::TransientRetired),
    ];

    #[test]
    fn unbatched_sends_go_one_by_one_as_they_come() {
        taken();
        let mut sends = Sends::new(false, one, all);
        for (i, &(a, n, e)) in SENT.iter().enumerate() {
            sends.send(a, n, e);
            assert_eq!(taken(), vec![("one", vec![SENT[i]])]);
        }
        sends.finish();
        assert!(taken().is_empty());
    }

    #[test]
    fn batched_sends_go_together_at_finish_in_the_order_they_came() {
        taken();
        let mut sends = Sends::new(true, one, all);
        for &(a, n, e) in &SENT {
            sends.send(a, n, e);
        }
        assert!(taken().is_empty());
        sends.finish();
        assert_eq!(taken(), vec![("all", SENT.to_vec())]);
        Sends::new(true, one, all).finish();
        assert!(taken().is_empty());
    }

    fn pool(base: usize, page: usize, marks: &[usize]) -> Pool {
        Pool { base, page, marks: marks.iter().map(|&m| AtomicUsize::new(m)).collect() }
    }

    #[test]
    fn a_released_page_goes_up_below_its_mark_and_the_mark_clears() {
        let (base, page) = (0x10_0000usize, 0x1000usize);
        let p = pool(base, page, &[base + 0x240, 0, base + page + 0x10_000, base + 3 * page, base + page]);
        assert_eq!(released(Some(&p), base, page), Some((base, 0x240)));
        assert_eq!(p.marks[0].load(Ordering::SeqCst), 0);
        assert_eq!(released(Some(&p), base, page), Some((base, page)));
        assert_eq!(released(Some(&p), base + page, page), Some((base + page, page)));
        assert_eq!(released(Some(&p), base + 2 * page, page), Some((base + 2 * page, page)));
        assert_eq!(p.marks[2].load(Ordering::SeqCst), 0);
        assert_eq!(released(Some(&p), base + 3 * page, page), None);
        assert_eq!(released(Some(&p), base + 4 * page, page), Some((base + 4 * page, page)));
        assert_eq!(released(Some(&p), base + 0x10, page), Some((base + 0x10, page)));
        assert_eq!(released(None, base, page), Some((base, page)));
        assert_eq!(released(Some(&p), 0, page), None);
    }

    #[test]
    fn writeback_timing_defaults_off_and_accepts_case_insensitive_truthy() {
        assert!(!parse_opt_in_env(None));
        for off in ["", "0", "false", "off", "no", "FALSE", "bogus"] {
            assert!(!parse_opt_in_env(Some(off)), "off={off:?}");
        }
        for on in ["1", "true", "on", "yes", " 1 ", "TRUE", "Yes"] {
            assert!(parse_opt_in_env(Some(on)), "on={on:?}");
        }
    }

    #[test]
    fn writeback_timing_formatter_renders_all_four_pools_and_finish() {
        let stats = WritebackTiming::new();
        assert!(stats.format_summary("serial", true).is_none());
        stats.calls.store(2, Ordering::Relaxed);
        stats.total_ns.store(1_900_000, Ordering::Relaxed);
        stats.max_ns.store(1_000_000, Ordering::Relaxed);
        stats.finish_ns.store(40, Ordering::Relaxed);
        stats.finish_max_ns.store(30, Ordering::Relaxed);
        stats.pools[0].record(64 << 10, true, WritebackPath::FastRebar, 10_000);
        stats.pools[1].record(128 << 10, true, WritebackPath::FastRebar, 20_000);
        stats.pools[2].record(0, false, WritebackPath::ZeroLen, 100);
        stats.pools[3].record(16 << 20, true, WritebackPath::FastRebarParallel, 800_000);
        let line = stats.format_summary("fast", true).expect("summary");
        assert!(line.contains("mode=fast calls=2"));
        assert!(line.contains("p0(fh1): avg_kb=64.0"));
        assert!(line.contains("p2(fh3): avg_kb=0.0"));
        assert!(line.contains("p3(gpupool): avg_kb=16384.0"));
        assert!(line.contains("fast_par=1"));
        assert!(line.contains("finish_avg_us="));
    }

    #[test]
    fn writeback_gpu_pools_2678250_preserves_fallback_order() {
        const EXPECT_FAST: &str = "LARP_TEST_EXPECT_WRITEBACK_FAST";
        if let Ok(expected) = std::env::var(EXPECT_FAST) {
            assert_eq!(writeback_fast_on(), expected == "1");
            assert!(!writeback_timing_on());
        } else {
            for (value, inline, expected) in [
                (None, None, "1"),
                (Some("1"), None, "1"),
                (Some("0"), None, "0"),
                (Some("0"), Some("0"), "0"),
                (Some("0"), Some("1"), "1"),
            ] {
                let mut child = std::process::Command::new(std::env::current_exe().unwrap());
                child.args(["--exact", "heap_events::enqueue_sends_tests::writeback_gpu_pools_2678250_preserves_fallback_order"])
                    .env(EXPECT_FAST, expected)
                    .env_remove("LARP_WRITEBACK_TIMING");
                match value {
                    Some(value) => child.env("LARP_WRITEBACK_FAST", value),
                    None => child.env_remove("LARP_WRITEBACK_FAST"),
                };
                match inline {
                    Some(inline) => child.env("LARP_WRITEBACK_INLINE", inline),
                    None => child.env_remove("LARP_WRITEBACK_INLINE"),
                };
                let output = child.output().unwrap();
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(
                    output.status.success() && stdout.contains("1 passed"),
                    "LARP_WRITEBACK_FAST={value:?} LARP_WRITEBACK_INLINE={inline:?}: {stdout}\n{}",
                    String::from_utf8_lossy(&output.stderr),
                );
            }
            return;
        }

        thread_local! {
            static EVENTS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
        }
        unsafe extern "win64" fn mock_wb(ptr: u64, len: u64) {
            EVENTS.with(|e| e.borrow_mut().push(format!("wb:{ptr:#x}:{len:#x}")));
        }
        unsafe extern "win64" fn mock_fin() {
            EVENTS.with(|e| e.borrow_mut().push("finish".into()));
        }
        EVENTS.with(|e| e.borrow_mut().clear());
        let pools = [(0x1000u64, 0x100u64), (0x2000, 0x200), (0x3000, 0), (0x4000, 0x10_0000)];
        unsafe { writeback_gpu_pools_2678250(pools.as_ptr(), pools.len(), mock_wb, mock_fin) };
        let got = EVENTS.with(|e| std::mem::take(&mut *e.borrow_mut()));
        assert_eq!(
            got,
            vec!["wb:0x1000:0x100", "wb:0x2000:0x200", "wb:0x3000:0x0", "wb:0x4000:0x100000", "finish"]
        );
    }

    #[test]
    fn p3_inaccessible_replaced_child_pointer_with_same_array_and_count_falls_back_without_fault() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
        };
        #[repr(C)]
        struct FakeSet {
            _pad: u32,
            count: u32,
            array: usize,
        }
        #[repr(C)]
        struct FakeChild {
            vtable: usize,
            _pad: u64,
            kind: u32,
            slot: i32,
            flags: u8,
        }

        // SAFETY: Allocate a non-null `PAGE_NOACCESS` page to act as an inaccessible
        // replacement child pointer and inaccessible vtable.
        let inaccessible = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_NOACCESS) };
        assert!(!inaccessible.is_null());

        let image = 0x1_4000_0000usize;
        let vtable = [0usize, 0, 0, image + 0x4f3f8c0];
        let child = FakeChild {
            vtable: vtable.as_ptr() as usize,
            _pad: 0,
            kind: 5,
            slot: 2,
            flags: 2, // dirty
        };
        let mut array = [std::ptr::from_ref(&child) as usize];
        let set = FakeSet {
            _pad: 0,
            count: 1,
            array: array.as_ptr() as usize,
        };
        let set_addr = std::ptr::from_ref(&set) as usize;

        // Pre-call snapshot succeeds on the valid child and vtable.
        let snapshot = p3_snapshot(set_addr, image).expect("pre-call snapshot succeeds");

        // Replace `array[0]` with the non-null `PAGE_NOACCESS` pointer while keeping
        // the `array` pointer and `count == 1` unchanged.
        array[0] = inaccessible as usize;

        let mut marked = false;
        let post = p3_rebuilt_with(set_addr, image, snapshot, |_, _, _| {
            marked = true;
            true
        });
        assert_eq!(post, Err("rebuilt_pointer_changed"));
        assert!(!marked, "mismatched child must not mark any slot");

        // Also verify pre-call snapshot handles an inaccessible child or vtable without faulting.
        assert!(matches!(p3_snapshot(set_addr, image), Err("child_fields_read")));
        let bad_vtable_child = FakeChild {
            vtable: inaccessible as usize,
            _pad: 0,
            kind: 5,
            slot: 2,
            flags: 2,
        };
        array[0] = std::ptr::from_ref(&bad_vtable_child) as usize;
        assert_eq!(array[0], std::ptr::from_ref(&bad_vtable_child) as usize);
        assert!(matches!(p3_snapshot(set_addr, image), Err("snapshot_prepare_read")));

        // Trigger the exact unknown-cut fallback marker and verify zero crash.
        heapfeed::p3::unknown("test", "probe_failure");
        assert_ne!(unsafe { VirtualFree(inaccessible, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn p3_scalar_reads_take_exact_widths_and_refuse_short_inaccessible_and_guarded_sources() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualProtect,
        };
        const PAGE: usize = 4096;
        let base = unsafe { VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!base.is_null());
        let at = base as usize;
        let bytes: [u8; 16] = [0x81, 0x92, 0xa3, 0xb4, 0xc5, 0xd6, 0xe7, 0xf8, 0x09, 0x1a, 0x2b, 0x3c, 0x4d, 0x5e, 0x6f, 0x70];
        let tail = at + PAGE - bytes.len();
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), tail as *mut u8, bytes.len());
            ((at + 2 * PAGE) as *mut u8).write_bytes(0x5a, PAGE);
        }
        let mut old = 0;
        assert_ne!(unsafe { VirtualProtect((at + PAGE) as *const _, PAGE, PAGE_NOACCESS, &mut old) }, 0);
        assert_ne!(unsafe { VirtualProtect((at + 2 * PAGE) as *const _, PAGE, PAGE_READWRITE | PAGE_GUARD, &mut old) }, 0);

        assert_eq!(p3_read_u8(tail, 3), Some(0xb4));
        assert_eq!(p3_read_u32(tail, 4), Some(u32::from_ne_bytes([0xc5, 0xd6, 0xe7, 0xf8])));
        assert_eq!(p3_read_usize(tail, 8), Some(usize::from_ne_bytes(bytes[8..16].try_into().unwrap())));

        assert_eq!(p3_read_u32(at + PAGE - 2, 0), None);
        assert_eq!(p3_read_usize(at + PAGE - 4, 0), None);
        assert_eq!(p3_read_usize(tail, 9), None);

        assert_eq!(p3_read_u8(at + PAGE, 0), None);
        assert_eq!(p3_read_u32(at + PAGE, 8), None);
        assert_eq!(p3_read_usize(at + PAGE, 16), None);
        assert_eq!(p3_read_u32(0, 0), None);
        assert_eq!(p3_read_usize(usize::MAX, 1), None);

        let guard = at + 2 * PAGE;
        assert_eq!(p3_read_u8(guard, 0), None);
        assert_eq!(p3_read_u32(guard, 4), None);
        assert_eq!(p3_read_usize(guard, 8), None);
        assert_eq!(guard_protect(guard), PAGE_READWRITE | PAGE_GUARD, "p3 probes must keep PAGE_GUARD");
        assert_ne!(unsafe { VirtualFree(base, 0, MEM_RELEASE) }, 0);
    }

    fn guard_protect(at: usize) -> u32 {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe { VirtualQuery(at as *const _, &mut mbi, std::mem::size_of_val(&mbi)) };
        assert_eq!(got, std::mem::size_of_val(&mbi));
        mbi.Protect
    }
}
