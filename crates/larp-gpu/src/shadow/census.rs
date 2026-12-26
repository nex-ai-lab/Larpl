//! Opt-in lifetime accounting. The same critical section changes LIVE and its
//! partition. Count wrappers, never table rows or references to a shared slab.
use super::{Contents, LIVE, Shadow, Upload};
use crate::bufobj::{Object, Origin};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex};
use std::time::Instant;

const LABELS: [&str; 13] = [
    "uploaded_le48k",
    "uploaded_gap",
    "uploaded_ge64k",
    "ring_le48k",
    "ring_gap",
    "ring_ge64k",
    "owned_pool",
    "taken",
    "taken_rb",
    "fed",
    "cpu_visible",
    "loose",
    "excluded_pieces",
];
const EXCLUDED: usize = 12;

fn bin(len: u64) -> usize {
    if len <= crate::directslab::MAX_SLICE {
        0
    } else if len < 65536 {
        1
    } else {
        2
    }
}

impl Shadow {
    fn bucket(&self) -> usize {
        match &self.contents {
            Contents::Pieces => EXCLUDED,
            _ if self.window => 11,
            Contents::CpuVisible => 10,
            Contents::Fed => 9,
            Contents::Taken(rb) => 7 + usize::from(rb.is_some()),
            Contents::Owned => 6,
            Contents::Uploaded(o) => bin(self.len) + 3 * usize::from(o.origin().ring),
        }
    }

    pub(super) fn rebar(&self) -> bool {
        self.direct().is_some_and(|lease| lease.rebar)
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Totals {
    count: u64,
    raw: u64,
    capacity: u64,
}

impl Totals {
    fn change(&mut self, raw: u64, capacity: u64, add: bool) {
        if add {
            self.count += 1;
            self.raw += raw;
            self.capacity += capacity;
        } else {
            self.count -= 1;
            self.raw -= raw;
            self.capacity -= capacity;
        }
    }
}

impl std::fmt::Display for Totals {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}/{}", self.count, self.raw, self.capacity)
    }
}

#[derive(Default, Clone)]
struct Sample {
    buckets: [Totals; LABELS.len()],
    origins: BTreeMap<(usize, Origin), Totals>,
    rebar: Totals,
    // Overlapping subsets for measuring placement. Never add these to total().
    taken_small: Totals,
    packed_taken: Totals,
    packed_ring: Totals,
    events: [[u64; 2]; 7],
    objects: [u64; 7],
    failed_reads: u64,
    spans: HashMap<u64, (usize, u64, u64)>,
}

impl Sample {
    fn change(
        &mut self,
        bucket: usize,
        raw: u64,
        capacity: u64,
        add: bool,
        origin: Option<Origin>,
        direct: bool,
    ) {
        self.buckets[bucket].change(raw, capacity, add);
        if let Some(origin) = origin {
            let key = (bucket, origin);
            let row = self.origins.entry(key).or_default();
            row.change(raw, capacity, add);
            if row.count == 0 {
                self.origins.remove(&key);
            }
        }
        if direct {
            self.rebar.change(raw, capacity, add);
        }
    }

    fn total(&self) -> Totals {
        self.buckets[..EXCLUDED]
            .iter()
            .fold(Totals::default(), |mut all, b| {
                all.count += b.count;
                all.raw += b.raw;
                all.capacity += b.capacity;
                all
            })
    }

    fn event(&mut self, o: &Object, i: usize, bytes: u64) {
        let bit = 1 << i;
        if o.census_events.fetch_or(bit, Relaxed) & bit == 0 {
            self.objects[i] += 1;
        }
        self.events[i][0] += 1;
        self.events[i][1] += bytes;
    }
}

static STATE: LazyLock<Mutex<Sample>> = LazyLock::new(Mutex::default);

// ReBAR alone never initializes STATE. Full census still samples its own
// counters under the lifetime lock for exact reconciliation with LIVE.
static SLICES: AtomicU64 = AtomicU64::new(0);
static RAW: AtomicU64 = AtomicU64::new(0);
static CAPACITY: AtomicU64 = AtomicU64::new(0);
static FILLS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static SUBSEQUENT_STAGED: AtomicU64 = AtomicU64::new(0);
static PLACEMENT_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn lifetime(s: &Shadow, add: bool) {
    let mut guard =
        crate::perf_flags::shadow_census().then(|| STATE.lock().unwrap_or_else(|e| e.into_inner()));
    if let Some(c) = guard.as_mut() {
        let bucket = s.bucket();
        if bucket == 7 && s.len <= crate::directslab::MAX_SLICE {
            c.taken_small.change(s.len, s.capacity, add);
            if s.direct().is_some() {
                c.packed_taken.change(s.len, s.capacity, add);
            }
        } else if bucket == 3 && s.direct().is_some() {
            c.packed_ring.change(s.len, s.capacity, add);
        }
        c.change(
            bucket,
            s.len,
            s.capacity,
            add,
            s.uploaded_object().map(|o| o.origin()),
            s.rebar(),
        );
        if add {
            let (start, len) = s.span();
            c.spans.insert(s.id, (bucket, start, len));
        } else {
            c.spans.remove(&s.id);
        }
        if !add && s.mutated.load(Relaxed) {
            let [raw, capacity] = &MUTATED[bucket];
            raw.fetch_sub(s.len, Relaxed);
            capacity.fetch_sub(s.capacity, Relaxed);
        }
    } else if s.rebar() {
        if add {
            SLICES.fetch_add(1, Relaxed);
            RAW.fetch_add(s.len, Relaxed);
            CAPACITY.fetch_add(s.capacity, Relaxed);
        } else {
            SLICES.fetch_sub(1, Relaxed);
            RAW.fetch_sub(s.len, Relaxed);
            CAPACITY.fetch_sub(s.capacity, Relaxed);
        }
    }
    if !s.pieces_buffer() {
        if add {
            LIVE[0].fetch_add(1, Relaxed);
            LIVE[1].fetch_add(s.len, Relaxed);
        } else {
            LIVE[0].fetch_sub(1, Relaxed);
            LIVE[1].fetch_sub(s.len, Relaxed);
        }
    }
}

pub(crate) fn class_exit(o: &Object) {
    if crate::perf_flags::shadow_census() {
        STATE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .event(o, 4, o.len as u64);
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn unobserved(o: &Object) {
    if crate::perf_flags::shadow_census() {
        STATE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .event(o, 5, o.len as u64);
    }
}

pub(super) fn staged(s: &Shadow, why: Upload, bytes: u64, dirty: bool) {
    if crate::perf_flags::shadow_census() {
        let mut c = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let event = match why {
            Upload::First => 0,
            Upload::Written => 1,
            Upload::Submit => 3,
            Upload::Readback => return,
        };
        let o = s.uploaded_object().expect("Uploaded publication");
        c.event(o, event, bytes);
        // Dirty is a subset of closes/open submits, one call per batch.
        if dirty {
            c.event(o, 2, bytes);
        }
    }
    if s.rebar() && matches!(why, Upload::Written | Upload::Submit) {
        SUBSEQUENT_STAGED.fetch_add(1, Relaxed);
    }
}

pub(super) fn placement_fallback() {
    PLACEMENT_FALLBACKS.fetch_add(1, Relaxed);
}

pub(super) fn direct(o: &Object, ok: bool) {
    if crate::perf_flags::shadow_census() {
        let mut c = STATE.lock().unwrap_or_else(|e| e.into_inner());
        c.event(o, 0, o.len as u64);
        c.event(o, 6, o.len as u64);
        c.failed_reads += u64::from(!ok);
    } else {
        FILLS.fetch_add(1, Relaxed);
        BYTES.fetch_add(o.len as u64, Relaxed);
        if !ok {
            FAILED.fetch_add(1, Relaxed);
        }
    }
}

fn rebar_line(r: Totals, [fills, bytes]: [u64; 2], failed: u64) -> String {
    // Rounding against standalone 64 KiB allocations. Lightweight counters
    // are sampled independently and can straddle a concurrent create/drop.
    let saved = (r.count * 65536).saturating_sub(r.capacity);
    let mib = crate::hostmem::mib;
    format!(
        "rebar_uploaded_live={} rebar_uploaded_mib={:.6} rebar_uploaded_raw={} rebar_uploaded_capacity={} \
         rebar_uploaded_direct_fills={fills} rebar_uploaded_direct_bytes={bytes} rebar_uploaded_placement_fallbacks={} rebar_uploaded_subsequent_staged={} \
         rebar_uploaded_vram_saved_mib={:.6} rounding_saved_bytes={saved} failed_reads={failed}",
        r.count,
        mib(r.capacity),
        r.raw,
        r.capacity,
        PLACEMENT_FALLBACKS.load(Relaxed),
        SUBSEQUENT_STAGED.load(Relaxed),
        mib(saved),
    )
}

pub(crate) fn report(phase: &str) {
    if !crate::perf_flags::shadow_census() {
        if crate::perf_flags::rebar_uploaded() {
            let r = Totals {
                count: SLICES.load(Relaxed),
                raw: RAW.load(Relaxed),
                capacity: CAPACITY.load(Relaxed),
            };
            let direct = [FILLS.load(Relaxed), BYTES.load(Relaxed)];
            tracing::info!(
                "rebar_uploaded phase={phase} {}",
                rebar_line(r, direct, FAILED.load(Relaxed))
            );
        }
        return;
    }
    // Table -> census is the publication order. Never take a renderer lock
    // with STATE held. A busy table only omits the auxiliary index count.
    let table = super::try_read_for_report(&super::BUFFERS);
    let (sample, live) = {
        let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        (
            guard.clone(),
            [LIVE[0].load(Relaxed), LIVE[1].load(Relaxed)],
        )
    };
    // Only buckets 0..=10 use BUFFERS. Windows and gut have their own
    // registries. A fresh maker not yet stored is also outside this index.
    let indexed = table
        .map(|t| {
            let mut seen = std::collections::HashSet::new();
            let mut published = Totals::default();
            for s in t.map().values().filter_map(|e| e.shadow.as_ref()) {
                if s.bucket() <= 10 && seen.insert(s.id) {
                    published.change(s.len, s.capacity, true);
                }
            }
            let live: u64 = sample.buckets[..=10].iter().map(|b| b.count).sum();
            format!(
                "{published} unindexed_or_retained={}",
                live.saturating_sub(published.count)
            )
        })
        .unwrap_or_else(|| "busy".to_owned());
    let all = sample.total();
    let rows = LABELS
        .iter()
        .zip(sample.buckets)
        .map(|(name, row)| format!("{name}={row}"))
        .collect::<Vec<_>>()
        .join(" ");
    let [
        [fc, fb],
        [cc, cb],
        [dc, db],
        [oc, ob],
        [ec, eb],
        [uc, ub],
        direct,
    ] = sample.events;
    let copies = crate::hostmem::copies_backing();
    tracing::info!(
        "shadow_census phase={phase} count/raw/capacity {rows} total={all} LIVE={}/{} reconciled={} table_unique={indexed} \
         calls/bytes first={fc}/{fb} lock_close={cc}/{cb} dirty_subset={dc}/{db} open_submit={oc}/{ob} class_exit={ec}/{eb} \
         unobserved={uc}/{ub} distinct_objects_in_order_plus_direct={:?} {} copies_backing_card_pc={copies:?} direct_slabs={:?} owned_reserved={} \
         taken_le48k={} packed_taken={} packed_ring={}",
        live[0],
        live[1],
        live == [all.count, all.raw],
        sample.objects,
        rebar_line(sample.rebar, direct, sample.failed_reads),
        crate::directslab::stats(),
        crate::ownedslab::reserved(),
        sample.taken_small,
        sample.packed_taken,
        sample.packed_ring,
    );
    tracing::info!("{}", pack_small_taken_line(phase, &sample));
    tracing::info!("{}", resident_line(phase, &sample));
    if crate::perf_flags::uma_census() {
        for line in uma_lines(phase, crate::frame::current(), &sample.buckets) {
            tracing::info!("{line}");
        }
    }
    if phase == "periodic" {
        return;
    }
    for ((bucket, o), row) in sample.origins {
        tracing::info!(
            "shadow_origin {} wc={} bind={:#x} cpu={} gpu={} raw_flags={:#x} init={} api={} borrowed={} count/raw/capacity={row}",
            LABELS[bucket],
            o.wc,
            o.bind,
            o.mem_flags & 3,
            (o.mem_flags >> 3) & 3,
            o.mem_flags,
            o.initial_data,
            o.by_api,
            o.borrowed
        );
    }
}

pub(crate) struct Meter<const N: usize>([[AtomicU64; 3]; N]);

impl<const N: usize> Meter<N> {
    pub(crate) const fn new() -> Self {
        Self([const { [const { AtomicU64::new(0) }; 3] }; N])
    }

    #[inline]
    pub(crate) fn add(&self, site: usize, calls: u64, bytes: u64, us: u64) {
        let [c, b, u] = &self.0[site];
        c.fetch_add(calls, Relaxed);
        b.fetch_add(bytes, Relaxed);
        u.fetch_add(us, Relaxed);
    }

    #[inline]
    pub(crate) fn timed(&self, site: usize, bytes: u64, started: Option<Instant>) {
        if let Some(started) = started {
            self.add(site, 1, bytes, started.elapsed().as_micros() as u64);
        }
    }

    pub(crate) fn line(&self, names: [&str; N], frames: f64) -> String {
        names
            .iter()
            .zip(&self.0)
            .map(|(name, row)| {
                let [calls, bytes, us] = row.each_ref().map(|n| n.load(Relaxed) as f64 / frames);
                format!("{name}={calls:.2}/{:.1}/{us:.1}", bytes / 1024.0)
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

#[inline]
pub(crate) fn uma_timer() -> Option<Instant> {
    crate::perf_flags::uma_census().then(Instant::now)
}

pub(crate) const PREP_SITES: [&str; 5] = ["step_copy", "step_fill", "shadow_update", "shadow_exact", "ask_ahead"];
pub(crate) const BACK_SITES: [&str; 4] = ["cpu_vis", "tex_rb", "buf_rb", "behind_list"];
pub(crate) const FINALS_SITES: [&str; 6] =
    ["streamed_make", "wcheap_make", "streamed_end", "wcheap_end", "refresh_uploaded", "refresh_skipped"];

static MUTATED: [[AtomicU64; 2]; LABELS.len()] = [const { [const { AtomicU64::new(0) }; 2] }; LABELS.len()];
static STEADY: [AtomicU64; LABELS.len()] = [const { AtomicU64::new(0) }; LABELS.len()];

pub(crate) fn note_mutation(s: &Shadow, bytes: u64) {
    count_mutation(s.bucket(), !s.mutated.swap(true, Relaxed), s.len, s.capacity, bytes);
}

fn count_mutation(bucket: usize, first: bool, len: u64, capacity: u64, bytes: u64) {
    if first {
        MUTATED[bucket][0].fetch_add(len, Relaxed);
        MUTATED[bucket][1].fetch_add(capacity, Relaxed);
    }
    STEADY[bucket].fetch_add(bytes, Relaxed);
}

fn shadows_line(phase: &str, frames: f64, live: &[Totals]) -> String {
    let mib = |bytes: u64| bytes as f64 / f64::from(1 << 20);
    let rows = LABELS
        .iter()
        .zip(live)
        .zip(MUTATED.iter().zip(&STEADY))
        .map(|((name, live), ([raw, capacity], steady))| {
            let (raw, capacity) = (raw.load(Relaxed), capacity.load(Relaxed));
            format!(
                "{name}=once:{:.1}/{:.1},mut:{:.1}/{:.1},steady_kib_f:{:.1}",
                mib(live.raw.saturating_sub(raw)),
                mib(live.capacity.saturating_sub(capacity)),
                mib(raw),
                mib(capacity),
                steady.load(Relaxed) as f64 / 1024.0 / frames,
            )
        })
        .collect::<Vec<_>>()
        .join(" ");
    format!("uma_census_shadows phase={phase} frames={frames} {rows}")
}

fn uma_lines(phase: &str, frame: u64, live: &[Totals]) -> [String; 5] {
    let frames = frame.max(1) as f64;
    [
        shadows_line(phase, frames, live),
        format!("uma_census_watch phase={phase} {}", crate::watch::uma_census_line(frames)),
        format!("uma_census_finals phase={phase} {}", crate::finals::UMA_FINALS.line(FINALS_SITES, frames)),
        format!("uma_census_prep phase={phase} {}", crate::host::UMA_PREP.line(PREP_SITES, frames)),
        format!("uma_census_copyback phase={phase} {}", crate::copyback::UMA_BACK.line(BACK_SITES, frames)),
    ]
}

const PAGE_BYTES: u64 = 4096;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Pages {
    pages: u64,
    resident: u64,
    committed: u64,
}

fn page_residency(ranges: &[(u64, u64)]) -> Pages {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const BATCH: usize = 4096;
    let mut out = Pages::default();
    let mut info: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = Vec::with_capacity(BATCH);
    let ask = |info: &mut Vec<PSAPI_WORKING_SET_EX_INFORMATION>, out: &mut Pages| {
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (info.len() * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        if asked {
            out.resident += info.iter().filter(|e| unsafe { e.VirtualAttributes.Flags } & 1 != 0).count() as u64;
        }
        info.clear();
    };
    for &(first, end) in ranges {
        out.pages += end - first;
        out.committed += committed_bytes(first * PAGE_BYTES, end * PAGE_BYTES) / PAGE_BYTES;
        for page in first..end {
            let mut entry: PSAPI_WORKING_SET_EX_INFORMATION = unsafe { std::mem::zeroed() };
            entry.VirtualAddress = (page * PAGE_BYTES) as usize as *mut _;
            info.push(entry);
            if info.len() == BATCH {
                ask(&mut info, &mut out);
            }
        }
    }
    if !info.is_empty() {
        ask(&mut info, &mut out);
    }
    out
}

fn committed_bytes(start: u64, end: u64) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut total = 0;
    let mut at = start;
    while at < end {
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(at as usize as *const _, &mut m, size_of_val(&m)) } == 0 {
            break;
        }
        let next = (m.BaseAddress as u64).saturating_add(m.RegionSize as u64);
        if next <= at {
            break;
        }
        if m.State == MEM_COMMIT {
            total += next.min(end) - at;
        }
        at = next;
    }
    total
}

fn page_ranges(spans: impl IntoIterator<Item = (u64, u64)>) -> Vec<(u64, u64)> {
    let mut ranges: Vec<(u64, u64)> = spans
        .into_iter()
        .filter(|&(_, len)| len > 0)
        .map(|(start, len)| (start / PAGE_BYTES, start.saturating_add(len).div_ceil(PAGE_BYTES)))
        .collect();
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (first, end) in ranges {
        match merged.last_mut() {
            Some(last) if first <= last.1 => last.1 = last.1.max(end),
            _ => merged.push((first, end)),
        }
    }
    merged
}

fn resident_line(phase: &str, sample: &Sample) -> String {
    let started = std::time::Instant::now();
    let mib = |pages: u64| crate::hostmem::mib(pages * PAGE_BYTES);
    let mut per_bucket: [Vec<(u64, u64)>; LABELS.len()] = Default::default();
    for &(bucket, start, len) in sample.spans.values() {
        per_bucket[bucket].push((start, len));
    }
    let union = page_ranges(per_bucket[..EXCLUDED].iter().flatten().copied());
    let rows = LABELS
        .iter()
        .zip(&per_bucket)
        .zip(&sample.buckets)
        .map(|((name, spans), totals)| {
            let p = page_residency(&page_ranges(spans.iter().copied()));
            format!(
                "{name}={:.3}/{:.3}/{:.3}/{:.3}",
                crate::hostmem::mib(totals.raw),
                mib(p.resident),
                mib(p.committed),
                mib(p.pages)
            )
        })
        .collect::<Vec<_>>()
        .join(" ");
    let all = page_residency(&union);
    format!(
        "shadow_resident_census: phase={phase} fields=logical_mib/resident_ram_mib/committed_ram_mib/unique_va_mib {rows} \
         total_logical_mib={:.3} total_unique_va_mib={:.3} total_unique_resident_mib={:.3} total_unique_committed_mib={:.3} \
         wrappers={} ranges={} sample_ms={:.3}",
        crate::hostmem::mib(sample.total().raw),
        mib(all.pages),
        mib(all.resident),
        mib(all.committed),
        sample.spans.len(),
        union.len(),
        started.elapsed().as_secs_f64() * 1e3,
    )
}

fn pack_small_taken_line(phase: &str, sample: &Sample) -> String {
    let saved = |t: Totals| (t.count * 65536).saturating_sub(t.capacity);
    let mib = crate::hostmem::mib;
    format!(
        "pack_small_taken: phase={phase} LARP_PACK_SMALL_TAKEN={} packed_taken_live={} packed_taken_capacity_mib={:.3} \
         packed_taken_saved_mib={:.3} packed_ring_live={} packed_ring_saved_mib={:.3} taken_le48k_live={}",
        u8::from(crate::perf_flags::pack_small_taken()),
        sample.packed_taken.count,
        mib(sample.packed_taken.capacity),
        mib(saved(sample.packed_taken)),
        sample.packed_ring.count,
        mib(saved(sample.packed_ring)),
        sample.taken_small.count,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bufobj::{Heap, Object};
    use crate::shadow::*;
    use std::sync::Arc;

    fn snapshot() -> Sample {
        let sample = STATE.lock().unwrap().clone();
        let total = sample.total();
        assert_eq!([total.count, total.raw], live_counts());
        sample
    }

    fn binding(s: &Shadow, offset: u64, capacity: u64) {
        let (start, len) = s.span();
        // SAFETY: the shadow retains its resource throughout the check.
        let gpu = unsafe { s.buffer.GetGPUVirtualAddress() };
        assert_eq!(s.capacity, capacity);
        assert_eq!(s.gpu(start + len - 1), gpu + offset + len - 1);
        assert_eq!(s.offset_in(start), Some(offset));
        assert_eq!(s.offset_in(start + len), None);
        assert_eq!(s.left(start), len);
        assert_eq!(s.room(start), if s.only_held() { capacity } else { len });
        let (at, lease) = crate::directslab::capture_view_lease(|| s.descriptor_offset(start + 1));
        assert_eq!(at, offset + 1);
        assert_eq!(lease.is_some(), s.direct().is_some());
        if let Some(lease) = lease {
            assert!(Arc::ptr_eq(&lease, s.direct().unwrap()));
        }
    }

    #[test]
    fn committed_upload_exit_and_taken_release_preserve_extents() {
        crate::cardmem::isolated_gpu_test_env(
            concat!(module_path!(), "::committed_upload_exit_and_taken_release_preserve_extents"),
            Some("32768"),
            &[
                ("LARP_SHADOW_CENSUS", Some("1")),
                ("LARP_COPY_SLAB", Some("0")),
                // Make fence completion deterministic instead of deferring COM release to a worker.
                ("LARP_OPT_RELEASE_HELD", Some("0")),
                ("LARP_FED_DIRECT", Some("off")),
                ("LARP_REBAR_UPLOADED", Some("0")),
                ("LARP_BUFOBJ_DIRTY_UPLOAD", Some("0")),
            ],
            || {
                let _host = host().unwrap();
                let baseline = snapshot();
                let data = vec![7u8; 4092];
                let start = data.as_ptr() as u64;
                let o = Object::new(start as usize, data.len(), 8, 1, Heap::WcHeap, false, false, false, true);
                register_object(o.clone());
                let seen = Seen::of(&buffers().map()[&(start, 0)]);
                let end = start + 4092;
                assert_eq!(view_extent(start, 4096, end), 4092);
                assert_eq!(view_extent(start, 4096, end + 1), 4096);
                let uploaded = lookup(start, 4092, end, LooseAsk::Ahead).unwrap();
                assert!(uploaded.uploaded() && matches!(uploaded.owner, Owner::Resource));
                binding(&uploaded, 0, 65536);
                crate::bufobj::lock_opened(&o);
                assert!(matches!(object_submitted(&o), crate::bufobj::Closed::Sent));
                assert!(crate::bufobj::lock_closing(&o));
                assert_eq!(owned_sends(1).len(), 2);
                let flight = crate::host::test_begin_in_flight();
                o.leave(crate::bufobj::Leave::CopyDest);
                assert!(!seen.holds(&buffers().map()[&(start, 0)]));
                let visible = lookup(start, 4092, end, LooseAsk::Ahead).unwrap();
                assert!(matches!(visible.contents, Contents::CpuVisible));
                binding(&visible, 0, 65536);
                let_go_object(&o);
                assert!(peek_existing(start, 1).is_none());
                assert!(crate::regions::take(start as usize, data.len()));
                insert(1, start, 4092, Registered::Taken(false));
                let taken = lookup(start, 4092, end, LooseAsk::Ahead).unwrap();
                assert!(taken.taken() && taken.owned());
                assert!(let_go_taken(start) && !let_go_taken(start));
                assert!(crate::regions::untake(start as usize));
                binding(&taken, 0, 65536);
                assert_eq!(snapshot().total().count, baseline.total().count + 3);
                drop((taken, visible, uploaded));
                assert_eq!(snapshot().total().count, baseline.total().count + 3);
                crate::host::test_finish_in_flight(flight);
                assert_eq!(snapshot().buckets, baseline.buckets);
            },
        );
    }

    #[test]
    fn real_wrappers_reconcile_including_lost_makers_shared_fed_and_exclusions() {
        crate::cardmem::isolated_gpu_test_env(
            concat!(
                module_path!(),
                "::real_wrappers_reconcile_including_lost_makers_shared_fed_and_exclusions"
            ),
            Some("32768"),
            &[
                ("LARP_SHADOW_CENSUS", Some("1")),
                ("LARP_REBAR_UPLOADED", Some("0")),
                ("LARP_FED_DIRECT", Some("0")),
            ],
            || {
                let _host = crate::host::host().expect("D3D12 host");
                assert!(!crate::perf_flags::rebar_uploaded());
                let baseline = snapshot();
                let data = vec![0u8; 13 * 65536];
                let base = data.as_ptr() as usize;
                let mut keep = Vec::new();
                for (i, len) in [49152, 49153, 65536, 4096, 65535, 65536]
                    .into_iter()
                    .enumerate()
                {
                    let o = Object::new(
                        base + i * 65536,
                        len,
                        8,
                        1,
                        Heap::WcHeap,
                        true,
                        false,
                        i >= 3,
                        false,
                    );
                    let (copy, first) = Shadow::uploaded_copy(o.clone(), false).unwrap();
                    assert!(first.is_none());
                    assert_eq!(copy.capacity, 65536);
                    keep.push(Arc::new(copy));
                    lost(Arc::new(Shadow::uploaded_copy(o, false).unwrap().0));
                }
                let at = |n: u64| base as u64 + n * 65536;
                keep.push(Arc::new(Shadow::owned_copy(at(6), 1024, false).unwrap()));
                for n in [7, 8] {
                    assert!(crate::regions::take(at(n) as usize, 1024));
                    if n == 8 {
                        crate::copyback::readbacks::created(at(n) as usize, 1024, false);
                    }
                    keep.push(Arc::new(Shadow::owned_copy(at(n), 1024, false).unwrap()));
                }
                let fed = Arc::new(Shadow::fed_copy(at(9), 65536).unwrap());
                keep.push(fed.clone());
                keep.push(fed);
                keep.push(cpu_visible_copy(at(10), 1024, false).unwrap());
                keep.push(Arc::new(Shadow::owned_copy(at(11), 65536, true).unwrap()));
                let buffer = keep[6].buffer.clone();
                keep.push(Arc::new(Shadow::pieces(buffer, at(12), 65536)));
                let now = snapshot();
                for (i, row) in now.buckets.iter().enumerate() {
                    assert_eq!(row.count, baseline.buckets[i].count + 1, "{}", LABELS[i]);
                    assert_eq!(row.capacity, baseline.buckets[i].capacity + 65536);
                    let spans = |s: &Sample| s.spans.values().filter(|v| v.0 == i).count() as u64;
                    assert_eq!(spans(&now), spans(&baseline) + 1, "{}", LABELS[i]);
                }
                let line = resident_line("test", &now);
                assert!(line.starts_with("shadow_resident_census: phase=test "), "{line}");
                assert!(LABELS.iter().all(|l| line.contains(&format!(" {l}="))), "{line}");
                assert_eq!(now.total().count, baseline.total().count + 12);
                assert_eq!(now.taken_small, Totals { count: 1, raw: 1024, capacity: 65536 });
                assert_eq!(now.packed_taken, Totals::default());
                assert_eq!(now.packed_ring, Totals::default());
                assert_eq!(now.origins.len(), 6);
                assert_eq!(now.rebar, Totals::default());
                drop(keep);
                assert_eq!(snapshot().buckets, baseline.buckets);
                assert!(snapshot().origins.is_empty());
                assert_eq!(snapshot().spans.len(), baseline.spans.len());
            },
        );
    }

    #[test]
    #[ignore = "requires D3D12 GPU_UPLOAD"]
    fn rebar_only_counts_fills_and_staging_without_initializing_census() {
        crate::cardmem::isolated_gpu_test_env(
            concat!(
                module_path!(),
                "::rebar_only_counts_fills_and_staging_without_initializing_census"
            ),
            Some("32768"),
            &[
                ("LARP_REBAR_UPLOADED", Some("1")),
                ("LARP_SHADOW_CENSUS", None),
                ("LARP_BUFOBJ_DIRTY_UPLOAD", Some("0")),
            ],
            || {
                let data = vec![0x55u8; 4096];
                let start = data.as_ptr() as usize;
                let at = start as u64;
                let o = Object::new(
                    start,
                    data.len(),
                    8,
                    1,
                    Heap::WcHeap,
                    false,
                    false,
                    false,
                    true,
                );
                let (loser, unused) = Shadow::uploaded_copy(o.clone(), true).unwrap();
                assert_eq!(SLICES.load(Relaxed), 1);
                drop((loser, unused));
                assert_eq!(SLICES.load(Relaxed), 0);
                register_object(o.clone());
                let copy = lookup(at, 4096, at + 4096, LooseAsk::Ahead).unwrap();
                assert!(copy.rebar());
                assert_eq!(SLICES.load(Relaxed), 1);
                assert_eq!(RAW.load(Relaxed), 4096);
                assert_eq!(CAPACITY.load(Relaxed), 4608);
                assert_eq!(FILLS.load(Relaxed), 1);
                assert_eq!(BYTES.load(Relaxed), 4096);
                assert_eq!(FAILED.load(Relaxed), 0);
                object_written(&o);
                assert_eq!(PLACEMENT_FALLBACKS.load(Relaxed), 0);
                assert_eq!(SUBSEQUENT_STAGED.load(Relaxed), 1);
                assert_eq!(owned_sends(1).len(), 1);
                o.leave(crate::bufobj::Leave::CopyDest);
                report("periodic");
                assert!(LazyLock::get(&STATE).is_none());
            },
        );
    }

    #[test]
    fn staged_small_taken_and_ring_keep_guest_bytes_and_readbacks_separate() {
        crate::cardmem::isolated_gpu_test_env(
            concat!(module_path!(), "::staged_small_taken_and_ring_keep_guest_bytes_and_readbacks_separate"),
            Some("32768"),
            &[
                ("LARP_PACK_SMALL_TAKEN", None),
                ("LARP_FED_DIRECT", Some("auto")),
                ("LARP_REBAR_UPLOADED", None),
                ("LARP_SHADOW_CENSUS", Some("1")),
                ("LARP_BUFOBJ_DIRTY_UPLOAD", Some("0")),
            ],
            || {
                let host = crate::host::host().expect("D3D12 host");
                let native = host.native_gpu_upload();
                let mut data = vec![0x55u8; 5 * 65536];
                let base = data.as_ptr() as usize;
                let at = |n: usize| base + n * 65536;
                let mut keep = Vec::new();
                for n in 0..3 {
                    assert!(crate::regions::take(at(n), 1024));
                    if n == 2 {
                        crate::copyback::readbacks::created(at(n), 1024, false);
                    }
                    let s = Shadow::owned_copy(at(n) as u64, 1024, false).unwrap();
                    assert!(s.taken() && s.data.is_null() && !s.rebar());
                    assert_eq!(s.direct().is_some(), native && n != 2);
                    assert_eq!(s.readback().is_some(), n == 2);
                    let offset = s.buffer_offset(at(n) as u64);
                    assert_eq!(offset, if native && n == 1 { crate::directslab::ALIGN } else { 0 });
                    binding(&s, offset, if native && n != 2 { crate::directslab::ALIGN } else { 65536 });
                    assert_eq!(s.host_shape().0, offset + s.capacity);
                    keep.push(s);
                }
                // A subrange of the readback has no exact registry hit.
                assert!(Shadow::owned_copy(at(2) as u64 + 16, 64, false).unwrap().direct().is_none());
                assert!(Shadow::owned_copy(at(0) as u64, 1024, true).unwrap().direct().is_none());
                let ring = |n| Object::new(at(n), 4096, 8, 0x1489, Heap::WcHeap, false, false, true, false);
                let (anchor, first) = Shadow::uploaded_copy(ring(3), false).unwrap();
                assert!(first.is_none());
                let o = ring(4);
                register_object(o.clone());
                let start = o.start as u64;
                let copy = lookup(start, 4096, start + 4096, LooseAsk::Ahead).unwrap();
                assert!(copy.data.is_null() && !copy.rebar());
                assert_eq!(copy.direct().is_some(), native);
                let offset = copy.buffer_offset(start);
                assert_eq!(offset, if native { anchor.capacity } else { 0 });
                binding(&copy, offset, if native { 4608 } else { 65536 });
                let (_, lease) = crate::directslab::capture_view_lease(|| copy.descriptor_gpu(start));
                assert_eq!(lease.is_some(), native);
                copy.flights.lock().unwrap().declare((0, 4096), 1);
                data[4 * 65536 + 8] ^= 0x11;
                object_written(&o);
                object_submitted(&o);
                let sends = owned_sends(1);
                assert_eq!(sends.len(), 3);
                assert!(sends.iter().all(|s| s.dst_at == offset && s.len == 4096 && Arc::ptr_eq(&s.copy, &copy)));
                assert_eq!(&data[4 * 65536 + 7..][..3], &[0x55, 0x44, 0x55]);
                let sample = snapshot();
                assert_eq!(sample.rebar, Totals::default());
                assert_eq!(sample.taken_small.count, 2);
                assert_eq!(sample.packed_taken.count, 2 * u64::from(native));
                assert_eq!(sample.packed_ring.count, 2 * u64::from(native));
                assert_eq!(sample.failed_reads, 0);
                unregister(0, start);
            },
        );
    }

    #[test]
    fn publication_stages_every_later_generation_even_during_a_flight() {
        crate::cardmem::isolated_gpu_test_env(
            concat!(
                module_path!(),
                "::publication_stages_every_later_generation_even_during_a_flight"
            ),
            Some("32768"),
            &[
                ("LARP_REBAR_UPLOADED", Some("1")),
                ("LARP_SHADOW_CENSUS", Some("1")),
                ("LARP_FED_DIRECT", Some("0")),
                ("LARP_BUFOBJ_DIRTY_UPLOAD", Some("0")),
            ],
            || {
                let host = crate::host::host().expect("D3D12 host");
                let mut data = vec![0x55u8; 4096];
                let start = data.as_ptr() as usize;
                let at = start as u64;
                let o = Object::new(
                    start,
                    data.len(),
                    8,
                    0x1680,
                    Heap::WcHeap,
                    false,
                    false,
                    false,
                    true,
                );
                register_object(o.clone());
                let copy = lookup(at, 4096, at + 4096, LooseAsk::Ahead).unwrap();
                assert!(copy.data.is_null());
                assert!(copy.uploaded());
                assert_eq!(copy.rebar(), host.native_gpu_upload());
                let initial = owned_sends(1);
                assert_eq!(initial.len(), usize::from(!copy.rebar()));
                assert_eq!(snapshot().events[0], [1, 4096]);
                assert_eq!(snapshot().events[6][0], u64::from(copy.rebar()));
                assert_eq!(snapshot().failed_reads, 0);
                assert!(data.iter().all(|&b| b == 0x55));
                copy.flights.lock().unwrap().declare((0, 4096), 1);
                data.fill(0x66);
                object_written(&o);
                object_submitted(&o);
                let later = owned_sends(2);
                assert_eq!(later.len(), 2);
                assert!(later.iter().all(|s| s.len == 4096
                    && s.dst_at == copy.buffer_offset(at)
                    && Arc::ptr_eq(&s.copy, &copy)));
                assert_eq!(snapshot().events[1], [1, 4096]);
                assert_eq!(snapshot().events[3], [1, 4096]);
                assert_eq!(PLACEMENT_FALLBACKS.load(Relaxed), u64::from(!copy.rebar()));
                assert_eq!(SUBSEQUENT_STAGED.load(Relaxed), 2 * u64::from(copy.rebar()));
                #[cfg(not(feature = "diagnostics"))]
                {
                    stage(&copy, Upload::Written, 72, Some(&[(32, 56), (80, 128)]));
                    let spans = owned_sends(3);
                    assert_eq!(spans.len(), 2);
                    assert_eq!(spans[1].dst_at, copy.buffer_offset(at) + 80);
                    assert_eq!(snapshot().events[2], [1, 72]);
                    assert_eq!(snapshot().events[1], [2, 4168]);
                    assert_eq!(snapshot().objects[1], 1);
                    assert_eq!(SUBSEQUENT_STAGED.load(Relaxed), 3 * u64::from(copy.rebar()));
                }
                o.leave(crate::bufobj::Leave::CopyDest);
                o.leave(crate::bufobj::Leave::ShaderWrites);
                assert_eq!(snapshot().events[4], [1, 4096]);
                assert!(!lookup(at, 4096, at + 4096, LooseAsk::Ahead).unwrap().uploaded());
                unregister(0, at);
                assert_eq!(snapshot().buckets[0].count, 1, "retained list references");
            },
        );
    }

    fn fields(line: &str, key: &str) -> Vec<f64> {
        let at = line.find(&format!(" {key}=")).unwrap_or_else(|| panic!("{key} in {line}"));
        line[at + key.len() + 2..]
            .split(' ')
            .next()
            .unwrap()
            .split('/')
            .map(|v| v.parse().unwrap())
            .collect()
    }

    #[test]
    fn page_ranges_merge_overlapping_and_adjacent_spans_and_drop_empty_ones() {
        assert_eq!(
            page_ranges([(0x1000, 0x10), (0x1008, 0x2000), (0x5000, 0), (0x3fff, 2), (0x10000, 0x1000)]),
            vec![(1, 5), (16, 17)]
        );
        assert_eq!(page_ranges([(0x1000, 0x1000), (0, 0x1000)]), vec![(0, 2)]);
        assert_eq!(page_ranges([(0x2fff, 1)]), vec![(2, 3)]);
        assert!(page_ranges([]).is_empty());
    }

    #[test]
    fn resident_census_counts_each_page_once_per_bucket_and_once_in_the_total() {
        let data = vec![1u8; 8 * 4096];
        let start = data.as_ptr() as u64;
        let len = data.len() as u64;
        let mut sample = Sample::default();
        sample.spans.insert(1, (7, start, len));
        sample.spans.insert(2, (7, start + 4096, 4096));
        sample.spans.insert(3, (9, start, len));
        sample.spans.insert(4, (EXCLUDED, start, len));
        sample.buckets[7].change(len, 65536, true);
        sample.buckets[7].change(4096, 65536, true);
        sample.buckets[9].change(len, 65536, true);
        let line = resident_line("test", &sample);
        let pages = page_ranges([(start, len)]);
        let unique = crate::hostmem::mib((pages[0].1 - pages[0].0) * PAGE_BYTES);
        let close = |a: f64, b: f64| (a - b).abs() < 1e-3;
        let taken = fields(&line, "taken");
        assert!(close(taken[0], crate::hostmem::mib(len + 4096)), "{line}");
        for row in [taken.clone(), fields(&line, "fed"), fields(&line, "excluded_pieces")] {
            assert!(close(row[3], unique) && close(row[1], unique) && close(row[2], unique), "{line}");
        }
        assert_eq!(fields(&line, "owned_pool"), vec![0.0; 4]);
        for key in ["total_unique_va_mib", "total_unique_resident_mib", "total_unique_committed_mib"] {
            assert!(close(fields(&line, key)[0], unique), "{key}: {line}");
        }
        assert!(line.contains(" wrappers=4 ranges=1 "), "{line}");
    }

    #[test]
    fn uma_census_is_off_by_default_and_arms_the_shadow_census_when_on() {
        if std::env::var_os("LARP_UMA_CENSUS").is_none() {
            assert!(!crate::perf_flags::uma_census());
        }
        crate::perf_flags::with_forced("LARP_UMA_CENSUS", false, || {
            assert!(!crate::perf_flags::uma_census_armed());
            assert!(uma_timer().is_none());
        });
        crate::perf_flags::with_forced("LARP_UMA_CENSUS", true, || {
            assert!(crate::perf_flags::uma_census() && crate::perf_flags::uma_census_armed());
            assert!(crate::perf_flags::shadow_census());
            assert!(uma_timer().is_some());
        });
    }

    #[test]
    fn uma_meter_lines_report_calls_kib_and_microseconds_per_frame() {
        let meter = Meter::<2>::new();
        meter.add(0, 4, 8192, 100);
        meter.timed(1, 2048, None);
        assert_eq!(meter.line(["a", "b"], 2.0), "a=2.00/4.0/50.0 b=0.00/0.0/0.0");
        meter.timed(1, 2048, Some(Instant::now()));
        let line = meter.line(["a", "b"], 2.0);
        assert!(line.starts_with("a=2.00/4.0/50.0 b=0.50/1.0/"), "{line}");
    }

    #[test]
    fn uma_shadows_line_splits_once_from_mutated_and_counts_steady_bytes() {
        let owned = LABELS.iter().position(|&l| l == "owned_pool").unwrap();
        let mib = 1 << 20;
        count_mutation(owned, true, 3 * mib, 4 * mib, 2048);
        count_mutation(owned, false, 3 * mib, 4 * mib, 2048);
        let mut live = [Totals::default(); LABELS.len()];
        live[owned] = Totals { count: 2, raw: 5 * mib, capacity: 8 * mib };
        let line = shadows_line("load", 2.0, &live);
        assert!(line.starts_with("uma_census_shadows phase=load frames=2 "), "{line}");
        assert!(line.contains(" owned_pool=once:2.0/4.0,mut:3.0/4.0,steady_kib_f:2.0"), "{line}");
        assert!(line.contains(" taken=once:0.0/0.0,mut:0.0/0.0,steady_kib_f:0.0"), "{line}");
        assert_eq!(uma_lines("load", 2, &live).map(|l| l.split(' ').next().unwrap().to_owned()), [
            "uma_census_shadows",
            "uma_census_watch",
            "uma_census_finals",
            "uma_census_prep",
            "uma_census_copyback",
        ]);
    }

    #[test]
    fn uma_census_counts_cpu_visible_copies_after_the_first_fill_as_mutation() {
        crate::cardmem::isolated_gpu_test_env(
            concat!(module_path!(), "::uma_census_counts_cpu_visible_copies_after_the_first_fill_as_mutation"),
            Some("32768"),
            &[
                ("LARP_UMA_CENSUS", Some("1")),
                ("LARP_COPY_SLAB", Some("0")),
                ("LARP_OPT_RELEASE_HELD", Some("0")),
                ("LARP_FED_DIRECT", Some("off")),
                ("LARP_REBAR_UPLOADED", Some("0")),
                ("LARP_BUFOBJ_DIRTY_UPLOAD", Some("0")),
            ],
            || {
                let _host = host().unwrap();
                let data = vec![7u8; 8192];
                let start = data.as_ptr() as usize;
                let visible = lookup(start as u64, 8192, (start + 8192) as u64, LooseAsk::Ahead).unwrap();
                assert!(matches!(visible.contents, Contents::CpuVisible));
                let (at, len) = (visible.start as usize, visible.len);
                assert!(at <= start && start + 8192 <= at + len as usize, "{at:#x}+{len}");
                let bucket = visible.bucket();
                let counted = || (MUTATED[bucket][0].load(Relaxed), STEADY[bucket].load(Relaxed));
                let before = counted();
                assert_eq!(visible.copy(start, start + 8192), 8192);
                assert_eq!(counted(), before, "the first fill is not a mutation");
                assert_eq!(visible.copy(start, start + 2048), 2048);
                assert_eq!(counted(), (before.0 + len, before.1 + 2048));
                assert_eq!(visible.copy(start + 2048, start + 8192), 6144);
                assert_eq!(counted(), (before.0 + len, before.1 + 8192), "a shadow's raw size is counted as mutated once");
            },
        );
    }

    #[test]
    fn pack_small_taken_line_reports_flag_live_slices_and_saved_mib() {
        let mut sample = Sample::default();
        sample.packed_taken.change(1024, 4608, true);
        sample.packed_taken.change(512, 4608, true);
        sample.packed_ring.change(4096, 4608, true);
        sample.taken_small.change(1024, 65536, true);
        crate::perf_flags::with_forced("LARP_PACK_SMALL_TAKEN", true, || {
            let line = pack_small_taken_line("load", &sample);
            assert!(line.starts_with("pack_small_taken: phase=load LARP_PACK_SMALL_TAKEN=1 packed_taken_live=2 "), "{line}");
            assert!(line.contains(&format!("packed_taken_saved_mib={:.3} ", crate::hostmem::mib(2 * 65536 - 2 * 4608))), "{line}");
            assert!(line.contains(&format!("packed_ring_live=1 packed_ring_saved_mib={:.3} ", crate::hostmem::mib(65536 - 4608))), "{line}");
            assert!(line.ends_with(" taken_le48k_live=1"), "{line}");
        });
    }

    #[test]
    fn page_residency_counts_touched_committed_and_reserved_pages_without_faulting_them() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let base = unsafe { VirtualAlloc(std::ptr::null(), 32 * PAGE_BYTES as usize, MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        let committed = unsafe { VirtualAlloc(base as *const _, 16 * PAGE_BYTES as usize, MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_eq!(committed, base);
        for page in 0..4 {
            unsafe { ((base + page * PAGE_BYTES) as *mut u8).write_volatile(1) };
        }
        let first = base / PAGE_BYTES;
        assert_eq!(page_residency(&[(first, first + 4)]), Pages { pages: 4, resident: 4, committed: 4 });
        assert_eq!(page_residency(&[(first + 16, first + 32)]), Pages { pages: 16, resident: 0, committed: 0 });
        let all = page_residency(&[(first, first + 2), (first + 2, first + 32)]);
        assert_eq!((all.pages, all.committed), (32, 16));
        assert!((4..=16).contains(&all.resident), "{all:?}");
        let rest = page_residency(&[(first + 4, first + 16)]);
        assert_eq!(rest.resident, all.resident - 4, "querying never faults pages in: {rest:?}");
        assert_ne!(unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) }, 0);
    }
}
