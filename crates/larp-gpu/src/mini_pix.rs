//! On-demand 4-frame zero-overhead "Mini-PIX" GPU Frame Graph & anomaly flight recorder.
//!
//! Idle overhead is a single relaxed `AtomicBool` load (`ACTIVE`) — zero heap allocations,
//! zero threads, zero query heaps until `Ctrl+F12` arms a 4-frame burst.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use crate::burst_diff::json_escape;

pub(crate) const MINI_PIX_FRAMES: u32 = 4;
const MAX_OPS_PER_FRAME: usize = 16_384;
const MAX_CBV_SNAPSHOT_BYTES: usize = 4096;
const MAX_INDIRECT_SNAPSHOT_BYTES: usize = 65_536;
const MAX_STAGED_SNAPSHOT_BYTES: usize = 8 << 20;
pub(crate) const MAX_EMITTED_SNAPSHOT_BYTES: usize = 6 << 20;

/// Single hot-path gate checked via relaxed load everywhere in `draw.rs`, `host.rs`,
/// `barriers.rs`, `descriptor/stage.rs`, and `dlssfg.rs`.
pub(crate) static ACTIVE: AtomicBool = AtomicBool::new(false);

static CURRENT_FRAME_IDX: AtomicU32 = AtomicU32::new(0);
static NEXT_SUB_ORD: AtomicU64 = AtomicU64::new(0);
static SEQ_STORM_THRESHOLD: u64 = 64;
static STAMPS_WAITING: AtomicUsize = AtomicUsize::new(0);
static AUTO_DUMP_STATE: AtomicU8 = AtomicU8::new(0);
static AUTO_DUMP: OnceLock<Option<AutoDumpConfig>> = OnceLock::new();
static AUTO_DUMP_DRAWN: AtomicU64 = AtomicU64::new(0);
static IN_WORLD_SINCE: OnceLock<Instant> = OnceLock::new();

#[inline(always)]
pub(crate) fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn set_active_for_test(active: bool) {
    ACTIVE.store(active, Ordering::Release);
}

#[inline(always)]
pub(crate) fn current_frame_index() -> u32 {
    CURRENT_FRAME_IDX.load(Ordering::Relaxed)
}

/// Dictionary entry describing a PSO and its shader stages / replacement status.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PsoDictEntry {
    pub(crate) hash_128: String,
    pub(crate) vs: Option<String>,
    pub(crate) ps: Option<String>,
    pub(crate) cs: Option<String>,
    pub(crate) ms: Option<String>,
    pub(crate) as_stage: Option<String>,
    pub(crate) replace_hit: bool,
    pub(crate) replace_file: Option<String>,
    pub(crate) shader_class: Option<String>,
    pub(crate) state: &'static str, // "ready" | "compiling" | "failed"
}

/// Dictionary entry describing a title/host GPU resource or shadow copy.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ResDictEntry {
    pub(crate) title_addr: u64,
    pub(crate) kind: &'static str, // "tex" | "buf" | "rtv" | "dsv" | "uav"
    pub(crate) fmt: u32,
    pub(crate) w: u32,
    pub(crate) h: u32,
    pub(crate) mips: u16,
    pub(crate) pool: &'static str,
    pub(crate) resident: bool,
    pub(crate) only_held: bool,
    pub(crate) unwatched: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct FrameRecord {
    pub(crate) f: u32,
    pub(crate) qpc: u64,
    pub(crate) dt_ms: f64,
    pub(crate) render_wh: [u32; 2],
    pub(crate) out_wh: [u32; 2],
    pub(crate) fg_backend: String,
    pub(crate) fg_gen_each: u32,
    pub(crate) fg_active: bool,
    pub(crate) present_slot: Option<u32>,
    pub(crate) seq_start: u64,
    pub(crate) seq_end: u64,
    pub(crate) seq_bumps: u64,
    pub(crate) buf_seq_bumps: u64,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct PassBreakCounts {
    pub(crate) barrier: u32,
    pub(crate) copy: u32,
    pub(crate) targets: u32,
    pub(crate) dispatch: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StampProof {
    Unsent,
    Fence(u64),
}

#[derive(Clone)]
pub(crate) struct StampMeta {
    pub(crate) list_id: u64,
    pub(crate) freq: u64,
    pub(crate) queue: usize,
    pub(crate) recording: Arc<AtomicU64>,
    pub(crate) generation: u64,
    pub(crate) proof: StampProof,
}

impl StampMeta {
    fn proven(&self, finished: u64) -> bool {
        match self.proof {
            StampProof::Unsent => false,
            StampProof::Fence(fence) => finished != u64::MAX && finished >= fence,
        }
    }

    fn still_recorded(&self) -> bool {
        self.recording.load(Ordering::SeqCst) == self.generation
    }

    fn sample(&self, finished: u64, read: impl FnOnce() -> Option<(u64, u64)>) -> Option<f64> {
        if self.freq == 0 || !self.proven(finished) || !self.still_recorded() {
            return None;
        }
        let (t0, t1) = read()?;
        (self.still_recorded() && t1 >= t0).then(|| (t1 - t0) as f64 * 1_000_000.0 / self.freq as f64)
    }
}

const MAX_CROSS_WAITS_PER_FRAME: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QueueCalSample {
    pub(crate) gpu_tick: u64,
    pub(crate) cpu_qpc: u64,
    pub(crate) gpu_freq: u64,
    pub(crate) qpc_freq: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CrossWaitEvent {
    pub(crate) waiter_fence: u64,
    pub(crate) peer_fence: u64,
    pub(crate) edge: &'static str,
}

pub(crate) fn gpu_tick_to_qpc_ns(gpu_tick: u64, cal: QueueCalSample) -> Option<i64> {
    if cal.gpu_freq == 0 || cal.qpc_freq == 0 {
        return None;
    }
    let base_qpc_ns = (cal.cpu_qpc as i128) * 1_000_000_000 / (cal.qpc_freq as i128);
    let delta_gpu = (gpu_tick as i128) - (cal.gpu_tick as i128);
    let delta_ns = delta_gpu * 1_000_000_000 / (cal.gpu_freq as i128);
    Some((base_qpc_ns + delta_ns) as i64)
}

pub(crate) fn cal_drift_ms(before: QueueCalSample, after: QueueCalSample) -> f64 {
    let (Some(pred), Some(actual)) = (
        gpu_tick_to_qpc_ns(after.gpu_tick, before),
        gpu_tick_to_qpc_ns(after.gpu_tick, after),
    ) else {
        return 0.0;
    };
    (actual - pred).unsigned_abs() as f64 / 1_000_000.0
}

pub(crate) fn merge_intervals(mut intervals: Vec<(i64, i64)>) -> Vec<(i64, i64)> {
    intervals.retain(|&(s, e)| e > s);
    intervals.sort_unstable_by_key(|&(s, _)| s);
    let mut out: Vec<(i64, i64)> = Vec::with_capacity(intervals.len());
    for (s, e) in intervals {
        if let Some(last) = out.last_mut()
            && s <= last.1
        {
            if e > last.1 {
                last.1 = e;
            }
        } else {
            out.push((s, e));
        }
    }
    out
}

pub(crate) fn compute_overlap_ms(gfx: &[(i64, i64)], cmp: &[(i64, i64)]) -> f64 {
    let mg = merge_intervals(gfx.to_vec());
    let mc = merge_intervals(cmp.to_vec());
    let (mut i, mut j) = (0usize, 0usize);
    let mut overlap_ns: i128 = 0;
    while i < mg.len() && j < mc.len() {
        let s = mg[i].0.max(mc[j].0);
        let e = mg[i].1.min(mc[j].1);
        if e > s {
            overlap_ns += (e - s) as i128;
        }
        if mg[i].1 < mc[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    overlap_ns as f64 / 1_000_000.0
}

#[derive(Clone, Debug, Default)]
pub(crate) struct FrameOverlapStats {
    pub(crate) compute_sent: u64,
    pub(crate) compute_beside: u64,
    pub(crate) direct_sent: u64,
    pub(crate) direct_beside: u64,
    pub(crate) gfx_waits_on_compute: Vec<CrossWaitEvent>,
    pub(crate) compute_waits_on_gfx: Vec<CrossWaitEvent>,
    pub(crate) gfx_waits_dropped: u64,
    pub(crate) compute_waits_dropped: u64,
}

fn push_wait_event(list: &mut Vec<CrossWaitEvent>, dropped: &mut u64, ev: CrossWaitEvent) {
    if list.len() < MAX_CROSS_WAITS_PER_FRAME {
        list.push(ev);
    } else {
        *dropped += 1;
    }
}

fn sample_queue_cal(queue: usize) -> Option<QueueCalSample> {
    let (gpu_tick, cpu_qpc, gpu_freq) = crate::host::capture_queue_calibration(queue)?;
    let qpc_freq = crate::host::capture_qpc_freq();
    Some(QueueCalSample { gpu_tick, cpu_qpc, gpu_freq, qpc_freq })
}

fn mark_sent(stamp: &mut StampMeta, list_id: u64, queue: usize, fence: u64, frequency: u64) -> bool {
    if stamp.list_id != list_id || stamp.proof != StampProof::Unsent {
        return false;
    }
    stamp.queue = queue;
    stamp.freq = frequency;
    stamp.proof = StampProof::Fence(fence);
    true
}

/// Lazy GPU timestamp query attached to a closed `HostList` during an armed burst.
pub(crate) struct PendingGpuStamp {
    pub(crate) readback: ID3D12Resource,
    pub(crate) meta: StampMeta,
}

// SAFETY: `ID3D12Resource` COM interface pointer is thread-safe for refcount/Map after fence completion.
unsafe impl Send for PendingGpuStamp {}

#[derive(Clone, Debug)]
pub(crate) struct SubRecord {
    pub(crate) f: u32,
    pub(crate) sub_ord: u64,
    pub(crate) queue: &'static str,
    pub(crate) q: u8,
    pub(crate) fence: u64,
    pub(crate) list_id: u64,
    pub(crate) open_to_close_us: u64,
    pub(crate) dispatch_host_us: u64,
    pub(crate) gpu_us: Option<f64>,
    pub(crate) raw_t0: Option<u64>,
    pub(crate) raw_t1: Option<u64>,
    pub(crate) qpc_start_ns: Option<i64>,
    pub(crate) qpc_end_ns: Option<i64>,
    pub(crate) draws: u32,
    pub(crate) dispatches: u32,
    pub(crate) indirects: u32,
    pub(crate) pass_breaks: PassBreakCounts,
    pub(crate) refresh_kb: u64,
    pub(crate) refresh_by_who: BTreeMap<String, u32>,
}

#[derive(Clone, Debug)]
pub(crate) enum OpKind {
    Draw {
        k: &'static str, // "di" | "cs" | "dm" | "ei"
        pso: PsoDictEntry,
        grid: [u32; 3],
        rt: Vec<u64>,
        ds: Option<u64>,
        ind_buf: Option<u64>,
        ind_cnt: u32,
        ind_clamped: bool,
        ind_dropped: bool,
        null_slots: Vec<u32>,
        heap_uavs: Vec<u64>,
    },
    Barrier {
        res_addr: u64,
        sb: u32,
        sa: u32,
        ab: u32,
        aa: u32,
        lb: u32,
        la: u32,
        site: &'static str,
        deep: bool,
    },
    Upscaler {
        backend: &'static str,
        render_wh: [u32; 2],
        out_wh: [u32; 2],
        gpu_us: Option<f64>,
    },
    Copy {
        dst_addr: u64,
        src_addr: u64,
        len: u64,
        site: &'static str,
    },
    Refresh {
        copy_id: u64,
        off: u64,
        len: u64,
        who: &'static str,
        only_held: bool,
        unwatched: bool,
        overlapped_writer_sub: Option<u64>,
    },
    Invalidate {
        kind: &'static str, // "placed_mip" | "all_ring"
        addr: u64,
        seq_after: u64,
    },
    FgInputs {
        depth: u64,
        mv: u64,
        hudless: u64,
        reactive: bool,
        depth_use_class_before: u32,
        depth_use_class_after: u32,
    },
}

#[derive(Clone, Debug)]
struct RecordedOp {
    f: u32,
    sub_ord: u64,
    seq_in_sub: u32,
    kind: OpKind,
}

#[derive(Clone, Debug)]
struct StagedSnapshot {
    frame: u32,
    sub_ord: u64,
    pso_hash: String,
    kind: &'static str, // "cbv" | "ind"
    slot: u32,
    title_addr: u64,
    bytes: Vec<u8>,
}

/// Summary of automatically detected anomalies across the 4-frame Mini-PIX capture.
#[derive(Clone, Debug, Default)]
pub(crate) struct MiniPixAnomalies {
    pub(crate) draw_dips: Vec<String>,
    pub(crate) indirect_dips: Vec<String>,
    pub(crate) pso_compiling_drops: Vec<String>,
    pub(crate) null_cbv_flips: Vec<String>,
    pub(crate) refresh_after_cull_overlaps: Vec<String>,
    pub(crate) depth_copy_unrestored: Vec<String>,
    pub(crate) seq_invalidation_storms: Vec<String>,
    pub(crate) max_gpu_passes_top10: Vec<(u32, u64, f64, u64)>, // (frame, sub_ord, gpu_us, open_to_close_us)
    /// PSO hashes or frames implicated in any anomaly (used to filter `gpu/snapshots/`).
    pub(crate) flagged_psos: HashSet<String>,
    pub(crate) flagged_frames: HashSet<u32>,
}

impl MiniPixAnomalies {
    pub(crate) fn any_triggered(&self) -> bool {
        !self.draw_dips.is_empty()
            || !self.indirect_dips.is_empty()
            || !self.pso_compiling_drops.is_empty()
            || !self.null_cbv_flips.is_empty()
            || !self.refresh_after_cull_overlaps.is_empty()
            || !self.depth_copy_unrestored.is_empty()
            || !self.seq_invalidation_storms.is_empty()
    }

    pub(crate) fn summary_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        if !self.draw_dips.is_empty() {
            lines.push(format!("DRAW_DIP: {}", self.draw_dips.iter().take(4).cloned().collect::<Vec<_>>().join("; ")));
        }
        if !self.indirect_dips.is_empty() {
            lines.push(format!("INDIRECT_DIP: {}", self.indirect_dips.iter().take(4).cloned().collect::<Vec<_>>().join("; ")));
        }
        if !self.pso_compiling_drops.is_empty() {
            lines.push(format!("PSO_DROP: {}", self.pso_compiling_drops.iter().take(4).cloned().collect::<Vec<_>>().join("; ")));
        }
        if !self.null_cbv_flips.is_empty() {
            lines.push(format!("NULL_CBV_FLIP: {}", self.null_cbv_flips.iter().take(4).cloned().collect::<Vec<_>>().join("; ")));
        }
        if !self.refresh_after_cull_overlaps.is_empty() {
            lines.push(format!("REFRESH_OVERLAP: {}", self.refresh_after_cull_overlaps.iter().take(4).cloned().collect::<Vec<_>>().join("; ")));
        }
        if !self.depth_copy_unrestored.is_empty() {
            lines.push(format!("DEPTH_COPY_UNRESTORED: {}", self.depth_copy_unrestored.iter().take(4).cloned().collect::<Vec<_>>().join("; ")));
        }
        if !self.seq_invalidation_storms.is_empty() {
            lines.push(format!("SEQ_STORM: {}", self.seq_invalidation_storms.join("; ")));
        }
        lines
    }
}

/// Finalized Mini-PIX bundle payload handed to `bug_bundle.rs`.
pub(crate) struct MiniPixOutput {
    pub(crate) frame_graph_jsonl: String,
    pub(crate) anomalies: MiniPixAnomalies,
    pub(crate) snapshots: Vec<(String, Vec<u8>)>,
    pub(crate) pass_breaks_json: String,
    pub(crate) frames_captured: u32,
}

#[derive(Clone, Copy)]
enum StampTarget {
    Submission(usize),
    Upscaler { sub: usize, op: usize },
}

impl StampTarget {
    fn submission(self) -> usize {
        match self {
            Self::Submission(sub) | Self::Upscaler { sub, .. } => sub,
        }
    }

    fn readback_offset(self) -> usize {
        match self {
            Self::Submission(_) => crate::host::STAMPS as usize * 8,
            Self::Upscaler { .. } => 0,
        }
    }

    fn write(
        self,
        subs: &mut [SubRecord],
        ops: &mut [RecordedOp],
        t0: u64,
        t1: u64,
        us: f64,
        cal: Option<QueueCalSample>,
    ) {
        match self {
            Self::Submission(sub) => {
                let s = &mut subs[sub];
                s.gpu_us = Some(us);
                s.raw_t0 = Some(t0);
                s.raw_t1 = Some(t1);
                if let Some(cal) = cal {
                    s.qpc_start_ns = gpu_tick_to_qpc_ns(t0, cal);
                    s.qpc_end_ns = gpu_tick_to_qpc_ns(t1, cal);
                }
            }
            Self::Upscaler { op, .. } => {
                if let OpKind::Upscaler { gpu_us, .. } = &mut ops[op].kind {
                    *gpu_us = Some(us);
                }
            }
        }
    }
}

struct CapturedStamp {
    target: StampTarget,
    stamp: PendingGpuStamp,
    _lease: Option<Arc<OpStampLease>>,
}

#[derive(Default)]
struct Session {
    done: bool,
    last_present: Option<Instant>,
    frame_seq_start: u64,
    frame_buf_seq_start: u64,
    frames: Vec<FrameRecord>,
    subs: Vec<SubRecord>,
    pending_stamps: Vec<CapturedStamp>,
    ops: Vec<RecordedOp>,
    ops_per_frame: [usize; 4],
    resources: HashMap<u64, ResDictEntry>,
    /// Tracks recent heap-UAV writes `(copy_id -> (frame, sub_ord))` for `Step::Refresh` overlap detection.
    recent_uav_writes: HashMap<u64, (u32, u64)>,
    staged_snapshots: Vec<StagedSnapshot>,
    staged_bytes: usize,
    total_pass_breaks: PassBreakCounts,
    cal_start: [Option<QueueCalSample>; 2],
    cal_end: [Option<QueueCalSample>; 2],
    overlap_stats: [FrameOverlapStats; 4],
}

static SESSION: OnceLock<(Mutex<Session>, Condvar)> = OnceLock::new();

fn session_pair() -> &'static (Mutex<Session>, Condvar) {
    SESSION.get_or_init(|| (Mutex::new(Session::default()), Condvar::new()))
}

struct ListOp {
    kind: OpKind,
    readback: Option<Weak<OpStampLease>>,
}

thread_local! {
    /// Per-thread lock-free op buffer keyed by `list_id`, flushed on `HostList::close()`.
    static TL_LIST_OPS: RefCell<HashMap<u64, Vec<ListOp>>> = RefCell::new(HashMap::new());
}

/// Arms the 4-frame Mini-PIX recorder (called from `bug_bundle::request()`).
#[cold]
#[inline(never)]
pub(crate) fn arm() {
    let (lock, _) = session_pair();
    let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
    *s = Session::default();
    STAMPS_WAITING.store(0, Ordering::Relaxed);
    s.frame_seq_start = crate::descriptor::stage::seq();
    s.frame_buf_seq_start = crate::descriptor::stage::buffer_seq();
    s.last_present = Some(Instant::now());
    s.cal_start = [
        sample_queue_cal(crate::queues::GRAPHICS),
        sample_queue_cal(crate::queues::COMPUTE),
    ];
    CURRENT_FRAME_IDX.store(0, Ordering::Release);
    NEXT_SUB_ORD.store(1, Ordering::Release);
    ACTIVE.store(true, Ordering::Release);
}

/// Disarms Mini-PIX immediately (e.g., watchdog timeout or abort).
#[cold]
#[inline(never)]
pub(crate) fn disarm() {
    ACTIVE.store(false, Ordering::Release);
    let (lock, cv) = session_pair();
    let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
    s.done = true;
    cv.notify_all();
}

/// Records an operation into the current thread's lock-free list buffer.
#[inline]
pub(crate) fn push_list_op(list_id: u64, op: OpKind) {
    push_stamped_op(list_id, op, None);
}

#[inline]
fn push_stamped_op(list_id: u64, kind: OpKind, readback: Option<Weak<OpStampLease>>) {
    if !active() {
        return;
    }
    TL_LIST_OPS.with(|map| {
        let mut map = map.borrow_mut();
        let vec = map.entry(list_id).or_default();
        if vec.len() < 4096 {
            vec.push(ListOp { kind, readback });
        }
    });
}

struct OpStampPair {
    heap: ID3D12QueryHeap,
    readback: ID3D12Resource,
}

struct OpStampLease(Arc<OpStampPair>);

/// Both the recording and capture retain a lease. The slot cannot be reused
/// until the list retires and the sampler reads or discards its result. Each
/// checkout has a unique lease so a stale weak reference cannot read new data.
#[cold]
fn lease_op_stamp() -> Option<Arc<OpStampLease>> {
    static POOL: Mutex<Vec<Arc<OpStampPair>>> = Mutex::new(Vec::new());
    let device = &crate::host::host()?.device;
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    checkout_op_stamp(&mut pool, device)
}

fn checkout_op_stamp(pool: &mut Vec<Arc<OpStampPair>>, device: &ID3D12Device) -> Option<Arc<OpStampLease>> {
    if let Some(pair) = pool.iter().find(|pair| Arc::strong_count(pair) == 1) {
        return Some(Arc::new(OpStampLease(Arc::clone(pair))));
    }
    const MAX_PAIRS: usize = 32;
    if pool.len() >= MAX_PAIRS {
        return None;
    }
    let pair = Arc::new(op_stamp_resources(device)?);
    pool.push(Arc::clone(&pair));
    Some(Arc::new(OpStampLease(pair)))
}

fn op_stamp_resources(device: &ID3D12Device) -> Option<OpStampPair> {
    let mut heap = None;
    let mut readback = None;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 16,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    // SAFETY: the descriptions request a two-timestamp heap and a readback buffer.
    unsafe {
        device.CreateQueryHeap(
            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 },
            &mut heap,
        ).ok()?;
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut readback,
        ).ok()?;
    }
    Some(OpStampPair { heap: heap?, readback: readback? })
}

fn bracket<T>(mut write_timestamp: impl FnMut(u32), record: impl FnOnce() -> T) -> T {
    write_timestamp(0);
    let result = record();
    write_timestamp(1);
    result
}

/// Times the commands issued by an upscaler or sharpener. Call inside the
/// open list's recording scope, after any resource preparation.
#[inline]
pub(crate) fn record_upscaler<T>(
    list: &crate::host::HostList,
    backend: &'static str,
    render_wh: [u32; 2],
    out_wh: [u32; 2],
    record: impl FnOnce() -> T,
) -> T {
    if !active() {
        return record();
    }

    let (result, readback) = if let Some(lease) = lease_op_stamp() {
        list.hold(Box::new(Arc::clone(&lease)));
        let l = list.list();
        let pair = &lease.0;
        let result = bracket(
            |slot| unsafe { l.EndQuery(&pair.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot) },
            record,
        );
        unsafe { l.ResolveQueryData(&pair.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &pair.readback, 0) };
        (result, Some(Arc::downgrade(&lease)))
    } else {
        (record(), None)
    };

    push_stamped_op(list.id(), OpKind::Upscaler { backend, render_wh, out_wh, gpu_us: None }, readback);
    result
}

#[cfg(all(test, feature = "runtime-shader-compiler"))]
pub(crate) fn list_ops_during(list_id: u64, record: impl FnOnce()) -> Vec<OpKind> {
    let before = TL_LIST_OPS.with(|map| map.borrow().get(&list_id).map_or(0, Vec::len));
    ACTIVE.store(true, Ordering::Relaxed);
    record();
    ACTIVE.store(false, Ordering::Relaxed);
    let ops = TL_LIST_OPS.with(|map| map.borrow_mut().remove(&list_id)).unwrap_or_default();
    ops.into_iter().skip(before).map(|op| op.kind).collect()
}

#[cfg(test)]
pub(crate) fn global_barriers_during(record: impl FnOnce()) -> Vec<[u32; 4]> {
    arm();
    record();
    disarm();
    let session = session_pair().0.lock().unwrap_or_else(|e| e.into_inner());
    let global = |op: &RecordedOp| match op.kind {
        OpKind::Barrier { sb, sa, ab, aa, site: "global", .. } => Some([sb, sa, ab, aa]),
        _ => None,
    };
    session.ops.iter().filter_map(global).collect()
}

/// Records a global/off-list event (e.g., `stage::invalidate` / `placed_mip_changed` or `Step::Refresh`).
#[cold]
#[inline(never)]
pub(crate) fn record_global_op(sub_ord: u64, mut op: OpKind) {
    if !active() {
        return;
    }
    let f = current_frame_index();
    if f >= MINI_PIX_FRAMES {
        return;
    }
    let (lock, _) = session_pair();
    let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
    let fi = f as usize;
    if s.ops_per_frame[fi] >= MAX_OPS_PER_FRAME {
        return;
    }
    if let OpKind::Refresh { copy_id, ref mut overlapped_writer_sub, .. } = op {
        if let Some(&(wf, ws)) = s.recent_uav_writes.get(&copy_id)
            && wf == f
        {
            *overlapped_writer_sub = Some(ws);
        }
    }
    let seq_in_sub = s.ops_per_frame[fi] as u32;
    s.ops_per_frame[fi] += 1;
    s.ops.push(RecordedOp { f, sub_ord, seq_in_sub, kind: op });
}

/// Registers resource metadata in the Mini-PIX dictionary (only when `active()`).
#[cold]
#[inline(never)]
pub(crate) fn note_resource(res: ResDictEntry) {
    if !active() {
        return;
    }
    let (lock, _) = session_pair();
    let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
    if s.resources.len() < 16_384 {
        s.resources.entry(res.title_addr).or_insert(res);
    }
}

/// Opportunistically stages a small CBV (<=4 KB) or indirect arg buffer (<=64 KB) slice
/// during an armed burst; only emitted into `gpu/snapshots/` if an anomaly triggers.
#[cold]
#[inline(never)]
pub(crate) fn stage_buffer_snapshot(
    sub_ord: u64,
    pso_hash: String,
    kind: &'static str,
    slot: u32,
    title_addr: u64,
    bytes: &[u8],
) {
    if !active() || bytes.is_empty() {
        return;
    }
    let f = current_frame_index();
    if f >= MINI_PIX_FRAMES {
        return;
    }
    let cap = if kind == "ind" { MAX_INDIRECT_SNAPSHOT_BYTES } else { MAX_CBV_SNAPSHOT_BYTES };
    let slice = &bytes[..bytes.len().min(cap)];
    let (lock, _) = session_pair();
    let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
    if s.staged_bytes + slice.len() > MAX_STAGED_SNAPSHOT_BYTES {
        return;
    }
    s.staged_bytes += slice.len();
    s.staged_snapshots.push(StagedSnapshot {
        frame: f,
        sub_ord,
        pso_hash,
        kind,
        slot,
        title_addr,
        bytes: slice.to_vec(),
    });
}

pub(crate) fn has_ops(list_id: u64) -> bool {
    TL_LIST_OPS.with(|map| map.borrow().contains_key(&list_id))
}

/// Flushes a closed `HostList`'s thread-local operations + metadata + optional lazy GPU timestamp.
#[cold]
#[inline(never)]
pub(crate) fn flush_list(
    list_id: u64,
    queue: &'static str,
    open_to_close_us: u64,
    dispatch_host_us: u64,
    stamp: Option<PendingGpuStamp>,
) -> u64 {
    let ops = TL_LIST_OPS.with(|map| map.borrow_mut().remove(&list_id)).unwrap_or_default();
    if !active() && ops.is_empty() {
        return 0;
    }
    let f = current_frame_index();
    if f >= MINI_PIX_FRAMES {
        return 0;
    }
    let sub_ord = NEXT_SUB_ORD.fetch_add(1, Ordering::Relaxed);
    let mut draws = 0u32;
    let mut dispatches = 0u32;
    let mut indirects = 0u32;
    let mut pass_breaks = PassBreakCounts::default();
    let mut refresh_bytes = 0u64;
    let mut refresh_by_who: BTreeMap<String, u32> = BTreeMap::new();

    let (lock, _) = session_pair();
    let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
    let fi = f as usize;
    let sub_idx = s.subs.len();

    for (idx, ListOp { kind: mut op, readback }) in ops.into_iter().enumerate() {
        match &mut op {
            OpKind::Draw { k, heap_uavs, .. } => {
                match *k {
                    "cs" => {
                        dispatches += 1;
                        pass_breaks.dispatch += 1;
                        for &cid in heap_uavs.iter() {
                            s.recent_uav_writes.insert(cid, (f, sub_ord));
                        }
                    }
                    "ei" => {
                        indirects += 1;
                        for &cid in heap_uavs.iter() {
                            s.recent_uav_writes.insert(cid, (f, sub_ord));
                        }
                    }
                    _ => {
                        draws += 1;
                    }
                }
            }
            OpKind::Barrier { .. } => {
                pass_breaks.barrier += 1;
            }
            OpKind::Copy { .. } => {
                pass_breaks.copy += 1;
            }
            OpKind::Refresh { copy_id, len, who, overlapped_writer_sub, .. } => {
                pass_breaks.copy += 1;
                refresh_bytes += *len;
                *refresh_by_who.entry((*who).to_owned()).or_insert(0) += 1;
                if let Some(&(wf, ws)) = s.recent_uav_writes.get(copy_id)
                    && wf == f
                {
                    *overlapped_writer_sub = Some(ws);
                }
            }
            OpKind::Invalidate { .. } | OpKind::FgInputs { .. } | OpKind::Upscaler { .. } => {}
        }
        if s.ops_per_frame[fi] < MAX_OPS_PER_FRAME {
            s.ops_per_frame[fi] += 1;
            if let Some(readback) = readback.and_then(|readback| readback.upgrade()) {
                let target = StampTarget::Upscaler { sub: sub_idx, op: s.ops.len() };
                let meta = stamp.as_ref().map(|st| st.meta.clone()).unwrap_or_else(|| StampMeta {
                    list_id,
                    freq: 0,
                    queue: crate::queues::GRAPHICS,
                    // The per-op buffer is unique to this recording.
                    recording: Arc::new(AtomicU64::new(0)),
                    generation: 0,
                    proof: StampProof::Unsent,
                });
                let stamp = PendingGpuStamp { readback: readback.0.readback.clone(), meta };
                s.pending_stamps.push(CapturedStamp { target, stamp, _lease: Some(readback) });
                STAMPS_WAITING.fetch_add(1, Ordering::Relaxed);
            }
            s.ops.push(RecordedOp {
                f,
                sub_ord,
                seq_in_sub: idx as u32,
                kind: op,
            });
        }
    }

    s.total_pass_breaks.barrier += pass_breaks.barrier;
    s.total_pass_breaks.copy += pass_breaks.copy;
    s.total_pass_breaks.targets += pass_breaks.targets;
    s.total_pass_breaks.dispatch += pass_breaks.dispatch;

    s.subs.push(SubRecord {
        f,
        sub_ord,
        queue,
        q: if queue == "compute" { 1 } else { 0 },
        fence: 0,
        list_id,
        open_to_close_us,
        dispatch_host_us,
        gpu_us: None,
        raw_t0: None,
        raw_t1: None,
        qpc_start_ns: None,
        qpc_end_ns: None,
        draws,
        dispatches,
        indirects,
        pass_breaks,
        refresh_kb: refresh_bytes / 1024,
        refresh_by_who,
    });
    if let Some(st) = stamp {
        s.pending_stamps.push(CapturedStamp { target: StampTarget::Submission(sub_idx), stamp: st, _lease: None });
        STAMPS_WAITING.fetch_add(1, Ordering::Relaxed);
    }
    sub_ord
}

pub(crate) fn stamps_waiting() -> bool {
    STAMPS_WAITING.load(Ordering::Relaxed) != 0
}

#[cold]
#[inline(never)]
pub(crate) fn stamp_sent(id: u64, fence: crate::host::QueueFence) {
    let (lock, _) = session_pair();
    let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
    let freq = crate::host::capture_timestamp_freq(fence.queue);
    let Session { pending_stamps, subs, .. } = &mut *s;
    for CapturedStamp { target, stamp, .. } in pending_stamps {
        if mark_sent(&mut stamp.meta, id, fence.queue, fence.value, freq) {
            let sub = &mut subs[target.submission()];
            sub.queue = if fence.queue == crate::queues::GRAPHICS { "graphics" } else { "compute" };
            sub.q = fence.queue as u8;
            sub.fence = fence.value;
        }
    }
}

#[cold]
#[inline(never)]
pub(crate) fn record_queue_submit(queue: usize, beside: bool) {
    if !active() {
        return;
    }
    let f = current_frame_index();
    if f >= MINI_PIX_FRAMES {
        return;
    }
    let (lock, _) = session_pair();
    let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
    let st = &mut s.overlap_stats[f as usize];
    if queue == crate::queues::COMPUTE {
        st.compute_sent += 1;
        if beside {
            st.compute_beside += 1;
        }
    } else {
        st.direct_sent += 1;
        if beside {
            st.direct_beside += 1;
        }
    }
}

#[cold]
#[inline(never)]
pub(crate) fn record_cross_wait(queue: usize, waiter_fence: u64, peer_fence: u64, edge: &'static str) {
    if !active() {
        return;
    }
    let f = current_frame_index();
    if f >= MINI_PIX_FRAMES {
        return;
    }
    let (lock, _) = session_pair();
    let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
    let st = &mut s.overlap_stats[f as usize];
    let ev = CrossWaitEvent { waiter_fence, peer_fence, edge };
    if queue == crate::queues::GRAPHICS {
        push_wait_event(&mut st.gfx_waits_on_compute, &mut st.gfx_waits_dropped, ev);
    } else {
        push_wait_event(&mut st.compute_waits_on_gfx, &mut st.compute_waits_dropped, ev);
    }
}

#[inline]
pub(crate) fn list_reopened(list_id: u64) {
    if STAMPS_WAITING.load(Ordering::Relaxed) != 0 {
        take_reopened(list_id);
    }
}

#[cold]
#[inline(never)]
fn take_reopened(list_id: u64) {
    let (lock, _) = session_pair();
    let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
    let mut i = 0;
    while i < s.pending_stamps.len() {
        if s.pending_stamps[i].stamp.meta.list_id != list_id {
            i += 1;
            continue;
        }
        let captured = s.pending_stamps.swap_remove(i);
        STAMPS_WAITING.fetch_sub(1, Ordering::Relaxed);
        let qcal = s.cal_start.get(captured.stamp.meta.queue).copied().flatten();
        let Session { subs, ops, .. } = &mut *s;
        apply_gpu_stamp(subs, ops, &captured, qcal);
    }
}

/// Called once per present at the frame boundary while `active()` is true.
#[cold]
#[inline(never)]
pub(crate) fn on_present(
    qpc: u64,
    render_wh: [u32; 2],
    out_wh: [u32; 2],
    fg_backend: String,
    fg_gen_each: u32,
    fg_active: bool,
    present_slot: Option<u32>,
) {
    if !active() {
        return;
    }
    let (lock, cv) = session_pair();
    let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
    if s.done {
        ACTIVE.store(false, Ordering::Release);
        return;
    }
    let f = CURRENT_FRAME_IDX.load(Ordering::Relaxed);
    let now = Instant::now();
    let dt_ms = s
        .last_present
        .replace(now)
        .map_or(0.0, |prev| now.duration_since(prev).as_secs_f64() * 1000.0);
    let seq_end = crate::descriptor::stage::seq();
    let buf_seq_end = crate::descriptor::stage::buffer_seq();
    let seq_start = s.frame_seq_start;
    let buf_seq_start = s.frame_buf_seq_start;
    s.frame_seq_start = seq_end;
    s.frame_buf_seq_start = buf_seq_end;

    s.frames.push(FrameRecord {
        f,
        qpc,
        dt_ms,
        render_wh,
        out_wh,
        fg_backend,
        fg_gen_each,
        fg_active,
        present_slot,
        seq_start,
        seq_end,
        seq_bumps: seq_end.saturating_sub(seq_start),
        buf_seq_bumps: buf_seq_end.saturating_sub(buf_seq_start),
    });

    let next = f + 1;
    CURRENT_FRAME_IDX.store(next, Ordering::Release);
    if next >= MINI_PIX_FRAMES {
        ACTIVE.store(false, Ordering::Release);
        s.done = true;
        cv.notify_all();
    }
}

/// Waits up to `timeout` for the 4-frame Mini-PIX window to finish, resolves lazy GPU timestamps,
/// runs cross-frame anomaly detection, and serializes `gpu/frame_graph.jsonl` + optional snapshots.
pub(crate) fn wait_and_finalize(
    timeout: Duration,
    burst_flicker_frames: &[usize],
) -> MiniPixOutput {
    let (lock, cv) = session_pair();
    let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
    let deadline = Instant::now() + timeout;
    while !s.done && ACTIVE.load(Ordering::Acquire) {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            ACTIVE.store(false, Ordering::Release);
            s.done = true;
            break;
        }
        let (guard, _) = cv.wait_timeout(s, rem).unwrap_or_else(|e| e.into_inner());
        s = guard;
    }
    let mut taken = std::mem::take(&mut *s);
    STAMPS_WAITING.store(0, Ordering::Relaxed);
    drop(s);
    taken.cal_end = [
        sample_queue_cal(crate::queues::GRAPHICS),
        sample_queue_cal(crate::queues::COMPUTE),
    ];
    let cal_for_resolve = [
        taken.cal_start[0].or(taken.cal_end[0]),
        taken.cal_start[1].or(taken.cal_end[1]),
    ];
    let cal_uncertainty_ms = [0usize, 1usize]
        .into_iter()
        .filter_map(|q| Some(cal_drift_ms(taken.cal_start[q]?, taken.cal_end[q]?)))
        .fold(0.0f64, f64::max);

    let mut subs = taken.subs;
    let mut ops = taken.ops;
    resolve_gpu_stamps(&mut subs, &mut ops, taken.pending_stamps, cal_for_resolve);

    build_output_with_overlap(
        taken.frames,
        subs,
        ops,
        taken.resources,
        taken.staged_snapshots,
        taken.total_pass_breaks,
        burst_flicker_frames,
        &taken.overlap_stats,
        cal_uncertainty_ms,
    )
}

fn resolve_gpu_stamps(
    subs: &mut [SubRecord],
    ops: &mut [RecordedOp],
    pending: Vec<CapturedStamp>,
    cals: [Option<QueueCalSample>; 2],
) {
    if pending.is_empty() {
        return;
    }
    let deadline = Instant::now() + Duration::from_millis(250);
    for captured in pending {
        let stamp = &captured.stamp;
        if let StampProof::Fence(fence) = stamp.meta.proof {
            while crate::host::capture_completed(stamp.meta.queue) < fence && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let qcal = cals.get(stamp.meta.queue).copied().flatten();
        apply_gpu_stamp(subs, ops, &captured, qcal);
    }
}

fn apply_gpu_stamp(
    subs: &mut [SubRecord],
    ops: &mut [RecordedOp],
    captured: &CapturedStamp,
    cal: Option<QueueCalSample>,
) {
    let CapturedStamp { target, stamp, .. } = captured;
    let mut pair = None;
    if let Some(us) = stamp.meta.sample(crate::host::capture_completed(stamp.meta.queue), || {
        pair = read_stamp_pair(&stamp.readback, target.readback_offset());
        pair
    }) && let Some((t0, t1)) = pair
    {
        target.write(subs, ops, t0, t1, us, cal);
    }
}

fn read_stamp_pair(readback: &ID3D12Resource, offset: usize) -> Option<(u64, u64)> {
    let mut data = std::ptr::null_mut();
    let range = D3D12_RANGE { Begin: offset, End: offset + 16 };
    // SAFETY: readback buffer resolved by the finished command list with 2 u64 timestamps.
    unsafe {
        if readback.Map(0, Some(&range), Some(&mut data)).is_ok() {
            let s = std::slice::from_raw_parts(data.cast::<u8>().add(offset).cast::<u64>(), 2);
            let out = (s[0], s[1]);
            readback.Unmap(0, None);
            Some(out)
        } else {
            None
        }
    }
}

#[cfg(test)]
fn build_output(
    frames: Vec<FrameRecord>,
    subs: Vec<SubRecord>,
    ops: Vec<RecordedOp>,
    resources: HashMap<u64, ResDictEntry>,
    staged_snapshots: Vec<StagedSnapshot>,
    total_pass_breaks: PassBreakCounts,
    burst_flicker_frames: &[usize],
) -> MiniPixOutput {
    let empty_stats: [FrameOverlapStats; 4] = Default::default();
    build_output_with_overlap(
        frames,
        subs,
        ops,
        resources,
        staged_snapshots,
        total_pass_breaks,
        burst_flicker_frames,
        &empty_stats,
        0.0,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_output_with_overlap(
    frames: Vec<FrameRecord>,
    subs: Vec<SubRecord>,
    ops: Vec<RecordedOp>,
    resources: HashMap<u64, ResDictEntry>,
    staged_snapshots: Vec<StagedSnapshot>,
    total_pass_breaks: PassBreakCounts,
    burst_flicker_frames: &[usize],
    overlap_stats: &[FrameOverlapStats; 4],
    cal_uncertainty_ms: f64,
) -> MiniPixOutput {
    // 1. Build deduplicated dictionaries for PSOs and resources.
    let mut pso_ids: HashMap<PsoDictEntry, u32> = HashMap::new();
    let mut pso_list: Vec<PsoDictEntry> = Vec::new();
    let mut get_pso_id = |entry: &PsoDictEntry| -> u32 {
        if let Some(&id) = pso_ids.get(entry) {
            return id;
        }
        let id = pso_list.len() as u32;
        pso_list.push(entry.clone());
        pso_ids.insert(entry.clone(), id);
        id
    };

    let mut res_ids: HashMap<u64, u32> = HashMap::new();
    let mut res_list: Vec<ResDictEntry> = Vec::new();
    let mut get_res_id = |addr: u64, kind: &'static str| -> u32 {
        if let Some(&id) = res_ids.get(&addr) {
            return id;
        }
        let id = res_list.len() as u32;
        let entry = resources.get(&addr).cloned().unwrap_or(ResDictEntry {
            title_addr: addr,
            kind,
            fmt: 0,
            w: 0,
            h: 0,
            mips: 0,
            pool: "unknown",
            resident: true,
            only_held: false,
            unwatched: false,
        });
        res_list.push(entry);
        res_ids.insert(addr, id);
        id
    };

    // Pre-populate dictionaries from all ops.
    let mut op_pso_ids: Vec<Option<u32>> = Vec::with_capacity(ops.len());
    for op in &ops {
        match &op.kind {
            OpKind::Draw { pso, rt, ds, ind_buf, .. } => {
                let pid = get_pso_id(pso);
                for &r in rt {
                    let _ = get_res_id(r, "rtv");
                }
                if let Some(d) = *ds {
                    let _ = get_res_id(d, "dsv");
                }
                if let Some(ib) = *ind_buf {
                    let _ = get_res_id(ib, "buf");
                }
                op_pso_ids.push(Some(pid));
            }
            OpKind::Barrier { res_addr, .. } => {
                let _ = get_res_id(*res_addr, "tex");
                op_pso_ids.push(None);
            }
            OpKind::Copy { dst_addr, src_addr, .. } => {
                let _ = get_res_id(*dst_addr, "buf");
                let _ = get_res_id(*src_addr, "buf");
                op_pso_ids.push(None);
            }
            OpKind::FgInputs { depth, mv, hudless, .. } => {
                if *depth != 0 {
                    let _ = get_res_id(*depth, "tex");
                }
                if *mv != 0 {
                    let _ = get_res_id(*mv, "tex");
                }
                if *hudless != 0 {
                    let _ = get_res_id(*hudless, "tex");
                }
                op_pso_ids.push(None);
            }
            _ => op_pso_ids.push(None),
        }
    }

    // 2. Cross-frame anomaly detection (ported from wt-flicker-flight-recorder + Mini-PIX spec).
    let anomalies = detect_anomalies(&frames, &subs, &ops, &op_pso_ids, &pso_list, burst_flicker_frames);

    // 3. Serialize dictionary-compressed JSONL (`gpu/frame_graph.jsonl`).
    let mut jsonl = String::with_capacity(32 * 1024);

    // Line 1: "t":"dict"
    let _ = write!(jsonl, "{{\"t\":\"dict\",\"psos\":[");
    for (id, p) in pso_list.iter().enumerate() {
        if id > 0 {
            jsonl.push(',');
        }
        let _ = write!(
            jsonl,
            "{{\"id\":{id},\"hash_128\":\"{}\"",
            json_escape(&p.hash_128)
        );
        if let Some(v) = &p.vs {
            let _ = write!(jsonl, ",\"vs\":\"{}\"", json_escape(v));
        }
        if let Some(v) = &p.ps {
            let _ = write!(jsonl, ",\"ps\":\"{}\"", json_escape(v));
        }
        if let Some(v) = &p.cs {
            let _ = write!(jsonl, ",\"cs\":\"{}\"", json_escape(v));
        }
        if let Some(v) = &p.ms {
            let _ = write!(jsonl, ",\"ms\":\"{}\"", json_escape(v));
        }
        if let Some(v) = &p.as_stage {
            let _ = write!(jsonl, ",\"as\":\"{}\"", json_escape(v));
        }
        let _ = write!(jsonl, ",\"replace_hit\":{}", p.replace_hit);
        if let Some(f) = &p.replace_file {
            let _ = write!(jsonl, ",\"replace_file\":\"{}\"", json_escape(f));
        }
        if let Some(c) = &p.shader_class {
            let _ = write!(jsonl, ",\"shader_class\":\"{}\"", json_escape(c));
        }
        let _ = write!(jsonl, ",\"state\":\"{}\"}}", p.state);
    }
    let _ = write!(jsonl, "],\"res\":[");
    for (id, r) in res_list.iter().enumerate() {
        if id > 0 {
            jsonl.push(',');
        }
        let _ = write!(
            jsonl,
            "{{\"id\":{id},\"title_addr\":\"0x{:x}\",\"kind\":\"{}\",\"fmt\":{},\"w\":{},\"h\":{},\"mips\":{},\"pool\":\"{}\",\"resident\":{},\"only_held\":{},\"unwatched\":{}}}",
            r.title_addr, r.kind, r.fmt, r.w, r.h, r.mips, r.pool, r.resident, r.only_held, r.unwatched
        );
    }
    let _ = writeln!(jsonl, "]}}");

    // Frame header lines ("t":"frame")
    for fr in &frames {
        let slot_str = fr
            .present_slot
            .map_or_else(|| "null".to_owned(), |s| s.to_string());
        let _ = writeln!(
            jsonl,
            "{{\"t\":\"frame\",\"f\":{},\"qpc\":{},\"dt_ms\":{:.3},\"render_wh\":[{},{}],\"out_wh\":[{},{}],\"fg_backend\":\"{}\",\"fg_gen_each\":{},\"fg_active\":{},\"present_slot\":{slot_str},\"seq_start\":{},\"seq_end\":{},\"seq_bumps\":{},\"buf_seq_bumps\":{}}}",
            fr.f,
            fr.qpc,
            fr.dt_ms,
            fr.render_wh[0],
            fr.render_wh[1],
            fr.out_wh[0],
            fr.out_wh[1],
            json_escape(&fr.fg_backend),
            fr.fg_gen_each,
            fr.fg_active,
            fr.seq_start,
            fr.seq_end,
            fr.seq_bumps,
            fr.buf_seq_bumps,
        );
    }

    let fmt_wait_list = |waits: &[CrossWaitEvent]| -> String {
        let mut out = String::from("[");
        for (i, w) in waits.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"waiter_fence\":{},\"peer_fence\":{},\"edge\":\"{}\"}}",
                w.waiter_fence, w.peer_fence, w.edge
            );
        }
        out.push(']');
        out
    };
    for fr in &frames {
        let fi = (fr.f as usize).min(3);
        let mut gfx_iv = Vec::new();
        let mut cmp_iv = Vec::new();
        for sub in subs.iter().filter(|s| s.f == fr.f) {
            if let (Some(s0), Some(s1)) = (sub.qpc_start_ns, sub.qpc_end_ns) {
                if sub.q == 1 {
                    cmp_iv.push((s0, s1));
                } else {
                    gfx_iv.push((s0, s1));
                }
            }
        }
        let overlap_ms = compute_overlap_ms(&gfx_iv, &cmp_iv);
        let st = &overlap_stats[fi];
        let g_first = st.gfx_waits_on_compute.first().map_or_else(
            || "null".to_owned(),
            |w| format!("{{\"waiter_fence\":{},\"peer_fence\":{},\"fence\":{},\"edge\":\"{}\"}}", w.waiter_fence, w.peer_fence, w.peer_fence, w.edge),
        );
        let c_first = st.compute_waits_on_gfx.first().map_or_else(
            || "null".to_owned(),
            |w| format!("{{\"waiter_fence\":{},\"peer_fence\":{},\"fence\":{},\"edge\":\"{}\"}}", w.waiter_fence, w.peer_fence, w.peer_fence, w.edge),
        );
        let g_waits = fmt_wait_list(&st.gfx_waits_on_compute);
        let c_waits = fmt_wait_list(&st.compute_waits_on_gfx);
        let _ = writeln!(
            jsonl,
            "{{\"t\":\"overlap\",\"f\":{},\"compute_overlap_ms\":{overlap_ms:.4},\"cal_uncertainty_ms\":{cal_uncertainty_ms:.4},\"gfx_intervals\":{},\"cmp_intervals\":{},\"compute_sent\":{},\"compute_beside\":{},\"direct_sent\":{},\"direct_beside\":{},\"gfx_waits_dropped\":{},\"compute_waits_dropped\":{},\"first_gfx_wait_on_compute\":{g_first},\"first_compute_wait_on_gfx\":{c_first},\"gfx_waits_on_compute\":{g_waits},\"compute_waits_on_gfx\":{c_waits}}}",
            fr.f,
            gfx_iv.len(),
            cmp_iv.len(),
            st.compute_sent,
            st.compute_beside,
            st.direct_sent,
            st.direct_beside,
            st.gfx_waits_dropped,
            st.compute_waits_dropped,
        );
        if st.compute_sent > 0 || overlap_ms > 0.0 || !st.gfx_waits_on_compute.is_empty() || !st.compute_waits_on_gfx.is_empty() {
            tracing::info!(
                "mini-pix overlap f={}: compute_overlap_ms={overlap_ms:.4} cal_uncertainty_ms={cal_uncertainty_ms:.4} compute_sent={} compute_beside={} direct_beside={} gfx_waits={} cmp_waits={}",
                fr.f,
                st.compute_sent,
                st.compute_beside,
                st.direct_beside,
                st.gfx_waits_on_compute.len(),
                st.compute_waits_on_gfx.len(),
            );
        }
    }

    // Submission / pass lines ("t":"sub")
    for sub in &subs {
        let gpu_str = sub
            .gpu_us
            .map_or_else(|| "null".to_owned(), |us| format!("{us:.2}"));
        let raw_t0_str = sub.raw_t0.map_or_else(|| "null".to_owned(), |v| v.to_string());
        let raw_t1_str = sub.raw_t1.map_or_else(|| "null".to_owned(), |v| v.to_string());
        let qpc_s_str = sub.qpc_start_ns.map_or_else(|| "null".to_owned(), |v| v.to_string());
        let qpc_e_str = sub.qpc_end_ns.map_or_else(|| "null".to_owned(), |v| v.to_string());
        let _ = write!(
            jsonl,
            "{{\"t\":\"sub\",\"f\":{},\"sub_ord\":{},\"queue\":\"{}\",\"q\":{},\"fence\":{},\"list_id\":{},\"open_to_close_us\":{},\"dispatch_host_us\":{},\"gpu_us\":{gpu_str},\"raw_t0\":{raw_t0_str},\"raw_t1\":{raw_t1_str},\"qpc_start_ns\":{qpc_s_str},\"qpc_end_ns\":{qpc_e_str},\"draws\":{},\"dispatches\":{},\"indirects\":{},\"pass_breaks\":{{\"barrier\":{},\"copy\":{},\"targets\":{},\"dispatch\":{}}},\"refresh_kb\":{},\"refresh_by_who\":{{",
            sub.f,
            sub.sub_ord,
            sub.queue,
            sub.q,
            sub.fence,
            sub.list_id,
            sub.open_to_close_us,
            sub.dispatch_host_us,
            sub.draws,
            sub.dispatches,
            sub.indirects,
            sub.pass_breaks.barrier,
            sub.pass_breaks.copy,
            sub.pass_breaks.targets,
            sub.pass_breaks.dispatch,
            sub.refresh_kb,
        );
        for (i, (who, cnt)) in sub.refresh_by_who.iter().enumerate() {
            if i > 0 {
                jsonl.push(',');
            }
            let _ = write!(jsonl, "\"{}\":{cnt}", json_escape(who));
        }
        let _ = writeln!(jsonl, "}}}}");
    }

    // Compact op stream ("t":"op")
    let mut bg_by_sub: HashMap<u64, u32> = HashMap::new();
    for (idx, op) in ops.iter().enumerate() {
        match &op.kind {
            OpKind::Draw {
                k,
                grid,
                rt,
                ds,
                ind_buf,
                ind_cnt,
                ind_clamped,
                ind_dropped,
                null_slots,
                heap_uavs,
                ..
            } => {
                let pid = op_pso_ids[idx].unwrap_or(0);
                let bg = bg_by_sub.get(&op.sub_ord).copied().unwrap_or(0);
                let _ = write!(
                    jsonl,
                    "{{\"t\":\"op\",\"f\":{},\"s\":{},\"i\":{},\"k\":\"{k}\",\"p\":{pid},\"bg\":{bg},\"g\":[{},{},{}]",
                    op.f, op.sub_ord, op.seq_in_sub, grid[0], grid[1], grid[2]
                );
                if !rt.is_empty() {
                    jsonl.push_str(",\"rt\":[");
                    for (j, r) in rt.iter().enumerate() {
                        if j > 0 {
                            jsonl.push(',');
                        }
                        let _ = write!(jsonl, "{}", res_ids.get(r).copied().unwrap_or(0));
                    }
                    jsonl.push(']');
                }
                if let Some(d) = ds {
                    let _ = write!(jsonl, ",\"ds\":{}", res_ids.get(d).copied().unwrap_or(0));
                }
                if let Some(ib) = ind_buf {
                    let _ = write!(
                        jsonl,
                        ",\"ind_buf\":{},\"ind_cnt\":{ind_cnt},\"ind_clamped\":{ind_clamped},\"ind_dropped\":{ind_dropped}",
                        res_ids.get(ib).copied().unwrap_or(0)
                    );
                }
                if !null_slots.is_empty() {
                    jsonl.push_str(",\"null_slots\":[");
                    for (j, sl) in null_slots.iter().enumerate() {
                        if j > 0 {
                            jsonl.push(',');
                        }
                        let _ = write!(jsonl, "{sl}");
                    }
                    jsonl.push(']');
                }
                if !heap_uavs.is_empty() {
                    jsonl.push_str(",\"heap_uavs\":[");
                    for (j, cid) in heap_uavs.iter().enumerate() {
                        if j > 0 {
                            jsonl.push(',');
                        }
                        let _ = write!(jsonl, "{cid}");
                    }
                    jsonl.push(']');
                }
                let _ = writeln!(jsonl, "}}");
            }
            OpKind::Copy { dst_addr, src_addr, len, site } => {
                let (dst, src) =
                    (res_ids.get(dst_addr).copied().unwrap_or(0), res_ids.get(src_addr).copied().unwrap_or(0));
                let _ = writeln!(
                    jsonl,
                    "{{\"t\":\"op\",\"f\":{},\"s\":{},\"i\":{},\"k\":\"cp\",\"dst\":{dst},\"src\":{src},\"len\":{len},\"site\":\"{site}\"}}",
                    op.f, op.sub_ord, op.seq_in_sub
                );
            }
            OpKind::Barrier { res_addr, sb, sa, ab, aa, lb, la, site, deep } => {
                let group = bg_by_sub.entry(op.sub_ord).or_default();
                let bg = *group;
                *group += 1;
                let rid = res_ids.get(res_addr).copied().unwrap_or(0);
                let _ = writeln!(
                    jsonl,
                    "{{\"t\":\"op\",\"f\":{},\"s\":{},\"i\":{},\"k\":\"bar\",\"bg\":{bg},\"res\":{rid},\"sb\":{sb},\"sa\":{sa},\"ab\":{ab},\"aa\":{aa},\"lb\":{lb},\"la\":{la},\"site\":\"{site}\",\"deep\":{deep}}}",
                    op.f, op.sub_ord, op.seq_in_sub
                );
            }
            OpKind::Upscaler { backend, render_wh, out_wh, gpu_us } => {
                let bg = bg_by_sub.get(&op.sub_ord).copied().unwrap_or(0);
                let _ = write!(
                    jsonl,
                    "{{\"t\":\"op\",\"f\":{},\"s\":{},\"i\":{},\"k\":\"upscale\",\"backend\":\"{}\",\"bg\":{bg},\"render_wh\":[{},{}],\"out_wh\":[{},{}]",
                    op.f, op.sub_ord, op.seq_in_sub, json_escape(backend), render_wh[0], render_wh[1], out_wh[0], out_wh[1],
                );
                if let Some(us) = gpu_us {
                    let _ = write!(jsonl, ",\"gpu_us\":{us:.3}");
                }
                let _ = writeln!(jsonl, "}}");
            }
            OpKind::Refresh {
                copy_id,
                off,
                len,
                who,
                only_held,
                unwatched,
                overlapped_writer_sub,
            } => {
                let ov = overlapped_writer_sub
                    .map_or_else(|| "null".to_owned(), |v| v.to_string());
                let _ = writeln!(
                    jsonl,
                    "{{\"t\":\"op\",\"f\":{},\"s\":{},\"i\":{},\"k\":\"ref\",\"copy\":{copy_id},\"off\":{off},\"len\":{len},\"who\":\"{who}\",\"only_held\":{only_held},\"unwatched\":{unwatched},\"overlapped_writer_sub\":{ov}}}",
                    op.f, op.sub_ord, op.seq_in_sub
                );
            }
            OpKind::Invalidate { kind, addr, seq_after } => {
                let _ = writeln!(
                    jsonl,
                    "{{\"t\":\"op\",\"f\":{},\"s\":{},\"i\":{},\"k\":\"inv\",\"kind\":\"{kind}\",\"addr\":\"0x{addr:x}\",\"seq_after\":{seq_after}}}",
                    op.f, op.sub_ord, op.seq_in_sub
                );
            }
            OpKind::FgInputs {
                depth,
                mv,
                hudless,
                reactive,
                depth_use_class_before,
                depth_use_class_after,
            } => {
                let d_id = res_ids.get(depth).copied().unwrap_or(0);
                let mv_id = res_ids.get(mv).copied().unwrap_or(0);
                let h_id = res_ids.get(hudless).copied().unwrap_or(0);
                let _ = writeln!(
                    jsonl,
                    "{{\"t\":\"op\",\"f\":{},\"s\":{},\"i\":{},\"k\":\"fg_in\",\"depth\":{d_id},\"mv\":{mv_id},\"hudless\":{h_id},\"reactive\":{reactive},\"depth_use_class_before\":{depth_use_class_before},\"depth_use_class_after\":{depth_use_class_after}}}",
                    op.f, op.sub_ord, op.seq_in_sub
                );
            }
        }
    }

    // Final line: "t":"anom"
    let _ = write!(jsonl, "{{\"t\":\"anom\"");
    write_str_array(&mut jsonl, "draw_dips", &anomalies.draw_dips);
    write_str_array(&mut jsonl, "indirect_dips", &anomalies.indirect_dips);
    write_str_array(&mut jsonl, "pso_compiling_drops", &anomalies.pso_compiling_drops);
    write_str_array(&mut jsonl, "null_cbv_flips", &anomalies.null_cbv_flips);
    write_str_array(&mut jsonl, "refresh_after_cull_overlaps", &anomalies.refresh_after_cull_overlaps);
    write_str_array(&mut jsonl, "depth_copy_unrestored", &anomalies.depth_copy_unrestored);
    write_str_array(&mut jsonl, "seq_invalidation_storms", &anomalies.seq_invalidation_storms);
    jsonl.push_str(",\"max_gpu_passes_top10\":[");
    for (i, (f, s, g, c)) in anomalies.max_gpu_passes_top10.iter().enumerate() {
        if i > 0 {
            jsonl.push(',');
        }
        let _ = write!(jsonl, "{{\"f\":{f},\"sub_ord\":{s},\"gpu_us\":{g:.2},\"open_to_close_us\":{c}}}");
    }
    let _ = writeln!(jsonl, "]}}");

    // 4. Auto-triggered offending-pass small-buffer snapshots (`gpu/snapshots/`), capped <= 6 MiB.
    let snapshots = collect_triggered_snapshots(&staged_snapshots, &anomalies, burst_flicker_frames);

    let pass_breaks_json = format!(
        "{{\"barrier\": {}, \"copy\": {}, \"targets\": {}, \"dispatch\": {}}}",
        total_pass_breaks.barrier,
        total_pass_breaks.copy,
        total_pass_breaks.targets,
        total_pass_breaks.dispatch
    );

    MiniPixOutput {
        frame_graph_jsonl: jsonl,
        anomalies,
        snapshots,
        pass_breaks_json,
        frames_captured: frames.len() as u32,
    }
}

#[derive(Debug, PartialEq)]
struct AutoDumpConfig {
    out_dir: PathBuf,
    after_s: f64,
    min_draws: u32,
}

fn auto_dump_config(dir: Option<String>, after_s: Option<String>, min_draws: Option<String>) -> Option<AutoDumpConfig> {
    let dir = dir.filter(|d| !d.trim().is_empty())?;
    Some(AutoDumpConfig {
        out_dir: PathBuf::from(dir.trim()),
        after_s: after_s.and_then(|v| v.trim().parse().ok()).filter(|v: &f64| v.is_finite() && *v >= 0.0).unwrap_or(28.0),
        min_draws: min_draws.and_then(|v| v.trim().parse().ok()).unwrap_or(500),
    })
}

fn clock_start() -> Option<Instant> {
    if crate::host::bench_director_active() { crate::host::gameplay_t0_instant() } else { IN_WORLD_SINCE.get().copied() }
}

#[inline]
pub(crate) fn poll_auto_dump() {
    let state = AUTO_DUMP_STATE.load(Ordering::Relaxed);
    if state != 1 && state != 3 {
        poll_auto_dump_waiting();
    }
}

#[cold]
#[inline(never)]
fn poll_auto_dump_waiting() {
    let drawn = crate::draw::drawn();
    let config = AUTO_DUMP.get_or_init(|| {
        AUTO_DUMP_DRAWN.store(drawn, Ordering::Relaxed);
        let var = |key| std::env::var(key).ok();
        auto_dump_config(var("LARP_MINI_PIX_DUMP"), var("LARP_MINI_PIX_AFTER_S"), var("LARP_MINI_PIX_MIN_DRAWS"))
    });
    let Some(cfg) = config else {
        AUTO_DUMP_STATE.store(1, Ordering::Relaxed);
        return;
    };
    let bursts = BURSTS.get_or_init(|| {
        let var = |key| std::env::var(key).ok();
        burst_config(
            var("LARP_MINI_PIX_EVERY_S"),
            var("LARP_MINI_PIX_MAX_DUMPS"),
            var("LARP_MINI_PIX_ON_ANOMALY"),
            var("LARP_MINI_PIX_COOLDOWN_S"),
        )
    });
    let _ = AUTO_DUMP_STATE.compare_exchange(0, 2, Ordering::AcqRel, Ordering::Relaxed);
    let draws = drawn.saturating_sub(AUTO_DUMP_DRAWN.swap(drawn, Ordering::Relaxed));
    let in_world = draws >= u64::from(cfg.min_draws);
    if in_world {
        IN_WORLD_SINCE.get_or_init(Instant::now);
    }
    if let Some(bursts) = bursts {
        if in_world {
            poll_bursts(cfg, bursts, draws);
        }
        return;
    }
    let due = clock_start().is_some_and(|since| since.elapsed().as_secs_f64() >= cfg.after_s);
    if !due || active() || AUTO_DUMP_STATE.compare_exchange(2, 3, Ordering::AcqRel, Ordering::Relaxed).is_err() {
        return;
    }
    arm();
    tracing::info!(dir = %cfg.out_dir.display(), after_s = cfg.after_s, "Mini-PIX auto-dump armed (LARP_MINI_PIX_DUMP)");
    if let Err(e) = std::thread::Builder::new().name("larp-minipix-dump".into()).spawn(move || write_auto_dump(cfg)) {
        disarm();
        tracing::warn!(error = %e, "Mini-PIX auto-dump: no thread for it");
    }
}

fn write_auto_dump(cfg: &AutoDumpConfig) {
    let out = wait_and_finalize(Duration::from_secs(4), &[]);
    let dir = &cfg.out_dir;
    let written = std::fs::create_dir_all(dir)
        .and_then(|()| std::fs::write(dir.join("frame_graph.jsonl"), &out.frame_graph_jsonl))
        .and_then(|()| std::fs::write(dir.join("pass_breaks.json"), &out.pass_breaks_json))
        .and_then(|()| std::fs::write(dir.join("anomalies.json"), anomalies_json(&out)));
    match written {
        Ok(()) => tracing::info!(dir = %dir.display(), frames = out.frames_captured, "Mini-PIX auto-dump written"),
        Err(e) => tracing::warn!(dir = %dir.display(), error = %e, "Mini-PIX auto-dump: not written"),
    }
}

#[derive(Debug, PartialEq)]
struct BurstConfig {
    every_s: Option<f64>,
    on_anomaly: bool,
    max_dumps: u32,
    cooldown_s: f64,
}

fn burst_config(
    every_s: Option<String>,
    max_dumps: Option<String>,
    on_anomaly: Option<String>,
    cooldown_s: Option<String>,
) -> Option<BurstConfig> {
    let every_s = every_s.and_then(|v| v.trim().parse().ok()).filter(|v: &f64| v.is_finite() && *v > 0.0);
    let on_anomaly = on_anomaly.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"));
    let max_dumps = max_dumps.and_then(|v| v.trim().parse().ok()).filter(|&n: &u32| n > 0);
    if every_s.is_none() && !on_anomaly && max_dumps.is_none_or(|n| n == 1) {
        return None;
    }
    Some(BurstConfig {
        every_s,
        on_anomaly,
        max_dumps: max_dumps.unwrap_or(24),
        cooldown_s: cooldown_s.and_then(|v| v.trim().parse().ok()).filter(|v: &f64| v.is_finite() && *v >= 0.0).unwrap_or(15.0),
    })
}

#[derive(Clone, Copy)]
enum Periodic {
    AfterStart,
    At(Instant),
    Off,
}

struct BurstBook {
    armed: u32,
    periodic: Periodic,
    last_anomaly: Option<Instant>,
    pending_anomaly_reason: Option<&'static str>,
}

static BURSTS: OnceLock<Option<BurstConfig>> = OnceLock::new();
static DUMP_WRITING: AtomicBool = AtomicBool::new(false);
static BURST_BOOK: Mutex<BurstBook> = Mutex::new(BurstBook {
    armed: 0,
    periodic: Periodic::AfterStart,
    last_anomaly: None,
    pending_anomaly_reason: None,
});
static BURST_INDEX: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn burst_book() -> std::sync::MutexGuard<'static, BurstBook> {
    BURST_BOOK.lock().unwrap_or_else(|e| e.into_inner())
}

#[inline]
pub(crate) fn request_anomaly_dump(reason: &'static str) {
    if AUTO_DUMP_STATE.load(Ordering::Relaxed) != 2 {
        return;
    }
    request_anomaly_dump_waiting(reason);
}

#[cold]
#[inline(never)]
fn request_anomaly_dump_waiting(reason: &'static str) {
    let Some(Some(bursts)) = BURSTS.get() else {
        return;
    };
    if !bursts.on_anomaly {
        return;
    }
    let mut book = burst_book();
    let cooled = book.last_anomaly.is_none_or(|at| at.elapsed().as_secs_f64() >= bursts.cooldown_s);
    if cooled && book.pending_anomaly_reason.is_none() {
        book.pending_anomaly_reason = Some(reason);
    }
}

fn periodic_due(periodic: Periodic, after_s: f64, now: Instant) -> bool {
    match periodic {
        Periodic::AfterStart => clock_start().is_some_and(|since| now.duration_since(since).as_secs_f64() >= after_s),
        Periodic::At(at) => now >= at,
        Periodic::Off => false,
    }
}

fn next_periodic(now: Instant, every_s: Option<f64>) -> Periodic {
    every_s
        .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
        .and_then(|interval| now.checked_add(interval))
        .map_or(Periodic::Off, Periodic::At)
}

struct BurstMeta {
    index: u32,
    trigger: &'static str,
    unix_ms: u64,
    present_id: u64,
    draws_at_arm: u64,
}

impl BurstMeta {
    fn json(&self, out: &MiniPixOutput) -> String {
        format!(
            "{{\"index\":{},\"trigger\":\"{}\",\"unix_ms\":{},\"present_id\":{},\"draws_at_arm\":{},\"frames_captured\":{},\"any_triggered\":{}}}",
            self.index,
            json_escape(self.trigger),
            self.unix_ms,
            self.present_id,
            self.draws_at_arm,
            out.frames_captured,
            out.anomalies.any_triggered()
        )
    }
}

fn poll_bursts(cfg: &'static AutoDumpConfig, bursts: &BurstConfig, draws: u64) {
    if active() || DUMP_WRITING.load(Ordering::Acquire) {
        return;
    }
    let now = Instant::now();
    let mut book = burst_book();
    let trigger = if let Some(reason) = book.pending_anomaly_reason.take() {
        book.last_anomaly = Some(now);
        reason
    } else if periodic_due(book.periodic, cfg.after_s, now) {
        book.periodic = next_periodic(now, bursts.every_s);
        "periodic"
    } else {
        return;
    };
    let index = book.armed;
    book.armed += 1;
    if book.armed >= bursts.max_dumps || (matches!(book.periodic, Periodic::Off) && !bursts.on_anomaly) {
        AUTO_DUMP_STATE.store(3, Ordering::Relaxed);
    }
    DUMP_WRITING.store(true, Ordering::Release);
    drop(book);
    let unix_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
    let meta = BurstMeta { index, trigger, unix_ms, present_id: crate::queue::presented(), draws_at_arm: draws };
    arm();
    tracing::info!(dir = %cfg.out_dir.display(), index, trigger, "Mini-PIX burst armed (LARP_MINI_PIX_DUMP)");
    if let Err(e) = std::thread::Builder::new().name("larp-minipix-dump".into()).spawn(move || write_burst(cfg, &meta)) {
        disarm();
        DUMP_WRITING.store(false, Ordering::Release);
        tracing::warn!(error = %e, index, "Mini-PIX burst: no thread for it");
    }
}

fn write_burst(cfg: &AutoDumpConfig, meta: &BurstMeta) {
    let out = wait_and_finalize(Duration::from_secs(4), &[]);
    let burst_dir = cfg.out_dir.join(format!("burst_{:03}", meta.index));
    let meta_json = meta.json(&out);
    let written = std::fs::create_dir_all(&burst_dir)
        .and_then(|()| std::fs::write(burst_dir.join("frame_graph.jsonl"), &out.frame_graph_jsonl))
        .and_then(|()| std::fs::write(burst_dir.join("pass_breaks.json"), &out.pass_breaks_json))
        .and_then(|()| std::fs::write(burst_dir.join("anomalies.json"), anomalies_json(&out)))
        .and_then(|()| std::fs::write(burst_dir.join("meta.json"), &meta_json));
    match written {
        Ok(()) => {
            write_burst_index(&cfg.out_dir, meta_json);
            tracing::info!(
                dir = %burst_dir.display(),
                index = meta.index,
                trigger = meta.trigger,
                frames = out.frames_captured,
                any_triggered = out.anomalies.any_triggered(),
                "Mini-PIX burst written"
            );
        }
        Err(e) => tracing::warn!(dir = %burst_dir.display(), error = %e, "Mini-PIX burst: not written"),
    }
    DUMP_WRITING.store(false, Ordering::Release);
}

fn write_burst_index(out_dir: &std::path::Path, meta_json: String) {
    let mut metas = BURST_INDEX.lock().unwrap_or_else(|e| e.into_inner());
    metas.push(meta_json);
    let staged = out_dir.join("index.json.tmp");
    let written = std::fs::write(&staged, burst_index_json(&metas)).and_then(|()| std::fs::rename(&staged, out_dir.join("index.json")));
    if let Err(e) = written {
        tracing::warn!(dir = %out_dir.display(), error = %e, "Mini-PIX burst index: not written");
    }
}

fn burst_index_json(metas: &[String]) -> String {
    format!("{{\"schema\":\"larp.mini_pix_bursts/1\",\"count\":{},\"bursts\":[{}]}}", metas.len(), metas.join(","))
}

fn anomalies_json(out: &MiniPixOutput) -> String {
    let a = &out.anomalies;
    let mut json = format!("{{\"frames_captured\":{},\"any_triggered\":{},\"max_gpu_passes_top10\":[", out.frames_captured, a.any_triggered());
    for (i, (frame, sub_ord, gpu_us, open_to_close_us)) in a.max_gpu_passes_top10.iter().enumerate() {
        let sep = if i > 0 { "," } else { "" };
        let _ = write!(json, "{sep}{{\"frame\":{frame},\"sub_ord\":{sub_ord},\"gpu_us\":{gpu_us:.3},\"open_to_close_us\":{open_to_close_us}}}");
    }
    json.push(']');
    let mut flagged_psos: Vec<String> = a.flagged_psos.iter().cloned().collect();
    flagged_psos.sort();
    for (key, items) in [
        ("draw_dips", &a.draw_dips),
        ("indirect_dips", &a.indirect_dips),
        ("pso_compiling_drops", &a.pso_compiling_drops),
        ("null_cbv_flips", &a.null_cbv_flips),
        ("refresh_after_cull_overlaps", &a.refresh_after_cull_overlaps),
        ("depth_copy_unrestored", &a.depth_copy_unrestored),
        ("seq_invalidation_storms", &a.seq_invalidation_storms),
        ("flagged_psos", &flagged_psos),
    ] {
        write_str_array(&mut json, key, items);
    }
    json.push('}');
    json
}

fn write_str_array(out: &mut String, key: &str, items: &[String]) {
    let _ = write!(out, ",\"{key}\":[");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"{}\"", json_escape(item));
    }
    out.push(']');
}

fn dipped_frames(counts: &[u32], min_peak: u32) -> Vec<u32> {
    let mut peak = 0;
    let dipped = |(&count, frame): (&u32, u32)| {
        peak = peak.max(count);
        (peak >= min_peak && count.saturating_mul(2) < peak).then_some(frame)
    };
    counts.iter().zip(0..).filter_map(dipped).collect()
}

fn detect_anomalies(
    frames: &[FrameRecord],
    subs: &[SubRecord],
    ops: &[RecordedOp],
    op_pso_ids: &[Option<u32>],
    pso_list: &[PsoDictEntry],
    burst_flicker_frames: &[usize],
) -> MiniPixAnomalies {
    let mut anom = MiniPixAnomalies::default();
    let num_frames = frames.len().max(1).min(MINI_PIX_FRAMES as usize);

    // Track per-(pso_id, frame) draw & indirect counts and per-(pso_id, slot) null vs non-null across frames.
    let mut draw_counts: HashMap<u32, [u32; 4]> = HashMap::new();
    let mut ind_counts: HashMap<u32, [u32; 4]> = HashMap::new();
    let mut null_slot_seen: HashMap<(u32, u32), [bool; 4]> = HashMap::new();
    let mut pso_seen_frame: HashMap<u32, [bool; 4]> = HashMap::new();
    let mut pso_drops_seen: HashSet<u32> = HashSet::new();

    for (idx, op) in ops.iter().enumerate() {
        let fi = (op.f as usize).min(3);
        match &op.kind {
            OpKind::Draw { k, pso, ind_dropped, null_slots, .. } => {
                let pid = op_pso_ids[idx].unwrap_or(0);
                pso_seen_frame.entry(pid).or_default()[fi] = true;
                if pso.state != "ready" || *ind_dropped {
                    if pso_drops_seen.insert(pid) {
                        anom.pso_compiling_drops.push(format!(
                            "f{} pso={} state={} ind_dropped={}",
                            op.f, pso.hash_128, pso.state, ind_dropped
                        ));
                        anom.flagged_psos.insert(pso.hash_128.clone());
                        anom.flagged_frames.insert(op.f);
                    }
                } else if *k == "ei" {
                    ind_counts.entry(pid).or_default()[fi] += 1;
                } else {
                    draw_counts.entry(pid).or_default()[fi] += 1;
                }
                for &slot in null_slots {
                    null_slot_seen.entry((pid, slot)).or_default()[fi] = true;
                }
            }
            OpKind::Refresh {
                copy_id,
                off,
                len,
                who,
                only_held,
                unwatched,
                overlapped_writer_sub,
            } => {
                if let Some(ws) = overlapped_writer_sub
                    && (*only_held || *unwatched)
                {
                    anom.refresh_after_cull_overlaps.push(format!(
                        "f{} sub={} copy={} off={} len={} who={} only_held={} unwatched={} writer_sub={}",
                        op.f, op.sub_ord, copy_id, off, len, who, only_held, unwatched, ws
                    ));
                    anom.flagged_frames.insert(op.f);
                }
            }
            OpKind::FgInputs {
                depth_use_class_before,
                depth_use_class_after,
                ..
            } => {
                if depth_use_class_before != depth_use_class_after && *depth_use_class_after == 0x800 {
                    anom.depth_copy_unrestored.push(format!(
                        "f{} sub={} depth left in COPY_SOURCE (before={:#x} after={:#x})",
                        op.f, op.sub_ord, depth_use_class_before, depth_use_class_after
                    ));
                    anom.flagged_frames.insert(op.f);
                }
            }
            _ => {}
        }
    }

    // Detect sharp draw dips & indirect dips across captured frames (>=2 frames).
    if num_frames >= 2 {
        for (&pid, counts) in &draw_counts {
            let dipped = dipped_frames(&counts[..num_frames], 4);
            if !dipped.is_empty() {
                let pso = &pso_list[pid as usize];
                anom.draw_dips.push(format!(
                    "pso={} counts={:?}",
                    pso.hash_128,
                    &counts[..num_frames]
                ));
                anom.flagged_psos.insert(pso.hash_128.clone());
                anom.flagged_frames.extend(dipped);
            }
        }
        for (&pid, counts) in &ind_counts {
            let dipped = dipped_frames(&counts[..num_frames], 2);
            if !dipped.is_empty() {
                let pso = &pso_list[pid as usize];
                anom.indirect_dips.push(format!(
                    "pso={} counts={:?}",
                    pso.hash_128,
                    &counts[..num_frames]
                ));
                anom.flagged_psos.insert(pso.hash_128.clone());
                anom.flagged_frames.extend(dipped);
            }
        }
        // Null CBV / table slot flip: null on some active frames of this PSO, non-null on others.
        for (&(pid, slot), null_frames) in &null_slot_seen {
            let seen = pso_seen_frame.get(&pid).copied().unwrap_or([false; 4]);
            let had_null = (0..num_frames).any(|f| seen[f] && null_frames[f]);
            let had_valid = (0..num_frames).any(|f| seen[f] && !null_frames[f]);
            if had_null && had_valid {
                let pso = &pso_list[pid as usize];
                anom.null_cbv_flips.push(format!(
                    "pso={} slot={} null_frames={:?}",
                    pso.hash_128,
                    slot,
                    &null_frames[..num_frames]
                ));
                anom.flagged_psos.insert(pso.hash_128.clone());
                for f in 0..num_frames {
                    if null_frames[f] {
                        anom.flagged_frames.insert(f as u32);
                    }
                }
            }
        }
    }

    // SEQ invalidation storms
    for fr in frames {
        if fr.seq_bumps >= SEQ_STORM_THRESHOLD {
            anom.seq_invalidation_storms.push(format!(
                "f{} seq_bumps={} buf_seq_bumps={}",
                fr.f, fr.seq_bumps, fr.buf_seq_bumps
            ));
            anom.flagged_frames.insert(fr.f);
        }
    }

    for &ff in burst_flicker_frames {
        if ff < MINI_PIX_FRAMES as usize {
            anom.flagged_frames.insert(ff as u32);
        }
    }

    // Top 10 slowest passes by GPU time (falling back to CPU prep time if GPU stamps unavailable).
    let mut ranked: Vec<(u32, u64, f64, u64)> = subs
        .iter()
        .map(|sub| (sub.f, sub.sub_ord, sub.gpu_us.unwrap_or(0.0), sub.open_to_close_us))
        .collect();
    ranked.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| b.3.cmp(&a.3))
            .then_with(|| a.1.cmp(&b.1))
    });
    ranked.truncate(10);
    anom.max_gpu_passes_top10 = ranked;

    anom
}

fn collect_triggered_snapshots(
    staged: &[StagedSnapshot],
    anom: &MiniPixAnomalies,
    burst_flicker_frames: &[usize],
) -> Vec<(String, Vec<u8>)> {
    let triggered = anom.any_triggered() || !burst_flicker_frames.is_empty();
    if !triggered || staged.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut manifest = String::from("[\n");
    let mut total_bytes = 0usize;
    let mut first = true;

    for snap in staged {
        let relevant = anom.flagged_psos.contains(&snap.pso_hash)
            || anom.flagged_frames.contains(&snap.frame)
            || burst_flicker_frames.iter().any(|&ff| ff as u32 == snap.frame)
            || (anom.flagged_psos.is_empty() && anom.flagged_frames.is_empty());
        if !relevant {
            continue;
        }
        if total_bytes + snap.bytes.len() > MAX_EMITTED_SNAPSHOT_BYTES {
            break;
        }
        let short_pso = &snap.pso_hash[..snap.pso_hash.len().min(12)];
        let name = format!(
            "gpu/snapshots/f{}_sub{}_p{}_{}_{}.bin",
            snap.frame, snap.sub_ord, short_pso, snap.kind, snap.slot
        );
        if !first {
            manifest.push_str(",\n");
        }
        first = false;
        let _ = write!(
            manifest,
            "  {{\"file\": \"{}\", \"frame\": {}, \"sub_ord\": {}, \"pso\": \"{}\", \"kind\": \"{}\", \"slot\": {}, \"title_addr\": \"0x{:x}\", \"bytes\": {}}}",
            json_escape(&name),
            snap.frame,
            snap.sub_ord,
            json_escape(&snap.pso_hash),
            snap.kind,
            snap.slot,
            snap.title_addr,
            snap.bytes.len()
        );
        total_bytes += snap.bytes.len();
        out.push((name, snap.bytes.clone()));
    }
    if out.is_empty() {
        return Vec::new();
    }
    manifest.push_str("\n]\n");
    out.insert(0, ("gpu/snapshots/manifest.json".to_owned(), manifest.into_bytes()));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upscaler_timestamps_bracket_only_the_dispatch() {
        let events = RefCell::new(vec!["prepare"]);
        let result = bracket(
            |slot| events.borrow_mut().push(if slot == 0 { "start" } else { "end" }),
            || {
                events.borrow_mut().push("dispatch");
                17
            },
        );
        events.borrow_mut().push("restore");
        assert_eq!(result, 17);
        assert_eq!(events.into_inner(), ["prepare", "start", "dispatch", "end", "restore"]);
    }

    #[test]
    fn upscaler_pool_recycles_only_after_recording_and_sampler_release() {
        let Some(device) = crate::fsr::test_pc_device() else {
            eprintln!("skip: no D3D12 adapter available");
            return;
        };
        let mut pool = Vec::new();
        let first = checkout_op_stamp(&mut pool, &device).unwrap();
        let first_pair = Arc::as_ptr(&first.0);
        let stale = Arc::downgrade(&first);
        let sampler = Arc::clone(&first);
        drop(first);
        let second = checkout_op_stamp(&mut pool, &device).unwrap();
        assert_ne!(Arc::as_ptr(&second.0), first_pair);
        drop(sampler);
        let reused = checkout_op_stamp(&mut pool, &device).unwrap();
        assert_eq!(Arc::as_ptr(&reused.0), first_pair);
        assert!(stale.upgrade().is_none());
        assert_eq!(pool.len(), 2);
    }

    #[test]
    fn upscaler_serialization_uses_only_its_fenced_timestamp_pair() {
        let barrier = |seq_in_sub| RecordedOp {
            f: 0,
            sub_ord: 7,
            seq_in_sub,
            kind: OpKind::Barrier { res_addr: 0, sb: 0, sa: 0, ab: 0, aa: 0, lb: 0, la: 0, site: "tex", deep: false },
        };
        let mut op = [barrier(0), RecordedOp {
            f: 0,
            sub_ord: 7,
            seq_in_sub: 1,
            kind: OpKind::Upscaler {
                backend: "fsr",
                render_wh: [1920, 1080],
                out_wh: [3840, 2160],
                gpu_us: None,
            },
        }, barrier(2)];
        let mut stamp = StampMeta {
            list_id: 42,
            freq: 0,
            queue: crate::queues::GRAPHICS,
            recording: Arc::new(AtomicU64::new(4)),
            generation: 4,
            proof: StampProof::Unsent,
        };
        assert!(mark_sent(&mut stamp, 42, crate::queues::GRAPHICS, 12, 1_000_000));
        assert_eq!(stamp.sample(11, || panic!("unfinished fence")), None);
        assert_eq!(stamp.sample(12, || Some((987, 130))), None);

        let target = StampTarget::Upscaler { sub: 0, op: 1 };
        assert_eq!(target.readback_offset(), 0);
        let us = stamp.sample(12, || Some((130, 987))).unwrap();
        target.write(&mut [], &mut op, 130, 987, us, None);
        let out = build_output(
            vec![], vec![], Vec::from(op), HashMap::new(), vec![], PassBreakCounts::default(), &[],
        );
        assert!(out.frame_graph_jsonl.contains(r#""i":0,"k":"bar","bg":0"#));
        assert!(out.frame_graph_jsonl.contains(r#""i":2,"k":"bar","bg":1"#));
        assert!(out.frame_graph_jsonl.contains(
            r#""k":"upscale","backend":"fsr","bg":1,"render_wh":[1920,1080],"out_wh":[3840,2160],"gpu_us":857.000"#,
        ));
    }


    fn recording(list_id: u64, counter: &Arc<AtomicU64>) -> StampMeta {
        StampMeta {
            list_id,
            freq: 0,
            queue: 0,
            recording: Arc::clone(counter),
            generation: counter.load(Ordering::SeqCst),
            proof: StampProof::Unsent,
        }
    }

    #[test]
    fn a_timing_sample_is_kept_only_with_proof_its_own_submission_finished() {
        let counter = Arc::new(AtomicU64::new(0));
        let mut first = recording(7, &counter);
        let mut other = recording(8, &Arc::new(AtomicU64::new(0)));
        assert_eq!(first.sample(u64::MAX, || Some((100, 400))), None, "never submitted");
        for stamp in [&mut first, &mut other] { mark_sent(stamp, 7, 1, 12, 1_000_000); }
        assert_eq!(first.queue, 1);
        assert_eq!(first.proof, StampProof::Fence(12));
        assert_eq!(other.proof, StampProof::Unsent);
        assert_eq!(first.sample(11, || Some((100, 400))), None, "flight not finished");
        assert_eq!(first.sample(12, || Some((100, 400))), Some(300.0));

        counter.fetch_add(1, Ordering::SeqCst);
        let mut second = recording(7, &counter);
        for stamp in [&mut first, &mut second] { mark_sent(stamp, 7, 0, 20, 1_000_000); }
        assert_eq!(first.proof, StampProof::Fence(12), "a later submission never re-ties an earlier recording");
        assert_eq!(first.sample(u64::MAX, || Some((100, 900))), None, "the list recorded again over its storage");
        assert_eq!(second.sample(20, || Some((100, 900))), Some(800.0));

        let racing = Arc::clone(&counter);
        assert_eq!(
            second.sample(20, || {
                racing.fetch_add(1, Ordering::SeqCst);
                Some((100, 900))
            }),
            None,
            "a reopen during the read leaves the pair unproven"
        );

        let mut waited = recording(9, &Arc::new(AtomicU64::new(3)));
        mark_sent(&mut waited, 9, 0, 1, 2_000_000);
        assert_eq!(waited.sample(u64::MAX, || Some((0, 4))), None);
        assert_eq!(waited.sample(1, || Some((0, 4))), Some(2.0));
        assert_eq!(waited.sample(1, || Some((5, 5))), Some(0.0));
        assert_eq!(waited.sample(1, || Some((6, 5))), None);
    }

    fn test_pso(hash: &str, cs: Option<&str>, state: &'static str) -> PsoDictEntry {
        PsoDictEntry {
            hash_128: hash.to_owned(),
            vs: None,
            ps: None,
            cs: cs.map(str::to_owned),
            ms: None,
            as_stage: None,
            replace_hit: false,
            replace_file: None,
            shader_class: None,
            state,
        }
    }

    #[test]
    fn dictionary_jsonl_and_draw_dip_plus_refresh_overlap_trigger_snapshots() {
        let frames = vec![
            FrameRecord {
                f: 0, qpc: 1000, dt_ms: 16.6, render_wh: [1920, 1080], out_wh: [3840, 2160],
                fg_backend: "skodar".into(), fg_gen_each: 1, fg_active: true, present_slot: Some(0),
                seq_start: 10, seq_end: 12, seq_bumps: 2, buf_seq_bumps: 1,
            },
            FrameRecord {
                f: 1, qpc: 2000, dt_ms: 16.6, render_wh: [1920, 1080], out_wh: [3840, 2160],
                fg_backend: "skodar".into(), fg_gen_each: 1, fg_active: true, present_slot: Some(1),
                seq_start: 12, seq_end: 90, seq_bumps: 78, buf_seq_bumps: 4,
            },
        ];
        let subs = vec![
            SubRecord {
                f: 0, sub_ord: 1, queue: "graphics", q: 0, fence: 1, list_id: 11,
                open_to_close_us: 320, dispatch_host_us: 45,
                gpu_us: Some(1450.5), raw_t0: None, raw_t1: None, qpc_start_ns: None, qpc_end_ns: None,
                draws: 6, dispatches: 1, indirects: 2,
                pass_breaks: PassBreakCounts { barrier: 2, copy: 1, targets: 1, dispatch: 1 },
                refresh_kb: 64, refresh_by_who: BTreeMap::from([("indirect".into(), 1)]),
            },
            SubRecord {
                f: 1, sub_ord: 2, queue: "graphics", q: 0, fence: 2, list_id: 12,
                open_to_close_us: 900, dispatch_host_us: 120,
                gpu_us: Some(4200.0), raw_t0: None, raw_t1: None, qpc_start_ns: None, qpc_end_ns: None,
                draws: 1, dispatches: 1, indirects: 0,
                pass_breaks: PassBreakCounts { barrier: 3, copy: 2, targets: 0, dispatch: 1 },
                refresh_kb: 128, refresh_by_who: BTreeMap::from([("draw".into(), 1)]),
            },
        ];
        let pso_foliage = test_pso("aaaabbbbccccdddd", None, "ready");
        let pso_cull = test_pso("55679a0547649d0b", Some("55679a0547649d0b"), "ready");
        let mut ops = Vec::new();
        // Frame 0: 6 draws + 2 indirects of foliage, 1 cull writing heap_uav copy 77.
        ops.push(RecordedOp {
            f: 0, sub_ord: 1, seq_in_sub: 0,
            kind: OpKind::Draw {
                k: "cs", pso: pso_cull.clone(), grid: [16, 1, 1], rt: vec![], ds: None,
                ind_buf: None, ind_cnt: 0, ind_clamped: false, ind_dropped: false,
                null_slots: vec![], heap_uavs: vec![77],
            },
        });
        for i in 0..6 {
            ops.push(RecordedOp {
                f: 0, sub_ord: 1, seq_in_sub: i + 1,
                kind: OpKind::Draw {
                    k: "di", pso: pso_foliage.clone(), grid: [1, 1, 1], rt: vec![0x1000], ds: Some(0x2000),
                    ind_buf: None, ind_cnt: 0, ind_clamped: false, ind_dropped: false,
                    null_slots: vec![], heap_uavs: vec![],
                },
            });
        }
        for i in 0..2 {
            ops.push(RecordedOp {
                f: 0, sub_ord: 1, seq_in_sub: 10 + i,
                kind: OpKind::Draw {
                    k: "ei", pso: pso_foliage.clone(), grid: [1, 1, 1], rt: vec![], ds: None,
                    ind_buf: Some(0x3000), ind_cnt: 4, ind_clamped: false, ind_dropped: false,
                    null_slots: vec![], heap_uavs: vec![],
                },
            });
        }
        // Frame 1: draw dip (only 1 draw, 0 indirects), null slot 3 flip, and Step::Refresh overlap on copy 77!
        ops.push(RecordedOp {
            f: 1, sub_ord: 2, seq_in_sub: 0,
            kind: OpKind::Draw {
                k: "di", pso: pso_foliage.clone(), grid: [1, 1, 1], rt: vec![0x1000], ds: Some(0x2000),
                ind_buf: None, ind_cnt: 0, ind_clamped: false, ind_dropped: false,
                null_slots: vec![3], heap_uavs: vec![],
            },
        });
        ops.push(RecordedOp {
            f: 1, sub_ord: 2, seq_in_sub: 1,
            kind: OpKind::Refresh {
                copy_id: 77, off: 0, len: 4096, who: "indirect",
                only_held: true, unwatched: true, overlapped_writer_sub: Some(1),
            },
        });
        let staged = vec![StagedSnapshot {
            frame: 1, sub_ord: 2, pso_hash: "aaaabbbbccccdddd".into(),
            kind: "ind", slot: 0, title_addr: 0x3000, bytes: vec![0u8; 64],
        }];

        let out = build_output(frames, subs, ops, HashMap::new(), staged, PassBreakCounts::default(), &[]);
        assert!(out.anomalies.any_triggered());
        assert_eq!(out.anomalies.draw_dips.len(), 1);
        assert_eq!(out.anomalies.indirect_dips.len(), 1);
        assert_eq!(out.anomalies.null_cbv_flips.len(), 1);
        assert_eq!(out.anomalies.refresh_after_cull_overlaps.len(), 1);
        assert_eq!(out.anomalies.seq_invalidation_storms.len(), 1);
        assert!(out.frame_graph_jsonl.contains("\"t\":\"dict\""));
        assert!(out.frame_graph_jsonl.contains("\"t\":\"frame\""));
        assert!(out.frame_graph_jsonl.contains("\"t\":\"sub\""));
        assert!(out.frame_graph_jsonl.contains("\"t\":\"op\""));
        assert!(out.frame_graph_jsonl.contains("\"t\":\"anom\""));
        assert_eq!(out.snapshots.len(), 2); // manifest.json + 1 snapshot bin
        assert_eq!(out.snapshots[0].0, "gpu/snapshots/manifest.json");
    }

    #[test]
    fn clean_frames_do_not_emit_buffer_snapshots() {
        let frames = vec![
            FrameRecord {
                f: 0, qpc: 1000, dt_ms: 16.6, render_wh: [1920, 1080], out_wh: [1920, 1080],
                fg_backend: "none".into(), fg_gen_each: 0, fg_active: false, present_slot: Some(0),
                seq_start: 1, seq_end: 2, seq_bumps: 1, buf_seq_bumps: 0,
            },
            FrameRecord {
                f: 1, qpc: 2000, dt_ms: 16.6, render_wh: [1920, 1080], out_wh: [1920, 1080],
                fg_backend: "none".into(), fg_gen_each: 0, fg_active: false, present_slot: Some(1),
                seq_start: 2, seq_end: 3, seq_bumps: 1, buf_seq_bumps: 0,
            },
        ];
        let pso = test_pso("1111222233334444", None, "ready");
        let ops = vec![
            RecordedOp {
                f: 0, sub_ord: 1, seq_in_sub: 0,
                kind: OpKind::Draw {
                    k: "di", pso: pso.clone(), grid: [1, 1, 1], rt: vec![], ds: None,
                    ind_buf: None, ind_cnt: 0, ind_clamped: false, ind_dropped: false,
                    null_slots: vec![], heap_uavs: vec![],
                },
            },
            RecordedOp {
                f: 1, sub_ord: 2, seq_in_sub: 0,
                kind: OpKind::Draw {
                    k: "di", pso, grid: [1, 1, 1], rt: vec![], ds: None,
                    ind_buf: None, ind_cnt: 0, ind_clamped: false, ind_dropped: false,
                    null_slots: vec![], heap_uavs: vec![],
                },
            },
        ];
        let staged = vec![StagedSnapshot {
            frame: 0, sub_ord: 1, pso_hash: "1111222233334444".into(),
            kind: "cbv", slot: 0, title_addr: 0x1000, bytes: vec![1u8; 64],
        }];
        let out = build_output(frames, vec![], ops, HashMap::new(), staged, PassBreakCounts::default(), &[]);
        assert!(!out.anomalies.any_triggered());
        assert!(out.snapshots.is_empty());
    }
    fn auto_dump_child(test: &str, dir: Option<&std::path::Path>) -> bool {
        auto_dump_child_with(test, dir, &[])
    }

    fn auto_dump_child_with(test: &str, dir: Option<&std::path::Path>, knobs: &[(&str, &str)]) -> bool {
        const CHILD: &str = "LARP_TEST_MINI_PIX_AUTO_DUMP_CHILD";
        if std::env::var(CHILD).as_deref() == Ok(test) {
            return false;
        }
        let mut child = std::process::Command::new(std::env::current_exe().expect("test executable"));
        child
            .args(["--exact", &format!("mini_pix::tests::{test}"), "--test-threads=1", "--nocapture"])
            .env(CHILD, test)
            .env_remove("LARP_MINI_PIX_DUMP")
            .env_remove("LARP_MINI_PIX_EVERY_S")
            .env_remove("LARP_MINI_PIX_MAX_DUMPS")
            .env_remove("LARP_MINI_PIX_ON_ANOMALY")
            .env_remove("LARP_MINI_PIX_COOLDOWN_S")
            .env_remove("LARP_BENCH_DIRECTOR")
            .env_remove("LARP_BENCH_ROUTE")
            .env("LARP_MINI_PIX_AFTER_S", "0")
            .env("LARP_MINI_PIX_MIN_DRAWS", "0")
            .envs(knobs.iter().copied());
        if let Some(dir) = dir {
            child.env("LARP_MINI_PIX_DUMP", dir);
        }
        let status = child.status().expect("auto dump test child");
        assert!(status.success(), "auto dump test child: {test}: {status}");
        true
    }

    #[test]
    fn auto_dump_config_reads_the_directory_and_its_optional_knobs() {
        let some = |v: &str| Some(v.to_owned());
        assert_eq!(auto_dump_config(None, some("0"), some("0")), None);
        assert_eq!(auto_dump_config(some("  "), some("0"), some("0")), None);
        assert_eq!(
            auto_dump_config(some(" D:/larp-bench/mp "), None, None),
            Some(AutoDumpConfig { out_dir: PathBuf::from("D:/larp-bench/mp"), after_s: 28.0, min_draws: 500 })
        );
        assert_eq!(
            auto_dump_config(some("out"), some("0"), some("0")),
            Some(AutoDumpConfig { out_dir: PathBuf::from("out"), after_s: 0.0, min_draws: 0 })
        );
        assert_eq!(
            auto_dump_config(some("out"), some("12.5"), some("750")),
            Some(AutoDumpConfig { out_dir: PathBuf::from("out"), after_s: 12.5, min_draws: 750 })
        );
        for bad in ["-1", "NaN", "inf", "soon"] {
            assert_eq!(auto_dump_config(some("out"), some(bad), some("x")).map(|c| (c.after_s, c.min_draws)), Some((28.0, 500)), "{bad}");
        }
    }

    fn draw_ops_per_frame(k: &'static str, counts: &[u32]) -> MiniPixAnomalies {
        let frames = (0..).zip(counts).map(|(f, _)| FrameRecord {
            f, qpc: 0, dt_ms: 16.6, render_wh: [64, 64], out_wh: [64, 64],
            fg_backend: "none".into(), fg_gen_each: 0, fg_active: false, present_slot: None,
            seq_start: 0, seq_end: 0, seq_bumps: 0, buf_seq_bumps: 0,
        }).collect();
        let pso = test_pso("aaaabbbbccccdddd", None, "ready");
        let draw = |f: u32, seq: u32| RecordedOp {
            f, sub_ord: u64::from(f), seq_in_sub: seq,
            kind: OpKind::Draw {
                k, pso: pso.clone(), grid: [1, 1, 1], rt: vec![], ds: None,
                ind_buf: None, ind_cnt: 0, ind_clamped: false, ind_dropped: false,
                null_slots: vec![], heap_uavs: vec![],
            },
        };
        let ops = (0..).zip(counts).flat_map(|(f, &n)| (0..n).map(move |seq| (f, seq))).map(|(f, seq)| draw(f, seq)).collect();
        build_output(frames, vec![], ops, HashMap::new(), vec![], PassBreakCounts::default(), &[]).anomalies
    }

    #[test]
    fn a_pipeline_that_only_gains_draws_is_no_dip() {
        for counts in [[0, 0, 5, 5], [0, 0, 6, 6], [0, 0, 16, 16], [0, 5, 5, 5], [0, 0, 0, 9], [0, 0, 2, 10], [5, 5, 5, 5]] {
            let found = draw_ops_per_frame("di", &counts);
            assert!(!found.any_triggered(), "{counts:?}: {:?}", found.draw_dips);
            assert!(found.flagged_psos.is_empty() && found.flagged_frames.is_empty(), "{counts:?}");
        }
    }

    #[test]
    fn a_pipeline_that_loses_draws_it_had_is_a_dip_in_the_low_frames() {
        for (counts, low) in [
            ([5, 5, 0, 5], vec![2]),
            ([16, 16, 0, 0], vec![2, 3]),
            ([16, 4, 16, 16], vec![1]),
            ([0, 8, 0, 8], vec![2]),
            ([0, 0, 16, 7], vec![3]),
        ] {
            let found = draw_ops_per_frame("di", &counts);
            assert_eq!(found.draw_dips, [format!("pso=aaaabbbbccccdddd counts={counts:?}")]);
            assert_eq!(found.flagged_frames, HashSet::from_iter(low), "{counts:?}");
        }
        assert!(draw_ops_per_frame("di", &[16, 8, 16, 16]).draw_dips.is_empty());
        assert!(draw_ops_per_frame("di", &[3, 0, 3, 3]).draw_dips.is_empty());
    }

    #[test]
    fn indirect_ramp_in_and_half_peak_do_not_flag_frames() {
        for counts in [[0, 0, 2, 2], [2, 1, 2, 2]] {
            let found = draw_ops_per_frame("ei", &counts);
            assert!(!found.any_triggered(), "{counts:?}: {:?}", found.indirect_dips);
            assert!(found.flagged_psos.is_empty() && found.flagged_frames.is_empty(), "{counts:?}");
        }
    }

    #[test]
    fn indirect_drop_flags_only_the_frame_after_the_peak() {
        let counts = [0, 2, 0, 2];
        let found = draw_ops_per_frame("ei", &counts);
        assert_eq!(found.indirect_dips, [format!("pso=aaaabbbbccccdddd counts={counts:?}")]);
        assert_eq!(found.flagged_frames, HashSet::from([2]));
    }

    #[test]
    fn an_unrepresentable_periodic_interval_stops_periodic_dumps() {
        let now = Instant::now();
        assert!(matches!(next_periodic(now, Some(f64::MAX)), Periodic::Off));
        assert!(matches!(next_periodic(now, Some(60.0)), Periodic::At(at) if at == now + Duration::from_secs(60)));
    }

    fn arms_only_after_gameplay_t0() {
        let boot = Instant::now();
        while boot.elapsed() < Duration::from_millis(1500) {
            poll_auto_dump();
            assert!(!active(), "armed before gameplay T0");
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(IN_WORLD_SINCE.get().is_some_and(|since| since.elapsed() >= Duration::from_secs(1)));
        crate::host::latch_gameplay_t0_now();
        let t0 = Instant::now();
        while !active() {
            assert!(t0.elapsed() < Duration::from_secs(20), "never armed after gameplay T0");
            poll_auto_dump();
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(t0.elapsed() >= Duration::from_millis(950), "armed {:?} after gameplay T0", t0.elapsed());
    }

    #[test]
    fn under_the_bench_director_the_dump_delay_counts_from_gameplay_t0() {
        let dir = std::env::temp_dir().join(format!("larp-minipix-director-{}", std::process::id()));
        let knobs = [("LARP_BENCH_DIRECTOR", "v4"), ("LARP_MINI_PIX_AFTER_S", "1")];
        if auto_dump_child_with("under_the_bench_director_the_dump_delay_counts_from_gameplay_t0", Some(&dir), &knobs) {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        arms_only_after_gameplay_t0();
        assert_eq!(AUTO_DUMP_STATE.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn under_the_bench_director_periodic_bursts_start_from_gameplay_t0() {
        let dir = std::env::temp_dir().join(format!("larp-minipix-director-bursts-{}", std::process::id()));
        let knobs = [("LARP_BENCH_DIRECTOR", "v4"), ("LARP_MINI_PIX_AFTER_S", "1"), ("LARP_MINI_PIX_EVERY_S", "60")];
        if auto_dump_child_with("under_the_bench_director_periodic_bursts_start_from_gameplay_t0", Some(&dir), &knobs) {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        arms_only_after_gameplay_t0();
        assert!(matches!(burst_book().periodic, Periodic::At(_)));
    }

    #[test]
    fn anomalies_json_lists_every_detector_and_the_slowest_passes() {
        let mut anomalies = MiniPixAnomalies::default();
        anomalies.draw_dips.push("pso \"a\" 10->2".into());
        anomalies.seq_invalidation_storms.push("f1 +80".into());
        anomalies.max_gpu_passes_top10 = vec![(2, 17, 812.25, 40), (0, 3, 90.0, 7)];
        anomalies.flagged_psos.extend(["bbbb".to_owned(), "aaaa".to_owned()]);
        let out = MiniPixOutput {
            frame_graph_jsonl: String::new(),
            anomalies,
            snapshots: vec![],
            pass_breaks_json: String::new(),
            frames_captured: 4,
        };
        assert_eq!(
            anomalies_json(&out),
            concat!(
                "{\"frames_captured\":4,\"any_triggered\":true,\"max_gpu_passes_top10\":[",
                "{\"frame\":2,\"sub_ord\":17,\"gpu_us\":812.250,\"open_to_close_us\":40},",
                "{\"frame\":0,\"sub_ord\":3,\"gpu_us\":90.000,\"open_to_close_us\":7}],",
                "\"draw_dips\":[\"pso \\\"a\\\" 10->2\"],\"indirect_dips\":[],\"pso_compiling_drops\":[],",
                "\"null_cbv_flips\":[],\"refresh_after_cull_overlaps\":[],\"depth_copy_unrestored\":[],",
                "\"seq_invalidation_storms\":[\"f1 +80\"],\"flagged_psos\":[\"aaaa\",\"bbbb\"]}"
            )
        );
    }

    #[test]
    fn auto_dump_stays_disabled_and_never_arms_without_the_variable() {
        if auto_dump_child("auto_dump_stays_disabled_and_never_arms_without_the_variable", None) {
            return;
        }
        for _ in 0..3 {
            poll_auto_dump();
        }
        assert_eq!(AUTO_DUMP_STATE.load(Ordering::Relaxed), 1);
        assert!(!active());
    }

    #[test]
    fn auto_dump_writes_the_four_frame_graph_once() {
        let dir = std::env::temp_dir().join(format!("larp-minipix-auto-{}", std::process::id()));
        if auto_dump_child("auto_dump_writes_the_four_frame_graph_once", Some(&dir)) {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        let dir = PathBuf::from(std::env::var("LARP_MINI_PIX_DUMP").expect("dump directory"));
        poll_auto_dump();
        assert!(active());
        assert_eq!(AUTO_DUMP_STATE.load(Ordering::Relaxed), 3);
        for frame in 0..MINI_PIX_FRAMES {
            on_present(u64::from(frame), [64, 64], [64, 64], "none".into(), 0, false, None);
        }
        assert!(!active());
        let anomalies = dir.join("anomalies.json");
        let deadline = Instant::now() + Duration::from_secs(10);
        while !std::fs::read_to_string(&anomalies).is_ok_and(|text| text.ends_with('}')) {
            assert!(Instant::now() < deadline, "no {}", anomalies.display());
            std::thread::sleep(Duration::from_millis(20));
        }
        let graph = std::fs::read_to_string(dir.join("frame_graph.jsonl")).expect("frame graph");
        assert_eq!(graph.lines().filter(|line| line.starts_with("{\"t\":\"frame\"")).count(), 4, "{graph}");
        let breaks = std::fs::read_to_string(dir.join("pass_breaks.json")).expect("pass breaks");
        assert!(breaks.starts_with('{') && breaks.trim_end().ends_with('}'), "{breaks}");
        let anomalies = std::fs::read_to_string(&anomalies).expect("anomalies");
        assert!(anomalies.starts_with("{\"frames_captured\":4,\"any_triggered\":false,"), "{anomalies}");
        poll_auto_dump();
        assert!(!active());
    }

    #[test]
    fn burst_config_switches_on_with_any_multi_burst_knob() {
        let some = |v: &str| Some(v.to_owned());
        assert_eq!(burst_config(None, None, None, None), None);
        assert_eq!(burst_config(some("0"), some("1"), some("0"), some("5")), None);
        assert_eq!(burst_config(some("-3"), some("x"), some("off"), None), None);
        assert_eq!(
            burst_config(some(" 45 "), None, None, None),
            Some(BurstConfig { every_s: Some(45.0), on_anomaly: false, max_dumps: 24, cooldown_s: 15.0 })
        );
        for on in ["1", "true", " ON "] {
            assert_eq!(
                burst_config(None, None, some(on), some("2.5")),
                Some(BurstConfig { every_s: None, on_anomaly: true, max_dumps: 24, cooldown_s: 2.5 }),
                "{on}"
            );
        }
        assert_eq!(
            burst_config(None, some("3"), None, some("-1")),
            Some(BurstConfig { every_s: None, on_anomaly: false, max_dumps: 3, cooldown_s: 15.0 })
        );
        assert_eq!(
            burst_config(some("0.01"), some("0"), some("1"), some("0")),
            Some(BurstConfig { every_s: Some(0.01), on_anomaly: true, max_dumps: 24, cooldown_s: 0.0 })
        );
    }

    #[test]
    fn burst_index_lists_every_burst_meta_in_order() {
        assert_eq!(burst_index_json(&[]), "{\"schema\":\"larp.mini_pix_bursts/1\",\"count\":0,\"bursts\":[]}");
        assert_eq!(
            burst_index_json(&["{\"index\":0}".to_owned(), "{\"index\":1}".to_owned()]),
            "{\"schema\":\"larp.mini_pix_bursts/1\",\"count\":2,\"bursts\":[{\"index\":0},{\"index\":1}]}"
        );
    }

    fn record_burst() {
        assert!(active());
        for frame in 0..MINI_PIX_FRAMES {
            on_present(u64::from(frame), [64, 64], [64, 64], "none".into(), 0, false, None);
        }
        assert!(!active());
        let deadline = Instant::now() + Duration::from_secs(10);
        while DUMP_WRITING.load(Ordering::Acquire) {
            assert!(Instant::now() < deadline, "burst never flushed");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn burst_meta(dir: &std::path::Path, index: u32, trigger: &str) -> String {
        let burst = dir.join(format!("burst_{index:03}"));
        let graph = std::fs::read_to_string(burst.join("frame_graph.jsonl")).expect("frame graph");
        assert_eq!(graph.lines().filter(|line| line.starts_with("{\"t\":\"frame\"")).count(), 4, "{graph}");
        let breaks = std::fs::read_to_string(burst.join("pass_breaks.json")).expect("pass breaks");
        assert!(breaks.starts_with('{') && breaks.trim_end().ends_with('}'), "{breaks}");
        let anomalies = std::fs::read_to_string(burst.join("anomalies.json")).expect("anomalies");
        assert!(anomalies.starts_with("{\"frames_captured\":4,\"any_triggered\":false,"), "{anomalies}");
        let meta = std::fs::read_to_string(burst.join("meta.json")).expect("meta");
        let head = format!("{{\"index\":{index},\"trigger\":\"{trigger}\",\"unix_ms\":");
        let rest = meta.strip_prefix(&head).unwrap_or_else(|| panic!("{meta}"));
        let rest = rest.strip_suffix(",\"draws_at_arm\":0,\"frames_captured\":4,\"any_triggered\":false}").unwrap_or_else(|| panic!("{meta}"));
        let (unix_ms, present_id) = rest.split_once(",\"present_id\":").unwrap_or_else(|| panic!("{meta}"));
        assert!(unix_ms.parse::<u64>().is_ok_and(|ms| ms > 1_600_000_000_000), "{meta}");
        assert_eq!(present_id, "0", "{meta}");
        meta
    }

    fn burst_index(dir: &std::path::Path) -> String {
        std::fs::read_to_string(dir.join("index.json")).expect("burst index")
    }

    #[test]
    fn periodic_bursts_fill_numbered_dirs_and_stop_at_max_dumps() {
        let dir = std::env::temp_dir().join(format!("larp-minipix-periodic-{}", std::process::id()));
        let knobs = [("LARP_MINI_PIX_EVERY_S", "0.01"), ("LARP_MINI_PIX_MAX_DUMPS", "3")];
        if auto_dump_child_with("periodic_bursts_fill_numbered_dirs_and_stop_at_max_dumps", Some(&dir), &knobs) {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        let dir = PathBuf::from(std::env::var("LARP_MINI_PIX_DUMP").expect("dump directory"));
        let deadline = Instant::now() + Duration::from_secs(20);
        let mut armed = 0;
        while AUTO_DUMP_STATE.load(Ordering::Relaxed) != 3 {
            assert!(Instant::now() < deadline, "{armed} bursts armed");
            poll_auto_dump();
            if active() {
                armed += 1;
                record_burst();
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert_eq!(armed, 3);
        for _ in 0..5 {
            std::thread::sleep(Duration::from_millis(15));
            poll_auto_dump();
            request_anomaly_dump("rr_fallback");
            assert!(!active());
        }
        let metas: Vec<String> = (0..3).map(|index| burst_meta(&dir, index, "periodic")).collect();
        assert_eq!(burst_index(&dir), format!("{{\"schema\":\"larp.mini_pix_bursts/1\",\"count\":3,\"bursts\":[{}]}}", metas.join(",")));
        assert!(!dir.join("burst_003").exists());
        assert!(!dir.join("frame_graph.jsonl").exists());
        assert!(!dir.join("index.json.tmp").exists());
    }

    #[test]
    fn anomaly_request_arms_a_burst_on_the_next_present_then_cools_down() {
        let dir = std::env::temp_dir().join(format!("larp-minipix-anomaly-{}", std::process::id()));
        let knobs = [("LARP_MINI_PIX_ON_ANOMALY", "1"), ("LARP_MINI_PIX_AFTER_S", "3600")];
        if auto_dump_child_with("anomaly_request_arms_a_burst_on_the_next_present_then_cools_down", Some(&dir), &knobs) {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        let dir = PathBuf::from(std::env::var("LARP_MINI_PIX_DUMP").expect("dump directory"));
        poll_auto_dump();
        assert_eq!(AUTO_DUMP_STATE.load(Ordering::Relaxed), 2);
        assert!(!active());
        request_anomaly_dump("rr_fallback");
        request_anomaly_dump("indirect_drop");
        poll_auto_dump();
        record_burst();
        let meta = burst_meta(&dir, 0, "rr_fallback");
        assert_eq!(burst_index(&dir), format!("{{\"schema\":\"larp.mini_pix_bursts/1\",\"count\":1,\"bursts\":[{meta}]}}"));
        request_anomaly_dump("null_specular_guide");
        for _ in 0..3 {
            poll_auto_dump();
            assert!(!active());
        }
        assert!(!dir.join("burst_001").exists());
        assert_eq!(AUTO_DUMP_STATE.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn anomaly_bursts_repeat_without_cooldown_until_max_dumps() {
        let dir = std::env::temp_dir().join(format!("larp-minipix-anomaly-cap-{}", std::process::id()));
        let knobs = [
            ("LARP_MINI_PIX_ON_ANOMALY", "on"),
            ("LARP_MINI_PIX_AFTER_S", "3600"),
            ("LARP_MINI_PIX_COOLDOWN_S", "0"),
            ("LARP_MINI_PIX_MAX_DUMPS", "2"),
        ];
        if auto_dump_child_with("anomaly_bursts_repeat_without_cooldown_until_max_dumps", Some(&dir), &knobs) {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        let dir = PathBuf::from(std::env::var("LARP_MINI_PIX_DUMP").expect("dump directory"));
        poll_auto_dump();
        for reason in ["indirect_drop", "null_specular_guide"] {
            request_anomaly_dump(reason);
            poll_auto_dump();
            record_burst();
        }
        assert_eq!(AUTO_DUMP_STATE.load(Ordering::Relaxed), 3);
        request_anomaly_dump("rr_fallback");
        poll_auto_dump();
        assert!(!active());
        let metas = [burst_meta(&dir, 0, "indirect_drop"), burst_meta(&dir, 1, "null_specular_guide")];
        assert_eq!(burst_index(&dir), format!("{{\"schema\":\"larp.mini_pix_bursts/1\",\"count\":2,\"bursts\":[{}]}}", metas.join(",")));
        assert!(!dir.join("burst_002").exists());
    }

    #[test]
    fn anomaly_request_is_ignored_by_the_single_shot_dump() {
        let dir = std::env::temp_dir().join(format!("larp-minipix-single-anomaly-{}", std::process::id()));
        if auto_dump_child_with("anomaly_request_is_ignored_by_the_single_shot_dump", Some(&dir), &[("LARP_MINI_PIX_AFTER_S", "3600")]) {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        poll_auto_dump();
        assert_eq!(AUTO_DUMP_STATE.load(Ordering::Relaxed), 2);
        for reason in ["rr_fallback", "null_specular_guide", "indirect_drop"] {
            request_anomaly_dump(reason);
            poll_auto_dump();
            assert!(!active());
        }
        assert!(BURSTS.get().is_some_and(Option::is_none));
        assert!(!dir.exists());
    }

    #[test]
    fn overlap_interval_union_intersection_math() {
        assert_eq!(compute_overlap_ms(&[(0, 1_000_000)], &[(2_000_000, 3_000_000)]), 0.0);
        assert_eq!(compute_overlap_ms(&[(0, 1_000_000)], &[(1_000_000, 2_000_000)]), 0.0);
        let partial = compute_overlap_ms(&[(0, 3_000_000)], &[(2_000_000, 5_000_000)]);
        assert!((partial - 1.0).abs() < 1e-9, "{partial}");
        let nested = compute_overlap_ms(
            &[(0, 3_000_000), (1_000_000, 4_000_000), (5_000_000, 8_000_000)],
            &[(1_000_000, 6_000_000), (2_000_000, 3_000_000)],
        );
        assert!((nested - 4.0).abs() < 1e-9, "{nested}");
    }

    #[test]
    fn calibration_converts_distinct_queue_frequencies_to_common_qpc_ns() {
        let cal_g = QueueCalSample { gpu_tick: 1_000, cpu_qpc: 100, gpu_freq: 1_000_000_000, qpc_freq: 10_000_000 };
        let cal_c = QueueCalSample { gpu_tick: 500, cpu_qpc: 100, gpu_freq: 500_000_000, qpc_freq: 10_000_000 };
        let gs = gpu_tick_to_qpc_ns(1_000 + 1_000_000, cal_g).unwrap();
        let cs = gpu_tick_to_qpc_ns(500 + 500_000, cal_c).unwrap();
        assert_eq!(gs, cs);
        assert_eq!(gs, 10_000 + 1_000_000);
        let cal_after = QueueCalSample { gpu_tick: 1_000_001_000, cpu_qpc: 10_000_100 + 2_000, gpu_freq: 1_000_000_000, qpc_freq: 10_000_000 };
        let drift = cal_drift_ms(cal_g, cal_after);
        assert!((drift - 0.2).abs() < 1e-6, "{drift}");
    }

    #[test]
    fn overlap_records_every_wait_event_with_distinct_edges_and_open_to_close_rename() {
        let mut st = FrameOverlapStats::default();
        push_wait_event(&mut st.gfx_waits_on_compute, &mut st.gfx_waits_dropped, CrossWaitEvent { waiter_fence: 10, peer_fence: 4, edge: "untold" });
        push_wait_event(&mut st.gfx_waits_on_compute, &mut st.gfx_waits_dropped, CrossWaitEvent { waiter_fence: 11, peer_fence: 5, edge: "send_readback" });
        push_wait_event(&mut st.compute_waits_on_gfx, &mut st.compute_waits_dropped, CrossWaitEvent { waiter_fence: 6, peer_fence: 9, edge: "behind_fetch" });
        let frames = vec![FrameRecord {
            f: 0, qpc: 1, dt_ms: 16.6, render_wh: [64, 64], out_wh: [64, 64],
            fg_backend: "none".into(), fg_gen_each: 0, fg_active: false, present_slot: None,
            seq_start: 0, seq_end: 0, seq_bumps: 0, buf_seq_bumps: 0,
        }];
        let subs = vec![SubRecord {
            f: 0, sub_ord: 1, queue: "compute", q: 1, fence: 6, list_id: 99,
            open_to_close_us: 1500, dispatch_host_us: 230,
            gpu_us: Some(200.0), raw_t0: Some(10), raw_t1: Some(210),
            qpc_start_ns: Some(1000), qpc_end_ns: Some(2000),
            draws: 0, dispatches: 10, indirects: 0,
            pass_breaks: PassBreakCounts::default(), refresh_kb: 0, refresh_by_who: BTreeMap::new(),
        }];
        let stats: [FrameOverlapStats; 4] = [st, FrameOverlapStats::default(), FrameOverlapStats::default(), FrameOverlapStats::default()];
        let out = build_output_with_overlap(frames, subs, vec![], HashMap::new(), vec![], PassBreakCounts::default(), &[], &stats, 0.05);
        assert!(out.frame_graph_jsonl.contains("\"edge\":\"untold\""));
        assert!(out.frame_graph_jsonl.contains("\"edge\":\"send_readback\""));
        assert!(out.frame_graph_jsonl.contains("\"edge\":\"behind_fetch\""));
        assert!(out.frame_graph_jsonl.contains("\"waiter_fence\":11,\"peer_fence\":5"));
        assert!(out.frame_graph_jsonl.contains("\"open_to_close_us\":1500,\"dispatch_host_us\":230"));
        assert!(!out.frame_graph_jsonl.contains("\"cpu_prep_us\""));
        assert!(!out.frame_graph_jsonl.contains("\"unknown_bindless\""));
    }
}
