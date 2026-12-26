//! Opt-in per-frame phase timeline probe (`LARP_PHASE_LOG=<path>`).
//!
//! Zero overhead when `LARP_PHASE_LOG` is unset (one relaxed atomic load per
//! event). When enabled, captures exact microsecond timestamps of Update,
//! Reflex sleep, frameheap flip, Render (`run_phases`), all 8 Subrender
//! workers (including per-worker imbalance and heaviest render phase vtable),
//! Submit (`Host::submit` + `copy_send`), and `Present` relative to the
//! previous `PresentEnd` (`t = 0.00 ms`).

use std::cell::Cell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

static ENABLED: AtomicBool = AtomicBool::new(false);
static TRACK_RUN_PHASES: AtomicBool = AtomicBool::new(false);
static RUN_PHASES_DEPTH: AtomicU32 = AtomicU32::new(0);
struct LocalPhaseDepth(Cell<u32>);
impl Drop for LocalPhaseDepth {
    fn drop(&mut self) {
        if self.0.get() > 0 {
            self.0.set(0);
            let _ = RUN_PHASES_DEPTH.fetch_update(Ordering::AcqRel, Ordering::Relaxed, |d| {
                Some(d.saturating_sub(1))
            });
        }
    }
}
thread_local! {
    static LOCAL_RUN_PHASES_DEPTH: LocalPhaseDepth = const { LocalPhaseDepth(Cell::new(0)) };
}
static GANTT_ARMED: AtomicBool = AtomicBool::new(false);
static T0: OnceLock<Instant> = OnceLock::new();
static STATE: OnceLock<Mutex<State>> = OnceLock::new();

pub fn capture_gantt_next() {
    GANTT_ARMED.store(true, Ordering::Release);
}

#[derive(Clone, Copy, Default)]
pub enum SubrenderRole {
    #[default]
    None,
    A,
    A1,
    A2,
    B,
    C,
    P11A,
    P11B,
}

impl SubrenderRole {
    fn name(self) -> &'static str {
        match self {
            Self::None => "",
            Self::A => "A",
            Self::A1 => "A1",
            Self::A2 => "A2",
            Self::B => "B",
            Self::C => "C",
            Self::P11A => "P11 A",
            Self::P11B => "P11 B",
        }
    }
}

thread_local! {
    static SUBRENDER_ROLE: std::cell::Cell<(SubrenderRole, u64)> =
        const { std::cell::Cell::new((SubrenderRole::None, 0)) };
}

pub fn set_subrender_role(role: SubrenderRole) {
    SUBRENDER_ROLE.set((role, 0));
}

pub fn subrender_role_wait(us: u64) {
    let (role, wait) = SUBRENDER_ROLE.get();
    SUBRENDER_ROLE.set((role, wait.saturating_add(us)));
}

#[derive(Default, Clone)]
struct WorkerFrame {
    first_us: u64,
    last_us: u64,
    busy_us: u64,
    tasks: u32,
    max_task_us: u64,
    max_phase: usize,
    max_role: SubrenderRole,
}

#[derive(Default)]
struct FrameRec {
    frame_start_us: u64,
    // Update (`title-main`)
    tick_begin_us: u64,
    tick_end_us: u64,
    reflex_sleep_us: u64,
    flip_us: u64,
    // Render (`T_render`)
    frame_posted_us: u64,
    run_phases_enter_us: u64,
    run_phases_exit_us: u64,
    // Subrender workers (keyed by worker slot index 0..16)
    workers: [WorkerFrame; 16],
    worker_used: u16,
    // Submit (`T_submit` + `Host::submit`)
    submit_begin_us: u64,
    host_submit_count: u32,
    host_submit_total_us: u64,
    host_submit_max_us: u64,
    host_submit_first_us: u64,
    host_submit_last_us: u64,
    copy_send_count: u32,
    copy_send_total_us: u64,
    // Present
    present_begin_us: u64,
}

struct State {
    writer: BufWriter<File>,
    cur: FrameRec,
    frame_idx: u64,
    tid_to_slot: HashMap<u64, usize>,
    phase_totals: HashMap<usize, (u64, u64, u64)>, // vtable_rva -> (calls, total_us, max_us)
    ow_frames: u64,
    sum_frame_us: u64,
    sum_run_phases_us: u64,
    sum_sub_first_us: u64,
    sum_sub_last_us: u64,
    sum_sub_imbal_us: u64,
    sum_sub_busy_avg_us: u64,
    sum_sub_max_task_us: u64,
    sum_submit_us: u64,
    sum_submit_last_us: u64,
    sum_copy_us: u64,
    sum_present_us: u64,
    sum_reflex_us: u64,
    sum_flip_us: u64,
    sum_post_us: u64,
    sum_tick_us: u64,
}

/// Call once at process startup (before hooks are installed).
pub fn init() {
    let Ok(path) = std::env::var("LARP_PHASE_LOG") else {
        return;
    };
    let path = path.trim();
    if path.is_empty() {
        return;
    }
    let Ok(file) = File::create(path) else {
        return;
    };
    let mut writer = BufWriter::new(file);
    let _ = writeln!(
        writer,
        "frame,draws,frame_ms,reflex_ms,tick_ms,flip_ms,post_ms,rp_start_ms,rp_end_ms,rp_dur_ms,sub_first_ms,sub_last_ms,sub_imbal_ms,sub_busy_avg_ms,sub_max_task_ms,sub_max_phase,sub_workers,hsub_n,hsub_first_ms,hsub_last_ms,hsub_tot_ms,hsub_max_ms,copy_ms,pres_start_ms,pres_dur_ms,sub_max_role"
    );
    let now = Instant::now();
    let _ = T0.set(now);
    let _ = STATE.set(Mutex::new(State {
        writer,
        cur: FrameRec { frame_start_us: 0, ..FrameRec::default() },
        frame_idx: 0,
        tid_to_slot: HashMap::new(),
        phase_totals: HashMap::new(),
        ow_frames: 0,
        sum_frame_us: 0,
        sum_run_phases_us: 0,
        sum_sub_first_us: 0,
        sum_sub_last_us: 0,
        sum_sub_imbal_us: 0,
        sum_sub_busy_avg_us: 0,
        sum_sub_max_task_us: 0,
        sum_submit_us: 0,
        sum_submit_last_us: 0,
        sum_copy_us: 0,
        sum_present_us: 0,
        sum_reflex_us: 0,
        sum_flip_us: 0,
        sum_post_us: 0,
        sum_tick_us: 0,
    }));
    ENABLED.store(true, Ordering::Release);
}

#[inline]
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Enable process-wide render phase tracking before the title starts.
pub fn enable_run_phases_tracking() {
    TRACK_RUN_PHASES.store(true, Ordering::Relaxed);
}

/// Returns `true` while any thread is inside `run_phases` (the render half),
/// when tracking has been enabled independently of `LARP_PHASE_LOG`.
#[inline]
pub fn in_run_phases() -> bool {
    RUN_PHASES_DEPTH.load(Ordering::Acquire) != 0
}

#[inline]
pub fn now_us() -> u64 {
    T0.get().map_or(0, |t0| t0.elapsed().as_micros() as u64)
}

fn rel(us: u64, base: u64) -> f64 {
    if us == 0 {
        -1.0
    } else {
        (us as i64 - base as i64) as f64 / 1000.0
    }
}

pub fn tick_begin(reflex_sleep_us: u64) {
    if !enabled() {
        return;
    }
    let t = now_us();
    if let Some(m) = STATE.get() {
        let mut s = m.lock().unwrap_or_else(|e| e.into_inner());
        s.cur.tick_begin_us = t;
        s.cur.reflex_sleep_us = s.cur.reflex_sleep_us.saturating_add(reflex_sleep_us);
    }
}

pub fn tick_end() {
    if !enabled() {
        return;
    }
    let t = now_us();
    if let Some(m) = STATE.get() {
        let mut s = m.lock().unwrap_or_else(|e| e.into_inner());
        s.cur.tick_end_us = t;
    }
}

pub fn flip() {
    if !enabled() {
        return;
    }
    let t = now_us();
    if let Some(m) = STATE.get() {
        let mut s = m.lock().unwrap_or_else(|e| e.into_inner());
        s.cur.flip_us = t;
    }
}

pub fn frame_posted() {
    if !enabled() {
        return;
    }
    let t = now_us();
    if let Some(m) = STATE.get() {
        let mut s = m.lock().unwrap_or_else(|e| e.into_inner());
        s.cur.frame_posted_us = t;
    }
}

thread_local! {
    static RENDERING: Cell<u32> = const { Cell::new(0) };
}

/// Marks the calling thread as the title's render thread until dropped.
pub struct RenderThread(std::marker::PhantomData<*const ()>);

impl RenderThread {
    pub fn enter() -> Self {
        RENDERING.set(RENDERING.get() + 1);
        Self(std::marker::PhantomData)
    }
}

impl Drop for RenderThread {
    fn drop(&mut self) {
        RENDERING.set(RENDERING.get() - 1);
    }
}

/// Whether the calling thread is inside a [`RenderThread`] scope.
#[inline]
pub fn on_render_thread() -> bool {
    RENDERING.get() != 0
}

#[test]
fn only_the_marked_thread_is_the_render_thread_and_only_inside_its_outermost_scope() {
    assert!(!on_render_thread());
    let outer = RenderThread::enter();
    drop(RenderThread::enter());
    assert!(on_render_thread());
    assert!(!std::thread::spawn(on_render_thread).join().unwrap());
    drop(outer);
    assert!(!on_render_thread());
}

pub fn run_phases_enter() {
    let became_active = TRACK_RUN_PHASES.load(Ordering::Relaxed)
        && LOCAL_RUN_PHASES_DEPTH.with(|d| {
            let cur = d.0.get();
            if let Some(next) = cur.checked_add(1) {
                d.0.set(next);
                cur == 0
            } else {
                false
            }
        });
    if became_active {
        RUN_PHASES_DEPTH.fetch_add(1, Ordering::Release);
        crate::thread_policy::enter_critical_phases_thread();
    }
    crate::flight::note_phases_begin();
    if !enabled() {
        return;
    }
    let t = now_us();
    if let Some(m) = STATE.get() {
        let mut s = m.lock().unwrap_or_else(|e| e.into_inner());
        s.cur.run_phases_enter_us = t;
    }
}

pub fn run_phases_exit() {
    let became_inactive = TRACK_RUN_PHASES.load(Ordering::Relaxed)
        && LOCAL_RUN_PHASES_DEPTH.with(|d| {
            let cur = d.0.get();
            if cur > 0 {
                let next = cur - 1;
                d.0.set(next);
                next == 0
            } else {
                false
            }
        });
    if became_inactive {
        let _ = RUN_PHASES_DEPTH.fetch_update(Ordering::AcqRel, Ordering::Relaxed, |d| {
            Some(d.saturating_sub(1))
        });
        crate::thread_policy::exit_critical_phases_thread();
    }
    if !enabled() {
        return;
    }
    let t = now_us();
    if let Some(m) = STATE.get() {
        let mut s = m.lock().unwrap_or_else(|e| e.into_inner());
        s.cur.run_phases_exit_us = t;
        if GANTT_ARMED.swap(false, Ordering::AcqRel) {
            let rp0 = s.cur.run_phases_enter_us;
            let _ = writeln!(s.writer, "# GANTT_END rp_dur={:.2}ms", rel(t, rp0));
            let _ = s.writer.flush();
        }
    }
}

pub fn subrender_task(tid: u64, start_us: u64, end_us: u64, phase_vtable_rva: usize) {
    if !enabled() {
        return;
    }
    let dur = end_us.saturating_sub(start_us);
    let (role, wait) = SUBRENDER_ROLE.get();
    if let Some(m) = STATE.get() {
        let mut s = m.lock().unwrap_or_else(|e| e.into_inner());
        let next = s.tid_to_slot.len();
        let slot = *s.tid_to_slot.entry(tid).or_insert_with(|| next.min(15));
        let w = &mut s.cur.workers[slot];
        if w.tasks == 0 {
            w.first_us = start_us;
        }
        w.last_us = end_us;
        w.busy_us = w.busy_us.saturating_add(dur);
        w.tasks += 1;
        if dur > w.max_task_us {
            w.max_task_us = dur;
            w.max_phase = phase_vtable_rva;
            w.max_role = role;
        }
        s.cur.worker_used |= 1u16 << slot;
        let e = s.phase_totals.entry(phase_vtable_rva).or_insert((0, 0, 0));
        e.0 += 1;
        e.1 += dur;
        if dur > e.2 {
            e.2 = dur;
        }
        if GANTT_ARMED.load(Ordering::Relaxed) {
            let pid = (phase_vtable_rva >> 40) & 0xffff;
            let fn_rva = phase_vtable_rva & 0xff_ffff_ffff;
            let rp0 = s.cur.run_phases_enter_us;
            let _ = writeln!(
                s.writer,
                "# GANTT w={} pid={:2} fn=GAME+0x{:08x} start={:.2}ms end={:.2}ms dur={:.2}ms role={} wait={:.3}ms",
                slot,
                pid,
                fn_rva,
                rel(start_us, rp0),
                rel(end_us, rp0),
                dur as f64 / 1000.0,
                role.name(),
                wait as f64 / 1000.0,
            );
        }
    }
}

pub fn submit_begin() {
    crate::thread_policy::enter_critical_render_thread();
    if !enabled() {
        return;
    }
    let t = now_us();
    if let Some(m) = STATE.get() {
        let mut s = m.lock().unwrap_or_else(|e| e.into_inner());
        s.cur.submit_begin_us = t;
    }
}

pub fn host_submit_done(start_us: u64, end_us: u64) {
    if !enabled() {
        return;
    }
    let dur = end_us.saturating_sub(start_us);
    if let Some(m) = STATE.get() {
        let mut s = m.lock().unwrap_or_else(|e| e.into_inner());
        if s.cur.host_submit_count == 0 {
            s.cur.host_submit_first_us = start_us;
        }
        s.cur.host_submit_last_us = end_us;
        s.cur.host_submit_count += 1;
        s.cur.host_submit_total_us = s.cur.host_submit_total_us.saturating_add(dur);
        if dur > s.cur.host_submit_max_us {
            s.cur.host_submit_max_us = dur;
        }
    }
}

pub fn copy_send_done(dur_us: u64) {
    if !enabled() {
        return;
    }
    if let Some(m) = STATE.get() {
        let mut s = m.lock().unwrap_or_else(|e| e.into_inner());
        s.cur.copy_send_count += 1;
        s.cur.copy_send_total_us = s.cur.copy_send_total_us.saturating_add(dur_us);
    }
}

pub fn present_begin() {
    if !enabled() {
        return;
    }
    let t = now_us();
    if let Some(m) = STATE.get() {
        let mut s = m.lock().unwrap_or_else(|e| e.into_inner());
        s.cur.present_begin_us = t;
    }
}

pub fn present_end(draws: u64) {
    if !enabled() {
        return;
    }
    let end_us = now_us();
    if let Some(m) = STATE.get() {
        let mut guard = m.lock().unwrap_or_else(|e| e.into_inner());
        let s = &mut *guard;
        let f = std::mem::replace(&mut s.cur, FrameRec { frame_start_us: end_us, ..FrameRec::default() });
        s.frame_idx += 1;
        let idx = s.frame_idx;
        static GANTT_TARGET: OnceLock<u64> = OnceLock::new();
        let gantt_target = *GANTT_TARGET.get_or_init(|| {
            std::env::var("LARP_GANTT_FRAME")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(0)
        });
        if gantt_target != 0 && idx == gantt_target {
            capture_gantt_next();
        }
        let base = f.frame_start_us;
        let frame_us = end_us.saturating_sub(base);
        if draws < 800 {
            return;
        }

        let mut min_first = u64::MAX;
        let mut max_last = 0u64;
        let mut min_last = u64::MAX;
        let mut sum_busy = 0u64;
        let mut active_w = 0u64;
        let mut max_task = 0u64;
        let mut max_phase = 0usize;
        let mut max_role = SubrenderRole::None;
        for slot in 0..16 {
            if (f.worker_used & (1u16 << slot)) != 0 {
                let w = &f.workers[slot];
                if w.tasks > 0 {
                    active_w += 1;
                    min_first = min_first.min(w.first_us);
                    max_last = max_last.max(w.last_us);
                    min_last = min_last.min(w.last_us);
                    sum_busy += w.busy_us;
                    if w.max_task_us > max_task {
                        max_task = w.max_task_us;
                        max_phase = w.max_phase;
                        max_role = w.max_role;
                    }
                }
            }
        }
        let sub_first = if min_first == u64::MAX { 0 } else { min_first };
        let sub_imbal = if active_w > 1 && max_last >= min_last { max_last - min_last } else { 0 };
        let sub_busy_avg = if active_w > 0 { sum_busy / active_w } else { 0 };
        let rp_dur = if f.run_phases_exit_us >= f.run_phases_enter_us && f.run_phases_enter_us > 0 {
            f.run_phases_exit_us - f.run_phases_enter_us
        } else {
            0
        };
        let tick_dur = if f.tick_end_us >= f.tick_begin_us && f.tick_begin_us > 0 {
            f.tick_end_us - f.tick_begin_us
        } else {
            0
        };
        let pres_dur = if f.present_begin_us > 0 { end_us.saturating_sub(f.present_begin_us) } else { 0 };

        let _ = writeln!(
            s.writer,
            "{},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},0x{:x},{},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{}",
            idx,
            draws,
            frame_us as f64 / 1000.0,
            f.reflex_sleep_us as f64 / 1000.0,
            tick_dur as f64 / 1000.0,
            rel(f.flip_us, base),
            rel(f.frame_posted_us, base),
            rel(f.run_phases_enter_us, base),
            rel(f.run_phases_exit_us, base),
            rp_dur as f64 / 1000.0,
            rel(sub_first, base),
            rel(max_last, base),
            sub_imbal as f64 / 1000.0,
            sub_busy_avg as f64 / 1000.0,
            max_task as f64 / 1000.0,
            max_phase,
            active_w,
            f.host_submit_count,
            rel(f.host_submit_first_us, base),
            rel(f.host_submit_last_us, base),
            f.host_submit_total_us as f64 / 1000.0,
            f.host_submit_max_us as f64 / 1000.0,
            f.copy_send_total_us as f64 / 1000.0,
            rel(f.present_begin_us, base),
            pres_dur as f64 / 1000.0,
            max_role.name(),
        );

        s.ow_frames += 1;
        s.sum_frame_us += frame_us;
        s.sum_run_phases_us += rp_dur;
        s.sum_sub_first_us += sub_first.saturating_sub(base);
        s.sum_sub_last_us += max_last.saturating_sub(base);
        s.sum_sub_imbal_us += sub_imbal;
        s.sum_sub_busy_avg_us += sub_busy_avg;
        s.sum_sub_max_task_us += max_task;
        s.sum_submit_us += f.host_submit_total_us;
        s.sum_submit_last_us += f.host_submit_last_us.saturating_sub(base);
        s.sum_copy_us += f.copy_send_total_us;
        s.sum_present_us += pres_dur;
        s.sum_reflex_us += f.reflex_sleep_us;
        s.sum_flip_us += f.flip_us.saturating_sub(base);
        s.sum_post_us += f.frame_posted_us.saturating_sub(base);
        s.sum_tick_us += tick_dur;

        if s.ow_frames % 120 == 0 {
            let n = s.ow_frames as f64;
            let _ = writeln!(
                s.writer,
                "# SUMMARY ow_n={} avg_frame={:.2}ms reflex={:.2}ms tick={:.2}ms flip_at={:.2}ms post_at={:.2}ms rp_dur={:.2}ms sub_first={:.2}ms sub_last={:.2}ms sub_imbal={:.2}ms sub_busy_avg={:.2}ms sub_max_task={:.2}ms hsub_tot={:.2}ms hsub_last={:.2}ms copy={:.2}ms pres={:.2}ms",
                s.ow_frames,
                s.sum_frame_us as f64 / n / 1000.0,
                s.sum_reflex_us as f64 / n / 1000.0,
                s.sum_tick_us as f64 / n / 1000.0,
                s.sum_flip_us as f64 / n / 1000.0,
                s.sum_post_us as f64 / n / 1000.0,
                s.sum_run_phases_us as f64 / n / 1000.0,
                s.sum_sub_first_us as f64 / n / 1000.0,
                s.sum_sub_last_us as f64 / n / 1000.0,
                s.sum_sub_imbal_us as f64 / n / 1000.0,
                s.sum_sub_busy_avg_us as f64 / n / 1000.0,
                s.sum_sub_max_task_us as f64 / n / 1000.0,
                s.sum_submit_us as f64 / n / 1000.0,
                s.sum_submit_last_us as f64 / n / 1000.0,
                s.sum_copy_us as f64 / n / 1000.0,
                s.sum_present_us as f64 / n / 1000.0,
            );
            let mut phases: Vec<(usize, u64, u64, u64)> =
                s.phase_totals.iter().map(|(&k, &(c, tot, mx))| (k, c, tot, mx)).collect();
            phases.sort_by_key(|x| std::cmp::Reverse(x.2));
            for (vtable, calls, tot, mx) in phases.iter().take(15) {
                let _ = writeln!(
                    s.writer,
                    "# PHASE vtable=GAME+0x{:x} calls={} avg_ms={:.3} tot_ms_per_fr={:.2} max_ms={:.2}",
                    vtable,
                    calls,
                    *tot as f64 / (*calls).max(1) as f64 / 1000.0,
                    *tot as f64 / n / 1000.0,
                    *mx as f64 / 1000.0,
                );
            }
            let _ = s.writer.flush();
        }
    }
}

// ============================================================================
// Lighting Split Command-Stream Parity Verifier (`LARP_LIGHTING_PARITY=<path>`)
// ============================================================================

#[derive(Clone, Copy)]
pub struct ParityDraw {
    pub role: u8,
    pub marker: u8,
    pub compute: bool,
    pub rt_count: u8,
    pub has_dsv: bool,
    pub shader_hash: u64,
    pub vp_w: u32,
    pub vp_h: u32,
    pub root_mask: u64,
    pub null_roots: u32,
    pub const_hash: u64,
}

static PARITY_ENABLED: AtomicBool = AtomicBool::new(false);
static PARITY_INIT: OnceLock<()> = OnceLock::new();
static PARITY_PATH: OnceLock<String> = OnceLock::new();
static PARITY_CAPTURED_FRAMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PARITY_BUF: Mutex<[Vec<ParityDraw>; 4]> = Mutex::new([Vec::new(), Vec::new(), Vec::new(), Vec::new()]);

thread_local! {
    static TLS_PARITY_ROLE: std::cell::Cell<(u8, u8)> = const { std::cell::Cell::new((0, 0)) };
}

pub fn parity_init() {
    PARITY_INIT.get_or_init(|| {
        if let Ok(path) = std::env::var("LARP_LIGHTING_PARITY") {
            let p = path.trim();
            if !p.is_empty() {
                let _ = PARITY_PATH.set(p.to_owned());
                PARITY_ENABLED.store(true, Ordering::Release);
            }
        }
    });
}

#[inline]
pub fn parity_active() -> bool {
    PARITY_ENABLED.load(Ordering::Relaxed)
}

#[inline]
pub fn parity_role() -> u8 {
    if parity_active() {
        TLS_PARITY_ROLE.with(|c| c.get().0)
    } else {
        0
    }
}

#[inline]
pub fn parity_set_role(role: u8, marker: u8) {
    if parity_active() {
        TLS_PARITY_ROLE.with(|c| c.set((role, marker)));
    }
}

#[inline]
pub fn parity_set_marker(marker: u8) {
    if parity_active() {
        TLS_PARITY_ROLE.with(|c| {
            let (r, _) = c.get();
            if r != 0 {
                c.set((r, marker));
            }
        });
    }
}

pub fn parity_record(mut d: ParityDraw) {
    let (role, marker) = TLS_PARITY_ROLE.with(|c| c.get());
    if role == 0 {
        return;
    }
    d.role = role;
    d.marker = marker;
    let slot = usize::from(role.saturating_sub(1)).min(3);
    if let Ok(mut buf) = PARITY_BUF.lock() {
        buf[slot].push(d);
    }
}

pub fn parity_finish_frame() {
    if !parity_active() {
        return;
    }
    let (a, a2, b, c) = {
        let mut buf = PARITY_BUF.lock().unwrap_or_else(|e| e.into_inner());
        (
            std::mem::take(&mut buf[0]),
            std::mem::take(&mut buf[1]),
            std::mem::take(&mut buf[2]),
            std::mem::take(&mut buf[3]),
        )
    };
    let total = a.len() + a2.len() + b.len() + c.len();
    if total < 200 {
        return;
    }
    let n = PARITY_CAPTURED_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    if n < 160 || n > 162 {
        if n > 162 {
            PARITY_ENABLED.store(false, Ordering::Release);
        }
        return;
    }
    if let Some(path) = PARITY_PATH.get() {
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(
                f,
                "=== FRAME {n} total={total} s0={} s1={} s2={} s3={} ===",
                a.len(),
                a2.len(),
                b.len(),
                c.len()
            );
            for (i, d) in a.iter().chain(a2.iter()).chain(b.iter()).chain(c.iter()).enumerate() {
                let _ = writeln!(
                    f,
                    "{i:04} role={} m={:#04x} cmp={} rt={} dsv={} vp={}x{} sh={:016x} rmask={:016x} null={} ch={:016x}",
                    d.role,
                    d.marker,
                    u8::from(d.compute),
                    d.rt_count,
                    u8::from(d.has_dsv),
                    d.vp_w,
                    d.vp_h,
                    d.shader_hash,
                    d.root_mask,
                    d.null_roots,
                    d.const_hash,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_run_phases_tracks_nesting_cross_thread_isolation_and_thread_exit_cleanup() {
        enable_run_phases_tracking();
        assert!(!in_run_phases());
        run_phases_exit();
        assert!(!in_run_phases());

        run_phases_enter();
        assert!(in_run_phases());
        std::thread::spawn(|| {
            run_phases_exit();
        })
        .join()
        .expect("join helper");
        assert!(in_run_phases());

        run_phases_enter();
        assert!(in_run_phases());
        run_phases_exit();
        assert!(in_run_phases());
        run_phases_exit();
        assert!(!in_run_phases());

        std::thread::spawn(|| {
            run_phases_enter();
            assert!(in_run_phases());
        })
        .join()
        .expect("join abandoned-enter thread");
        assert!(!in_run_phases());
    }
}
