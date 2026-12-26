//! Timings for parallel recorder tasks. A wave is all worker batches joined
//! by one frame_run_render_phases call. Its origin is the first worker task
//! entry, and its last finisher is the last worker task to return, before the
//! title signals that task's event. Inline render-thread phases are excluded.

use std::ffi::OsStr;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

const RECORDERS: usize = 16;
const RING_LEN: usize = 16_384;
static TIMING: OnceLock<Timing> = OnceLock::new();

thread_local! {
    // A recorder owns this shard for the lifetime of the process.
    static RECORDER: Option<usize> = {
        let index = TIMING.get().unwrap().next_recorder.fetch_add(1, Relaxed);
        (index < RECORDERS).then_some(index)
    };
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct Key {
    phase_id: u32,
    task_fn: usize,
}

#[derive(Clone, Copy)]
struct Sample {
    wave: u64,
    key: Key,
    start: u64,
    end: u64,
}

#[derive(Default)]
struct Slot {
    wave: AtomicU64,
    phase_id: AtomicU32,
    task_fn: AtomicUsize,
    start: AtomicU64,
    end: AtomicU64,
}

/// Single-producer, single-consumer ring. The recorder publishes writes via
/// `head`. The folder releases consumed slots via `tail`. Unjoined work stays
/// queued, so a fold cannot award a last-finisher vote to a partial wave.
#[repr(align(64))]
struct Ring {
    slots: Box<[Slot]>,
    head: AtomicUsize,
    tail: AtomicUsize,
}

impl Ring {
    fn new(len: usize) -> Self {
        assert!(len.is_power_of_two());
        Self {
            slots: (0..len).map(|_| Slot::default()).collect(),
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        }
    }

    fn push(&self, sample: Sample) -> bool {
        let head = self.head.load(Relaxed);
        if head.wrapping_sub(self.tail.load(Acquire)) == self.slots.len() {
            return false;
        }
        let slot = &self.slots[head & (self.slots.len() - 1)];
        slot.wave.store(sample.wave, Relaxed);
        slot.phase_id.store(sample.key.phase_id, Relaxed);
        slot.task_fn.store(sample.key.task_fn, Relaxed);
        slot.start.store(sample.start, Relaxed);
        slot.end.store(sample.end, Relaxed);
        self.head.store(head.wrapping_add(1), Release);
        true
    }

    fn drain(&self, through: u64, into: &mut Vec<Sample>) {
        let mut tail = self.tail.load(Relaxed);
        let head = self.head.load(Acquire);
        while tail != head {
            let slot = &self.slots[tail & (self.slots.len() - 1)];
            let wave = slot.wave.load(Relaxed);
            if wave > through {
                break;
            }
            into.push(Sample {
                wave,
                key: Key {
                    phase_id: slot.phase_id.load(Relaxed),
                    task_fn: slot.task_fn.load(Relaxed),
                },
                start: slot.start.load(Relaxed),
                end: slot.end.load(Relaxed),
            });
            tail = tail.wrapping_add(1);
        }
        self.tail.store(tail, Release);
    }
}

struct Timing {
    started: Instant,
    title_base: usize,
    title_size: usize,
    output: Option<PathBuf>,
    next_recorder: AtomicUsize,
    rings: [Ring; RECORDERS],
    active_wave: AtomicU64,
    joined_wave: AtomicU64,
    last_dropped_wave: AtomicU64,
    dropped_samples: AtomicU64,
    // The reporting thread and lifecycle callback are the only lockers.
    folder: Mutex<Folder>,
}

fn enabled(switch: Option<&OsStr>, rea: bool, mini_pix: bool) -> bool {
    match switch.and_then(OsStr::to_str).map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => rea || mini_pix,
    }
}

pub(crate) fn init(title_base: usize, title_size: usize) -> bool {
    let switch = std::env::var_os("LARP_PHASE_TIMING");
    let rea = std::env::var("LARP_REA_PROFILE").unwrap_or_default();
    let mini_pix = std::env::var("LARP_MINI_PIX_DUMP").unwrap_or_default();
    if !enabled(
        switch.as_deref(),
        !rea.trim().is_empty(),
        !mini_pix.trim().is_empty(),
    ) {
        return false;
    }

    TIMING.get_or_init(|| Timing {
        started: Instant::now(),
        title_base,
        title_size,
        // REA takes a filename, including on benchmark_runner --diag boots.
        output: (!rea.trim().is_empty())
            .then(|| PathBuf::from(rea.trim()).with_file_name("phase_timing.json")),
        next_recorder: AtomicUsize::new(0),
        rings: std::array::from_fn(|_| Ring::new(RING_LEN)),
        active_wave: AtomicU64::new(0),
        joined_wave: AtomicU64::new(0),
        last_dropped_wave: AtomicU64::new(0),
        dropped_samples: AtomicU64::new(0),
        folder: Mutex::new(Folder::default()),
    });
    if let Err(error) = std::thread::Builder::new()
        .name("larp-phase-timing".into())
        .spawn(|| {
            let timing = TIMING.get().unwrap();
            loop {
                std::thread::sleep(Duration::from_secs(5));
                let mut folder = timing.folder.lock().unwrap_or_else(|e| e.into_inner());
                if folder.closed {
                    break;
                }
                folder.fold(timing);
            }
        })
    {
        tracing::warn!(%error, "phase_timing: periodic folding unavailable");
    }
    larp_hle::modules::lifecycle::log_at_exit(report);
    true
}

#[inline(always)]
pub(super) fn run_wave<const TIMED: bool>(run: impl FnOnce() -> u64) -> u64 {
    if !TIMED {
        return run();
    }
    let timing = TIMING.get().unwrap();
    // Only T_Render opens and joins waves. The original joins every worker
    // before returning, including worker batches separated by inline phases.
    let wave = timing.joined_wave.load(Relaxed) + 1;
    timing.active_wave.store(wave, Release);
    let result = run();
    timing.active_wave.store(0, Release);
    timing.joined_wave.store(wave, Release);
    result
}

#[inline(always)]
pub(crate) fn record_task<const TIMED: bool>(task: usize, run: impl FnOnce() -> u64) -> u64 {
    if !TIMED || task == 0 {
        return run();
    }
    let timing = TIMING.get().unwrap();
    let wave = timing.active_wave.load(Acquire);
    if wave == 0 {
        return run();
    }
    // SAFETY: the existing worker-task hook supplies a live queue slot; its
    // first pointer owns the phase record up until the original frees it.
    let phase = unsafe { (task as *const usize).read() };
    if phase == 0 {
        return run();
    }
    let key = unsafe {
        Key {
            phase_id: ((phase + 0x1c) as *const u32).read(),
            task_fn: ((phase + 0x08) as *const usize).read(),
        }
    };
    let start = timing.started.elapsed().as_nanos() as u64;
    let result = run();
    let end = timing.started.elapsed().as_nanos() as u64;
    let written = RECORDER.with(|recorder| {
        recorder.is_some_and(|index| {
            timing.rings[index].push(Sample {
                wave,
                key,
                start,
                end,
            })
        })
    });
    if !written {
        timing.last_dropped_wave.fetch_max(wave, Relaxed);
        timing.dropped_samples.fetch_add(1, Relaxed);
    }
    result
}

#[derive(Default)]
struct Distribution {
    sum_ns: u64,
    max_ns: u64,
    bins: Vec<u64>,
}

impl Distribution {
    fn add(&mut self, ns: u64) {
        self.sum_ns += ns;
        self.max_ns = self.max_ns.max(ns);
        let us = ns / 1_000;
        // Exact whole microseconds through 63 us, then 32 bins per octave.
        let shift = us.checked_ilog2().unwrap_or(0).saturating_sub(5);
        let index = (shift * 32) as usize + (us >> shift) as usize;
        if self.bins.len() <= index {
            self.bins.resize(index + 1, 0);
        }
        self.bins[index] += 1;
    }

    fn mean_us(&self, count: u64) -> f64 {
        self.sum_ns as f64 / (count as f64 * 1_000.0)
    }

    fn p95_us(&self, count: u64) -> u64 {
        let rank = count - count / 20;
        let mut seen = 0;
        for (index, n) in self.bins.iter().enumerate() {
            seen += n;
            if seen >= rank {
                let shift = (index / 32).saturating_sub(1);
                return (((index - shift * 32 + 1) as u64) << shift) - 1;
            }
        }
        0
    }
}

#[derive(Default)]
struct PhaseStats {
    invocations: u64,
    duration: Distribution,
    start: Distribution,
    end: Distribution,
    last_finisher: u64,
}

#[derive(Default)]
struct Folder {
    closed: bool,
    through: u64,
    voted_waves: u64,
    excluded_waves: u64,
    samples: Vec<Sample>,
    phases: std::collections::BTreeMap<Key, PhaseStats>,
}

impl Folder {
    fn fold(&mut self, timing: &Timing) {
        let through = timing.joined_wave.load(Acquire);
        if through == self.through {
            return;
        }
        self.samples.clear();
        let recorders = timing.next_recorder.load(Acquire).min(RECORDERS);
        for ring in &timing.rings[..recorders] {
            ring.drain(through, &mut self.samples);
        }
        // A dropped sample could have been either edge of its wave. Discard
        // waves through the most recent loss in this fold to avoid bogus
        // offsets or votes. Later waves and previous folds are preserved.
        let last_loss = timing.last_dropped_wave.load(Acquire).min(through);
        self.fold_samples(last_loss);
        self.through = through;
    }

    fn fold_samples(&mut self, last_loss: u64) {
        self.excluded_waves += last_loss.saturating_sub(self.through);
        self.samples.sort_unstable_by_key(|sample| sample.wave);
        for wave in self.samples.chunk_by(|a, b| a.wave == b.wave) {
            if wave[0].wave <= last_loss {
                continue;
            }
            let start = wave.iter().map(|sample| sample.start).min().unwrap();
            // Use the phase key as a stable tie-breaker for equal clock ticks.
            let last = wave
                .iter()
                .max_by_key(|sample| (sample.end, sample.key))
                .unwrap();
            for sample in wave {
                let phase = self.phases.entry(sample.key).or_default();
                phase.invocations += 1;
                phase.duration.add(sample.end.saturating_sub(sample.start));
                phase.start.add(sample.start - start);
                phase.end.add(sample.end.saturating_sub(start));
            }
            self.phases.get_mut(&last.key).unwrap().last_finisher += 1;
            self.voted_waves += 1;
        }
    }
}

fn module_base(address: usize) -> Option<usize> {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleHandleExW,
    };
    let mut module = std::ptr::null_mut();
    // FROM_ADDRESS treats the parameter as an address rather than a string.
    let ok = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as _,
            &mut module,
        )
    };
    (ok != 0).then_some(module as usize)
}

fn report() {
    let timing = TIMING.get().unwrap();
    let mut folder = timing.folder.lock().unwrap_or_else(|e| e.into_inner());
    if folder.closed {
        return;
    }
    folder.closed = true;
    folder.fold(timing);
    let runtime_base = module_base(report as *const () as usize);
    let identity = |key: Key| {
        if let Some(rva) = key
            .task_fn
            .checked_sub(timing.title_base)
            .filter(|&rva| rva < timing.title_size)
        {
            return ("title", Some(rva));
        }
        match module_base(key.task_fn) {
            Some(base) if Some(base) == runtime_base => ("runtime", Some(key.task_fn - base)),
            Some(base) => ("other", Some(key.task_fn - base)),
            None => ("unknown", None),
        }
    };

    let joined = folder.through;
    let voted = folder.voted_waves;
    let excluded = folder.excluded_waves;
    let dropped = timing.dropped_samples.load(Relaxed);
    tracing::info!(
        joined_waves = joined,
        waves_with_finisher = voted,
        excluded_waves = excluded,
        dropped_samples = dropped,
        "phase_timing: summary"
    );

    let mut rows: Vec<Value> = Vec::new();
    for (&key, stats) in &folder.phases {
        let (image, rva) = identity(key);
        let invocations = stats.invocations;
        let mean = stats.duration.mean_us(invocations);
        let p95 = stats.duration.p95_us(invocations);
        let max = stats.duration.max_ns as f64 / 1_000.0;
        let start_mean = stats.start.mean_us(invocations);
        let start_p95 = stats.start.p95_us(invocations);
        let end_mean = stats.end.mean_us(invocations);
        let end_p95 = stats.end.p95_us(invocations);
        tracing::info!(
            phase_id = key.phase_id,
            task_fn_image = image,
            task_fn_rva = rva.unwrap_or_default(),
            invocations,
            mean_us = mean,
            p95_us = p95,
            max_us = max,
            start_offset_from_wave_start_mean_us = start_mean,
            start_offset_from_wave_start_p95_us = start_p95,
            end_offset_from_wave_start_mean_us = end_mean,
            end_offset_from_wave_start_p95_us = end_p95,
            wave_last_finisher_count = stats.last_finisher,
            "phase_timing: phase"
        );
        if timing.output.is_some() {
            rows.push(json!({
                "phase_id": key.phase_id, "task_fn_image": image, "task_fn_rva": rva,
                "invocations": invocations, "mean_us": mean, "p95_us": p95, "max_us": max,
                "start_offset_from_wave_start_us": {"mean": start_mean, "p95": start_p95},
                "end_offset_from_wave_start_us": {"mean": end_mean, "p95": end_p95},
                "wave_last_finisher_count": stats.last_finisher,
            }));
        }
    }

    let mut finishers: Vec<_> = folder
        .phases
        .iter()
        .filter(|(_, stats)| stats.last_finisher > 0)
        .collect();
    finishers.sort_unstable_by_key(|(key, stats)| (std::cmp::Reverse(stats.last_finisher), **key));
    let mut top: Vec<Value> = Vec::new();
    for (rank, (&key, stats)) in finishers.into_iter().take(5).enumerate() {
        let (image, rva) = identity(key);
        tracing::info!(
            rank = rank + 1,
            phase_id = key.phase_id,
            task_fn_image = image,
            task_fn_rva = rva.unwrap_or_default(),
            wave_last_finisher_count = stats.last_finisher,
            "phase_timing: wave_last_finisher"
        );
        if timing.output.is_some() {
            top.push(
                json!({"phase_id": key.phase_id, "task_fn_image": image, "task_fn_rva": rva,
                "wave_last_finisher_count": stats.last_finisher}),
            );
        }
    }

    if let Some(path) = &timing.output {
        let data = json!({"joined_waves": joined, "waves_with_finisher": voted, "excluded_waves": excluded,
            "dropped_samples": dropped, "phases": rows, "wave_last_finishers": top});
        let write = || -> std::io::Result<()> {
            if let Some(parent) = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
            {
                std::fs::create_dir_all(parent)?;
            }
            let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
            serde_json::to_writer_pretty(&mut file, &data)?;
            file.flush()
        };
        if let Err(error) = write() {
            tracing::warn!(%error, path = %path.display(), "phase_timing: could not write JSON");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(phase_id: u32, task_fn: usize) -> Key {
        Key { phase_id, task_fn }
    }

    fn sample(wave: u64, key: Key, start_us: u64, end_us: u64) -> Sample {
        Sample {
            wave,
            key,
            start: start_us * 1_000,
            end: end_us * 1_000,
        }
    }

    #[test]
    fn phase_timing_uses_earliest_start_and_latest_end_across_recorders() {
        let early = key(25, 0x111c540);
        let late = key(67, 0xfd2d80);
        let same_id_other_function = key(67, 0xfd2d90);
        let mut folder = Folder {
            // Deliberately drain worker shards out of chronological order.
            samples: vec![
                sample(2, late, 32_100, 32_110),
                sample(1, late, 12_000, 12_040),
                sample(2, early, 32_000, 32_120),
                sample(1, early, 11_980, 12_020),
                sample(1, same_id_other_function, 12_021, 12_039),
            ],
            ..Folder::default()
        };
        folder.fold_samples(0);

        assert_eq!(folder.voted_waves, 2);
        let late = &folder.phases[&late];
        assert_eq!(late.invocations, 2);
        assert_eq!(late.duration.mean_us(2), 25.0);
        assert_eq!(late.duration.p95_us(2), 40);
        assert_eq!(late.duration.max_ns, 40_000);
        assert_eq!(late.start.mean_us(2), 60.0);
        assert_eq!(late.start.p95_us(2), 101); // histogram upper bound
        assert_eq!(late.end.mean_us(2), 85.0);
        assert_eq!(late.end.p95_us(2), 111);
        assert_eq!(late.last_finisher, 1);
        assert_eq!(folder.phases[&early].last_finisher, 1);
        assert_eq!(folder.phases[&same_id_other_function].last_finisher, 0);
    }

    #[test]
    fn phase_timing_ring_preserves_unjoined_samples_and_recovers_after_full() {
        let ring = Ring::new(2);
        let phase = key(25, 0x111c540);
        assert!(ring.push(sample(1, phase, 1, 2)));
        assert!(ring.push(sample(2, phase, 3, 4)));
        assert!(!ring.push(sample(3, phase, 5, 6)));
        let mut drained = Vec::new();
        ring.drain(1, &mut drained);
        assert!(ring.push(sample(4, phase, 7, 8)));
        ring.drain(4, &mut drained);
        assert_eq!(
            drained.iter().map(|record| record.wave).collect::<Vec<_>>(),
            [1, 2, 4]
        );

        let mut folder = Folder {
            samples: drained,
            ..Folder::default()
        };
        folder.fold_samples(3);
        assert_eq!(folder.excluded_waves, 3);
        assert_eq!(folder.voted_waves, 1);
        assert_eq!(folder.phases[&phase].invocations, 1);
        assert_eq!(folder.phases[&phase].last_finisher, 1);
    }

    #[test]
    fn phase_timing_off_skips_state_clock_and_task_memory() {
        assert!(!enabled(None, false, false));
        assert!(enabled(None, true, false));
        assert!(enabled(None, false, true));
        assert!(enabled(Some(OsStr::new("1")), false, false));
        assert!(!enabled(Some(OsStr::new("0")), true, true));

        // No timing state installed, and address 1 cannot be dereferenced.
        // In a scored callback the compile-time false branch forwards it.
        assert_eq!(run_wave::<false>(|| record_task::<false>(1, || 42)), 42);
    }

    #[test]
    fn phase_timing_diag_child() {
        if std::env::var_os("LARP_TEST_PHASE_TIMING_CHILD").is_none() {
            return;
        }
        #[repr(C)]
        struct Phase {
            reserved: usize,
            callback: usize,
            argument: usize,
            index: u32,
            id: u32,
        }

        extern "system" fn worker(task: usize, _: usize, _: usize) -> u64 {
            // The active callback is the actual runtime worker-task binding.
            assert_ne!(task, 0);
            42
        }

        extern "system" fn render(_: usize, _: usize, _: usize, _: usize) -> u64 {
            let invoke = |id| {
                let phase = Phase {
                    reserved: 0,
                    callback: worker as *const () as usize,
                    argument: 0,
                    index: 0,
                    id,
                };
                let task = &phase as *const Phase;
                crate::hooks::phase_subrender_task::<true>(&task as *const _ as usize, 0, 0)
            };
            assert_eq!(std::thread::spawn(move || invoke(25)).join().unwrap(), 42);
            assert_eq!(std::thread::spawn(move || invoke(67)).join().unwrap(), 42);
            0
        }

        larp_core::logging::init();
        let callback = worker as *const () as usize;
        let base = callback - 0x1000;
        assert!(init(base, 0x2000));
        crate::hooks::ORIG_SUBRENDER_TASK.store(callback, Release);
        super::super::TRACKED_NATIVE_PHASES.store(render as *const () as usize, Release);
        assert_eq!(super::super::tracked_native_phases::<true>(0, 0, 0, 0), 0);
        larp_hle::modules::kernel::exit(0);
    }

    #[test]
    fn phase_timing_diag_writes_joined_worker_rows_and_top_finisher() {
        let output = std::env::temp_dir().join(format!("larp-phase-timing-{}", std::process::id()));
        std::fs::create_dir_all(&output).unwrap();
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "subrender::phase_timing::tests::phase_timing_diag_child",
            ])
            .env("LARP_TEST_PHASE_TIMING_CHILD", "1")
            .env("LARP_LOG", "info")
            .env("LARP_LOG_FILE", output.join("native-vi.log"))
            .env_remove("LARP_LOG_SYNC")
            .env_remove("LARP_PHASE_LOG")
            .env("LARP_REA_PROFILE", output.join("rea_profile.txt"))
            .env_remove("LARP_PHASE_TIMING")
            .env_remove("LARP_MINI_PIX_DUMP")
            .status()
            .unwrap();
        assert!(status.success());
        let bytes = std::fs::read(output.join("phase_timing.json")).unwrap();
        let log = std::fs::read_to_string(output.join("native-vi.log")).unwrap();
        std::fs::remove_dir_all(output).unwrap();
        assert_eq!(
            log.matches("phase_timing: phase phase_id=").count(),
            2,
            "{log}"
        );
        assert!(
            log.contains("phase_timing: wave_last_finisher rank="),
            "{log}"
        );
        let summary: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(summary["joined_waves"], 1);
        assert_eq!(summary["dropped_samples"], 0);
        assert_eq!(summary["phases"].as_array().unwrap().len(), 2);
        assert_eq!(
            summary["phases"][0]["start_offset_from_wave_start_us"]["mean"],
            0.0
        );
        assert!(
            summary["phases"][1]["start_offset_from_wave_start_us"]["mean"]
                .as_f64()
                .unwrap()
                > 0.0
        );
        assert_eq!(summary["wave_last_finishers"][0]["phase_id"], 67);
        assert_eq!(summary["wave_last_finishers"][0]["task_fn_rva"], 0x1000);
        assert_eq!(
            summary["wave_last_finishers"][0]["wave_last_finisher_count"],
            1
        );
    }
}
