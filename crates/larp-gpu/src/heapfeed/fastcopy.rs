use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once, OnceLock};
use std::thread::Thread;
use std::time::{Duration, Instant};

const DEFAULT_HELPERS: usize = 2;
const MOST_HELPERS: usize = 8;
const DEFAULT_MIN_BYTES: usize = 256 << 10;
const DEFAULT_SPIN_US: usize = 20;
const MOST_SPIN_US: usize = 1000;
const PAGE: usize = 4096;

pub(super) type Copier = fn(usize, *mut u8, usize) -> bool;

fn flag(name: &str) -> Option<String> {
    std::env::var(name).ok().map(|v| v.trim().to_owned())
}

fn parse_on(value: Option<&str>) -> bool {
    matches!(
        value.map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "true" | "on" | "yes")
    )
}

fn parse_count(value: Option<&str>, default: usize, most: usize) -> usize {
    value
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default)
        .min(most)
}

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_on(flag("LARP_HEAPFEED_FAST_COPY").as_deref()))
}

pub(super) fn min_bytes() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        parse_count(
            flag("LARP_HEAPFEED_FAST_COPY_MIN").as_deref(),
            DEFAULT_MIN_BYTES,
            usize::MAX,
        )
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Piece {
    pub(super) src: usize,
    pub(super) dst: usize,
    pub(super) len: usize,
}

pub(super) fn overlapping(pieces: &[Piece]) -> bool {
    let mut spans: Vec<(usize, usize)> = pieces
        .iter()
        .filter(|p| p.len > 0)
        .map(|p| (p.dst, p.dst + p.len))
        .collect();
    spans.sort_unstable();
    spans.windows(2).any(|w| w[1].0 < w[0].1)
}

pub(super) fn sharing_a_page(pieces: &[Piece]) -> bool {
    let mut pages: Vec<(usize, usize)> = pieces
        .iter()
        .filter(|p| p.len > 0)
        .map(|p| (p.src / PAGE, (p.src + p.len - 1) / PAGE))
        .collect();
    pages.sort_unstable();
    pages.windows(2).any(|w| w[1].0 <= w[0].1)
}

/// Returns true if any two non-empty pieces touch the same 64-byte destination
/// cache line (strictly stronger than [`overlapping`], preventing WC fill-buffer
/// partial-line collisions and data races across parallel copy helpers).
pub(super) fn shares_cache_line(pieces: &[Piece]) -> bool {
    let mut lines: Vec<(usize, usize)> = pieces
        .iter()
        .filter(|p| p.len > 0)
        .map(|p| (p.dst >> 6, (p.dst + p.len - 1) >> 6))
        .collect();
    lines.sort_unstable();
    lines.windows(2).any(|w| w[1].0 <= w[0].1)
}

fn store_fence() {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
    #[cfg(not(target_arch = "x86_64"))]
    std::sync::atomic::fence(Ordering::SeqCst);
}

#[repr(align(64))]
struct Line<T>(T);

pub(super) struct Landed {
    pub(super) faulted: Vec<bool>,
    pub(super) helped: bool,
}

struct Job {
    pieces: Vec<Piece>,
    next: Line<AtomicUsize>,
    done: Line<AtomicUsize>,
    faulted: Vec<AtomicBool>,
    helped: AtomicBool,
    copy: Copier,
    lock: Mutex<()>,
    landed: Condvar,
}

impl Job {
    fn work(&self, helper: bool) -> bool {
        let mut copied = 0;
        loop {
            let i = self.next.0.fetch_add(1, Ordering::Relaxed);
            let Some(p) = self.pieces.get(i) else { break };
            if !(self.copy)(p.src, p.dst as *mut u8, p.len) {
                self.faulted[i].store(true, Ordering::Relaxed);
            }
            copied += 1;
        }
        if copied == 0 {
            return false;
        }
        if helper {
            self.helped.store(true, Ordering::Relaxed);
        }
        store_fence();
        self.done.0.fetch_add(copied, Ordering::Release) + copied >= self.pieces.len()
    }

    fn finished(&self) -> bool {
        self.done.0.load(Ordering::Acquire) >= self.pieces.len()
    }

    fn tell_landed(&self) {
        let _held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.landed.notify_all();
    }

    fn wait_landed(&self, spin: Duration) {
        let waiting = Instant::now();
        while !self.finished() {
            if waiting.elapsed() >= spin {
                let mut held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                while !self.finished() {
                    held = self
                        .landed
                        .wait_timeout(held, Duration::from_millis(1))
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                }
                return;
            }
            std::hint::spin_loop();
        }
    }
}

pub(super) struct Pool {
    helpers: usize,
    spin: Duration,
    threads: OnceLock<Vec<Thread>>,
    job: Mutex<Option<Arc<Job>>>,
    generation: AtomicUsize,
    busy: AtomicBool,
}

impl Pool {
    pub(super) fn new(helpers: usize, spin: Duration) -> Self {
        Pool {
            helpers,
            spin,
            threads: OnceLock::new(),
            job: Mutex::new(None),
            generation: AtomicUsize::new(0),
            busy: AtomicBool::new(false),
        }
    }

    fn threads(&'static self) -> &'static [Thread] {
        self.threads.get_or_init(|| {
            let seen = self.generation.load(Ordering::Acquire);
            (0..self.helpers)
                .filter_map(|i| {
                    std::thread::Builder::new()
                        .name(format!("larp-heapfeed-copy-{i}"))
                        .spawn(move || self.serve(seen))
                        .ok()
                        .map(|h| h.thread().clone())
                })
                .collect()
        })
    }

    fn serve(&'static self, mut seen: usize) {
        loop {
            let idle = Instant::now();
            while self.generation.load(Ordering::Acquire) == seen {
                if idle.elapsed() < self.spin {
                    std::hint::spin_loop();
                } else {
                    std::thread::park();
                }
            }
            seen = self.generation.load(Ordering::Acquire);
            let job = self.job.lock().unwrap_or_else(|e| e.into_inner()).clone();
            if let Some(job) = job
                && job.work(true)
            {
                job.tell_landed();
            }
        }
    }

    pub(super) fn has_helpers(&self) -> bool {
        self.helpers > 0
    }

    pub(super) fn run(&'static self, pieces: &[Piece], copy: Copier) -> Option<Landed> {
        let threads = self.threads();
        if threads.is_empty() || self.busy.swap(true, Ordering::Acquire) {
            return None;
        }
        let job = Arc::new(Job {
            pieces: pieces.to_vec(),
            next: Line(AtomicUsize::new(0)),
            done: Line(AtomicUsize::new(0)),
            faulted: pieces.iter().map(|_| AtomicBool::new(false)).collect(),
            helped: AtomicBool::new(false),
            copy,
            lock: Mutex::new(()),
            landed: Condvar::new(),
        });
        *self.job.lock().unwrap_or_else(|e| e.into_inner()) = Some(job.clone());
        self.generation.fetch_add(1, Ordering::Release);
        for t in threads {
            t.unpark();
        }
        job.work(false);
        job.wait_landed(self.spin);
        *self.job.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.busy.store(false, Ordering::Release);
        Some(Landed {
            faulted: job
                .faulted
                .iter()
                .map(|f| f.load(Ordering::Relaxed))
                .collect(),
            helped: job.helped.load(Ordering::Relaxed),
        })
    }
}

#[cfg(feature = "diagnostics")]
static BATCHES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

#[cfg(feature = "diagnostics")]
pub(super) fn tally(shared: bool, bytes: usize) {
    let at = if shared { 0 } else { 2 };
    BATCHES[at].fetch_add(1, Ordering::Relaxed);
    BATCHES[at + 1].fetch_add(bytes as u64, Ordering::Relaxed);
}

#[cfg(feature = "diagnostics")]
pub(super) fn line(frames: f64) {
    let b: [u64; 4] = std::array::from_fn(|i| BATCHES[i].swap(0, Ordering::Relaxed));
    if b[0] + b[2] == 0 {
        return;
    }
    tracing::debug!(
        "the fed graphics heap's enqueue batches per frame (LARP_HEAPFEED_FAST_COPY): shared {:.1} ({:.2} MB), on this thread alone {:.1} ({:.2} MB)",
        b[0] as f64 / frames,
        b[1] as f64 / 1e6 / frames,
        b[2] as f64 / frames,
        b[3] as f64 / 1e6 / frames,
    );
}

pub(super) fn shared() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let helpers = parse_count(
            flag("LARP_HEAPFEED_FAST_COPY_THREADS").as_deref(),
            DEFAULT_HELPERS,
            MOST_HELPERS,
        );
        let spin = parse_count(
            flag("LARP_HEAPFEED_FAST_COPY_SPIN_US").as_deref(),
            DEFAULT_SPIN_US,
            MOST_SPIN_US,
        );
        Pool::new(helpers, Duration::from_micros(spin as u64))
    })
}

const DEFAULT_WRITEBACK_HELPERS: usize = 3;
const DEFAULT_WRITEBACK_MIN_BYTES: usize = 128 << 10;
const DEFAULT_WRITEBACK_CHUNK_BYTES: usize = 256 << 10;
const MIN_WRITEBACK_CHUNK_BYTES: usize = 64 << 10;
const MAX_WRITEBACK_CHUNK_BYTES: usize = 4 << 20;

/// Dedicated persistent copy-helper pool for `0x2678250` (`LARP_WRITEBACK_FAST=1`).
/// Spawned lazily when fast write-back executes a batch.
pub(super) fn writeback_pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let helpers = writeback_helpers();
        let spin = parse_count(
            flag("LARP_WRITEBACK_SPIN_US").as_deref(),
            DEFAULT_SPIN_US,
            MOST_SPIN_US,
        );
        Pool::new(helpers, Duration::from_micros(spin as u64))
    })
}

pub(super) fn writeback_inline() -> bool {
    static INLINE: OnceLock<bool> = OnceLock::new();
    *INLINE.get_or_init(|| inline_on(flag("LARP_WRITEBACK_INLINE").as_deref()))
}

fn inline_on(value: Option<&str>) -> bool {
    crate::perf_flags::flag_on_default_on(value)
}

pub(super) fn writeback_inline_requested() -> bool {
    static REQUESTED: OnceLock<bool> = OnceLock::new();
    *REQUESTED.get_or_init(|| parse_on(flag("LARP_WRITEBACK_INLINE").as_deref()))
}

fn writeback_helpers() -> usize {
    helpers_for(writeback_inline(), flag("LARP_WRITEBACK_THREADS").as_deref())
}

fn helpers_for(inline: bool, threads: Option<&str>) -> usize {
    if inline { 0 } else { parse_count(threads, DEFAULT_WRITEBACK_HELPERS, MOST_HELPERS) }
}

pub(super) fn writeback_banner(fast: bool) -> bool {
    static BANNER: Once = Once::new();
    let mut logged = false;
    BANNER.call_once(|| {
        tracing::info!(
            writeback_inline = writeback_inline(),
            writeback_helpers = writeback_helpers(),
            writeback_fast = fast,
            "heapfeed: writeback config"
        );
        logged = true;
    });
    logged
}

pub(super) fn writeback_min_bytes() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        parse_count(
            flag("LARP_WRITEBACK_MIN_BYTES").as_deref(),
            DEFAULT_WRITEBACK_MIN_BYTES,
            usize::MAX,
        )
    })
}

pub(super) fn writeback_chunk_bytes() -> usize {
    static CHUNK: OnceLock<usize> = OnceLock::new();
    *CHUNK.get_or_init(|| {
        let raw = parse_count(
            flag("LARP_WRITEBACK_CHUNK_BYTES").as_deref(),
            DEFAULT_WRITEBACK_CHUNK_BYTES,
            MAX_WRITEBACK_CHUNK_BYTES,
        );
        (raw.max(MIN_WRITEBACK_CHUNK_BYTES) + 4095) & !4095
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writeback_inline_stays_on_unless_switched_off_and_banner_logs_once() {
        assert!(inline_on(None));
        for on in ["1", "true", "on", "yes", ""] {
            assert!(inline_on(Some(on)), "{on}");
        }
        for off in ["0", "false", "off", "no", "FALSE", "Off"] {
            assert!(!inline_on(Some(off)), "{off}");
        }
        assert_eq!(helpers_for(true, Some("5")), 0);
        assert_eq!(helpers_for(false, None), DEFAULT_WRITEBACK_HELPERS);
        assert_eq!(helpers_for(false, Some("5")), 5);
        assert_eq!(helpers_for(false, Some("99")), MOST_HELPERS);
        assert!(writeback_banner(true));
        assert!(!writeback_banner(true));
        assert!(!writeback_banner(false));
    }

    struct Banner(Arc<Mutex<Vec<String>>>);

    impl tracing::Subscriber for Banner {
        fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            let mut line = String::new();
            event.record(&mut |field: &tracing::field::Field, value: &dyn std::fmt::Debug| {
                line += &format!("{}={value:?} ", field.name());
            });
            self.0.lock().unwrap().push(line);
        }
    }

    #[test]
    fn writeback_inline_default_and_opt_out_reach_the_pool_the_bridge_and_the_banner() {
        const CHILD: &str = "LARP_TEST_WRITEBACK_INLINE_CHILD";
        let Ok(expected) = std::env::var(CHILD) else {
            let name = concat!(
                module_path!(),
                "::writeback_inline_default_and_opt_out_reach_the_pool_the_bridge_and_the_banner"
            )
            .split_once("::")
            .unwrap()
            .1;
            for (value, expected) in [
                (None, "true 0 false"),
                (Some("1"), "true 0 true"),
                (Some("0"), "false 3 false"),
                (Some("off"), "false 3 false"),
            ] {
                let mut child = std::process::Command::new(std::env::current_exe().unwrap());
                child.args(["--exact", name, "--nocapture"]).env(CHILD, expected);
                for unset in ["LARP_WRITEBACK_INLINE", "LARP_WRITEBACK_THREADS", "LARP_P3_DIRTY_WRITEBACK"] {
                    child.env_remove(unset);
                }
                if let Some(value) = value {
                    child.env("LARP_WRITEBACK_INLINE", value);
                }
                let out = child.output().unwrap();
                let stdout = String::from_utf8_lossy(&out.stdout);
                assert!(
                    out.status.success() && stdout.contains("1 passed"),
                    "LARP_WRITEBACK_INLINE={value:?}: {stdout}{}",
                    String::from_utf8_lossy(&out.stderr),
                );
            }
            return;
        };
        let want: Vec<&str> = expected.split(' ').collect();
        let lines = Arc::new(Mutex::new(Vec::new()));
        tracing::subscriber::with_default(Banner(lines.clone()), || assert!(writeback_banner(true)));
        let banner = format!("writeback_inline={} writeback_helpers={} writeback_fast=true ", want[0], want[1]);
        assert!(lines.lock().unwrap().iter().any(|line| line.contains(&banner)), "{:?}", lines.lock().unwrap());
        assert_eq!(writeback_pool().helpers.to_string(), want[1]);
        assert_eq!(super::super::writeback_override().to_string(), want[2]);
    }

    const UNIT: usize = 64 << 10;

    fn plain_copy(src: usize, dst: *mut u8, len: usize) -> bool {
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst, len) };
        true
    }

    fn on_helper() -> bool {
        std::thread::current()
            .name()
            .is_some_and(|n| n.starts_with("larp-heapfeed-copy"))
    }

    static HELPER_STARTED: AtomicUsize = AtomicUsize::new(0);
    static HELPER_LANDED: AtomicUsize = AtomicUsize::new(0);
    static RELEASED: AtomicBool = AtomicBool::new(false);

    fn until(what: &str, done: impl Fn() -> bool) {
        let waiting = Instant::now();
        while !done() {
            assert!(waiting.elapsed() < Duration::from_secs(10), "{what}");
            std::hint::spin_loop();
        }
    }

    fn helper_held_on_a_latch(src: usize, dst: *mut u8, len: usize) -> bool {
        if on_helper() {
            HELPER_STARTED.fetch_add(1, Ordering::SeqCst);
            until("the latch was never released", || {
                RELEASED.load(Ordering::SeqCst)
            });
            plain_copy(src, dst, len);
            HELPER_LANDED.fetch_add(1, Ordering::SeqCst);
            return true;
        }
        until("no helper took a piece", || {
            HELPER_STARTED.load(Ordering::SeqCst) > 0
        });
        plain_copy(src, dst, len)
    }

    fn leaked(helpers: usize) -> &'static Pool {
        Box::leak(Box::new(Pool::new(helpers, Duration::from_micros(50))))
    }

    fn noise(len: usize, seed: u64) -> Vec<u8> {
        let mut x = seed | 1;
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect()
    }

    fn pieces_over(src: &[u8], dst: &mut [u8], seed: u64) -> Vec<Piece> {
        let mut x = seed | 1;
        let mut next = |most: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x as usize) % most
        };
        let mut out = Vec::new();
        let mut at = 0;
        while at < src.len() {
            let gap = next(97);
            let len = (1 + next(3 * UNIT + 4099)).min(src.len().saturating_sub(at + gap));
            if len == 0 {
                break;
            }
            let from = at + gap;
            out.push(Piece {
                src: src.as_ptr() as usize + from,
                dst: dst.as_mut_ptr() as usize + from,
                len,
            });
            at = from + len;
        }
        out
    }

    fn serial(pieces: &[Piece]) {
        for p in pieces {
            plain_copy(p.src, p.dst as *mut u8, p.len);
        }
    }

    static POISON: AtomicUsize = AtomicUsize::new(usize::MAX);

    fn poisoned_copy(src: usize, dst: *mut u8, len: usize) -> bool {
        let poison = POISON.load(Ordering::SeqCst);
        plain_copy(src, dst, len) && !(src..src + len).contains(&poison)
    }

    #[test]
    fn each_piece_that_faults_is_reported_and_only_that_one() {
        let src = noise(16 * UNIT, 11);
        for helpers in [1, 2, 4] {
            let pool = leaked(helpers);
            let mut dst = vec![0u8; src.len()];
            let pieces: Vec<Piece> = (0..16)
                .map(|i| Piece {
                    src: src.as_ptr() as usize + i * UNIT,
                    dst: dst.as_mut_ptr() as usize + i * UNIT,
                    len: UNIT,
                })
                .collect();
            for at in [0, 7 * UNIT + 1, 16 * UNIT - 1] {
                POISON.store(src.as_ptr() as usize + at, Ordering::SeqCst);
                let faulted = pool.run(&pieces, poisoned_copy).map(|l| l.faulted);
                POISON.store(usize::MAX, Ordering::SeqCst);
                let want: Vec<bool> = (0..16).map(|i| i == at / UNIT).collect();
                assert_eq!(faulted, Some(want), "helpers {helpers}: fault at {at}");
            }
            assert_eq!(
                pool.run(&pieces, poisoned_copy).map(|l| l.faulted),
                Some(vec![false; 16])
            );
        }
    }

    #[test]
    fn a_pool_without_helpers_shares_nothing_and_copies_nothing() {
        let src = noise(4 * UNIT, 3);
        let mut dst = vec![0u8; src.len()];
        let pieces = pieces_over(&src, &mut dst, 5);
        assert!(!leaked(0).has_helpers() && leaked(2).has_helpers());
        assert!(leaked(0).run(&pieces, plain_copy).is_none());
        assert!(dst.iter().all(|&b| b == 0));
    }

    #[test]
    fn overlapping_finds_any_two_pieces_writing_one_byte() {
        let p = |src: usize, dst: usize, len: usize| Piece { src, dst, len };
        assert!(!overlapping(&[]));
        assert!(!overlapping(&[
            p(0, 5000, 100),
            p(0, 4000, 1000),
            p(9, 5100, 1)
        ]));
        assert!(!overlapping(&[p(0, 5000, 100), p(0, 5050, 0)]));
        assert!(overlapping(&[p(0, 5000, 100), p(7, 4000, 1001)]));
        assert!(overlapping(&[p(0, 5000, 100), p(0, 5000, 100)]));
        assert!(overlapping(&[
            p(0, 9000, 1),
            p(0, 5000, 100),
            p(100, 5099, 3)
        ]));
    }

    #[test]
    fn sharing_a_page_finds_any_two_pieces_reading_one_source_page() {
        let p = |src: usize, len: usize| Piece { src, dst: 0, len };
        assert!(!sharing_a_page(&[]));
        assert!(!sharing_a_page(&[
            p(2 * PAGE, PAGE),
            p(0, 2 * PAGE),
            p(3 * PAGE, 1)
        ]));
        assert!(!sharing_a_page(&[p(0, PAGE), p(PAGE - 1, 0)]));
        assert!(sharing_a_page(&[p(0, PAGE + 1), p(2 * PAGE - 1, 1)]));
        assert!(sharing_a_page(&[
            p(5 * PAGE, 10),
            p(0, 1),
            p(5 * PAGE + 10, 1)
        ]));
        assert!(sharing_a_page(&[p(7, 1), p(7, 1)]));
    }

    #[test]
    fn pool_copy_is_byte_identical_to_serial_copy() {
        let src = noise(5 << 20, 0x5eed);
        for helpers in [1, 3] {
            let pool = leaked(helpers);
            for seed in 1..6u64 {
                let mut want = vec![0xa5u8; src.len()];
                let mut got = vec![0xa5u8; src.len()];
                serial(&pieces_over(&src, &mut want, seed));
                let pieces = pieces_over(&src, &mut got, seed);
                assert_eq!(
                    pool.run(&pieces, plain_copy).map(|l| l.faulted),
                    Some(vec![false; pieces.len()])
                );
                assert!(
                    want == got,
                    "helpers {helpers} seed {seed}: bytes differ from the serial copy"
                );
            }
        }
    }

    #[test]
    fn run_returns_only_after_helpers_land_their_pieces() {
        let pool = leaked(3);
        let src: &'static [u8] = noise(32 * UNIT, 7).leak();
        for round in 0..3 {
            HELPER_STARTED.store(0, Ordering::SeqCst);
            HELPER_LANDED.store(0, Ordering::SeqCst);
            RELEASED.store(false, Ordering::SeqCst);
            let dst: &'static mut [u8] = vec![0u8; src.len()].leak();
            let pieces: Vec<Piece> = (0..32)
                .map(|i| Piece {
                    src: src.as_ptr() as usize + i * UNIT,
                    dst: dst.as_mut_ptr() as usize + i * UNIT,
                    len: UNIT,
                })
                .collect();
            let returned = Arc::new(AtomicBool::new(false));
            let watcher = {
                let returned = returned.clone();
                std::thread::spawn(move || {
                    until("no helper took a piece", || {
                        HELPER_STARTED.load(Ordering::SeqCst) > 0
                    });
                    std::thread::sleep(Duration::from_millis(50));
                    let early = returned.load(Ordering::SeqCst);
                    RELEASED.store(true, Ordering::SeqCst);
                    early
                })
            };
            let landed = pool.run(&pieces, helper_held_on_a_latch);
            returned.store(true, Ordering::SeqCst);
            let early = watcher.join().expect("the watcher panicked");
            let started = HELPER_STARTED.load(Ordering::SeqCst);
            until("a held helper never landed", || {
                HELPER_LANDED.load(Ordering::SeqCst) == started
            });
            assert!(
                !early,
                "round {round}: run returned while a helper held a piece"
            );
            assert!(landed.is_some_and(|l| l.helped));
            assert!(dst[..] == src[..], "round {round}: bytes differ");
        }
    }

    #[test]
    fn concurrent_batches_each_copy_all_their_bytes() {
        let pool = leaked(2);
        let src = Arc::new(noise(2 << 20, 99));
        let handles: Vec<_> = (0..6u64)
            .map(|seed| {
                let src = src.clone();
                std::thread::spawn(move || {
                    for round in 0..20u64 {
                        let mut want = vec![0u8; src.len()];
                        let mut got = vec![0u8; src.len()];
                        serial(&pieces_over(&src, &mut want, seed * 31 + round));
                        let pieces = pieces_over(&src, &mut got, seed * 31 + round);
                        match pool.run(&pieces, plain_copy) {
                            Some(landed) => assert!(landed.faulted.iter().all(|&f| !f)),
                            None => serial(&pieces),
                        }
                        assert!(want == got, "batch {seed}/{round} differs");
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().expect("a batch thread panicked");
        }
    }

    #[test]
    fn flag_parsing_defaults_off_and_accepts_case_insensitive_opt_in() {
        assert!(!parse_on(None));
        for on in ["1", "true", "on", "yes", "TRUE", "ON", "YES"] {
            assert!(parse_on(Some(on)), "value={on:?}");
        }
        for off in ["0", "false", "off", "no", "FALSE", "OFF", "NO", "", "bogus"] {
            assert!(!parse_on(Some(off)), "value={off:?}");
        }
        assert_eq!(parse_count(None, 2, 8), 2);
        assert_eq!(parse_count(Some("5"), 2, 8), 5);
        assert_eq!(parse_count(Some("99"), 2, 8), 8);
        assert_eq!(parse_count(Some("x"), 2, 8), 2);
    }

    #[test]
    fn shares_cache_line_detects_same_64b_line_and_allows_adjacent_lines() {
        let ok = [
            Piece { src: 0x1000, dst: 0x2000, len: 64 },
            Piece { src: 0x1040, dst: 0x2040, len: 64 },
            Piece { src: 0x1080, dst: 0x2080, len: 128 },
        ];
        assert!(!shares_cache_line(&ok));

        let same_line = [
            Piece { src: 0x1000, dst: 0x2000, len: 32 },
            Piece { src: 0x1020, dst: 0x2020, len: 32 },
        ];
        assert!(shares_cache_line(&same_line));

        let overlapping_dst = [
            Piece { src: 0x1000, dst: 0x2000, len: 128 },
            Piece { src: 0x2000, dst: 0x2040, len: 64 },
        ];
        assert!(shares_cache_line(&overlapping_dst));
    }
}
