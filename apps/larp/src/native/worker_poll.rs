use std::sync::OnceLock;
use std::sync::atomic::{
    AtomicU32, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};

use crate::hooks::worker_events::TSC_PER_US;
use crate::thread_policy::pool_running;
use crate::title_opt::priority_scan::scan;

const TAKE_CALL: usize = 0x0221_c259;
const TAKE_RETURN: usize = 0x0221_c261;
const TAKE_BYTES: [u8; 11] = [0x48, 0x89, 0xf9, 0xe8, 0x8f, 0x17, 0xb8, 0x02, 0x48, 0x85, 0xc0];
const SLOT_AWAKE: usize = 0x10;
const SLOT_INDEX: usize = 0x20;
const POOL_ID: usize = 0x10;
const POOL_LINKED: usize = 0x30;
const JOB_POOLS: usize = 2;
const EVERY_JOB_POOL: u32 = (1 << JOB_POOLS) - 1;
const DEFAULT_POOLS: u32 = 0b01;
const DEFAULT_MAX_SPINNERS: u32 = 3;
const MAX_WORKERS: usize = 16;
const WAKE_SHARDS: usize = 32;
const PAUSES_PER_LOOK: u32 = 16;
const MAX_WINDOW_US: u64 = 200;

static ARMED: Armed = Armed::new();
static SPINNERS: [Spinners; JOB_POOLS] = [const { Spinners::new() }; JOB_POOLS];
static WORKERS: [[WorkerTally; MAX_WORKERS]; JOB_POOLS] =
    [const { [const { WorkerTally::new() }; MAX_WORKERS] }; JOB_POOLS];
static WAKES: [[WakeTally; JOB_POOLS]; WAKE_SHARDS] = [const { [const { WakeTally::new() }; JOB_POOLS] }; WAKE_SHARDS];

#[repr(align(64))]
struct Armed {
    title_take: AtomicUsize,
    window_ticks: [AtomicU64; JOB_POOLS],
    pools: AtomicU32,
    max_spinners: AtomicU32,
}

impl Armed {
    const fn new() -> Self {
        Self {
            title_take: AtomicUsize::new(0),
            window_ticks: [const { AtomicU64::new(0) }; JOB_POOLS],
            pools: AtomicU32::new(0),
            max_spinners: AtomicU32::new(0),
        }
    }
}

#[repr(align(64))]
struct Spinners {
    active: AtomicU32,
}

const _: () = assert!(size_of::<Spinners>() == 64);

impl Spinners {
    const fn new() -> Self {
        Self { active: AtomicU32::new(0) }
    }
}

struct SpinnerGuard<'a>(&'a AtomicU32);

impl<'a> SpinnerGuard<'a> {
    fn claim(active: &'a AtomicU32, max: u32) -> Option<Self> {
        let mut spinning = active.load(Relaxed);
        while spinning < max {
            match active.compare_exchange_weak(spinning, spinning + 1, Acquire, Relaxed) {
                Ok(_) => return Some(Self(active)),
                Err(now) => spinning = now,
            }
        }
        None
    }
}

impl Drop for SpinnerGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Release);
    }
}

#[repr(align(64))]
struct WorkerTally {
    entries: AtomicU64,
    hits: AtomicU64,
    linked_hits: AtomicU64,
    timeouts: AtomicU64,
    skipped: AtomicU64,
    capped: AtomicU64,
    ticks: AtomicU64,
    hit_ticks: AtomicU64,
}

const _: () = assert!(size_of::<WorkerTally>() == 64);

impl WorkerTally {
    const fn new() -> Self {
        Self {
            entries: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            linked_hits: AtomicU64::new(0),
            timeouts: AtomicU64::new(0),
            skipped: AtomicU64::new(0),
            capped: AtomicU64::new(0),
            ticks: AtomicU64::new(0),
            hit_ticks: AtomicU64::new(0),
        }
    }
}

#[repr(align(64))]
struct WakeTally {
    calls: AtomicU64,
    claims: AtomicU64,
    signals: AtomicU64,
}

impl WakeTally {
    const fn new() -> Self {
        Self { calls: AtomicU64::new(0), claims: AtomicU64::new(0), signals: AtomicU64::new(0) }
    }
}

fn add_as_only_writer(counter: &AtomicU64, n: u64) {
    counter.store(counter.load(Relaxed).wrapping_add(n), Relaxed);
}

pub(crate) fn default_poll_for_threads(logical_threads: usize) -> (u32, u32) {
    if logical_threads < 8 {
        (0, 0)
    } else {
        (15, ((logical_threads / 4) as u32).min(3))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Settings {
    logical_threads: usize,
    window_us: u64,
    pools: u32,
    max_spinners: u32,
}

impl Settings {
    fn parse(logical_threads: usize, window: Option<&str>, pools: Option<&str>, max_spinners: Option<&str>) -> Self {
        let (default_us, mut cap) = default_poll_for_threads(logical_threads);
        let window_us = window.map_or(u64::from(default_us), parse_window);
        if cap == 0 && window_us > 0 {
            cap = DEFAULT_MAX_SPINNERS;
        }
        Self {
            logical_threads,
            window_us,
            pools: parse_pools(pools),
            max_spinners: parse_max_spinners(max_spinners, cap),
        }
    }

    fn polls(self) -> bool {
        self.window_us != 0 && self.pools != 0
    }

    fn polls_pool(self, id: usize) -> bool {
        self.window_us != 0 && self.pools >> id & 1 != 0
    }

    fn pool_spec(self) -> &'static str {
        match self.pools {
            0b01 => "0",
            0b10 => "1",
            0b11 => "0,1",
            _ => "none",
        }
    }
}

fn parse_window(raw: &str) -> u64 {
    let raw = raw.trim();
    raw.parse::<u64>().map(|us| us.min(MAX_WINDOW_US)).unwrap_or_else(|_| {
        tracing::warn!(value = raw, "LARP_WORKER_POLL_US is not a number of microseconds; worker poll stays off");
        0
    })
}

fn parse_pools(raw: Option<&str>) -> u32 {
    let raw = raw.unwrap_or_default().trim().to_ascii_lowercase();
    match raw.as_str() {
        "" => return DEFAULT_POOLS,
        "both" => return EVERY_JOB_POOL,
        "none" | "off" => return 0,
        _ => {}
    }
    let mut asked = 0u32;
    for c in raw.chars().filter(|c| !matches!(c, ',' | ' ')) {
        let Some(id) = c.to_digit(10) else {
            tracing::warn!(value = raw, "LARP_WORKER_POLL_POOLS is not a list of pools; worker poll stays off");
            return 0;
        };
        asked |= 1 << id;
    }
    if asked & !EVERY_JOB_POOL != 0 {
        tracing::warn!(value = raw, "LARP_WORKER_POLL_POOLS names pools that never poll; only 0 and 1 can");
    }
    asked & EVERY_JOB_POOL
}

fn parse_max_spinners(raw: Option<&str>, default: u32) -> u32 {
    let raw = raw.unwrap_or_default().trim();
    if raw.is_empty() {
        return default;
    }
    raw.parse().unwrap_or_else(|_| {
        tracing::warn!(value = raw, "LARP_WORKER_POLL_MAX_SPINNERS is not a count; {default} workers may poll");
        default
    })
}

fn settings() -> Settings {
    static SETTINGS: OnceLock<Settings> = OnceLock::new();
    *SETTINGS.get_or_init(|| {
        let env = |name| std::env::var_os(name).map(|s| s.to_string_lossy().into_owned());
        Settings::parse(
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
            env("LARP_WORKER_POLL_US").as_deref(),
            env("LARP_WORKER_POLL_POOLS").as_deref(),
            env("LARP_WORKER_POLL_MAX_SPINNERS").as_deref(),
        )
    })
}

pub(crate) fn requested() -> bool {
    settings().polls()
}

pub(crate) fn start(base: usize) {
    let (settings, per_us) = (settings(), TSC_PER_US.load(Acquire));
    let enabled = unsafe { arm(base, settings, per_us) };
    for line in banner(settings, per_us, enabled) {
        #[cfg(test)]
        println!("{line}");
        tracing::info!("{line}");
    }
    if enabled {
        #[cfg(test)]
        assert_eq!(ARMED.max_spinners.load(Relaxed), settings.max_spinners);
        larp_hle::modules::lifecycle::log_at_exit(report);
    }
}

unsafe fn arm(base: usize, settings: Settings, per_us: u64) -> bool {
    if !settings.polls() || per_us == 0 {
        return false;
    }
    let found = unsafe { ((base + TAKE_CALL) as *const [u8; TAKE_BYTES.len()]).read_unaligned() };
    if found != TAKE_BYTES {
        tracing::warn!("worker_poll: the title's take site does not match; worker poll stays off");
        return false;
    }
    for (id, window) in ARMED.window_ticks.iter().enumerate() {
        window.store(if settings.polls_pool(id) { settings.window_us * per_us } else { 0 }, Relaxed);
    }
    ARMED.max_spinners.store(settings.max_spinners, Relaxed);
    ARMED.pools.store(settings.pools, Relaxed);
    ARMED.title_take.store(base + TAKE_RETURN, Release);
    true
}

fn banner(settings: Settings, per_us: u64, enabled: bool) -> [String; 3] {
    let (us, pools, max) = (settings.window_us, settings.pool_spec(), settings.max_spinners);
    [
        format!("LARP_WORKER_POLL_US={us} LARP_WORKER_POLL_POOLS={pools} LARP_WORKER_POLL_MAX_SPINNERS={max} ticks_per_us={per_us} enabled={enabled} logical_threads={}", settings.logical_threads),
        format!("LARP_WORKER_POLL_POOLS={pools} pool 1 on={}; pools 2 and 3 never poll", settings.pools & 0b10 != 0),
        format!("LARP_WORKER_POLL_MAX_SPINNERS={max} cap on={}", max != 0),
    ]
}

#[cfg(test)]
pub(crate) fn take_return() -> usize {
    ARMED.title_take.load(Acquire)
}

#[cfg(test)]
pub(crate) fn polled_pools() -> Vec<usize> {
    (0..JOB_POOLS).filter(|&id| ARMED.window_ticks[id].load(Relaxed) != 0).collect()
}

#[unsafe(naked)]
pub(crate) unsafe extern "win64" fn take(pool: *mut u8) -> u64 {
    core::arch::naked_asm!("mov rdx, [rsp]", "mov r8, rsi", "jmp {take}", take = sym take_from)
}

unsafe extern "win64" fn take_from(pool: *mut u8, caller: usize, slot: usize) -> u64 {
    unsafe {
        let job = scan(pool);
        if job != 0 || caller != ARMED.title_take.load(Acquire) {
            return job;
        }
        match window_ticks(pool) {
            0 => 0,
            window => poll_before_sleep(pool, slot, window),
        }
    }
}

unsafe fn pool_id(pool: usize) -> usize {
    unsafe { ((pool + POOL_ID) as *const u32).read() as usize }
}

unsafe fn window_ticks(pool: *mut u8) -> u64 {
    ARMED.window_ticks.get(unsafe { pool_id(pool as usize) }).map_or(0, |window| window.load(Relaxed))
}

unsafe fn worker_tally(id: usize, slot: usize) -> Option<&'static WorkerTally> {
    let index = unsafe { ((slot + SLOT_INDEX) as *const u32).read() } as usize;
    WORKERS.get(id)?.get(index)
}

unsafe fn take_linked(pool: *mut u8) -> u64 {
    unsafe {
        let linked = AtomicUsize::from_ptr(pool.add(POOL_LINKED).cast()).load(Acquire);
        if linked == 0 { 0 } else { scan(linked as *mut u8) }
    }
}

#[inline(never)]
unsafe fn poll_before_sleep(pool: *mut u8, slot: usize, window: u64) -> u64 {
    unsafe {
        let id = pool_id(pool as usize);
        let Some(tally) = worker_tally(id, slot) else {
            return 0;
        };
        let job = take_linked(pool);
        if job != 0 {
            return job;
        }
        add_as_only_writer(&tally.entries, 1);
        if AtomicU32::from_ptr((slot + SLOT_AWAKE) as *mut u32).load(Relaxed) == 0 {
            add_as_only_writer(&tally.skipped, 1);
            return 0;
        }
        let max = ARMED.max_spinners.load(Relaxed);
        let spinner = if max == 0 { None } else { SpinnerGuard::claim(&SPINNERS[id].active, max) };
        if max != 0 && spinner.is_none() {
            add_as_only_writer(&tally.capped, 1);
            return 0;
        }
        let start = core::arch::x86_64::_rdtsc();
        loop {
            for _ in 0..PAUSES_PER_LOOK {
                std::hint::spin_loop();
            }
            let own = scan(pool);
            let job = if own != 0 { own } else { take_linked(pool) };
            let spent = core::arch::x86_64::_rdtsc().wrapping_sub(start);
            if job != 0 {
                add_as_only_writer(&tally.hits, 1);
                add_as_only_writer(&tally.linked_hits, u64::from(own == 0));
                add_as_only_writer(&tally.ticks, spent);
                add_as_only_writer(&tally.hit_ticks, spent);
                return job;
            }
            if spent >= window || !pool_running(pool as usize) {
                add_as_only_writer(&tally.timeouts, 1);
                add_as_only_writer(&tally.ticks, spent);
                return 0;
            }
        }
    }
}

fn wake_shard() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static SHARD: usize = NEXT.fetch_add(1, Relaxed) % WAKE_SHARDS;
    }
    SHARD.try_with(|&shard| shard).unwrap_or(0)
}

pub(crate) unsafe fn note_wake(pool: usize, claims: u32, signals: u64) {
    let counted = ARMED.pools.load(Relaxed);
    if counted == 0 {
        return;
    }
    let id = unsafe { pool_id(pool) };
    if id >= JOB_POOLS || counted >> id & 1 == 0 {
        return;
    }
    let tally = &WAKES[wake_shard()][id];
    tally.calls.fetch_add(1, Relaxed);
    if claims != 0 {
        tally.claims.fetch_add(claims.into(), Relaxed);
    }
    if signals != 0 {
        tally.signals.fetch_add(signals, Relaxed);
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Totals {
    entries: u64,
    hits: u64,
    linked_hits: u64,
    timeouts: u64,
    skipped: u64,
    capped: u64,
    ticks: u64,
    hit_ticks: u64,
    wake_calls: u64,
    wake_claims: u64,
    wake_signals: u64,
}

fn totals(pool: usize) -> Totals {
    let workers = |field: fn(&WorkerTally) -> &AtomicU64| WORKERS[pool].iter().map(|t| field(t).load(Relaxed)).sum();
    let wakes = |field: fn(&WakeTally) -> &AtomicU64| WAKES.iter().map(|shard| field(&shard[pool]).load(Relaxed)).sum();
    Totals {
        entries: workers(|t| &t.entries),
        hits: workers(|t| &t.hits),
        linked_hits: workers(|t| &t.linked_hits),
        timeouts: workers(|t| &t.timeouts),
        skipped: workers(|t| &t.skipped),
        capped: workers(|t| &t.capped),
        ticks: workers(|t| &t.ticks),
        hit_ticks: workers(|t| &t.hit_ticks),
        wake_calls: wakes(|t| &t.calls),
        wake_claims: wakes(|t| &t.claims),
        wake_signals: wakes(|t| &t.signals),
    }
}

fn average_us(ticks: u64, count: u64, per_us: u64) -> f64 {
    ticks as f64 / count.max(1) as f64 / per_us.max(1) as f64
}

fn summary(pool: usize, t: Totals, window: u64, max_spinners: u32, per_us: u64) -> String {
    format!(
        "worker_poll: poll_us={} pool={pool} max_spinners={max_spinners} poll_entries={} poll_hits={} poll_hits_linked={} poll_timeouts={} poll_skipped={} poll_capped={} poll_cycles={} poll_avg_us={:.2} poll_hit_avg_us={:.2} wake_calls={} wake_claims={} wake_signals={} at=exit",
        window / per_us.max(1),
        t.entries,
        t.hits,
        t.linked_hits,
        t.timeouts,
        t.skipped,
        t.capped,
        t.ticks,
        average_us(t.ticks, t.hits + t.timeouts, per_us),
        average_us(t.hit_ticks, t.hits, per_us),
        t.wake_calls,
        t.wake_claims,
        t.wake_signals,
    )
}

fn report() {
    let (max_spinners, per_us) = (ARMED.max_spinners.load(Relaxed), TSC_PER_US.load(Relaxed));
    for (pool, window) in ARMED.window_ticks.iter().enumerate() {
        let window = window.load(Relaxed);
        if window != 0 {
            tracing::info!("{}", summary(pool, totals(pool), window, max_spinners, per_us));
        }
    }
}

#[cfg(test)]
#[path = "worker_poll/tests.rs"]
mod tests;
