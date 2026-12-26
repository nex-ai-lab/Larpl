use super::*;
use crate::hooks::{SYSDEP_FUTEX_READY, sysdep_wake_workers, sysdep_worker_wait, worker_events};
use crate::thread_policy::sysdep_fake::{Crew, Pool};
use crate::thread_policy::wake_exact;
use larp_recomp::sync::recomp_mpmc_priority_push;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::SeqCst};
use std::sync::{Barrier, Mutex, MutexGuard};
use std::time::{Duration, Instant};

const TOP: i32 = 6;
const RENDER_WORKERS: usize = 8;
const UPDATE_WORKERS: usize = 5;
const STRANDED_US: u64 = 25_000;
const LONG_WINDOW: u64 = 20_000_000_000;

static ALONE: Mutex<()> = Mutex::new(());

fn alone() -> MutexGuard<'static, ()> {
    ALONE.lock().unwrap_or_else(|e| e.into_inner())
}

#[unsafe(naked)]
unsafe extern "win64" fn title_take_site(pool: usize, slot: usize) -> u64 {
    core::arch::naked_asm!(
        "test rcx, rcx",
        "jz 3f",
        "push rsi",
        "sub rsp, 0x20",
        "mov rsi, rdx",
        "call {take}",
        "2:",
        "add rsp, 0x20",
        "pop rsi",
        "ret",
        "3:",
        "lea rax, [rip + 2b]",
        "ret",
        take = sym take,
    )
}

fn arm_take_site() {
    ARMED.title_take.store(unsafe { title_take_site(0, 0) } as usize, SeqCst);
}

fn arm_like_the_title(settings: Settings, per_us: u64) -> bool {
    static SITE: [u8; TAKE_BYTES.len()] = TAKE_BYTES;
    let armed = unsafe { arm((SITE.as_ptr() as usize).wrapping_sub(TAKE_CALL), settings, per_us) };
    if armed {
        arm_take_site();
    }
    armed
}

fn disarm() {
    ARMED.title_take.store(0, SeqCst);
    ARMED.pools.store(0, SeqCst);
    ARMED.max_spinners.store(0, SeqCst);
    for window in &ARMED.window_ticks {
        window.store(0, SeqCst);
    }
}

fn spinning(id: usize) -> u32 {
    SPINNERS[id].active.load(SeqCst)
}

fn rdtsc() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}

fn measured_ticks_per_us() -> u64 {
    let (ticks, began) = (rdtsc(), Instant::now());
    std::thread::sleep(Duration::from_millis(30));
    ((rdtsc() - ticks) / (began.elapsed().as_micros() as u64).max(1)).max(1)
}

fn pool(id: u32) -> Pool {
    let pool = Pool::new(TOP);
    pool.set_id(id);
    pool.set_running(true);
    pool
}

fn word(at: usize) -> &'static AtomicUsize {
    unsafe { &*(at as *const AtomicUsize) }
}

fn spin_for(us: u64) {
    let until = Instant::now() + Duration::from_micros(us);
    while Instant::now() < until {
        std::hint::spin_loop();
    }
}

fn since(before: Totals, after: Totals) -> Totals {
    Totals {
        entries: after.entries - before.entries,
        hits: after.hits - before.hits,
        linked_hits: after.linked_hits - before.linked_hits,
        timeouts: after.timeouts - before.timeouts,
        skipped: after.skipped - before.skipped,
        capped: after.capped - before.capped,
        ticks: after.ticks - before.ticks,
        hit_ticks: after.hit_ticks - before.hit_ticks,
        wake_calls: after.wake_calls - before.wake_calls,
        wake_claims: after.wake_claims - before.wake_claims,
        wake_signals: after.wake_signals - before.wake_signals,
    }
}

#[test]
fn defaults_and_overrides_follow_logical_thread_count() {
    for threads in [1, 2, 4, 6, 7, 8, 10, 11, 12, 16, 24, 32] {
        let expected = match threads {
            1..=7 => (0, 0),
            8..=11 => (15, 2),
            _ => (15, 3),
        };
        assert_eq!(default_poll_for_threads(threads), expected);
        let defaults = Settings::parse(threads, None, None, None);
        assert_eq!((defaults.window_us, defaults.pools, defaults.max_spinners), (expected.0.into(), 1, expected.1));
        assert!(!Settings::parse(threads, Some("0"), None, None).polls());
        let forced = Settings::parse(threads, Some("10"), None, None);
        assert_eq!((forced.window_us, forced.max_spinners), (10, if expected.1 == 2 { 2 } else { 3 }));
        assert_eq!(Settings::parse(threads, Some("20"), None, Some("0")).max_spinners, 0);
        assert_eq!(Settings::parse(threads, Some("20"), None, Some("1")).max_spinners, 1);
    }
}

#[test]
fn explicit_window_is_bounded() {
    for raw in ["", "  ", "0", "off", "-1", "30us"] {
        assert_eq!(parse_window(raw), 0, "{raw:?}");
    }
    for (raw, us) in [(" 15 ", 15), ("10", 10), ("20", 20), ("30", 30), ("50", 50), ("200", 200), ("5000", 200)] {
        assert_eq!(parse_window(raw), us, "{raw:?}");
    }
}

#[test]
fn pools_default_to_zero_and_never_reach_two_or_three() {
    for raw in [None, Some(""), Some(" "), Some("0"), Some(" 0 "), Some("0,2"), Some("0,3"), Some("023")] {
        assert_eq!(parse_pools(raw), 0b01, "{raw:?}");
    }
    for raw in ["0,1", "01", "both", "BOTH", "0, 1", "1,0", "0,1,2,3", "0123"] {
        assert_eq!(parse_pools(Some(raw)), 0b11, "{raw:?}");
    }
    assert_eq!(parse_pools(Some("1")), 0b10);
    for raw in ["none", "off", "Off", "2", "3", "2,3", "9", "all", "-1", "0;1", "0\u{fffd}"] {
        assert_eq!(parse_pools(Some(raw)), 0, "{raw:?}");
    }
}

#[test]
fn max_spinners_defaults_to_three_and_zero_lifts_the_cap() {
    for raw in [None, Some(""), Some(" "), Some("3"), Some("-1"), Some("two"), Some("2.5"), Some("99999999999")] {
        assert_eq!(parse_max_spinners(raw, 3), 3, "{raw:?}");
    }
    for (raw, max) in [("0", 0), ("1", 1), ("2", 2), (" 4 ", 4), ("8", 8)] {
        assert_eq!(parse_max_spinners(Some(raw), 3), max, "{raw:?}");
    }
}

#[test]
fn a_zero_window_or_no_pools_arms_nothing() {
    let _alone = alone();
    let nothing = (0, 0, vec![]);
    let armed = || (take_return(), ARMED.pools.load(SeqCst), polled_pools());
    disarm();
    for (us, pools) in
        [(Some("0"), None), (Some("0"), Some("0,1")), (Some("15"), Some("none")), (Some("15"), Some("2,3"))]
    {
        let settings = Settings::parse(16, us, pools, None);
        assert!(!settings.polls() && !arm_like_the_title(settings, 1000), "{us:?} {pools:?}");
        assert_eq!(armed(), nothing, "{us:?} {pools:?}");
    }
    let settings = Settings::parse(16, Some("15"), None, None);
    assert!(!arm_like_the_title(settings, 0));
    let changed = [0u8; TAKE_BYTES.len()];
    assert!(!unsafe { arm((changed.as_ptr() as usize).wrapping_sub(TAKE_CALL), settings, 1000) });
    assert_eq!(armed(), nothing);
    assert!(arm_like_the_title(settings, 1000));
    assert_eq!((ARMED.pools.load(SeqCst), polled_pools(), ARMED.max_spinners.load(SeqCst)), (0b01, vec![0], 3));
    assert_eq!(ARMED.window_ticks[0].load(SeqCst), 15_000);
    disarm();
}

fn pools_that_reach_a_linked_job(pools: Option<&str>) -> Vec<u32> {
    assert!(arm_like_the_title(Settings::parse(16, Some("200"), pools, None), 1000));
    let reached = (0..4)
        .filter(|&id| {
            let (own, linked) = (pool(id), pool(7));
            own.link_to(Some(&linked));
            let crew = Crew::new(&own, 1);
            linked.push(2, 0x55);
            let taken = unsafe { title_take_site(own.at(), crew.slot(0)) };
            assert_eq!(linked.pop(2), (taken == 0).then_some(0x55), "pool {id}");
            taken == 0x55
        })
        .collect();
    disarm();
    reached
}

#[test]
fn only_the_selected_job_pools_look_past_their_own_queue() {
    let _alone = alone();
    for (pools, reached) in [
        (None, vec![0]),
        (Some("0"), vec![0]),
        (Some("1"), vec![1]),
        (Some("0,1"), vec![0, 1]),
        (Some("0,1,2,3"), vec![0, 1]),
    ] {
        assert_eq!(pools_that_reach_a_linked_job(pools), reached, "{pools:?}");
    }
}

#[test]
fn a_pool_left_out_counts_nothing() {
    let _alone = alone();
    assert!(arm_like_the_title(Settings::parse(16, Some("1"), None, None), 1));
    let before = [totals(0), totals(1)];
    for id in 0..4 {
        let pool = pool(id);
        let crew = Crew::new(&pool, 1);
        assert_eq!(unsafe { title_take_site(pool.at(), crew.slot(0)) }, 0);
        unsafe { note_wake(pool.at(), 2, 1) };
    }
    disarm();
    let polled = since(before[0], totals(0));
    assert_eq!((polled.entries, polled.timeouts), (1, 1));
    assert_eq!((polled.wake_calls, polled.wake_claims, polled.wake_signals), (1, 2, 1));
    assert_eq!(totals(1), before[1]);
}

fn most_inside_at_once(max: u32) -> u32 {
    const THREADS: usize = 8;
    let (active, inside, most) = (AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0));
    let together = Barrier::new(THREADS);
    std::thread::scope(|scope| {
        for _ in 0..THREADS {
            scope.spawn(|| {
                together.wait();
                for _ in 0..20_000 {
                    if let Some(_spinner) = SpinnerGuard::claim(&active, max) {
                        most.fetch_max(inside.fetch_add(1, SeqCst) + 1, SeqCst);
                        std::hint::spin_loop();
                        inside.fetch_sub(1, SeqCst);
                    }
                }
            });
        }
    });
    assert_eq!(active.load(SeqCst), 0, "max={max}");
    most.load(SeqCst)
}

#[test]
fn claims_never_pass_the_cap_and_are_all_given_back() {
    for max in 1..=4 {
        assert!((1..=max).contains(&most_inside_at_once(max)), "max={max}");
    }
    assert!((0..3).any(|_| most_inside_at_once(8) > 4), "the threads never overlapped enough to test the cap");
}

#[test]
fn a_claim_is_given_back_when_its_holder_panics() {
    let active = AtomicU32::new(0);
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _spinner = SpinnerGuard::claim(&active, 1).unwrap();
        assert!(SpinnerGuard::claim(&active, 1).is_none());
        panic!("while holding a claim");
    }));
    assert!(panicked.is_err());
    assert_eq!(active.load(SeqCst), 0);
}

fn a_full_crew_runs_dry(max: u32) -> Totals {
    let own = pool(0);
    let crew = Crew::new(&own, RENDER_WORKERS);
    let before = totals(0);
    ARMED.max_spinners.store(max, SeqCst);
    let capped = if max == 0 { 0 } else { (RENDER_WORKERS as u32).saturating_sub(max) };
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..RENDER_WORKERS)
            .map(|i| {
                let (at, slot) = (own.at(), crew.slot(i));
                scope.spawn(move || unsafe { poll_before_sleep(at as *mut u8, slot, LONG_WINDOW) })
            })
            .collect();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let now = since(before, totals(0));
            assert!(spinning(0) <= max, "max={max}");
            if (now.entries, now.capped) == (RENDER_WORKERS as u64, capped.into()) {
                break;
            }
            assert!(Instant::now() < deadline, "max={max} {now:?}");
        }
        assert!(workers.iter().filter(|w| !w.is_finished()).count() as u32 >= RENDER_WORKERS as u32 - capped);
        assert_eq!(spinning(0), max.min(RENDER_WORKERS as u32));
        own.set_running(false);
        for worker in workers {
            assert_eq!(worker.join().unwrap(), 0);
        }
    });
    disarm();
    assert_eq!((spinning(0), spinning(1)), (0, 0));
    since(before, totals(0))
}

#[test]
fn a_dry_pool_spins_only_as_many_workers_as_the_cap() {
    let _alone = alone();
    for (max, capped) in [(1, 7), (2, 6), (3, 5), (4, 4), (8, 0), (0, 0)] {
        let t = a_full_crew_runs_dry(max);
        assert_eq!((t.entries, t.capped, t.timeouts), (8, capped, 8 - capped), "max={max}");
        check_tallies(t);
    }
}

#[test]
fn a_capped_worker_returns_without_spinning_and_only_for_its_own_pool() {
    let _alone = alone();
    let held: Vec<_> = (0..3).map(|_| SpinnerGuard::claim(&SPINNERS[0].active, 3).unwrap()).collect();
    ARMED.max_spinners.store(3, SeqCst);
    let before = [totals(0), totals(1)];
    for id in [0, 1] {
        let pool = pool(id);
        let crew = Crew::new(&pool, 1);
        assert_eq!(unsafe { poll_before_sleep(pool.at() as *mut u8, crew.slot(0), 1) }, 0);
    }
    let [own, other] = [since(before[0], totals(0)), since(before[1], totals(1))];
    assert_eq!((own.entries, own.capped, own.timeouts, own.ticks), (1, 1, 0, 0));
    assert_eq!((other.entries, other.capped, other.timeouts), (1, 0, 1));
    assert_eq!((spinning(0), spinning(1)), (3, 0));
    drop(held);
    disarm();
    assert_eq!(spinning(0), 0);
}

#[test]
fn a_hit_gives_its_claim_back() {
    let _alone = alone();
    ARMED.max_spinners.store(1, SeqCst);
    let (own, linked) = (pool(0), pool(1));
    let crew = Crew::new(&own, 1);
    let spun = |act: &dyn Fn()| {
        while_polling(&own, &crew, || {
            while spinning(0) != 1 {
                std::hint::spin_loop();
            }
            act();
        })
    };
    assert_eq!(spun(&|| own.push(4, 0x99)), 0x99);
    assert_eq!(spinning(0), 0);
    linked.push(0, 0x42);
    assert_eq!(spun(&|| word(own.at() + POOL_LINKED).store(linked.at(), SeqCst)), 0x42);
    assert_eq!(spinning(0), 0);
    disarm();
}

#[test]
fn banner_names_every_setting_where_the_score_report_reads_them() {
    let lines = |us, pools, max, enabled| banner(Settings::parse(16, us, pools, max), 4691, enabled);
    assert_eq!(
        lines(None, None, None, true),
        [
            "LARP_WORKER_POLL_US=15 LARP_WORKER_POLL_POOLS=0 LARP_WORKER_POLL_MAX_SPINNERS=3 ticks_per_us=4691 enabled=true logical_threads=16",
            "LARP_WORKER_POLL_POOLS=0 pool 1 on=false; pools 2 and 3 never poll",
            "LARP_WORKER_POLL_MAX_SPINNERS=3 cap on=true",
        ]
    );
    assert_eq!(
        lines(Some("30"), Some("both"), Some("0"), true),
        [
            "LARP_WORKER_POLL_US=30 LARP_WORKER_POLL_POOLS=0,1 LARP_WORKER_POLL_MAX_SPINNERS=0 ticks_per_us=4691 enabled=true logical_threads=16",
            "LARP_WORKER_POLL_POOLS=0,1 pool 1 on=true; pools 2 and 3 never poll",
            "LARP_WORKER_POLL_MAX_SPINNERS=0 cap on=false",
        ]
    );
    assert!(lines(Some("15"), Some("off"), None, false)[1].starts_with("LARP_WORKER_POLL_POOLS=none pool 1 on=false"));
}

#[test]
fn only_the_take_site_polls() {
    let _alone = alone();
    let pool = pool(0);
    let crew = Crew::new(&pool, 1);
    let before = totals(0);
    ARMED.window_ticks[0].store(1, SeqCst);
    ARMED.title_take.store(1, SeqCst);
    assert_eq!(unsafe { title_take_site(pool.at(), crew.slot(0)) }, 0);
    assert_eq!(totals(0), before);
    arm_take_site();
    assert_eq!(unsafe { title_take_site(pool.at(), crew.slot(0)) }, 0);
    let polled = since(before, totals(0));
    assert_eq!((polled.entries, polled.hits, polled.timeouts), (1, 0, 1));
    pool.push(3, 0x77);
    assert_eq!(unsafe { title_take_site(pool.at(), crew.slot(0)) }, 0x77);
    assert_eq!(since(before, totals(0)).entries, 1);
    disarm();
}

#[test]
fn single_worker_pools_never_poll() {
    let _alone = alone();
    for id in [2, 3, 7] {
        let pool = pool(id);
        let crew = Crew::new(&pool, 1);
        assert_eq!(unsafe { poll_before_sleep(pool.at() as *mut u8, crew.slot(0), LONG_WINDOW) }, 0);
    }
}

#[test]
fn a_zero_window_neither_polls_nor_counts() {
    let _alone = alone();
    disarm();
    arm_take_site();
    let (own, linked) = (pool(1), pool(0));
    own.link_to(Some(&linked));
    linked.push(2, 0x55);
    let crew = Crew::new(&own, 1);
    let before = totals(1);
    assert_eq!(unsafe { title_take_site(own.at(), crew.slot(0)) }, 0);
    assert_eq!(totals(1), before);
    disarm();
}

#[test]
fn a_worker_already_marked_asleep_does_not_poll() {
    let _alone = alone();
    let pool = pool(0);
    let crew = Crew::new(&pool, 1);
    crew.awake(0).store(0, SeqCst);
    let before = totals(0);
    assert_eq!(unsafe { poll_before_sleep(pool.at() as *mut u8, crew.slot(0), LONG_WINDOW) }, 0);
    let counted = since(before, totals(0));
    assert_eq!((counted.entries, counted.skipped, counted.timeouts), (1, 1, 0));
}

#[test]
fn a_linked_job_already_waiting_is_not_a_poll_hit() {
    let _alone = alone();
    let (own, linked) = (pool(1), pool(0));
    own.link_to(Some(&linked));
    let crew = Crew::new(&own, 1);
    linked.push(2, 0x55);
    let before = totals(1);
    assert_eq!(unsafe { poll_before_sleep(own.at() as *mut u8, crew.slot(0), LONG_WINDOW) }, 0x55);
    assert_eq!(totals(1), before);
}

fn while_polling(own: &Pool, crew: &Crew, act: impl FnOnce()) -> u64 {
    let id = unsafe { ((own.at() + POOL_ID) as *const u32).read() } as usize;
    let entered = totals(id).entries;
    std::thread::scope(|scope| {
        let (at, slot) = (own.at(), crew.slot(0));
        let worker = scope.spawn(move || unsafe { poll_before_sleep(at as *mut u8, slot, LONG_WINDOW) });
        while totals(id).entries == entered {
            std::hint::spin_loop();
        }
        act();
        worker.join().unwrap()
    })
}

#[test]
fn a_polling_worker_counts_as_awake_and_takes_the_job_unsignaled() {
    let _alone = alone();
    let own = pool(0);
    let crew = Crew::new(&own, 1);
    let before = totals(0);
    let job = while_polling(&own, &crew, || {
        assert_eq!(crew.awake(0).load(SeqCst), 1);
        own.push(4, 0x99);
        assert_eq!(wake_exact(1, 1, |i| crew.awake(i), |_| panic!("signaled a polling worker")), Some(0));
    });
    assert_eq!(job, 0x99);
    let polled = since(before, totals(0));
    assert_eq!((polled.hits, polled.linked_hits, polled.timeouts), (1, 0, 0));
}

#[test]
fn a_pool_linked_during_the_poll_is_served() {
    let _alone = alone();
    let (own, linked) = (pool(1), pool(0));
    let crew = Crew::new(&own, 1);
    let before = totals(1);
    linked.push(0, 0x42);
    let job = while_polling(&own, &crew, || word(own.at() + POOL_LINKED).store(linked.at(), SeqCst));
    assert_eq!(job, 0x42);
    let polled = since(before, totals(1));
    assert_eq!((polled.hits, polled.linked_hits), (1, 1));
}

#[test]
fn stopping_the_pool_ends_the_poll() {
    let _alone = alone();
    let own = pool(0);
    let crew = Crew::new(&own, 1);
    let running = own.at() + 0x20;
    let job = while_polling(&own, &crew, || {
        unsafe { AtomicU32::from_ptr(running as *mut u32) }.store(0, SeqCst);
    });
    assert_eq!(job, 0);
}

#[test]
fn summary_names_every_counter() {
    let t = Totals {
        entries: 14,
        hits: 6,
        linked_hits: 2,
        timeouts: 3,
        skipped: 1,
        capped: 4,
        ticks: 90_000,
        hit_ticks: 30_000,
        wake_calls: 20,
        wake_claims: 9,
        wake_signals: 8,
    };
    assert_eq!(
        summary(1, t, 30_000, 3, 1000),
        "worker_poll: poll_us=30 pool=1 max_spinners=3 poll_entries=14 poll_hits=6 poll_hits_linked=2 poll_timeouts=3 poll_skipped=1 poll_capped=4 poll_cycles=90000 poll_avg_us=10.00 poll_hit_avg_us=5.00 wake_calls=20 wake_claims=9 wake_signals=8 at=exit"
    );
}

#[repr(C, align(16))]
struct Item {
    pushed_at: AtomicU64,
    unused: u32,
    priority: AtomicU8,
}

impl Item {
    fn new() -> Self {
        Self { pushed_at: AtomicU64::new(0), unused: 0, priority: AtomicU8::new(0) }
    }
}

fn push(pool: usize, item: &Item, priority: u8) {
    item.priority.store(priority, Relaxed);
    item.pushed_at.store(rdtsc(), Relaxed);
    let queues = word(pool + 0x08).load(Relaxed);
    recomp_mpmc_priority_push(queues as *mut u8, item as *const Item as *mut u8);
}

fn signal_pending(pool: usize, ask: i32) {
    sysdep_wake_workers(pool, ask);
    let own = unsafe { ((pool + 0x14) as *const i32).read_volatile() };
    let overflow = word(pool + 0x28).load(Acquire);
    if ask > own && overflow != 0 {
        sysdep_wake_workers(overflow, ask - own);
    }
}

struct Ledger {
    pushed: AtomicU64,
    taken: AtomicU64,
    stranded: AtomicU64,
    worst_us: AtomicU64,
}

impl Ledger {
    fn new() -> Self {
        Self {
            pushed: AtomicU64::new(0),
            taken: AtomicU64::new(0),
            stranded: AtomicU64::new(0),
            worst_us: AtomicU64::new(0),
        }
    }

    fn drain(&self) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while self.taken.load(SeqCst) != self.pushed.load(SeqCst) {
            assert!(Instant::now() < deadline, "deadlock: taken={:?} pushed={:?}", self.taken, self.pushed);
            std::hint::spin_loop();
        }
    }
}

fn title_worker(pool: usize, slot: usize, recheck: bool, ledger: &Ledger) {
    let per_us = TSC_PER_US.load(Relaxed);
    let awake = unsafe { AtomicU32::from_ptr((slot + SLOT_AWAKE) as *mut u32) };
    let running = unsafe { AtomicU32::from_ptr((pool + 0x20) as *mut u32) };
    let mut slept_through = false;
    let mut round = slot as u32 >> 6;
    let run = |job: u64, slept_through: bool| {
        let item = unsafe { &*(job as *const Item) };
        let waited = rdtsc().saturating_sub(item.pushed_at.load(Relaxed)) / per_us;
        ledger.worst_us.fetch_max(waited, Relaxed);
        if slept_through && waited >= STRANDED_US {
            ledger.stranded.fetch_add(1, SeqCst);
        }
        for _ in 0..64 {
            std::hint::spin_loop();
        }
        ledger.taken.fetch_add(1, SeqCst);
    };
    loop {
        let mut job = unsafe { title_take_site(pool, slot) };
        if job == 0 {
            job = unsafe { take_linked(pool as *mut u8) };
        }
        if job != 0 {
            run(job, std::mem::take(&mut slept_through));
            continue;
        }
        slept_through = false;
        round = round.wrapping_add(1);
        for _ in 0..round % 8 {
            std::hint::spin_loop();
        }
        awake.swap(0, SeqCst);
        if recheck {
            let job = unsafe { scan(pool as *mut u8) };
            if job != 0 {
                awake.store(1, SeqCst);
                run(job, false);
                continue;
            }
        }
        sysdep_worker_wait(slot);
        slept_through = awake.load(SeqCst) == 0;
        if running.load(SeqCst) == 0 {
            return;
        }
    }
}

fn start_child(settings: Settings) {
    let per_us = measured_ticks_per_us();
    worker_events::init(true);
    SYSDEP_FUTEX_READY.store(true, SeqCst);
    TSC_PER_US.store(per_us, SeqCst);
    assert_eq!(arm_like_the_title(settings, per_us), settings.polls());
    ARMED.pools.store(EVERY_JOB_POOL, SeqCst);
}

fn stop(pool: &Pool, workers: usize) {
    pool.set_running(false);
    sysdep_wake_workers(pool.at(), workers as i32);
}

fn check_tallies(t: Totals) {
    assert_eq!(t.entries, t.hits + t.timeouts + t.skipped + t.capped);
    assert!(t.linked_hits <= t.hits && t.hit_ticks <= t.ticks);
    assert!(t.wake_signals <= t.wake_claims);
}

fn bursts(settings: Settings) {
    const PRODUCERS: usize = 4;
    const BURSTS: usize = 6250;
    const BURST_MAX: usize = 4;
    start_child(settings);
    let (render, update) = (pool(0), pool(1));
    let render_crew = Crew::new(&render, RENDER_WORKERS);
    let update_crew = Crew::new(&update, UPDATE_WORKERS);
    let items: Vec<Item> = (0..PRODUCERS * BURSTS * BURST_MAX).map(|_| Item::new()).collect();
    let ledger = Ledger::new();
    let done = AtomicBool::new(false);
    let began = Instant::now();
    std::thread::scope(|scope| {
        let (ledger, done) = (&ledger, &done);
        for i in 0..RENDER_WORKERS {
            let (pool, slot) = (render.at(), render_crew.slot(i));
            scope.spawn(move || title_worker(pool, slot, true, ledger));
        }
        for i in 0..UPDATE_WORKERS {
            let (pool, slot) = (update.at(), update_crew.slot(i));
            scope.spawn(move || title_worker(pool, slot, true, ledger));
        }
        let (r, u) = (render.at(), update.at());
        let relink = scope.spawn(move || {
            let mut on = false;
            while !done.load(SeqCst) {
                on = !on;
                word(u + 0x30).store(if on { r } else { 0 }, SeqCst);
                word(r + 0x28).store(if on { u } else { 0 }, SeqCst);
                spin_for(300);
            }
        });
        let producers: Vec<_> = items
            .chunks(BURSTS * BURST_MAX)
            .enumerate()
            .map(|(n, mine)| {
                scope.spawn(move || {
                    let mut x = 0x2545_f491u32 ^ (n as u32 + 1).wrapping_mul(0x9e37_79b9);
                    let mut next = || {
                        x ^= x << 13;
                        x ^= x >> 17;
                        x ^= x << 5;
                        x
                    };
                    for burst in mine.chunks(BURST_MAX) {
                        spin_for(u64::from(next() % 81));
                        let pool = if next() % 4 == 0 { u } else { r };
                        let count = 1 + next() as usize % BURST_MAX;
                        ledger.pushed.fetch_add(count as u64, SeqCst);
                        for item in &burst[..count] {
                            push(pool, item, (next() % (TOP as u32 + 1)) as u8);
                        }
                        signal_pending(pool, count as i32);
                    }
                })
            })
            .collect();
        for producer in producers {
            producer.join().unwrap();
        }
        ledger.drain();
        done.store(true, SeqCst);
        relink.join().unwrap();
        stop(&render, RENDER_WORKERS);
        stop(&update, UPDATE_WORKERS);
    });
    let (pushed, taken) = (ledger.pushed.load(SeqCst), ledger.taken.load(SeqCst));
    let (a, b) = (totals(0), totals(1));
    println!(
        "worker_poll_result jobs={taken} lost={} worst_us={} signals={} hits={} linked_hits={} timeouts={} capped={} elapsed_ms={}",
        ledger.stranded.load(SeqCst),
        ledger.worst_us.load(SeqCst),
        a.wake_signals + b.wake_signals,
        a.hits + b.hits,
        a.linked_hits + b.linked_hits,
        a.timeouts + b.timeouts,
        a.capped + b.capped,
        began.elapsed().as_millis()
    );
    assert!(pushed >= 50_000);
    assert_eq!(taken, pushed);
    assert_eq!(ledger.stranded.load(SeqCst), 0, "lost wakeups");
    check_tallies(a);
    check_tallies(b);
    for (id, t) in [a, b].into_iter().enumerate() {
        let polls = settings.polls_pool(id);
        assert_eq!((t.entries > 0, t.hits > 0, t.ticks > 0), (polls, polls, polls), "pool {id}");
        assert!(t.capped == 0 || settings.max_spinners != 0);
        assert_eq!(spinning(id), 0);
    }
}

fn single_worker(us: u64, linked: bool, recheck: bool) {
    const ROUNDS: u64 = 60_000;
    const LOST_ENOUGH: u64 = 3;
    start_child(Settings { logical_threads: 16, window_us: us, pools: EVERY_JOB_POOL, max_spinners: DEFAULT_MAX_SPINNERS });
    let (render, update) = (pool(0), pool(1));
    let render_crew = Crew::new(&render, usize::from(!linked));
    let update_crew = Crew::new(&update, usize::from(linked));
    if linked {
        update.link_to(Some(&render));
        render.overflow_to(Some(&update));
    }
    let ledger = Ledger::new();
    let item = Item::new();
    let began = Instant::now();
    std::thread::scope(|scope| {
        let ledger = &ledger;
        let (pool, slot) = if linked { (&update, update_crew.slot(0)) } else { (&render, render_crew.slot(0)) };
        let at = pool.at();
        scope.spawn(move || title_worker(at, slot, recheck, ledger));
        for round in 0..ROUNDS {
            let gap = round * 7919 % (2 * us.max(5) * TSC_PER_US.load(Relaxed));
            let began = rdtsc();
            while rdtsc().wrapping_sub(began) < gap {
                std::hint::spin_loop();
            }
            ledger.pushed.fetch_add(1, SeqCst);
            push(render.at(), &item, (round % (TOP as u64 + 1)) as u8);
            signal_pending(render.at(), 1);
            ledger.drain();
            if !recheck && ledger.stranded.load(SeqCst) >= LOST_ENOUGH {
                break;
            }
        }
        stop(pool, 1);
    });
    let t = totals(usize::from(linked));
    println!(
        "worker_poll_result jobs={} lost={} worst_us={} signals={} hits={} linked_hits={} timeouts={} elapsed_ms={}",
        ledger.taken.load(SeqCst),
        ledger.stranded.load(SeqCst),
        ledger.worst_us.load(SeqCst),
        t.wake_signals,
        t.hits,
        t.linked_hits,
        t.timeouts,
        began.elapsed().as_millis()
    );
    check_tallies(t);
    if recheck {
        assert_eq!(ledger.taken.load(SeqCst), ROUNDS);
        assert_eq!(ledger.stranded.load(SeqCst), 0, "lost wakeups");
        assert_eq!(t.linked_hits, if linked { t.hits } else { 0 });
        assert_eq!(t.hits > 0, us != 0);
        assert_eq!((t.capped, spinning(0), spinning(1)), (0, 0, 0));
        assert!(us == 0 || t.timeouts >= ROUNDS / 5, "too few polls expired to test the edge");
    }
}

const CHILD: &str = "LARP_TEST_WORKER_POLL_CHILD";

fn run_arm(arm: &str) -> impl Fn(&str) -> f64 {
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
        .env(CHILD, arm)
        .env("LARP_SYSDEP_WAIT_MODE", "event")
        .env_remove("LARP_JOB_FUTEX")
        .env_remove("LARP_SYSDEP_EXACT_WAKE")
        .env_remove("LARP_SYSDEP_LINKED_RECHECK")
        .env_remove("LARP_SYSDEP_QUEUE_WAKE");
    let out = cmd.output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success() && stdout.contains("1 passed"), "arm={arm} out={out:?}");
    let line = stdout.lines().find(|l| l.starts_with("worker_poll_result ")).unwrap().to_string();
    println!("{arm}: {line}");
    move |key| {
        line.split_whitespace()
            .find_map(|kv| kv.strip_prefix(key)?.strip_prefix('='))
            .unwrap()
            .parse()
            .unwrap()
    }
}

#[test]
fn worker_poll_bursts_lose_nothing_and_signal_less() {
    if let Ok(arm) = std::env::var(CHILD) {
        let parts: Vec<_> = arm.split('/').map(Some).collect();
        return bursts(Settings::parse(16, parts[0], parts[1], parts[2]));
    }
    let _alone = alone();
    let mut fewer = false;
    for _ in 0..3 {
        let per_job = ["0/0/3", "30/0,1/0", "15/0/2", "15/0/3", "15/0/4", "15/0/0", "30/0/3"].map(|arm| {
            let field = run_arm(arm);
            field("signals") / field("jobs")
        });
        println!("signals per job at off, 30 us both pools uncapped, 15 us pool 0 capped at 2, 3, 4 and none, 30 us pool 0 capped at 3: {per_job:.3?}");
        fewer |= per_job[1] < 0.9 * per_job[0] && per_job[6] < 0.9 * per_job[0];
        if fewer {
            break;
        }
    }
    assert!(fewer, "polling did not cut signals per job");
}

#[test]
fn worker_poll_expiry_never_strands_a_job() {
    if let Ok(arm) = std::env::var(CHILD) {
        let mut parts = arm.split('/');
        let (us, linked, recheck) = (parts.next().unwrap(), parts.next().unwrap(), parts.next().unwrap());
        return single_worker(us.parse().unwrap(), linked == "linked", recheck == "recheck");
    }
    let _alone = alone();
    for arm in ["30/own/recheck", "30/linked/recheck", "15/own/recheck", "0/own/recheck"] {
        assert_eq!(run_arm(arm)("lost"), 0.0, "{arm}");
    }
    assert!(run_arm("30/own/no-recheck")("lost") > 0.0, "the detector missed a protocol without its recheck");
}
