//! Opt-in SMT policy setup and SysDependency render-half spin budget.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering, fence};

const SYSDEP_SPIN_ITERS: u32 = 16;
const UPDATE_SPIN_ITERS: u32 = 128;
const MAX_EXACT_SLOTS: usize = 64;
const SLOT_POOL: usize = 0x08;
const POOL_QUEUES: usize = 0x08;
const POOL_TOP_PRIORITY: usize = 0x18;
const POOL_RUNNING: usize = 0x20;
const POOL_LINKED: usize = 0x30;
const QUEUE_STRIDE: usize = 0x6008;
const QUEUE_ENQUEUE: usize = 0x00;
const QUEUE_DEQUEUE: usize = 0x04;
const QUEUE_SEQS: usize = 0x08;
const QUEUE_MASK: u32 = 0x7FF;
const QUEUE_CAPACITY: u32 = QUEUE_MASK + 1;
const MAX_QUEUE_LEVELS: i32 = 64;

fn parse_render_park(raw: Option<&str>) -> bool {
    raw.is_some_and(|value| {
        let value = value.trim();
        value == "1" || value.eq_ignore_ascii_case("on")
    })
}

fn parse_default_on(raw: Option<&str>) -> bool {
    !raw.is_some_and(|value| matches!(value.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QueueWake {
    Off,
    One,
    Cap2,
    Exact,
}

fn parse_queue_wake(raw: Option<&str>) -> QueueWake {
    match raw.unwrap_or_default().trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => QueueWake::One,
        "cap2" => QueueWake::Cap2,
        "exact" => QueueWake::Exact,
        _ => QueueWake::Off,
    }
}

fn render_park_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED
        .get_or_init(|| parse_render_park(std::env::var("LARP_SYSDEP_RENDER_PARK").ok().as_deref()))
}

fn phase_aware_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_default_on(std::env::var("LARP_PHASE_AWARE_SPIN").ok().as_deref()))
}

pub(crate) fn exact_wake_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_default_on(std::env::var("LARP_SYSDEP_EXACT_WAKE").ok().as_deref()))
}

pub(crate) fn linked_recheck_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_default_on(std::env::var("LARP_SYSDEP_LINKED_RECHECK").ok().as_deref()))
}

pub(crate) fn queue_wake() -> QueueWake {
    static MODE: OnceLock<QueueWake> = OnceLock::new();
    *MODE.get_or_init(|| parse_queue_wake(std::env::var("LARP_SYSDEP_QUEUE_WAKE").ok().as_deref()))
}

unsafe fn queue_head_published(queue: usize) -> bool {
    let dequeue = unsafe { &*((queue + QUEUE_DEQUEUE) as *const AtomicU32) }.load(Ordering::Acquire);
    let seq = unsafe { &*((queue + QUEUE_SEQS + 4 * (dequeue & QUEUE_MASK) as usize) as *const AtomicU32) };
    seq.load(Ordering::Acquire) == dequeue.wrapping_add(1)
}

pub(crate) unsafe fn pool_has_published_job(pool: usize) -> bool {
    if pool == 0 {
        return false;
    }
    let top = unsafe { ((pool + POOL_TOP_PRIORITY) as *const i32).read_volatile() };
    let queues = unsafe { ((pool + POOL_QUEUES) as *const usize).read_volatile() };
    if top < 0 || queues == 0 {
        return false;
    }
    (0..=top as usize)
        .rev()
        .any(|priority| unsafe { queue_head_published(queues + priority * QUEUE_STRIDE) })
}

/// A reserved tail says nothing about how much work a consumer can take.
/// Count only a contiguous published prefix of each stable ring.
pub(crate) unsafe fn published_prefix(pool: usize, limit: usize) -> usize {
    if pool == 0 || limit == 0 {
        return 0;
    }
    let top = unsafe { ((pool + POOL_TOP_PRIORITY) as *const i32).read_volatile() };
    let queues = unsafe { ((pool + POOL_QUEUES) as *const usize).read_volatile() };
    if top < 0 || queues == 0 {
        return 0;
    }
    let mut total = 0;
    for level in (0..=top as usize).rev() {
        let q = queues + level * QUEUE_STRIDE;
        let d = unsafe { &*((q + QUEUE_DEQUEUE) as *const AtomicU32) };
        total += stable_prefix(d, limit - total, |pos| {
            let offset = QUEUE_SEQS + 4 * (pos & QUEUE_MASK) as usize;
            unsafe { &*((q + offset) as *const AtomicU32) }.load(Ordering::Acquire)
        });
        if total == limit {
            break;
        }
    }
    total
}

#[inline]
fn stable_prefix(d: &AtomicU32, limit: usize, seq: impl Fn(u32) -> u32) -> usize {
    let start = d.load(Ordering::Acquire);
    let mut k = 0;
    while k < limit {
        let pos = start.wrapping_add(k as u32);
        if seq(pos) != pos.wrapping_add(1) {
            break;
        }
        k += 1;
    }
    if d.load(Ordering::Acquire) == start {
        k
    } else {
        0
    }
}

pub(crate) unsafe fn linked_job_waiting(slot: usize) -> bool {
    fence(Ordering::SeqCst);
    let pool = unsafe { ((slot + SLOT_POOL) as *const usize).read_volatile() };
    if pool == 0 {
        return false;
    }
    let linked = unsafe { &*((pool + POOL_LINKED) as *const AtomicUsize) }.load(Ordering::Acquire);
    unsafe { pool_has_published_job(linked) }
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) unsafe fn own_or_linked_job_waiting(pool: usize) -> bool {
    fence(Ordering::SeqCst);
    if pool == 0 {
        return false;
    }
    if unsafe { pool_has_published_job(pool) } {
        return true;
    }
    let linked = unsafe { &*((pool + POOL_LINKED) as *const AtomicUsize) }.load(Ordering::Acquire);
    unsafe { pool_has_published_job(linked) }
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) unsafe fn pool_running(pool: usize) -> bool {
    pool == 0 || unsafe { &*((pool + POOL_RUNNING) as *const AtomicU32) }.load(Ordering::Acquire) != 0
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) unsafe fn pool_queued_upper_bound(pool: usize, limit: i32) -> i32 {
    let limit = limit.max(0) as usize;
    unsafe { queued_depth(pool, limit) }.min(limit) as i32
}

/// Read the dequeue cursor first so a concurrent pop can only inflate the
/// estimate. Tail reservations count even before the sequence is published.
/// MAX distinguishes invalid metadata from actually reaching the budget.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) unsafe fn queued_depth(pool: usize, limit: usize) -> usize {
    if pool == 0 {
        return usize::MAX;
    }
    if limit == 0 {
        return 0;
    }
    let linked = unsafe { &*((pool + POOL_LINKED) as *const AtomicUsize) }.load(Ordering::Acquire);
    let mut total = 0usize;
    for p in [pool, linked] {
        if p == 0 {
            continue;
        }
        let top = unsafe { ((p + POOL_TOP_PRIORITY) as *const i32).read_volatile() };
        let queues = unsafe { ((p + POOL_QUEUES) as *const usize).read_volatile() };
        if !(0..MAX_QUEUE_LEVELS).contains(&top) || queues == 0 {
            return usize::MAX;
        }
        for level in 0..=top as usize {
            let q = queues + level * QUEUE_STRIDE;
            let pop = unsafe { &*((q + QUEUE_DEQUEUE) as *const AtomicU32) }.load(Ordering::Acquire);
            let push = unsafe { &*((q + QUEUE_ENQUEUE) as *const AtomicU32) }.load(Ordering::Acquire);
            let depth = push.wrapping_sub(pop);
            if depth > QUEUE_CAPACITY {
                return usize::MAX;
            }
            total = total.saturating_add(depth as usize);
            if total >= limit {
                return limit;
            }
        }
    }
    total
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) unsafe fn running_pool_drained(pool: usize) -> bool {
    fence(Ordering::SeqCst);
    unsafe { pool_running(pool) && pool_queued_upper_bound(pool, 1) == 0 }
}

#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QueueView {
    pub(crate) cap: Option<i32>,
    pub(crate) published: usize,
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) unsafe fn pool_queue_view(pool: usize, need: i32, capped: bool, sample_published: bool) -> QueueView {
    // Queue depth limits surplus wakes. Always allow the final wake when a producer still needs one.
    QueueView {
        cap: (capped && need > 1 && unsafe { pool_running(pool) })
            .then(|| unsafe { pool_queued_upper_bound(pool, need) }),
        published: if sample_published { unsafe { published_prefix(pool, need.max(0) as usize) } } else { 0 },
    }
}

pub(crate) fn note_linked_recheck_hit() -> u64 {
    static HITS: AtomicU64 = AtomicU64::new(0);
    let hits = HITS.fetch_add(1, Ordering::Relaxed) + 1;
    if hits.is_power_of_two() {
        tracing::info!(hits, "SysDependency linked-pool recheck kept a worker awake for a queued linked-pool job");
    }
    hits
}

fn spin_iters(phase_aware: bool, render_park: bool, in_run_phases: bool) -> u32 {
    match (phase_aware, in_run_phases) {
        (true, true) => 0,
        (true, false) => UPDATE_SPIN_ITERS,
        (false, true) if render_park => 0,
        _ => SYSDEP_SPIN_ITERS,
    }
}

#[inline]
pub(crate) fn sysdep_spin_iters() -> u32 {
    let phase_aware = phase_aware_enabled();
    let render_park = render_park_enabled();
    spin_iters(
        phase_aware,
        render_park,
        (phase_aware || render_park) && larp_core::phase::in_run_phases(),
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WakeStats {
    pub(crate) woken: u32,
    pub(crate) awake: usize,
    pub(crate) sleepers: usize,
    pub(crate) published: usize,
    pub(crate) extra: u32,
    pub(crate) failed: u32,
    pub(crate) suppressed: u32,
}

#[cfg(test)]
pub(crate) fn wake_exact<'a>(
    n: usize,
    ask: i32,
    slot: impl Fn(usize) -> &'a AtomicU32,
    wake: impl FnMut(usize),
) -> Option<u32> {
    wake_exact_with_stats(
        n,
        ask,
        QueueWake::Off,
        false,
        slot,
        wake,
        |_| unreachable!(),
    )
    .map(|stats| stats.woken)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn wake_exact_with_stats<'a>(
    n: usize,
    ask: i32,
    policy: QueueWake,
    traced: bool,
    slot: impl Fn(usize) -> &'a AtomicU32,
    wake: impl FnMut(usize),
    snapshot: impl FnOnce(usize) -> usize,
) -> Option<WakeStats> {
    wake_exact_gated(n, ask, (policy, traced), slot, wake, snapshot, |need, _| need)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn empty_wake_budget(need: usize, awake: usize, drained: impl FnOnce() -> bool) -> usize {
    if need > 0 && awake > 0 && drained() { 0 } else { need }
}

pub(crate) fn wake_exact_gated<'a>(
    n: usize,
    ask: i32,
    (policy, traced): (QueueWake, bool),
    slot: impl Fn(usize) -> &'a AtomicU32,
    mut wake: impl FnMut(usize),
    snapshot: impl FnOnce(usize) -> usize,
    budget: impl FnOnce(usize, usize) -> usize,
) -> Option<WakeStats> {
    if n > MAX_EXACT_SLOTS {
        return None;
    }
    fence(Ordering::SeqCst);
    let mut need = i64::from(ask).min(n as i64);
    let mut asleep = [0u8; MAX_EXACT_SLOTS];
    let mut sleepers = 0;
    for i in 0..n {
        if slot(i).load(Ordering::SeqCst) != 0 {
            need -= 1;
        } else {
            asleep[sleepers] = i as u8;
            sleepers += 1;
        }
    }
    let legacy = (need.max(0) as usize).min(sleepers);
    if sleepers > 0 && (legacy > 0 || (ask == 0 && sleepers == n)) {
        need = budget(legacy, n - sleepers) as i64;
    }
    let suppressed = if need == 0 { legacy as u32 } else { 0 };
    // Preserve QueueWake's covered-ask policy even for a zero-ask safety wake.
    let covered = legacy == 0 || need == 0;
    let limit = match policy {
        QueueWake::Cap2 if covered => sleepers.min(2),
        QueueWake::Exact if covered => sleepers,
        QueueWake::Off if !traced => 0,
        _ => sleepers.min(1),
    };
    let published = if limit == 0 {
        0
    } else {
        snapshot(limit).min(limit)
    };
    if covered && policy != QueueWake::Off && published != 0 {
        // The extra claim below already provides the zero-ask safety wake.
        need = 0;
    }
    let mut failed = 0;
    let mut claim = |i: u8| {
        let i = usize::from(i);
        let claimed = slot(i)
            .compare_exchange(0, 1, Ordering::SeqCst, Ordering::Relaxed)
            .is_ok();
        if claimed {
            wake(i);
        } else {
            failed += 1;
        }
        claimed
    };
    let mut woken = 0u32;
    // A competing claim may already be running a different payload. Keep
    // the original attempt limit, but spend the reduced budget only on wins.
    // With an unchanged ask this examines exactly the same slots as before.
    let attempts = if legacy == 0 && need > 0 { sleepers } else { legacy };
    for &i in &asleep[..attempts] {
        if need <= 0 {
            break;
        }
        if claim(i) {
            woken += 1;
            need -= 1;
        }
    }
    let extra = match policy {
        // The one-worker policy skips contested slots until one claim wins.
        QueueWake::One if covered && woken == 0 && published != 0 => {
            u32::from(asleep[..sleepers].iter().any(|&i| claim(i)))
        }
        // Here another producer's claim spends one unit of the budget.
        QueueWake::Cap2 | QueueWake::Exact if covered => {
            asleep[..published].iter().filter(|&&i| claim(i)).count() as u32
        }
        _ => 0,
    };
    Some(WakeStats {
        woken: woken + extra,
        awake: n - sleepers,
        sleepers,
        published,
        extra,
        failed,
        suppressed,
    })
}

#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Peer {
    Cold,
    Spinning,
    Woken,
}

#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WakeV2 {
    pub(crate) stats: WakeStats,
    pub(crate) kernel: u32,
    pub(crate) capped: bool,
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn wake_exact_v2<'a>(
    n: usize,
    ask: i32,
    cursor: &AtomicU32,
    slot: impl Fn(usize) -> &'a AtomicU32,
    peer: impl Fn(usize) -> Peer,
    mut wake: impl FnMut(usize) -> bool,
    queued: impl FnOnce(i32) -> QueueView,
) -> Option<WakeV2> {
    if n > MAX_EXACT_SLOTS {
        return None;
    }
    fence(Ordering::SeqCst);
    let mut need = i64::from(ask).min(n as i64);
    let mut spinners = [0u8; MAX_EXACT_SLOTS];
    let mut sleepers = [0u8; MAX_EXACT_SLOTS];
    let (mut s, mut z) = (0, 0);
    for i in 0..n {
        if slot(i).load(Ordering::SeqCst) != 0 {
            need -= 1;
        } else if peer(i) == Peer::Spinning {
            spinners[s] = i as u8;
            s += 1;
        } else {
            sleepers[z] = i as u8;
            z += 1;
        }
    }
    let mut out = WakeV2 {
        stats: WakeStats { woken: 0, awake: n - s - z, sleepers: s + z, published: 0, extra: 0, failed: 0, suppressed: 0 },
        kernel: 0,
        capped: false,
    };
    if need <= 0 {
        return Some(out);
    }
    let view = queued(need.min(i64::from(i32::MAX)) as i32);
    out.stats.published = view.published;
    if let Some(depth) = view.cap.map(|depth| i64::from(depth.max(0)))
        && depth < need
    {
        out.capped = true;
        need = depth;
    }
    let turn = if s + z == 0 { 0 } else { cursor.fetch_add(1, Ordering::Relaxed) as usize };
    let (hot, cold) = (if s == 0 { 0 } else { turn % s }, if z == 0 { 0 } else { turn % z });
    let order = spinners[hot..s]
        .iter()
        .chain(&spinners[..hot])
        .chain(&sleepers[cold..z])
        .chain(&sleepers[..cold]);
    for &i in order {
        if need <= 0 {
            break;
        }
        let i = usize::from(i);
        if slot(i).compare_exchange(0, 1, Ordering::SeqCst, Ordering::Relaxed).is_ok() {
            out.stats.woken += 1;
            out.kernel += u32::from(wake(i));
            need -= 1;
        } else {
            out.stats.failed += 1;
            if !out.capped {
                need -= 1;
            }
        }
    }
    Some(out)
}

pub(crate) fn start() {
    larp_core::thread_policy::init();
    let phase_aware = phase_aware_enabled();
    let render_park = render_park_enabled();
    if phase_aware || render_park {
        larp_core::phase::enable_run_phases_tracking();
    }
    if phase_aware {
        tracing::info!(
            update = UPDATE_SPIN_ITERS,
            render = 0,
            "LARP_PHASE_AWARE_SPIN=1: SysDependency spin before futex wait depends on run_phases"
        );
    } else if render_park {
        tracing::info!("LARP_SYSDEP_RENDER_PARK requested for SysDependency futex waits");
    }
    tracing::info!(enabled = linked_recheck_enabled(), "LARP_SYSDEP_LINKED_RECHECK: SysDependency workers recheck the linked pool before sleeping");
    tracing::info!(
        mode = ?queue_wake(),
        "LARP_SYSDEP_QUEUE_WAKE: pool 0 published-work policy"
    );
}

#[cfg(test)]
pub(crate) mod sysdep_fake {
    use std::cell::UnsafeCell;

    const SLOT_POOL: usize = 0x08;
    const SLOT_AWAKE: usize = 0x10;
    const SLOT_INDEX: usize = 0x20;
    const SLOT_STRIDE: usize = 0x40;
    const POOL_SLOTS: usize = 0x00;
    const POOL_QUEUES: usize = 0x08;
    const POOL_ID: usize = 0x10;
    const POOL_COUNT: usize = 0x14;
    const POOL_TOP_PRIORITY: usize = 0x18;
    const POOL_RUNNING: usize = 0x20;
    const POOL_OVERFLOW: usize = 0x28;
    const POOL_LINKED: usize = 0x30;
    const QUEUE_STRIDE: usize = 0x6008;
    const QUEUE_DEQUEUE: usize = 0x04;
    const QUEUE_SEQS: usize = 0x08;
    const QUEUE_ITEMS: usize = 0x2008;
    pub(crate) const QUEUE_SLOTS: u32 = 2048;

    struct Words(Box<[UnsafeCell<u64>]>);

    impl Words {
        fn new(count: usize) -> Self {
            Self((0..count).map(|_| UnsafeCell::new(0)).collect())
        }

        fn at(&self) -> usize {
            UnsafeCell::raw_get(self.0.as_ptr()) as usize
        }
    }

    fn read_u32(at: usize) -> u32 {
        unsafe { (at as *const u32).read_volatile() }
    }

    fn write_u32(at: usize, value: u32) {
        unsafe { (at as *mut u32).write_volatile(value) }
    }

    fn write_u64(at: usize, value: u64) {
        unsafe { (at as *mut u64).write_volatile(value) }
    }

    fn seq_at(queue: usize, pos: u32) -> usize {
        queue + QUEUE_SEQS + 4 * (pos % QUEUE_SLOTS) as usize
    }

    fn item_at(queue: usize, pos: u32) -> usize {
        queue + QUEUE_ITEMS + 8 * (pos % QUEUE_SLOTS) as usize
    }

    pub(crate) struct Pool {
        words: Words,
        queues: Words,
    }

    impl Pool {
        pub(crate) fn new(top: i32) -> Self {
            let count = usize::try_from(top + 1).unwrap_or(0).max(1);
            let pool = Self { words: Words::new(8), queues: Words::new(count * QUEUE_STRIDE / 8) };
            for queue in 0..count {
                for i in 0..QUEUE_SLOTS {
                    write_u32(seq_at(pool.queue(queue), i), i);
                }
            }
            write_u64(pool.at() + POOL_QUEUES, pool.queues.at() as u64);
            pool.set_top(top);
            pool
        }

        pub(crate) fn at(&self) -> usize {
            self.words.at()
        }

        fn queue(&self, priority: usize) -> usize {
            self.queues.at() + priority * QUEUE_STRIDE
        }

        pub(crate) fn set_top(&self, top: i32) {
            write_u32(self.at() + POOL_TOP_PRIORITY, top as u32);
        }

        pub(crate) fn clear_queues(&self) {
            write_u64(self.at() + POOL_QUEUES, 0);
        }

        pub(crate) fn link_to(&self, other: Option<&Pool>) {
            write_u64(self.at() + POOL_LINKED, other.map_or(0, |p| p.at() as u64));
        }

        pub(crate) fn overflow_to(&self, other: Option<&Pool>) {
            write_u64(self.at() + POOL_OVERFLOW, other.map_or(0, |p| p.at() as u64));
        }

        pub(crate) fn set_id(&self, id: u32) {
            write_u32(self.at() + POOL_ID, id);
        }

        pub(crate) fn set_running(&self, running: bool) {
            write_u32(self.at() + POOL_RUNNING, u32::from(running));
        }

        pub(crate) fn queues_base(&self) -> usize {
            self.queues.at()
        }

        pub(crate) fn reserve(&self, priority: usize) -> u32 {
            let queue = self.queue(priority);
            let pos = read_u32(queue);
            assert_eq!(read_u32(seq_at(queue, pos)), pos);
            write_u32(queue, pos.wrapping_add(1));
            pos
        }

        pub(crate) fn publish(&self, priority: usize, pos: u32, job: u64) {
            let queue = self.queue(priority);
            write_u64(item_at(queue, pos), job);
            write_u32(seq_at(queue, pos), pos.wrapping_add(1));
        }

        pub(crate) fn push(&self, priority: usize, job: u64) {
            let pos = self.reserve(priority);
            self.publish(priority, pos, job);
        }

        pub(crate) fn pop(&self, priority: usize) -> Option<u64> {
            let queue = self.queue(priority);
            let pos = read_u32(queue + QUEUE_DEQUEUE);
            if read_u32(seq_at(queue, pos)) != pos.wrapping_add(1) {
                return None;
            }
            write_u32(queue + QUEUE_DEQUEUE, pos.wrapping_add(1));
            let job = unsafe { (item_at(queue, pos) as *const u64).read_volatile() };
            write_u32(seq_at(queue, pos), pos.wrapping_add(QUEUE_SLOTS));
            Some(job)
        }
    }

    pub(crate) struct Crew {
        words: Words,
    }

    impl Crew {
        pub(crate) fn new(pool: &Pool, n: usize) -> Self {
            let crew = Self { words: Words::new(n.max(1) * SLOT_STRIDE / 8) };
            for i in 0..n {
                write_u64(crew.slot(i) + SLOT_POOL, pool.at() as u64);
                write_u32(crew.slot(i) + SLOT_AWAKE, 1);
                write_u32(crew.slot(i) + SLOT_INDEX, i as u32);
            }
            write_u64(pool.at() + POOL_SLOTS, crew.slot(0) as u64);
            write_u32(pool.at() + POOL_COUNT, n as u32);
            crew
        }

        pub(crate) fn slot(&self, i: usize) -> usize {
            self.words.at() + i * SLOT_STRIDE
        }

        pub(crate) fn awake(&self, i: usize) -> &std::sync::atomic::AtomicU32 {
            unsafe { &*((self.slot(i) + SLOT_AWAKE) as *const std::sync::atomic::AtomicU32) }
        }
    }

    pub(crate) struct Worker {
        words: Words,
    }

    impl Worker {
        pub(crate) fn of(pool: Option<&Pool>) -> Self {
            let worker = Self { words: Words::new(8) };
            write_u64(worker.at() + SLOT_POOL, pool.map_or(0, |p| p.at() as u64));
            worker
        }

        pub(crate) fn at(&self) -> usize {
            self.words.at()
        }

        pub(crate) fn awake(&self) -> u32 {
            read_u32(self.at() + SLOT_AWAKE)
        }

        pub(crate) fn set_awake(&self, value: u32) {
            write_u32(self.at() + SLOT_AWAKE, value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    fn linked_pair(top: i32) -> (sysdep_fake::Pool, sysdep_fake::Pool, sysdep_fake::Worker) {
        let local = sysdep_fake::Pool::new(top);
        let linked = sysdep_fake::Pool::new(top);
        local.link_to(Some(&linked));
        let worker = sysdep_fake::Worker::of(Some(&local));
        (local, linked, worker)
    }

    #[test]
    fn linked_recheck_sees_a_published_linked_job_at_every_priority() {
        for priority in 0..=3usize {
            let (_local, linked, worker) = linked_pair(3);
            assert!(!unsafe { linked_job_waiting(worker.at()) });
            linked.push(priority, 0x1000 + priority as u64);
            assert!(unsafe { linked_job_waiting(worker.at()) }, "priority {priority}");
            assert_eq!(linked.pop(priority), Some(0x1000 + priority as u64));
            assert!(!unsafe { linked_job_waiting(worker.at()) }, "priority {priority} after pop");
        }
    }

    #[test]
    fn linked_recheck_ignores_a_reserved_slot_the_guest_pop_cannot_take_yet() {
        let (_local, linked, worker) = linked_pair(2);
        let pos = linked.reserve(1);
        assert!(!unsafe { linked_job_waiting(worker.at()) });
        assert_eq!(linked.pop(1), None);
        linked.publish(1, pos, 7);
        assert!(unsafe { linked_job_waiting(worker.at()) });
        assert_eq!(linked.pop(1), Some(7));
    }

    #[test]
    fn linked_recheck_looks_only_at_the_linked_pool_while_linked() {
        let (local, linked, worker) = linked_pair(1);
        local.push(0, 1);
        assert!(!unsafe { linked_job_waiting(worker.at()) });
        linked.push(0, 2);
        local.link_to(None);
        assert!(!unsafe { linked_job_waiting(worker.at()) });
        local.link_to(Some(&linked));
        assert!(unsafe { linked_job_waiting(worker.at()) });
        let orphan = sysdep_fake::Worker::of(None);
        assert!(!unsafe { linked_job_waiting(orphan.at()) });
    }

    #[test]
    fn linked_recheck_follows_the_queue_across_its_ring_wrap() {
        let (_local, linked, worker) = linked_pair(0);
        for job in 0..(3 * u64::from(sysdep_fake::QUEUE_SLOTS) + 5) {
            linked.push(0, job);
            assert!(unsafe { linked_job_waiting(worker.at()) }, "job {job}");
            assert_eq!(linked.pop(0), Some(job));
            assert!(!unsafe { linked_job_waiting(worker.at()) }, "job {job} after pop");
        }
    }

    #[test]
    fn linked_recheck_scans_every_queue_up_to_the_pool_top_priority() {
        let (_local, linked, worker) = linked_pair(19);
        linked.push(19, 5);
        assert!(unsafe { linked_job_waiting(worker.at()) });
        assert_eq!(linked.pop(19), Some(5));
        assert!(!unsafe { linked_job_waiting(worker.at()) });
    }

    #[test]
    fn linked_recheck_declines_a_pool_without_queues() {
        let (_local, linked, worker) = linked_pair(1);
        linked.push(1, 9);
        linked.set_top(0);
        assert!(!unsafe { linked_job_waiting(worker.at()) });
        linked.set_top(-1);
        assert!(!unsafe { linked_job_waiting(worker.at()) });
        linked.set_top(1);
        assert!(unsafe { linked_job_waiting(worker.at()) });
        linked.clear_queues();
        assert!(!unsafe { linked_job_waiting(worker.at()) });
        assert!(!unsafe { pool_has_published_job(0) });
    }

    #[test]
    fn render_park_is_opt_in() {
        for value in [None, Some(""), Some("0"), Some("off"), Some("typo")] {
            assert!(!parse_render_park(value), "{value:?}");
        }
        for value in [Some("1"), Some("on"), Some(" ON ")] {
            assert!(parse_render_park(value), "{value:?}");
        }
    }

    #[test]
    fn phase_aware_and_exact_wake_default_on_with_zero_fallback() {
        for value in [None, Some(""), Some("1"), Some("on"), Some("typo")] {
            assert!(parse_default_on(value), "{value:?}");
        }
        for value in [Some("0"), Some(" OFF "), Some("false"), Some("no")] {
            assert!(!parse_default_on(value), "{value:?}");
        }
    }

    #[test]
    fn queue_wake_is_opt_in() {
        for value in [
            None,
            Some(""),
            Some("0"),
            Some("off"),
            Some("no"),
            Some("typo"),
        ] {
            assert_eq!(parse_queue_wake(value), QueueWake::Off, "{value:?}");
        }
        for value in [Some("1"), Some("true"), Some(" ON "), Some("Yes")] {
            assert_eq!(parse_queue_wake(value), QueueWake::One, "{value:?}");
        }
        assert_eq!(parse_queue_wake(Some("cap2")), QueueWake::Cap2);
        assert_eq!(parse_queue_wake(Some("exact")), QueueWake::Exact);
    }

    #[test]
    fn legacy_spin_budget_changes_only_during_render_with_render_park() {
        for active in [false, true, false] {
            assert_eq!(spin_iters(false, false, active), 16);
            assert_eq!(spin_iters(false, true, active), if active { 0 } else { 16 });
        }
    }

    #[test]
    fn phase_aware_spin_is_long_in_update_and_zero_in_render() {
        for render_park in [false, true] {
            assert_eq!(spin_iters(true, render_park, false), UPDATE_SPIN_ITERS);
            assert_eq!(spin_iters(true, render_park, true), 0);
        }
        assert!((64..=128).contains(&UPDATE_SPIN_ITERS));
    }

    fn slots(awake: &[u32]) -> Vec<AtomicU32> {
        awake.iter().map(|&a| AtomicU32::new(a)).collect()
    }

    fn woken_by(awake: &[u32], ask: i32) -> (Option<u32>, Vec<usize>, Vec<u32>) {
        let s = slots(awake);
        let mut hit = Vec::new();
        let r = wake_exact(s.len(), ask, |i| &s[i], |i| hit.push(i));
        (r, hit, s.iter().map(|a| a.load(Ordering::SeqCst)).collect())
    }

    #[test]
    fn exact_wake_claims_only_ask_minus_awake_sleepers() {
        assert_eq!(woken_by(&[1, 0, 0, 1, 0], 2), (Some(0), vec![], vec![1, 0, 0, 1, 0]));
        assert_eq!(woken_by(&[1, 0, 0, 1, 0], 4), (Some(2), vec![1, 2], vec![1, 1, 1, 1, 0]));
        assert_eq!(woken_by(&[1, 0, 0, 1, 0], 99), (Some(3), vec![1, 2, 4], vec![1; 5]));
        assert_eq!(woken_by(&[0, 0, 0], 0), (Some(0), vec![], vec![0, 0, 0]));
        assert_eq!(woken_by(&[0, 0, 0], -3), (Some(0), vec![], vec![0, 0, 0]));
        assert_eq!(woken_by(&[], 5), (Some(0), vec![], vec![]));
    }

    #[test]
    fn snapshot_precedes_claim_and_last_job_consumption() {
        let pool = sysdep_fake::Pool::new(0);
        pool.push(0, 123);
        let word = AtomicU32::new(0);
        let sampled = std::cell::Cell::new(false);
        let stats = wake_exact_with_stats(
            1,
            1,
            QueueWake::Off,
            true,
            |_| &word,
            |_| {
                assert!(sampled.get());
                assert_eq!(pool.pop(0), Some(123));
            },
            |limit| {
                assert_eq!(word.load(Ordering::SeqCst), 0);
                assert!(!sampled.replace(true));
                unsafe { published_prefix(pool.at(), limit) }
            },
        )
        .unwrap();
        assert_eq!(stats.published, 1);
        assert_eq!(unsafe { published_prefix(pool.at(), 8) }, 0);
    }

    #[test]
    fn published_prefix_respects_holes_priorities_and_ring_wrap() {
        let pool = sysdep_fake::Pool::new(19);
        for i in 0..2047 {
            pool.push(19, i);
            assert_eq!(pool.pop(19), Some(i));
        }
        pool.push(19, 1);
        pool.push(19, 2);
        let hole = pool.reserve(19);
        pool.push(19, 4);
        pool.push(2, 5);
        assert_eq!(unsafe { published_prefix(pool.at(), 8) }, 3);
        pool.publish(19, hole, 3);
        assert_eq!(unsafe { published_prefix(pool.at(), 4) }, 4);
        assert_eq!(unsafe { published_prefix(pool.at(), 8) }, 5);
        let d = AtomicU32::new(u32::MAX);
        assert_eq!(stable_prefix(&d, 3, |p| p.wrapping_add(1)), 3);
        assert_eq!(
            stable_prefix(&d, 3, |p| {
                d.store(1, Ordering::Release);
                p.wrapping_add(1)
            }),
            0
        );
    }

    #[test]
    fn covered_extras_are_bounded_even_under_contention() {
        for (policy, cap) in [
            (QueueWake::One, 1),
            (QueueWake::Cap2, 2),
            (QueueWake::Exact, 8),
        ] {
            for ready in [0, 1, 5, 49] {
                let s = slots(&[0; 8]);
                let mut hit = vec![];
                let stats = wake_exact_with_stats(
                    8,
                    i32::MIN,
                    policy,
                    false,
                    |i| &s[i],
                    |i| hit.push(i),
                    |limit| ready.min(limit),
                )
                .unwrap();
                assert_eq!(hit, (0..ready.min(cap)).collect::<Vec<_>>());
                assert_eq!(stats.extra as usize, hit.len());
            }
            for ask in [0, 1] {
                let s = slots(&[0; 8]);
                let mut hit = vec![];
                let stats = wake_exact_with_stats(
                    8,
                    ask,
                    policy,
                    false,
                    |i| &s[i],
                    |i| hit.push(i),
                    |limit| {
                        s[0].store(1, Ordering::SeqCst);
                        limit
                    },
                )
                .unwrap();
                let expected = if ask > 0 {
                    0
                } else if policy == QueueWake::One {
                    1
                } else {
                    cap - 1
                };
                assert_eq!(hit, (1..=expected).collect::<Vec<_>>());
                assert_eq!(stats.extra as usize, expected);
                assert!(stats.failed >= 1);
            }
        }
    }

    fn queue_woken_by(
        awake: &[u32],
        ask: i32,
        queue_wake: bool,
        published: bool,
    ) -> (WakeStats, Vec<usize>, Vec<u32>, u32) {
        let s = slots(awake);
        let mut hit = Vec::new();
        let asked = std::cell::Cell::new(0);
        let stats = wake_exact_with_stats(
            s.len(),
            ask,
            if queue_wake {
                QueueWake::One
            } else {
                QueueWake::Off
            },
            false,
            |i| &s[i],
            |i| hit.push(i),
            |_| {
                asked.set(asked.get() + 1);
                usize::from(published)
            },
        )
        .unwrap();
        let after = s.iter().map(|a| a.load(Ordering::SeqCst)).collect();
        (stats, hit, after, asked.get())
    }

    fn stats(woken: u32, awake: usize, sleepers: usize, published: usize, extra: u32) -> WakeStats {
        WakeStats {
            woken,
            awake,
            sleepers,
            published,
            extra,
            failed: 0,
            suppressed: 0,
        }
    }

    fn gated(awake: &[u32], ask: i32, drained: bool) -> (WakeStats, Vec<usize>, u32) {
        let s = slots(awake);
        let mut hit = Vec::new();
        let mut asked = 0;
        let stats = wake_exact_gated(
            s.len(),
            ask,
            (QueueWake::Off, false),
            |i| &s[i],
            |i| hit.push(i),
            |_| unreachable!(),
            |need, awake| empty_wake_budget(need, awake, || {
                asked += 1;
                drained
            }),
        )
        .unwrap();
        (stats, hit, asked)
    }

    #[test]
    fn empty_gate_suppresses_only_surplus_wakes_behind_an_awake_worker() {
        for (ask, surplus) in [(2, 1), (3, 2), (99, 3)] {
            assert_eq!(
                gated(&[0, 1, 0, 0], ask, true),
                (WakeStats { suppressed: surplus, ..stats(0, 1, 3, 0, 0) }, vec![], 1)
            );
            let all = [0, 2, 3];
            assert_eq!(
                gated(&[0, 1, 0, 0], ask, false),
                (stats(surplus, 1, 3, 0, 0), all[..surplus as usize].to_vec(), 1)
            );
        }
    }

    #[test]
    fn empty_gate_is_never_consulted_without_an_awake_worker_or_a_sleeper() {
        for ask in 1..=3 {
            assert_eq!(
                gated(&[0, 0, 0], ask, true),
                (stats(ask as u32, 0, 3, 0, 0), (0..ask as usize).collect(), 0)
            );
        }
        assert_eq!(gated(&[1, 1], 9, true), (stats(0, 2, 0, 0, 0), vec![], 0));
        assert_eq!(gated(&[1, 0], 1, true), (stats(0, 1, 1, 0, 0), vec![], 0));
    }

    #[test]
    fn drained_needs_a_running_pool_with_no_reserved_or_linked_job() {
        let (local, linked, _worker) = linked_pair(19);
        let drained = |pool: &sysdep_fake::Pool| unsafe { running_pool_drained(pool.at()) };
        assert!(!drained(&local));
        local.set_running(true);
        assert!(drained(&local));
        for priority in [0, 7, 19] {
            for pool in [&local, &linked] {
                let hole = pool.reserve(priority);
                assert_eq!(unsafe { published_prefix(pool.at(), 8) }, 0);
                assert!(!drained(&local));
                pool.publish(priority, hole, 1);
                assert!(!drained(&local));
                assert_eq!(pool.pop(priority), Some(1));
                assert!(drained(&local));
            }
        }
        linked.push(3, 1);
        local.link_to(None);
        assert!(drained(&local));
        local.set_top(-1);
        assert!(!drained(&local));
        local.set_top(19);
        local.clear_queues();
        assert!(!drained(&local));
        assert!(!unsafe { running_pool_drained(0) });
    }

    #[test]
    fn queue_wake_off_never_wakes_when_the_ask_is_covered() {
        for ask in [-1, 0, 1, 2] {
            assert_eq!(
                queue_woken_by(&[1, 0, 0, 1, 0], ask, false, true),
                (stats(0, 2, 3, 0, 0), vec![], vec![1, 0, 0, 1, 0], 0)
            );
        }
    }

    #[test]
    fn queue_wake_wakes_exactly_the_lowest_sleeper_for_a_published_job() {
        for ask in [-1, 0, 1, 2] {
            assert_eq!(
                queue_woken_by(&[1, 0, 0, 1, 0], ask, true, true),
                (stats(1, 2, 3, 1, 1), vec![1], vec![1, 1, 0, 1, 0], 1)
            );
        }
        assert_eq!(
            queue_woken_by(&[0, 0, 1], 1, true, true),
            (stats(1, 1, 2, 1, 1), vec![0], vec![1, 0, 1], 1)
        );
    }

    #[test]
    fn queue_wake_wakes_nothing_without_a_published_job() {
        assert_eq!(
            queue_woken_by(&[1, 0, 0, 1, 0], 2, true, false),
            (stats(0, 2, 3, 0, 0), vec![], vec![1, 0, 0, 1, 0], 1)
        );
    }

    #[test]
    fn queue_wake_adds_nothing_once_the_exact_wake_woke_a_sleeper() {
        assert_eq!(
            queue_woken_by(&[1, 0, 0, 1, 0], 3, true, true),
            (stats(1, 2, 3, 1, 0), vec![1], vec![1, 1, 0, 1, 0], 1)
        );
        assert_eq!(
            queue_woken_by(&[1, 0, 0, 1, 0], 4, true, true),
            (stats(2, 2, 3, 1, 0), vec![1, 2], vec![1, 1, 1, 1, 0], 1)
        );
    }

    #[test]
    fn queue_wake_wakes_nothing_when_every_slot_is_awake() {
        for ask in [0, 1, 3, 9] {
            assert_eq!(
                queue_woken_by(&[1, 1, 1], ask, true, true),
                (stats(0, 3, 0, 0, 0), vec![], vec![1, 1, 1], 0)
            );
        }
        assert_eq!(
            queue_woken_by(&[], 1, true, true),
            (stats(0, 0, 0, 0, 0), vec![], vec![], 0)
        );
    }

    #[test]
    fn queue_wake_skips_a_sleeper_claimed_after_the_scan_and_stops_after_one() {
        let s = slots(&[1, 0, 0, 0]);
        let mut hit = Vec::new();
        let woke = wake_exact_with_stats(
            s.len(),
            1,
            QueueWake::One,
            false,
            |i| &s[i],
            |i| hit.push(i),
            |_| {
                s[1].store(1, Ordering::SeqCst);
                1
            },
        );
        assert_eq!(
            woke,
            Some(WakeStats {
                failed: 1,
                ..stats(1, 1, 3, 1, 1)
            })
        );
        assert_eq!(hit, [2]);
        assert_eq!(
            [1u32, 1, 1, 0],
            [0, 1, 2, 3].map(|i| s[i].load(Ordering::SeqCst))
        );
    }

    #[test]
    fn exact_wake_counts_a_slot_that_woke_after_the_scan_toward_the_ask() {
        let s = slots(&[0, 0, 0]);
        let calls = std::cell::Cell::new(0);
        let mut hit = Vec::new();
        let woken = wake_exact(
            s.len(),
            1,
            |i| {
                if calls.replace(calls.get() + 1) == s.len() {
                    s[i].store(1, Ordering::SeqCst);
                }
                &s[i]
            },
            |i| hit.push(i),
        );
        assert_eq!(woken, Some(0));
        assert!(hit.is_empty());
        assert_eq!([1u32, 0, 0], [0, 1, 2].map(|i| s[i].load(Ordering::SeqCst)));
    }

    #[test]
    fn exact_wake_declines_pools_larger_than_its_table() {
        let s = slots(&[0; MAX_EXACT_SLOTS + 1]);
        let mut calls = 0;
        assert_eq!(wake_exact(s.len(), 1, |i| &s[i], |_| calls += 1), None);
        assert_eq!(calls, 0);
        assert!(s.iter().all(|a| a.load(Ordering::SeqCst) == 0));
    }

    fn read_word(at: usize) -> u64 {
        unsafe { (at as *const u64).read_volatile() }
    }

    #[test]
    fn futex_v2_fake_pool_layout_matches_retail_offsets() {
        let pool = sysdep_fake::Pool::new(6);
        let other = sysdep_fake::Pool::new(6);
        let crew = sysdep_fake::Crew::new(&pool, 8);
        pool.set_id(1);
        pool.set_running(true);
        pool.overflow_to(Some(&other));
        pool.link_to(Some(&other));
        let at = pool.at();
        assert_eq!(read_word(at) as usize, crew.slot(0));
        assert_eq!(read_word(at + 0x08) as usize, pool.queues_base());
        assert_eq!(read_word(at + 0x10), 1 | (8 << 32));
        assert_eq!(read_word(at + 0x18) as u32, 6);
        assert_eq!(read_word(at + 0x20) as u32, 1);
        assert_eq!(read_word(at + 0x28) as usize, other.at());
        assert_eq!(read_word(at + 0x30) as usize, other.at());
        for i in 0..8 {
            assert_eq!(crew.slot(i), crew.slot(0) + i * 0x40);
            assert_eq!(read_word(crew.slot(i) + 0x08) as usize, at);
            assert_eq!(crew.awake(i).load(Ordering::SeqCst), 1);
            assert_eq!(read_word(crew.slot(i) + 0x20) as u32, i as u32);
        }
        assert!(unsafe { pool_running(at) });
        pool.set_running(false);
        assert!(!unsafe { pool_running(at) });
        assert!(unsafe { pool_running(0) });
    }

    #[test]
    fn futex_v2_own_or_linked_recheck_sees_both_pools_only_when_published() {
        let (local, linked, _worker) = linked_pair(2);
        assert!(!unsafe { own_or_linked_job_waiting(local.at()) });
        let pos = local.reserve(2);
        assert!(!unsafe { own_or_linked_job_waiting(local.at()) });
        local.publish(2, pos, 1);
        assert!(unsafe { own_or_linked_job_waiting(local.at()) });
        assert_eq!(local.pop(2), Some(1));
        linked.push(0, 2);
        assert!(unsafe { own_or_linked_job_waiting(local.at()) });
        local.link_to(None);
        assert!(!unsafe { own_or_linked_job_waiting(local.at()) });
        assert!(!unsafe { own_or_linked_job_waiting(0) });
    }

    #[test]
    fn futex_v2_queue_depth_cap_ignores_stale_inflight_peers_and_sums_steal_pool() {
        let (local, linked, _worker) = linked_pair(6);
        let elsewhere = sysdep_fake::Pool::new(6);
        local.overflow_to(Some(&elsewhere));
        local.set_running(true);
        let bound = |limit| unsafe { pool_queued_upper_bound(local.at(), limit) };
        assert_eq!(bound(4), 0);
        local.push(3, 1);
        assert_eq!(bound(4), 1);
        let _reserved = local.reserve(6);
        assert_eq!(bound(4), 2);
        linked.push(0, 2);
        assert_eq!(bound(4), 3);
        elsewhere.push(0, 3);
        elsewhere.push(1, 4);
        assert_eq!(bound(4), 3);
        assert_eq!(bound(2), 2);
        assert_eq!(bound(0), 0);
        assert_eq!(bound(-3), 0);

        let crew = sysdep_fake::Crew::new(&local, 8);
        for i in 0..8 {
            crew.awake(i).store(if i < 4 { 1 } else { 0 }, Ordering::SeqCst);
        }
        let cursor = AtomicU32::new(0);
        let mut hit = vec![];
        let out = wake_exact_v2(8, 17, &cursor, |i| crew.awake(i), |_| Peer::Cold, |i| { hit.push(i); true }, |need| {
            assert_eq!(need, 4);
            unsafe { pool_queue_view(local.at(), need, true, true) }
        })
        .unwrap();
        assert!(out.capped);
        assert_eq!((out.stats.woken, out.kernel, hit.len(), out.stats.published), (3, 3, 3, 1));
        for i in 0..8 {
            crew.awake(i).store(if i < 4 { 1 } else { 0 }, Ordering::SeqCst);
        }
        let in_flight = |i: usize| if i < 2 { Peer::Woken } else { Peer::Cold };
        let out = wake_exact_v2(8, 17, &cursor, |i| crew.awake(i), in_flight, |_| false, |need| {
            assert_eq!(need, 4);
            unsafe { pool_queue_view(local.at(), need, true, false) }
        })
        .unwrap();
        assert!(out.capped);
        assert_eq!((out.stats.woken, out.kernel, out.stats.published), (3, 0, 0));
        for i in 0..8 {
            crew.awake(i).store(if i < 4 { 1 } else { 0 }, Ordering::SeqCst);
        }
        let out = wake_exact_v2(8, 17, &cursor, |i| crew.awake(i), |_| Peer::Cold, |_| false, |need| {
            unsafe { pool_queue_view(local.at(), need, false, false) }
        })
        .unwrap();
        assert!(!out.capped);
        assert_eq!(out.stats.woken, 4);

        let wrapped = sysdep_fake::Pool::new(0);
        unsafe { &*(wrapped.queues_base() as *const AtomicU32) }.store(QUEUE_CAPACITY + 1, Ordering::SeqCst);
        assert_eq!(unsafe { pool_queued_upper_bound(wrapped.at(), 5) }, 5);
        let empty = sysdep_fake::Pool::new(0);
        empty.set_top(-1);
        assert_eq!(unsafe { pool_queued_upper_bound(empty.at(), 5) }, 5);
        empty.set_top(0);
        empty.clear_queues();
        assert_eq!(unsafe { pool_queued_upper_bound(empty.at(), 5) }, 5);
        local.link_to(Some(&empty));
        assert_eq!(bound(4), 4);
    }

    fn uncapped(_: i32) -> QueueView {
        QueueView { cap: None, published: 0 }
    }

    #[test]
    fn futex_v2_single_wake_bypasses_queue_depth_cap() {
        let pool = sysdep_fake::Pool::new(6);
        pool.set_running(true);
        let crew = sysdep_fake::Crew::new(&pool, 2);
        let cursor = AtomicU32::new(0);
        crew.awake(1).store(0, Ordering::SeqCst);
        let out = wake_exact_v2(2, 2, &cursor, |i| crew.awake(i), |_| Peer::Cold, |i| {
            assert_eq!(i, 1);
            assert_eq!(pool.pop(0), Some(0xa));
            true
        }, |need| {
            assert_eq!(need, 1);
            let view = unsafe { pool_queue_view(pool.at(), need, true, false) };
            // Publish after the view, before the claim.
            pool.push(0, 0xa);
            view
        })
        .unwrap();
        assert_eq!((out.stats.woken, out.kernel, out.capped), (1, 1, false));
        assert_eq!(pool.pop(0), None);

        crew.awake(0).store(0, Ordering::SeqCst);
        crew.awake(1).store(0, Ordering::SeqCst);
        pool.push(0, 0xb);
        let out = wake_exact_v2(2, 2, &cursor, |i| crew.awake(i), |_| Peer::Cold, |_| {
            assert_eq!(pool.pop(0), Some(0xb));
            true
        }, |need| {
            assert_eq!(need, 2);
            unsafe { pool_queue_view(pool.at(), need, true, false) }
        })
        .unwrap();
        assert_eq!((out.stats.woken, out.kernel, out.capped), (1, 1, true));
    }

    #[test]
    fn futex_v2_woken_peer_pop_does_not_suppress_needed_wake() {
        let pool = sysdep_fake::Pool::new(0);
        pool.set_running(true);
        let crew = sysdep_fake::Crew::new(&pool, 2);
        crew.awake(0).store(1, Ordering::SeqCst);
        crew.awake(1).store(0, Ordering::SeqCst);
        pool.push(0, 0xa);
        pool.push(0, 0xb);
        let state = std::cell::Cell::new(Peer::Woken);
        let cursor = AtomicU32::new(0);
        let mut hit = vec![];
        let out = wake_exact_v2(2, 2, &cursor, |i| crew.awake(i), |i| if i == 0 { state.get() } else { Peer::Cold }, |i| {
            hit.push(i);
            true
        }, |need| {
            state.set(Peer::Cold);
            assert_eq!(pool.pop(0), Some(0xa));
            unsafe { pool_queue_view(pool.at(), need, true, true) }
        })
        .unwrap();
        assert_eq!(hit, vec![1]);
        assert_eq!((out.stats.woken, out.kernel, out.capped, out.stats.published), (1, 1, false, 1));
        assert_eq!(crew.awake(1).load(Ordering::SeqCst), 1);
    }

    #[test]
    fn futex_v2_contested_slot_does_not_spend_last_capped_wake() {
        let pool = sysdep_fake::Pool::new(0);
        pool.set_running(true);
        let crew = sysdep_fake::Crew::new(&pool, 2);
        crew.awake(0).store(0, Ordering::SeqCst);
        crew.awake(1).store(0, Ordering::SeqCst);
        pool.push(0, 0xa);
        pool.push(0, 0xb);
        let cursor = AtomicU32::new(0);
        let mut hit = vec![];
        let out = wake_exact_v2(2, 2, &cursor, |i| crew.awake(i), |_| Peer::Cold, |i| {
            hit.push(i);
            true
        }, |need| {
            assert_eq!(need, 2);
            crew.awake(0).store(1, Ordering::SeqCst);
            assert_eq!(pool.pop(0), Some(0xa));
            let view = unsafe { pool_queue_view(pool.at(), need, true, true) };
            assert_eq!(view.cap, Some(1));
            view
        })
        .unwrap();
        assert_eq!(hit, vec![1]);
        assert_eq!((out.stats.woken, out.stats.failed, out.kernel, out.capped), (1, 1, 1, true));
        assert_eq!(crew.awake(1).load(Ordering::SeqCst), 1);
    }

    #[test]
    fn futex_v2_shutdown_bypasses_queue_depth_cap() {
        let pool = sysdep_fake::Pool::new(0);
        let crew = sysdep_fake::Crew::new(&pool, 6);
        let cursor = AtomicU32::new(0);
        let sleep_all = || (0..6).for_each(|i| crew.awake(i).store(0, Ordering::SeqCst));
        let wake_all = |hit: &mut Vec<usize>| {
            wake_exact_v2(6, 6, &cursor, |i| crew.awake(i), |_| Peer::Cold, |i| {
                hit.push(i);
                true
            }, |need| unsafe { pool_queue_view(pool.at(), need, true, false) })
            .unwrap()
        };
        pool.set_running(true);
        sleep_all();
        let mut hit = vec![];
        let out = wake_all(&mut hit);
        assert_eq!((out.stats.woken, out.capped, hit.len()), (0, true, 0));
        pool.set_running(false);
        assert_eq!(unsafe { pool_queued_upper_bound(pool.at(), 6) }, 0);
        sleep_all();
        let mut hit = vec![];
        let out = wake_all(&mut hit);
        hit.sort_unstable();
        assert_eq!(hit, (0..6).collect::<Vec<_>>());
        assert_eq!((out.stats.woken, out.kernel, out.capped), (6, 6, false));
        assert!((0..6).all(|i| crew.awake(i).load(Ordering::SeqCst) == 1));
    }

    #[test]
    fn futex_v2_lifo_spinning_first_picks_spinner_over_cold_sleeper() {
        let pool = sysdep_fake::Pool::new(0);
        let crew = sysdep_fake::Crew::new(&pool, 6);
        let reset = |awake: [u32; 6]| {
            for (i, a) in awake.iter().enumerate() {
                crew.awake(i).store(*a, Ordering::SeqCst);
            }
        };
        let cursor = AtomicU32::new(0);
        let run = |ask: i32, spinners: &[usize]| {
            let mut hit = vec![];
            let peer = |i| if spinners.contains(&i) { Peer::Spinning } else { Peer::Cold };
            let out = wake_exact_v2(6, ask, &cursor, |i| crew.awake(i), peer, |i| {
                hit.push(i);
                !spinners.contains(&i)
            }, uncapped)
            .unwrap();
            (out, hit)
        };
        reset([0; 6]);
        let (out, hit) = run(1, &[5]);
        assert_eq!((hit, out.kernel, out.stats.woken, out.capped), (vec![5], 0, 1, false));
        reset([0; 6]);
        let (out, mut hit) = run(2, &[2, 5]);
        hit.sort_unstable();
        assert_eq!((hit, out.kernel), (vec![2, 5], 0));
        reset([0; 6]);
        let (out, hit) = run(3, &[2, 5]);
        let mut hot = hit[..2].to_vec();
        hot.sort_unstable();
        assert_eq!((hit.len(), hot, out.kernel), (3, vec![2, 5], 1));
        assert!(![2, 5].contains(&hit[2]));
        let hot_firsts: Vec<usize> = (0..4).map(|_| {
            reset([0; 6]);
            run(1, &[2, 5]).1[0]
        }).collect();
        assert!(hot_firsts.contains(&2) && hot_firsts.contains(&5), "rotated spinner cursor {hot_firsts:?}");
        let firsts: Vec<usize> = (0..5).map(|_| {
            reset([1, 0, 0, 0, 0, 0]);
            run(2, &[]).1[0]
        }).collect();
        let mut sorted = firsts.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted, vec![1, 2, 3, 4, 5], "rotated sleeper cursor {firsts:?}");
        reset([0, 0, 0, 0, 0, 1]);
        let (out, hit) = run(1, &[]);
        assert_eq!((out.stats.awake, out.stats.woken, hit.len()), (1, 0, 0));
        reset([0; 6]);
        let only_four = |i| if i == 4 { Peer::Spinning } else { Peer::Cold };
        let contested = wake_exact_v2(6, 1, &cursor, |i| crew.awake(i), only_four, |_| unreachable!(), |need| {
            crew.awake(4).store(1, Ordering::SeqCst);
            uncapped(need)
        })
        .unwrap();
        assert_eq!((contested.stats.failed, contested.stats.woken), (1, 0));
        reset([1, 1, 0, 1, 0, 1]);
        let probed = std::cell::RefCell::new(vec![]);
        let out = wake_exact_v2(
            6,
            5,
            &cursor,
            |i| crew.awake(i),
            |i| {
                probed.borrow_mut().push(i);
                if i == 2 { Peer::Spinning } else { Peer::Cold }
            },
            |_| false,
            uncapped,
        )
        .unwrap();
        assert_eq!(*probed.borrow(), vec![2, 4]);
        assert_eq!((out.stats.awake, out.stats.woken), (4, 1));
        let big = slots(&[0; MAX_EXACT_SLOTS + 1]);
        assert!(wake_exact_v2(big.len(), 1, &cursor, |i| &big[i], |_| Peer::Cold, |_| unreachable!(), uncapped).is_none());
    }

    #[test]
    fn exact_wake_with_dekker_fence_never_loses_a_wake_under_contention() {
        const WORKERS: usize = 12;
        const BATCHES: usize = 4000;
        let awake = Arc::new((0..WORKERS).map(|_| AtomicU32::new(1)).collect::<Vec<_>>());
        let signaled = Arc::new((0..WORKERS).map(|_| std::sync::atomic::AtomicBool::new(false)).collect::<Vec<_>>());
        let pushed = Arc::new(AtomicUsize::new(0));
        let taken = Arc::new(AtomicUsize::new(0));
        let lost = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let take = |pushed: &AtomicUsize, taken: &AtomicUsize| loop {
            let t = taken.load(Ordering::SeqCst);
            if t >= pushed.load(Ordering::SeqCst) {
                return false;
            }
            if taken.compare_exchange(t, t + 1, Ordering::SeqCst, Ordering::SeqCst).is_ok() {
                return true;
            }
        };
        let signaled_before_done = |flag: &std::sync::atomic::AtomicBool, done: &std::sync::atomic::AtomicBool| {
            while !flag.load(Ordering::SeqCst) && !done.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
            flag.load(Ordering::SeqCst)
        };
        let handles: Vec<_> = (0..WORKERS)
            .map(|i| {
                let (awake, signaled, pushed, taken, lost, done) = (
                    Arc::clone(&awake),
                    Arc::clone(&signaled),
                    Arc::clone(&pushed),
                    Arc::clone(&taken),
                    Arc::clone(&lost),
                    Arc::clone(&done),
                );
                std::thread::spawn(move || {
                    while !done.load(Ordering::SeqCst) {
                        if take(&pushed, &taken) {
                            continue;
                        }
                        signaled[i].store(false, Ordering::SeqCst);
                        awake[i].swap(0, Ordering::SeqCst);
                        if take(&pushed, &taken) {
                            awake[i].store(1, Ordering::SeqCst);
                            continue;
                        }
                        let mut pushed_before = None;
                        let mut gave_up = false;
                        while awake[i].load(Ordering::SeqCst) == 0 && !done.load(Ordering::SeqCst) {
                            std::thread::park_timeout(Duration::from_millis(200));
                            if awake[i].load(Ordering::SeqCst) != 0 {
                                break;
                            }
                            if pushed_before.is_some_and(|p| taken.load(Ordering::SeqCst) < p) {
                                lost.fetch_add(1, Ordering::SeqCst);
                                awake[i].store(1, Ordering::SeqCst);
                                gave_up = true;
                                break;
                            }
                            pushed_before = Some(pushed.load(Ordering::SeqCst));
                        }
                        if !gave_up && awake[i].load(Ordering::SeqCst) != 0 && !signaled_before_done(&signaled[i], &done) {
                            lost.fetch_add(1, Ordering::SeqCst);
                        }
                    }
                })
            })
            .collect();
        let threads: Vec<_> = handles.iter().map(|h| h.thread().clone()).collect();
        let mut woken_total = 0u64;
        for batch in 0..BATCHES {
            let k = 1 + batch % 5;
            let p = pushed.load(Ordering::Relaxed);
            pushed.store(p + k, Ordering::Relaxed);
            let woken = wake_exact(WORKERS, k as i32, |i| &awake[i], |i| {
                signaled[i].store(true, Ordering::SeqCst);
                threads[i].unpark();
            })
            .unwrap();
            assert!(woken as usize <= k);
            woken_total += u64::from(woken);
            if batch % 64 == 0 {
                std::thread::yield_now();
            }
        }
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while taken.load(Ordering::SeqCst) < pushed.load(Ordering::SeqCst) && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        done.store(true, Ordering::SeqCst);
        for t in &threads {
            t.unpark();
        }
        for h in handles {
            h.join().unwrap();
        }
        println!("exact wake stress: pushed={} woken={woken_total} lost={}", pushed.load(Ordering::SeqCst), lost.load(Ordering::SeqCst));
        assert_eq!(taken.load(Ordering::SeqCst), pushed.load(Ordering::SeqCst));
        assert_eq!(lost.load(Ordering::SeqCst), 0, "a sleeping worker missed queued work");
    }
}
