use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

const HEAPS: usize = 6;
const WORKERS: usize = 512;
const UNKNOWN: u64 = u64::MAX;

static NEXT: AtomicUsize = AtomicUsize::new(0);
thread_local! {
    static WORKER: usize = NEXT.fetch_add(1, Relaxed).min(WORKERS);
}

#[repr(align(64))]
struct Bounds {
    base: AtomicU64,
    initial: AtomicU64,
}

static BOUNDS: [Bounds; HEAPS] = [const {
    Bounds { base: AtomicU64::new(0), initial: AtomicU64::new(0) }
}; HEAPS];

#[repr(align(64))]
struct Counters {
    requested: AtomicU64,
    slack: AtomicU64,
    retries: AtomicU64,
    fallbacks: AtomicU64,
    min_free: AtomicU64,
    peak_used: AtomicU64,
    unknown: AtomicU64,
    committed: AtomicU64,
}

impl Counters {
    const fn new() -> Self {
        Self {
            requested: AtomicU64::new(0), slack: AtomicU64::new(0), retries: AtomicU64::new(0),
            fallbacks: AtomicU64::new(0), min_free: AtomicU64::new(UNKNOWN),
            peak_used: AtomicU64::new(0), unknown: AtomicU64::new(0), committed: AtomicU64::new(0),
        }
    }

    #[inline]
    fn record(&self, shared: bool, bytes: u32, retries: u64, bounds: Option<(u64, u64, u64)>) {
        let add = |counter: &AtomicU64, n: u64| {
            if shared {
                counter.fetch_add(n, Relaxed);
            } else {
                counter.store(counter.load(Relaxed).wrapping_add(n), Relaxed);
            }
        };
        add(&self.requested, u64::from(bytes));
        if retries != 0 {
            add(&self.retries, retries);
        }
        let Some((initial, before, after)) = bounds else {
            add(&self.fallbacks, 1);
            return;
        };
        add(&self.committed, 1);
        let free = |state: u64| (state >> 32).checked_sub(state & 0xffff_ffff);
        let Some((old, left)) = free(before).zip(free(after)) else {
            add(&self.unknown, 1);
            return;
        };
        let Some(slack) = old.checked_sub(left + u64::from(bytes)) else {
            add(&self.unknown, 1);
            return;
        };
        add(&self.slack, slack);
        let Some(capacity) = free(initial).filter(|&n| n >= old && n != 0) else {
            add(&self.unknown, 1);
            return;
        };
        let used = capacity - left;
        if shared {
            self.min_free.fetch_min(left, Relaxed);
            self.peak_used.fetch_max(used, Relaxed);
        } else {
            self.min_free.store(left.min(self.min_free.load(Relaxed)), Relaxed);
            self.peak_used.store(used.max(self.peak_used.load(Relaxed)), Relaxed);
        }
    }
}

static COUNTERS: [[Counters; HEAPS]; WORKERS + 1] =
    [const { [const { Counters::new() }; HEAPS] }; WORKERS + 1];

pub fn reset(heap: usize, base: u64, state: u64, size: u32) {
    let Some(b) = BOUNDS.get(heap) else { return };
    let high = state >> 32;
    let valid = base != 0 && high <= u64::from(size) && u64::from(state as u32) < high;
    b.base.store(base, Relaxed);
    b.initial.store(if valid { state } else { 0 }, Relaxed);
}

#[inline]
pub fn committed(heap: usize, base: u64, size: u32, retries: u64, before: u64, after: u64) {
    let Some(b) = BOUNDS.get(heap) else { return };
    let initial = if base == b.base.load(Relaxed) { b.initial.load(Relaxed) } else { 0 };
    WORKER.with(|&i| COUNTERS[i][heap].record(i == WORKERS, size, retries, Some((initial, before, after))));
}

pub fn fallback(heap: usize, size: u32, retries: u64) {
    if heap < HEAPS {
        WORKER.with(|&i| COUNTERS[i][heap].record(i == WORKERS, size, retries, None));
    }
}

pub fn report() {
    crate::frame_lists::report();
    for (heap, b) in BOUNDS.iter().enumerate() {
        let mut min_free = UNKNOWN;
        let mut peak = 0;
        let mut sums = [0u64; 6];
        for row in &COUNTERS {
            let c = &row[heap];
            min_free = min_free.min(c.min_free.load(Relaxed));
            peak = peak.max(c.peak_used.load(Relaxed));
            for (sum, value) in sums.iter_mut().zip([&c.requested, &c.slack, &c.retries, &c.fallbacks, &c.unknown, &c.committed]) {
                *sum += value.load(Relaxed);
            }
        }
        let [requested_bytes, alignment_slack, cas_retries, fallbacks, unknown_samples, committed] = sums;
        let initial = b.initial.load(Relaxed);
        let initial_capacity = (initial != 0).then(|| (initial >> 32) - u64::from(initial as u32));
        let peak_used = (min_free != UNKNOWN).then_some(peak);
        let min_free = (min_free != UNKNOWN).then_some(min_free);
        tracing::info!(heap, ?initial_capacity, requested_bytes, alignment_slack, ?peak_used, ?min_free,
            cas_retries, fallbacks, unknown_samples, committed, "frame heap");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_cursors_count_only_committed_motion_and_one_fallback() {
        for shared in [false, true] {
            let c = Counters::new();
            let start = (4096u64 << 32) | 16;
            let lo = (4096u64 << 32) | 320;
            let hi = (3840u64 << 32) | 320;
            c.record(shared, 64, 2, Some((start, start, lo)));
            c.record(shared, 129, 0, Some((start, lo, hi)));
            c.record(shared, 4096, 1, None);
            assert_eq!(c.slack.load(Relaxed), 240 + 127);
            assert_eq!(c.requested.load(Relaxed), 64 + 129 + 4096);
            assert_eq!(c.min_free.load(Relaxed), 3520);
            assert_eq!(c.peak_used.load(Relaxed), 560);
            assert_eq!(c.retries.load(Relaxed), 3);
            assert_eq!(c.fallbacks.load(Relaxed), 1);
            assert_eq!(c.committed.load(Relaxed), 2);
            c.record(shared, 64, 0, Some((0, start, lo)));
            c.record(shared, 64, 0, Some((start, lo, start)));
            assert_eq!(c.unknown.load(Relaxed), 2);
            assert_eq!(c.peak_used.load(Relaxed), 560);
        }
    }
}
