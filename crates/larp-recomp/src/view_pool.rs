use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

const WAIT: Duration = Duration::from_millis(250);
const POLL: Duration = Duration::from_millis(1);

static RECLAIM: OnceLock<fn() -> usize> = OnceLock::new();
static POOL: Starvation = Starvation::new();

/// Registers what gives freed view slots back to the title's pool, called when an allocation finds the pool empty.
pub fn on_starved(reclaim: fn() -> usize) {
    let _ = RECLAIM.set(reclaim);
}

struct Starvation {
    starved: AtomicU64,
    recovered: AtomicU64,
    unserved: AtomicU64,
    waited_us: AtomicU64,
    wait_spent: AtomicBool,
}

impl Starvation {
    const fn new() -> Self {
        Self {
            starved: AtomicU64::new(0),
            recovered: AtomicU64::new(0),
            unserved: AtomicU64::new(0),
            waited_us: AtomicU64::new(0),
            wait_spent: AtomicBool::new(false),
        }
    }

    fn recover(
        &self,
        budget: Duration,
        mut reclaim: impl FnMut() -> usize,
        mut pop: impl FnMut() -> Option<u64>,
    ) -> Option<u64> {
        let first = self.starved.fetch_add(1, Relaxed) == 0;
        let started = Instant::now();
        let budget = if self.wait_spent.load(Relaxed) { Duration::ZERO } else { budget };
        let slot = loop {
            reclaim();
            if let Some(slot) = pop() {
                break Some(slot);
            }
            if started.elapsed() >= budget {
                break None;
            }
            std::thread::sleep(POLL);
        };
        let waited = started.elapsed();
        self.waited_us.fetch_add(waited.as_micros() as u64, Relaxed);
        self.wait_spent.store(slot.is_none(), Relaxed);
        let outcome = if slot.is_some() { &self.recovered } else { &self.unserved };
        let first_outcome = outcome.fetch_add(1, Relaxed) == 0;
        if first || first_outcome {
            tracing::warn!(
                served = slot.is_some(),
                waited_us = waited.as_micros() as u64,
                "view pool: empty at an allocation; freed slots were reclaimed (said at the first of each outcome)"
            );
        }
        slot
    }
}

#[cold]
#[inline(never)]
pub(crate) fn recover(pop: impl FnMut() -> Option<u64>) -> Option<u64> {
    let reclaim = RECLAIM.get()?;
    POOL.recover(WAIT, reclaim, pop)
}

/// Logs how often the title's view pool ran empty and whether the allocations were served.
pub fn log_exit_summary() {
    tracing::info!(
        starved = POOL.starved.load(Relaxed),
        recovered = POOL.recovered.load(Relaxed),
        unserved = POOL.unserved.load(Relaxed),
        waited_us = POOL.waited_us.load(Relaxed),
        "view pool: allocations that found it empty"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn counts(pool: &Starvation) -> [u64; 3] {
        [&pool.starved, &pool.recovered, &pool.unserved].map(|count| count.load(Relaxed))
    }

    #[test]
    fn an_empty_pool_is_served_from_the_slots_that_can_go_back() {
        let pool = Starvation::new();
        let free = Cell::new(None);
        let slot = pool.recover(Duration::ZERO, || { free.set(Some(0x40)); 1 }, || free.take());
        assert_eq!(slot, Some(0x40));
        assert_eq!(counts(&pool), [1, 1, 0]);
    }

    #[test]
    fn an_empty_pool_waits_for_the_lists_that_still_name_its_slots() {
        let pool = Starvation::new();
        let (tries, free) = (Cell::new(0), Cell::new(None));
        let reclaim = || {
            tries.set(tries.get() + 1);
            if tries.get() == 3 {
                free.set(Some(0x60));
            }
            usize::from(tries.get() == 3)
        };
        assert_eq!(pool.recover(Duration::from_secs(60), reclaim, || free.take()), Some(0x60));
        assert_eq!((tries.get(), counts(&pool)), (3, [1, 1, 0]));
    }

    #[test]
    fn a_burst_on_an_empty_pool_is_served_whole_once_the_held_slots_land() {
        const BURST: u64 = 1078;
        const LANDS_AT_POLL: u32 = 4;
        let pool = Starvation::new();
        let (polls, held, free) = (Cell::new(0), Cell::new(BURST), std::cell::RefCell::new(Vec::new()));
        let reclaim = || {
            polls.set(polls.get() + 1);
            if polls.get() < LANDS_AT_POLL {
                return 0;
            }
            let back = held.replace(0);
            free.borrow_mut().extend((0..back).map(|i| 0x40 + i * 0x20));
            back as usize
        };
        let mut served: Vec<u64> = (0..BURST)
            .map(|_| {
                let pop = || free.borrow_mut().pop();
                pop().or_else(|| pool.recover(Duration::from_secs(60), reclaim, pop)).unwrap()
            })
            .collect();
        served.sort_unstable();
        assert_eq!(served, (0..BURST).map(|i| 0x40 + i * 0x20).collect::<Vec<_>>());
        assert_eq!((polls.get(), counts(&pool)), (LANDS_AT_POLL, [1, 1, 0]));
    }

    #[test]
    fn a_spent_wait_is_not_repeated_until_a_slot_comes_back() {
        let pool = Starvation::new();
        assert_eq!(pool.recover(Duration::ZERO, || 0, || None), None);
        let tries = Cell::new(0);
        let count = || { tries.set(tries.get() + 1); 0 };
        assert_eq!(pool.recover(Duration::from_secs(60), count, || None), None);
        assert_eq!(tries.get(), 1);
        assert_eq!(pool.recover(Duration::from_secs(60), || 1, || Some(0x20)), Some(0x20));
        assert!(!pool.wait_spent.load(Relaxed));
        assert_eq!(counts(&pool), [3, 1, 2]);
    }
}
