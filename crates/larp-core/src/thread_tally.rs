//! Event counts for hot paths that many threads run at once.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

const OWNED_LINES: usize = 512;
const UNCLAIMED: usize = usize::MAX;

static CLAIMED: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static LINE: Cell<usize> = const { Cell::new(UNCLAIMED) };
}

#[repr(align(64))]
struct Line<const N: usize>([AtomicU64; N]);

impl<const N: usize> Line<N> {
    const fn zero() -> Self {
        Self([const { AtomicU64::new(0) }; N])
    }
}

/// `N` counts that each thread adds to on a cache line of its own. Threads past the owned lines
/// share one, so no count is lost.
pub struct ThreadTally<const N: usize> {
    owned: [Line<N>; OWNED_LINES],
    shared: Line<N>,
}

impl<const N: usize> ThreadTally<N> {
    pub const fn new() -> Self {
        Self { owned: [const { Line::zero() }; OWNED_LINES], shared: Line::zero() }
    }

    /// Adds each `(count, amount)` for the calling thread.
    #[inline]
    pub fn add<const K: usize>(&self, amounts: [(usize, u64); K]) {
        self.add_on(thread_line(), amounts);
    }

    #[inline]
    fn add_on<const K: usize>(&self, line: usize, amounts: [(usize, u64); K]) {
        if let Some(Line(counts)) = self.owned.get(line) {
            for (count, amount) in amounts {
                counts[count].store(counts[count].load(Relaxed).wrapping_add(amount), Relaxed);
            }
        } else {
            for (count, amount) in amounts {
                add_shared(&self.shared.0[count], amount);
            }
        }
    }

    /// The sums over every thread that ever added, including those that have ended.
    pub fn totals(&self) -> [u64; N] {
        std::array::from_fn(|count| {
            self.owned
                .iter()
                .chain([&self.shared])
                .fold(0, |sum, line| line.0[count].load(Relaxed).wrapping_add(sum))
        })
    }
}

impl<const N: usize> Default for ThreadTally<N> {
    fn default() -> Self {
        Self::new()
    }
}

#[cold]
#[inline(never)]
extern "C" fn add_shared(count: &AtomicU64, amount: u64) {
    count.fetch_add(amount, Relaxed);
}

extern "C" fn thread_line() -> usize {
    let line = LINE.get();
    if line == UNCLAIMED { claim_line() } else { line }
}

#[cold]
#[inline(never)]
fn claim_line() -> usize {
    let line = CLAIMED.fetch_add(1, Relaxed).min(OWNED_LINES);
    LINE.set(line);
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn totals_keep_every_add_from_threads_that_ended() {
        static TALLY: ThreadTally<3> = ThreadTally::new();
        std::thread::scope(|scope| {
            for _ in 0..16 {
                scope.spawn(|| {
                    for _ in 0..10_000 {
                        TALLY.add([(0, 1), (2, 7)]);
                    }
                });
            }
        });
        assert_eq!(TALLY.totals(), [160_000, 0, 1_120_000]);
    }

    #[test]
    fn threads_past_the_owned_lines_lose_no_adds() {
        static TALLY: ThreadTally<1> = ThreadTally::new();
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..10_000 {
                        TALLY.add_on(OWNED_LINES, [(0, 1)]);
                    }
                });
            }
        });
        assert_eq!(TALLY.totals(), [80_000]);
        assert_eq!(TALLY.shared.0[0].load(Relaxed), 80_000);
    }

    #[test]
    fn each_thread_adds_on_its_own_cache_line() {
        let mine = thread_line();
        let theirs = std::thread::spawn(|| thread_line()).join().unwrap();
        assert_ne!(mine, theirs);
        assert_eq!(mine, thread_line());
        assert_eq!(size_of::<Line<1>>(), 64);
        assert_eq!(align_of::<Line<8>>(), 64);
    }
}
