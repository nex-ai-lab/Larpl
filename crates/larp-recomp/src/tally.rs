use std::cell::Cell;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

/// What a recording thread counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tally {
    RingFast,
    RingSlow,
    RingUsers,
    InnerSlice,
    Uncertified,
    Unaligned,
    Typed,
    ClearRefused,
    Unpublished,
    Unfilled,
}

const TALLIES: usize = Tally::Unfilled as usize + 1;

/// One thread's counts. Only that thread writes them; the block outlives it.
#[repr(align(128))]
struct Counts {
    counts: [AtomicU64; TALLIES],
    next: *const Counts,
}

static ALL: AtomicPtr<Counts> = AtomicPtr::new(std::ptr::null_mut());

thread_local!(static MINE: Cell<*const Counts> = const { Cell::new(std::ptr::null()) });

#[cold]
#[inline(never)]
fn join() -> *const Counts {
    let mine = Box::into_raw(Box::new(Counts { counts: [const { AtomicU64::new(0) }; TALLIES], next: std::ptr::null() }));
    let mut head = ALL.load(Relaxed);
    loop {
        unsafe { (*mine).next = head };
        match ALL.compare_exchange_weak(head, mine, Release, Relaxed) {
            Ok(_) => break,
            Err(now) => head = now,
        }
    }
    MINE.set(mine);
    mine
}

#[inline(always)]
pub(crate) fn add(tally: Tally) {
    let mine = MINE.get();
    let mine = if mine.is_null() { join() } else { mine };
    let count = unsafe { &(&(*mine).counts)[tally as usize] };
    count.store(count.load(Relaxed).wrapping_add(1), Relaxed);
}

/// The count over every thread, living or gone.
pub(crate) fn total(tally: Tally) -> u64 {
    let mut sum = 0;
    let mut at = ALL.load(Acquire).cast_const();
    while let Some(block) = unsafe { at.as_ref() } {
        sum += block.counts[tally as usize].load(Relaxed);
        at = block.next;
    }
    sum
}

#[cfg(test)]
pub(crate) fn mine(tally: Tally) -> u64 {
    unsafe { MINE.get().as_ref() }.map_or(0, |mine| mine.counts[tally as usize].load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_threads_counts_are_exact_while_it_runs_and_after_it_is_gone() {
        const THREADS: u64 = 16;
        const EACH: u64 = 200_003;
        if std::env::var_os("LARP_TEST_TALLY").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap()])
                .env("LARP_TEST_TALLY", "1").output().unwrap();
            assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{out:?}");
            return;
        }
        let before = [Tally::RingSlow, Tally::Unfilled].map(total);
        let counted = std::sync::Barrier::new(THREADS as usize + 1);
        let read = std::sync::Barrier::new(THREADS as usize + 1);
        let grown = || [total(Tally::RingSlow) - before[0], total(Tally::Unfilled) - before[1]];
        let running = std::thread::scope(|scope| {
            for thread in 0..THREADS {
                let (counted, read) = (&counted, &read);
                scope.spawn(move || {
                    for _ in 0..EACH + thread {
                        add(Tally::RingSlow);
                    }
                    add(Tally::Unfilled);
                    assert_eq!([mine(Tally::RingSlow), mine(Tally::Unfilled), mine(Tally::Typed)], [EACH + thread, 1, 0]);
                    counted.wait();
                    read.wait();
                });
            }
            counted.wait();
            let running = grown();
            read.wait();
            running
        });
        assert_eq!([running, grown()], [[THREADS * EACH + THREADS * (THREADS - 1) / 2, THREADS]; 2]);
    }
}
