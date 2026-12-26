//! One consumer per auto-reset event. Zero means active, ordinary generations
//! mean committed to wait, and PENDING owns exactly one (possibly in-flight)
//! kernel token. A timeout or a cancelled park cannot revoke that ownership.
use std::sync::atomic::{
    AtomicU32, AtomicU64,
    Ordering::{Relaxed, SeqCst},
};

const PENDING: u64 = u64::MAX;

pub(super) fn arm(ticket: &AtomicU64, generation: u64, awake: &AtomicU32) -> bool {
    // Either publish before the producer checks, or observe its earlier claim.
    // The only nonzero state on entry is a token left over from a prior park.
    let _ = ticket.compare_exchange(0, generation, SeqCst, SeqCst);
    if awake.load(SeqCst) != 0 {
        retire(ticket, generation, false);
        return false;
    }
    true
}

pub(super) fn claim(ticket: &AtomicU64, awake: &AtomicU32) -> bool {
    let t = ticket.load(SeqCst);
    t != 0
        && t != PENDING
        && awake.load(SeqCst) == 1
        && ticket.compare_exchange(t, PENDING, SeqCst, Relaxed).is_ok()
}

pub(super) fn retire(ticket: &AtomicU64, generation: u64, consumed: bool) {
    if consumed {
        // Before rechecking awake. A producer that saw PENDING must have
        // claimed before this store, even if the kernel just consumed it.
        ticket.store(0, SeqCst);
    } else {
        let _ = ticket.compare_exchange(generation, 0, SeqCst, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::time::Duration;

    #[test]
    fn active_cancelled_and_pending_need_no_more_sets() {
        let ticket = AtomicU64::new(0);
        let awake = AtomicU32::new(1);
        assert!(!claim(&ticket, &awake));
        assert!(!arm(&ticket, 1, &awake));
        awake.store(0, SeqCst);
        assert!(arm(&ticket, 2, &awake));
        awake.store(1, SeqCst);
        assert!(claim(&ticket, &awake));
        // Timeout before the sender calls SetEvent. A second park must not
        // replace the reservation or require a second kernel call.
        retire(&ticket, 2, false);
        awake.store(0, SeqCst);
        assert!(arm(&ticket, 3, &awake));
        awake.store(1, SeqCst);
        for _ in 0..100 {
            assert!(!claim(&ticket, &awake));
        }
        retire(&ticket, 3, true);
        assert_eq!(ticket.load(SeqCst), 0);
    }

    #[test]
    fn sleep_boundary_100k() {
        let ticket = AtomicU64::new(0);
        let awake = AtomicU32::new(0);
        let start = Barrier::new(2);
        let done = Barrier::new(2);
        #[cfg(windows)]
        use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent, WaitForSingleObject};
        #[cfg(windows)]
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) } as usize;
        #[cfg(windows)]
        assert_ne!(event, 0);
        #[cfg(not(windows))]
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let timeout = Duration::from_secs(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for _ in 0..100_000 {
                    start.wait();
                    awake.compare_exchange(0, 1, SeqCst, Relaxed).unwrap();
                    if claim(&ticket, &awake) {
                        #[cfg(windows)]
                        assert_ne!(unsafe { SetEvent(event as _) }, 0);
                        #[cfg(not(windows))]
                        tx.try_send(()).unwrap();
                    }
                    done.wait();
                }
            });
            for generation in 1..=100_000 {
                awake.store(0, SeqCst);
                // Force both sides of the boundary as well as an unscripted race.
                let mut armed = if generation % 3 == 0 {
                    let armed = arm(&ticket, generation, &awake);
                    start.wait();
                    armed
                } else {
                    start.wait();
                    if generation % 3 == 1 {
                        done.wait();
                    }
                    arm(&ticket, generation, &awake)
                };
                while armed {
                    #[cfg(windows)]
                    assert_eq!(
                        unsafe { WaitForSingleObject(event as _, timeout.as_millis() as u32) },
                        0
                    );
                    #[cfg(not(windows))]
                    rx.recv_timeout(timeout).unwrap();
                    retire(&ticket, generation, true);
                    // A stale auto-reset token can precede this round's claim.
                    armed = awake.load(SeqCst) == 0 && arm(&ticket, generation, &awake);
                }
                if generation % 3 != 1 {
                    done.wait();
                }
                assert_eq!(awake.load(SeqCst), 1);
            }
        });
        #[cfg(windows)]
        unsafe {
            windows_sys::Win32::Foundation::CloseHandle(event as _);
        }
    }
}
