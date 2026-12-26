// Modified for the larp integration of codingkoala/bink2-decoder.
//! Reusable workers for owned slice and filter jobs.

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use super::{loop_filter::FilterWork, video::SliceWork};

pub(crate) const MAX_THREADS: usize = 8;

pub(crate) enum Work {
    Slice(SliceWork),
    Filter(FilterWork),
}

impl Work {
    fn run(&mut self) {
        match self {
            Self::Slice(slice) => slice.run(),
            Self::Filter(filter) => filter.run(),
        }
    }
}

static POOL: Mutex<Pool<Work>> = Mutex::new(Pool::new());

pub(crate) fn run(jobs: &mut [Option<Work>], threads: usize) {
    if threads <= 1 || jobs.len() <= 1 {
        for job in jobs.iter_mut().flatten() {
            job.run();
        }
        return;
    }
    POOL.lock()
        .unwrap_or_else(|e| e.into_inner())
        .run(jobs, threads, Work::run);
}

pub(in super::super) fn shutdown() {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    *pool = Pool::new();
}

type Panic = Box<dyn Any + Send>;

enum Slot<T> {
    Idle,
    Queued(T, fn(&mut T)),
    Complete(T, Option<Panic>),
    Stopping,
}

// A slot belongs to one pool caller and one worker. The caller drains the
// result before reusing the slot, and the condition variable uses no queue.
struct Mailbox<T> {
    slot: Mutex<Slot<T>>,
    changed: Condvar,
}

struct Worker<T> {
    mailbox: Arc<Mailbox<T>>,
    thread: Option<JoinHandle<()>>,
}

impl<T: Send + 'static> Worker<T> {
    fn start() -> std::io::Result<Self> {
        let mailbox = Arc::new(Mailbox {
            slot: Mutex::new(Slot::Idle),
            changed: Condvar::new(),
        });
        let receiver = Arc::clone(&mailbox);
        let thread = thread::Builder::new().name("bink2-decode".into()).spawn(move || {
            loop {
                let mut slot = receiver
                    .changed
                    .wait_while(receiver.slot.lock().unwrap(), |slot| {
                        matches!(slot, Slot::Idle | Slot::Complete(..))
                    })
                    .unwrap();
                let Slot::Queued(mut job, run) = std::mem::replace(&mut *slot, Slot::Idle) else {
                    return;
                };
                drop(slot);
                let panic = catch_unwind(AssertUnwindSafe(|| run(&mut job))).err();
                *receiver.slot.lock().unwrap() = Slot::Complete(job, panic);
                receiver.changed.notify_one();
            }
        })?;
        Ok(Self {
            mailbox,
            thread: Some(thread),
        })
    }

    fn submit(&self, job: T, run: fn(&mut T)) {
        *self.mailbox.slot.lock().unwrap() = Slot::Queued(job, run);
        self.mailbox.changed.notify_one();
    }

    fn complete(&self) -> (T, Option<Panic>) {
        let mut slot = self
            .mailbox
            .changed
            .wait_while(self.mailbox.slot.lock().unwrap(), |slot| {
                !matches!(slot, Slot::Complete(..))
            })
            .unwrap();
        match std::mem::replace(&mut *slot, Slot::Idle) {
            Slot::Complete(job, panic) => (job, panic),
            _ => unreachable!(),
        }
    }
}

impl<T> Drop for Worker<T> {
    fn drop(&mut self) {
        *self.mailbox.slot.lock().unwrap() = Slot::Stopping;
        self.mailbox.changed.notify_one();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

struct Pool<T> {
    workers: Vec<Worker<T>>,
}

impl<T: Send + 'static> Pool<T> {
    const fn new() -> Self {
        Self { workers: Vec::new() }
    }

    fn run(&mut self, jobs: &mut [Option<T>], threads: usize, run: fn(&mut T)) {
        let helpers = threads.min(MAX_THREADS).min(jobs.len()).saturating_sub(1);
        while self.workers.len() < helpers {
            let Ok(worker) = Worker::start() else { break };
            self.workers.push(worker);
        }
        let helpers = helpers.min(self.workers.len());
        for batch in jobs.chunks_mut(helpers + 1) {
            let (first, others) = batch.split_first_mut().expect("nonempty batch");
            for (worker, job) in self.workers.iter().zip(others.iter_mut()) {
                worker.submit(job.take().expect("queued job"), run);
            }
            let mut panic = catch_unwind(AssertUnwindSafe(|| run(first.as_mut().expect("queued job")))).err();
            // Drain all dispatched jobs before propagating a panic. A failed job returns
            // its owned buffers too, so the next batch never receives stale work.
            for (worker, slot) in self.workers.iter().zip(others) {
                let (job, error) = worker.complete();
                *slot = Some(job);
                if let Some(error) = error {
                    panic.get_or_insert(error);
                }
            }
            if let Some(error) = panic {
                resume_unwind(error);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_keep_task_order() {
        let mut pool = Pool::new();
        for threads in [0, 1, 2, 5, 64] {
            let mut jobs: [_; 37] = std::array::from_fn(|i| Some(i));
            pool.run(&mut jobs, threads, |i| *i *= *i);
            assert_eq!(jobs, std::array::from_fn(|i| Some(i * i)), "{threads} threads");
        }
        pool.run(&mut [], 4, |_| unreachable!());
    }

    #[test]
    fn worker_ids_persist_and_panics_do_not_leave_pending_jobs() {
        let mut pool = Pool::new();
        let caller = thread::current().id();
        let mut jobs = [None; MAX_THREADS].map(Some);
        let record = |id: &mut Option<_>| *id = Some(thread::current().id());
        pool.run(&mut jobs, MAX_THREADS, record);
        let first = jobs;
        assert_eq!(first[0], Some(Some(caller)));
        assert!(first[1..].iter().all(|&id| id != Some(Some(caller))));
        let failed = catch_unwind(AssertUnwindSafe(|| {
            pool.run(&mut jobs, MAX_THREADS, |id| {
                let own = thread::current().id();
                assert_ne!(*id, Some(own));
            });
        }));
        assert!(failed.is_err());
        pool.run(&mut jobs, MAX_THREADS, record);
        assert_eq!(jobs, first);
    }
}
