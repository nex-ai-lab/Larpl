use std::any::Any;
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

pub(super) type Payload = Box<dyn Any + Send>;
const BATCH: usize = 64;
const HIGH_WATER: usize = 4096;
const BYTE_WATERMARK: u128 = 64 * 1024 * 1024;
// Zero is used for opaque batches that can hold buffers or slabs. Charge
// one allocation-granularity unit per payload when its size is unknown.
const UNKNOWN_PAYLOAD_BYTES: usize = 64 * 1024;

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Backlog {
    pub(super) ready_bytes: u128,
    pub(super) unresolved_bytes: u128,
    pub(super) estimated_bytes: u128,
}

#[derive(Default)]
struct Submission {
    bytes: u128,
    items: VecDeque<(usize, bool, Payload)>,
}

#[derive(Default)]
struct Pending {
    finished: u64,
    dropping: bool,
    queued: usize,
    ready_items: usize,
    ready_bytes: u128,
    queued_bytes: u128,
    estimated_bytes: u128,
    by_submission: BTreeMap<u64, Submission>,
}

impl Pending {
    fn ready(&self) -> bool {
        self.ready_items != 0
    }

    fn under_pressure(&self) -> bool {
        self.ready_items >= HIGH_WATER || self.ready_bytes >= BYTE_WATERMARK
    }

    fn defer(&mut self, at: u64, bytes: usize, item: Payload) -> bool {
        // Already-ready arrivals join the newest ready stamp, so a steady
        // stream of immediate releases cannot starve an older stamp.
        let at = at.max(self.finished);
        let estimated = bytes == 0;
        let bytes = if estimated { UNKNOWN_PAYLOAD_BYTES } else { bytes };
        let submission = self.by_submission.entry(at).or_default();
        submission.items.push_back((bytes, estimated, item));
        submission.bytes += bytes as u128;
        self.queued_bytes += bytes as u128;
        if estimated {
            self.estimated_bytes += bytes as u128;
        }
        self.queued += 1;
        if at == self.finished {
            self.ready_items += 1;
            self.ready_bytes += bytes as u128;
            true
        } else {
            false
        }
    }

    fn complete(&mut self, at: u64) {
        if at <= self.finished {
            return;
        }
        use std::ops::Bound::{Excluded, Included};

        // Count only newly completed stamps, using their existing totals.
        // The worker remains responsible for moving and dropping payloads.
        for (_, submission) in self.by_submission.range((Excluded(self.finished), Included(at))) {
            self.ready_items += submission.items.len();
            self.ready_bytes += submission.bytes;
        }
        self.finished = at;
    }

    fn take_ready(&mut self, batch: &mut Vec<Payload>) {
        while batch.len() < BATCH
            && let Some(mut entry) = self.by_submission.first_entry()
            && *entry.key() <= self.finished
        {
            let submission = entry.get_mut();
            let take = submission.items.len().min(BATCH - batch.len());
            for (bytes, estimated, item) in submission.items.drain(..take) {
                submission.bytes -= bytes as u128;
                self.ready_bytes -= bytes as u128;
                self.queued_bytes -= bytes as u128;
                if estimated {
                    self.estimated_bytes -= bytes as u128;
                }
                batch.push(item);
            }
            self.queued -= take;
            self.ready_items -= take;
            if submission.items.is_empty() {
                entry.remove();
            }
        }
    }

    fn backlog(&self) -> Backlog {
        Backlog {
            ready_bytes: self.ready_bytes,
            unresolved_bytes: self.queued_bytes - self.ready_bytes,
            estimated_bytes: self.estimated_bytes,
        }
    }
}

/// A completed fence advances a watermark. The submitter never moves or
/// destroys a batch; the worker takes at most 64 objects under the queue lock
/// and destroys them after releasing it. A partially drained stamp stays
/// ready even if there are no more submissions or completion notifications.
#[derive(Default)]
pub(super) struct Reaper {
    pending: Mutex<Pending>,
    changed: Condvar,
    pressure: AtomicBool,
}

impl Reaper {
    #[inline(never)]
    pub(super) fn start() -> Option<Arc<Self>> {
        let reaper = Arc::new(Self::default());
        let reader = reaper.clone();
        std::thread::Builder::new()
            .name("larp-completion-reap".into())
            .spawn(move || reader.run())
            .inspect_err(|error| tracing::warn!(%error, "submit: completion reaper unavailable"))
            .ok()?;
        Some(reaper)
    }

    #[inline(never)]
    pub(super) fn defer(&self, at: u64, bytes: usize, item: Payload) {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let worker_waits = !pending.ready();
        if pending.defer(at, bytes, item) {
            self.pressure.store(pending.under_pressure(), Ordering::Relaxed);
            if worker_waits {
                self.changed.notify_all();
            }
        }
    }

    #[inline(never)]
    pub(super) fn defer_batch(
        &self,
        at: u64,
        items: impl IntoIterator<Item = (usize, Payload)>,
    ) -> usize {
        let mut iter = items.into_iter().peekable();
        if iter.peek().is_none() {
            return 0;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let mut count = 0usize;
        let mut any_ready = false;
        for (bytes, item) in iter {
            if pending.defer(at, bytes, item) {
                any_ready = true;
            }
            count += 1;
        }
        if any_ready {
            self.pressure.store(pending.under_pressure(), Ordering::Relaxed);
            self.changed.notify_all();
        }
        count
    }

    #[inline(never)]
    pub(super) fn complete(&self, at: u64) {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        pending.complete(at);
        if pending.ready() {
            self.pressure.store(pending.under_pressure(), Ordering::Relaxed);
            self.changed.notify_all();
        }
    }

    pub(super) fn waiting(&self) -> usize {
        let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        pending.queued
    }

    pub(super) fn backlog(&self) -> Backlog {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).backlog()
    }

    /// Called before the global submission lock. A large backlog of completed
    /// objects slows producers without making a sender destroy them. Work
    /// waiting on an uncompleted stamp never gates submission.
    #[inline(never)]
    pub(super) fn wait_for_room(&self, on_pressure: impl FnOnce()) {
        if !self.pressure.load(Ordering::Relaxed) {
            return;
        }
        on_pressure();
        let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        drop(self.changed.wait_while(pending, |p| p.under_pressure())
            .unwrap_or_else(|e| e.into_inner()));
    }

    pub(super) fn flush_ready(&self, budget: Duration) -> bool {
        let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let (pending, _) = self.changed.wait_timeout_while(pending, budget, |p| p.ready() || p.dropping)
            .unwrap_or_else(|e| e.into_inner());
        !pending.ready() && !pending.dropping
    }

    fn run(&self) {
        let mut batch = Vec::with_capacity(BATCH);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            pending = self.changed.wait_while(pending, |p| !p.ready()).unwrap_or_else(|e| e.into_inner());
            let was_full = pending.under_pressure();
            pending.take_ready(&mut batch);
            pending.dropping = true;
            if was_full && !pending.under_pressure() {
                self.pressure.store(false, Ordering::Relaxed);
                self.changed.notify_all();
            }
            drop(pending);
            let started = super::slow_submit::info_start();
            for item in batch.drain(..) {
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(item))).is_err() {
                    tracing::error!("submit: a completed resource panicked during release");
                }
            }
            super::slow_submit::record_worker_reap(started);
            pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            pending.dropping = false;
            if !pending.ready() {
                self.changed.notify_all();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    struct CountDrop(Arc<AtomicUsize>);

    impl Drop for CountDrop {
        fn drop(&mut self) {
            self.0.fetch_add(1, Relaxed);
        }
    }

    #[test]
    fn reaps_multiple_batches_with_one_completion_and_accepts_already_finished_work() {
        let reaper = Reaper::start().unwrap();
        let drops = Arc::new(AtomicUsize::new(0));
        for stamp in std::iter::repeat_n(2, BATCH * 3 + 1).chain([3]) {
            reaper.defer(stamp, 0, Box::new(CountDrop(drops.clone())));
        }
        reaper.complete(1);
        assert_eq!(drops.load(Relaxed), 0);
        reaper.complete(2);
        assert!(reaper.flush_ready(Duration::from_secs(5)));
        assert_eq!(drops.load(Relaxed), BATCH * 3 + 1);
        reaper.defer(1, 0, Box::new(CountDrop(drops.clone())));
        reaper.complete(1);
        assert!(reaper.flush_ready(Duration::from_secs(5)));
        assert_eq!(drops.load(Relaxed), BATCH * 3 + 2);
        reaper.complete(3);
        assert!(reaper.flush_ready(Duration::from_secs(5)));
        assert_eq!(drops.load(Relaxed), BATCH * 3 + 3);
        assert_eq!(reaper.waiting(), 0);
    }

    #[test]
    fn batch_size_is_bounded_even_if_a_single_stamp_fills_all_batches() {
        let queued = BATCH * 2 + 1;
        let mut pending = Pending::default();
        for i in 0..queued {
            pending.defer(0, 0, Box::new(i));
        }
        let mut batch = Vec::new();
        for expected in [BATCH, BATCH, 1] {
            pending.take_ready(&mut batch);
            assert_eq!(batch.len(), expected);
            batch.clear();
        }
        assert!(!pending.ready());
    }

    #[test]
    fn backpressure_counts_only_completed_items_and_charges_unknown_bytes() {
        let mut pending = Pending::default();
        let bytes = BYTE_WATERMARK as usize;
        let unknown_to_fill = bytes / UNKNOWN_PAYLOAD_BYTES;
        assert!(unknown_to_fill < HIGH_WATER);
        pending.defer(1, 0, Box::new(()));
        pending.defer(2, bytes, Box::new(()));
        for _ in 0..unknown_to_fill {
            pending.defer(3, 0, Box::new(()));
        }
        assert!(!pending.under_pressure());
        assert_eq!(pending.backlog().unresolved_bytes, BYTE_WATERMARK * 2 + UNKNOWN_PAYLOAD_BYTES as u128);

        pending.complete(1);
        assert!(pending.ready());
        assert!(!pending.under_pressure());
        pending.complete(2);
        assert!(pending.under_pressure());

        let mut batch = Vec::new();
        pending.take_ready(&mut batch);
        assert_eq!(batch.len(), 2);
        assert!(!pending.ready());
        assert!(!pending.under_pressure());

        pending.complete(3);
        pending.complete(2);
        pending.complete(3);
        assert!(pending.under_pressure());
        assert_eq!(pending.ready_items, unknown_to_fill);
        assert_eq!(pending.backlog().ready_bytes, BYTE_WATERMARK);
        assert_eq!(pending.backlog().estimated_bytes, BYTE_WATERMARK);
        assert_eq!(pending.backlog().unresolved_bytes, 0);
        batch.clear();
        pending.take_ready(&mut batch);
        assert_eq!(batch.len(), BATCH);
        assert_eq!(pending.ready_items, unknown_to_fill - BATCH);
        assert_eq!(pending.backlog().estimated_bytes, BYTE_WATERMARK - (BATCH * UNKNOWN_PAYLOAD_BYTES) as u128);
        assert!(!pending.under_pressure());
    }

    #[test]
    fn immediate_arrivals_do_not_jump_a_completed_submission() {
        let reaper = Reaper::default();
        reaper.defer(1, 0, Box::new(1u32));
        reaper.defer(2, 0, Box::new(2u32));
        reaper.complete(2);
        reaper.defer(0, 0, Box::new(3u32));
        let mut batch = Vec::new();
        reaper.pending.lock().unwrap().take_ready(&mut batch);
        let order: Vec<u32> = batch.into_iter().map(|item| *item.downcast::<u32>().unwrap()).collect();
        assert_eq!(order, [1, 2, 3]);
    }

    #[test]
    fn unwinding_one_payload_does_not_strand_the_rest() {
        struct PanicOnDrop;
        impl Drop for PanicOnDrop {
            fn drop(&mut self) {
                panic!("fixture retirement panic");
            }
        }
        let reaper = Reaper::start().unwrap();
        let drops = Arc::new(AtomicUsize::new(0));
        reaper.defer(1, 0, Box::new(PanicOnDrop));
        reaper.defer(1, 0, Box::new(CountDrop(drops.clone())));
        reaper.complete(1);
        assert!(reaper.flush_ready(Duration::from_secs(5)));
        assert_eq!(drops.load(Relaxed), 1);
    }

    #[test]
    fn ready_items_from_many_threads_are_all_dropped_without_another_completion() {
        const EACH: usize = 5_000;
        let reaper = Reaper::start().unwrap();
        let drops = Arc::new(AtomicUsize::new(0));
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..EACH {
                        reaper.defer(0, 1, Box::new(CountDrop(drops.clone())));
                    }
                });
            }
        });
        assert!(reaper.flush_ready(Duration::from_secs(5)));
        assert_eq!(drops.load(Relaxed), 4 * EACH);
        assert_eq!(reaper.waiting(), 0);
    }

    #[test]
    fn defer_batch_enqueues_all_under_one_lock_and_tracks_bytes_and_pressure() {
        let reaper = Reaper::start().unwrap();
        let drops = Arc::new(AtomicUsize::new(0));
        let n = BATCH * 2 + 7;
        let enqueued = reaper.defer_batch(
            5,
            (0..n).map(|_| (1024usize, Box::new(CountDrop(drops.clone())) as Payload)),
        );
        assert_eq!(enqueued, n);
        assert_eq!(reaper.waiting(), n);
        assert_eq!(drops.load(Relaxed), 0);

        // Empty batch is a no-op.
        assert_eq!(reaper.defer_batch(5, std::iter::empty()), 0);
        assert_eq!(reaper.waiting(), n);

        reaper.complete(5);
        assert!(reaper.flush_ready(Duration::from_secs(5)));
        assert_eq!(drops.load(Relaxed), n);
        assert_eq!(reaper.waiting(), 0);
    }
}
