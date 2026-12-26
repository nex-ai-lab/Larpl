//! One bounded pass on an existing below-normal gameplay worker. Idle
//! claims are outside the compile count so phase drains never wait for them.

use super::super::blobs;
use super::*;

const MAX_ATTEMPTS: usize = 2048;
const BLOB_BYTES: usize = 384 << 20;
pub(super) const GAP: Duration = Duration::from_millis(8);
const RETRY: Duration = Duration::from_millis(500);

fn enabled(ram: Option<u64>, setting: Option<&str>) -> bool {
    ram.is_some_and(|gib| gib > 32) && asked_for(setting)
}

fn asked_for(setting: Option<&str>) -> bool {
    setting.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes" | "gameplay")
    })
}

pub(super) fn idle() -> bool {
    crate::host::world_entered()
        && crate::queue::presented() >= IN_PLAY_AFTER_PRESENTS
        && WAITING.load(Ordering::Relaxed) == 0
        && DONE_WAITERS.load(Ordering::Relaxed) == 0
        && making_now() == 0
}

fn enough_room(room: Headroom, video: Option<u64>) -> bool {
    room.commit_at_least(LOW_COMMIT_HEADROOM_BYTES)
        && room.phys != u64::MAX
        && room.phys >= 4 << 30
        && video.is_some_and(|spare| spare >= 1 << 30)
}

fn eligible(p: &Pending) -> bool {
    p.base.is_none()
        && !p.computes()
        && p.warmed.load(Ordering::Relaxed)
        && p.asked.load(Ordering::Relaxed) == u64::MAX
        && p.made.get().is_none()
}

pub(super) struct Pass {
    pending: Option<Vec<Arc<Pending>>>,
    next: Instant,
    budget: blobs::IdleBudget,
    kept: usize,
}

impl Pass {
    pub(super) fn new() -> Option<Self> {
        if !enabled(total_ram_gib(), std::env::var("LARP_PSO_IDLE_HYDRATE").ok().as_deref())
            // The optional specialized bank can translate another shader
            // or create an uncached twin. Leave those pipelines to demand.
            || crate::uber_guard::enabled()
            || demand_only()
            || keep_graphics_pipelines()
            || !keep_lasting_pipelines_enabled()
        {
            return None;
        }
        Some(Self {
            pending: None,
            next: Instant::now() + RETRY,
            budget: blobs::IdleBudget::new(BLOB_BYTES),
            kept: 0,
        })
    }

    pub(super) fn exhausted(&self) -> bool {
        self.budget.spent() || self.pending.as_ref().is_some_and(Vec::is_empty)
    }

    fn end_if_stalled(&mut self) {
        if self.budget.stalled {
            let left = self.pending.replace(Vec::new()).map_or(0, |pending| pending.len());
            tracing::warn!(kept = self.kept, left, "pipelines: idle cached graphics pass ended by a slow driver call");
        }
    }

    pub(super) fn delay(&self) -> Duration {
        self.next.saturating_duration_since(Instant::now())
    }

    pub(super) fn postpone(&mut self) {
        self.next = Instant::now() + RETRY;
    }

    pub(super) fn prepare(&mut self) -> bool {
        self.postpone();
        if !enough_room(Headroom::sample(), crate::cardmem::room().1) {
            return false;
        }
        if self.pending.is_some() {
            return true;
        }
        let mut pending: Vec<_> = {
            let Ok(shared) = SHARED.try_lock() else { return false };
            shared.iter().flat_map(|map| map.values())
                .filter(|p| eligible(p))
                .take(MAX_ATTEMPTS * 2)
                .cloned()
                .collect()
        };
        // Rank without holding SHARED. Put blocking draws and mesh pipelines
        // at the end so the next pop takes the highest priority candidate.
        pending.sort_unstable_by(|p, q| {
            let priority = |p: &Pending| (p.blocks_draw(), p.shaders.iter().any(|s| s.stage == "mesh"));
            priority(p).cmp(&priority(q)).then_with(|| p.key.cmp(&q.key))
        });
        if pending.len() > MAX_ATTEMPTS {
            pending.drain(..pending.len() - MAX_ATTEMPTS);
        }
        tracing::info!(candidates = pending.len(), "pipelines: idle cached graphics pass (LARP_PSO_IDLE_HYDRATE)");
        self.pending = Some(pending);
        false // Recheck demand and memory after taking the snapshot.
    }

    pub(super) fn claim(&mut self, _queue: &mut Queue, worker: usize) -> Option<Arc<Pending>> {
        let pending = self.pending.as_mut()?;
        while let Some(p) = pending.pop() {
            if p.queue_state.load(Ordering::Relaxed) == NOT_QUEUED && eligible(&p) {
                p.queue_state.store(MAKING, Ordering::Relaxed);
                p.maker.store(worker_id(worker), Ordering::Release);
                return Some(p);
            }
        }
        None
    }

    pub(super) fn make(&mut self, p: &Pending) {
        self.hydrate(p);
        self.end_if_stalled();
    }

    fn hydrate(&mut self, p: &Pending) {
        let made = blobs::cached_only(&mut self.budget, hydrate_can_read, || {
            HostPipeline::named(p.name, &p.shaders, p.graphics.as_deref(), false)
        });
        if let Some(made) = made {
            let prev = KEPT_FOR_DRAWS.fetch_add(1, Ordering::Relaxed);
            if (prev + 1).is_multiple_of(DRAWN_COMMIT_CHECK_STRIDE) {
                refresh_drawn_commit_guard();
            }
            p.finish_with(Some(made));
            p.maker.store(0, Ordering::Release);
            self.kept += 1;
            if self.kept.is_power_of_two() {
                tracing::info!(kept = self.kept, blob_bytes = BLOB_BYTES - self.budget.bytes, "pipelines: hydrated cached graphics");
            }
        } else {
            {
                let _queue = QUEUE.lock();
                if p.asked.load(Ordering::Relaxed) == u64::MAX {
                    // Clear our maker before making the claim available.
                    p.maker.store(0, Ordering::Release);
                    p.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
                    self.next = Instant::now() + GAP;
                    return;
                }
            }
            // A draw won the race with the release. Complete its existing
            // claim normally, so it cannot wait on an abandoned pipeline.
            blobs::in_play(|| p.make());
            p.maker.store(0, Ordering::Release);
        }
        self.next = Instant::now() + GAP;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_hydration_is_opt_in_and_respects_the_memory_floor() {
        for off in [None, Some(""), Some("0"), Some(" OFF "), Some("false"), Some("no"), Some("loading")] {
            assert!(!enabled(Some(63), off), "{off:?}");
        }
        for on in ["1", " ON ", "true", "yes", "gameplay", "Gameplay"] {
            assert!(enabled(Some(63), Some(on)), "{on}");
        }
        assert!(!enabled(Some(32), Some("1")));
        assert!(!enabled(None, Some("1")));
        let roomy = Headroom { commit: Some(8 << 30), phys: 4 << 30 };
        assert!(enough_room(roomy, Some(1 << 30)));
        assert!(!enough_room(roomy, None));
        assert!(!enough_room(Headroom { phys: u64::MAX, ..roomy }, Some(1 << 30)));
    }

    #[test]
    fn a_slow_driver_call_ends_the_pass_with_candidates_and_bytes_left() {
        let pass = |stalled| {
            let pending = (0..3).map(|_| Arc::new(Pending::new(vec![], None))).collect();
            let budget = blobs::IdleBudget { bytes: BLOB_BYTES, stalled };
            Pass { pending: Some(pending), next: Instant::now(), budget, kept: 1 }
        };
        let mut quick = pass(false);
        quick.end_if_stalled();
        assert!(!quick.exhausted());
        assert_eq!(quick.pending.as_ref().map(Vec::len), Some(3));

        let mut slow = pass(true);
        assert!(slow.exhausted());
        slow.end_if_stalled();
        assert!(slow.exhausted());
        assert_eq!(slow.pending.as_ref().map(Vec::len), Some(0));
        assert_eq!(slow.budget.bytes, BLOB_BYTES);
    }
}
