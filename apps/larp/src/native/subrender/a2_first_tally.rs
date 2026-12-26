use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use larp_core::thread_tally::ThreadTally;

#[derive(Clone, Copy)]
pub(super) enum Decision {
    InitialSwap,
    DynamicHoist,
    KeptHead,
}

#[repr(align(64))]
pub(super) struct QueueLockedTally {
    waves: AtomicU64,
    hit_waves: AtomicU64,
    last_wave: AtomicU64,
    last_hit: AtomicU64,
    decisions: [AtomicU64; 3],
}

impl QueueLockedTally {
    const fn new() -> Self {
        Self {
            waves: AtomicU64::new(0),
            hit_waves: AtomicU64::new(0),
            last_wave: AtomicU64::new(0),
            last_hit: AtomicU64::new(0),
            decisions: [const { AtomicU64::new(0) }; 3],
        }
    }

    pub(super) fn wave(&self, epoch: u64) {
        count_epoch_once(&self.last_wave, &self.waves, epoch);
    }

    pub(super) fn decided(&self, epoch: u64, decision: Decision) {
        self.wave(epoch);
        count_epoch_once(&self.last_hit, &self.hit_waves, epoch);
        add_one(&self.decisions[decision as usize]);
    }

    fn summary(&self, enabled: bool) -> String {
        let waves = self.waves.load(Relaxed);
        let hits = self.hit_waves.load(Relaxed);
        let misses = if enabled { waves.saturating_sub(hits) } else { 0 };
        let [swaps, hoists, kept] = self.decisions.each_ref().map(|count| count.load(Relaxed));
        format!(
            "SUBRENDER_A2_FIRST exit enabled={} split4_waves={waves} hit_waves={hits} miss_waves={misses} \
             initial_swaps={swaps} dynamic_a2_hoists={hoists} dynamic_a2_kept_head={kept}",
            u8::from(enabled)
        )
    }
}

fn count_epoch_once(last: &AtomicU64, count: &AtomicU64, epoch: u64) {
    if last.load(Relaxed) != epoch {
        last.store(epoch, Relaxed);
        add_one(count);
    }
}

fn add_one(count: &AtomicU64) {
    count.store(count.load(Relaxed) + 1, Relaxed);
}

pub(super) static QUEUE: QueueLockedTally = QueueLockedTally::new();

const SLOW_PATHS: usize = 0;
const BLOCKED_US: usize = 1;
const EMA_SUBTRACTS: usize = 2;
static B_WAIT: ThreadTally<3> = ThreadTally::new();
static B_BLOCKED_US_MAX: AtomicU64 = AtomicU64::new(0);

pub(super) fn b_took_slow_path() {
    B_WAIT.add([(SLOW_PATHS, 1)]);
}

pub(super) fn b_blocked(us: u64) {
    B_WAIT.add([(BLOCKED_US, us)]);
    if us > B_BLOCKED_US_MAX.load(Relaxed) {
        B_BLOCKED_US_MAX.fetch_max(us, Relaxed);
    }
}

pub(super) fn b_ema_subtracted() {
    B_WAIT.add([(EMA_SUBTRACTS, 1)]);
}

pub(super) fn log_exit_summary(enabled: bool) {
    tracing::info!("{}", QUEUE.summary(enabled));
    let [slow_paths, blocked_us, ema_subtracts] = B_WAIT.totals();
    tracing::info!(
        "SUBRENDER_A2_FIRST B_wait exit slow_path_count={slow_paths} blocked_us_sum={blocked_us} \
         blocked_us_max={} ema_subtract_hits={ema_subtracts}",
        B_BLOCKED_US_MAX.load(Relaxed)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a2_first_tally_counts_each_split_wave_and_hit_wave_once() {
        let tally = QueueLockedTally::new();
        tally.wave(1);
        tally.wave(1);
        tally.decided(1, Decision::InitialSwap);
        tally.decided(1, Decision::DynamicHoist);
        tally.wave(2);
        tally.wave(3);
        tally.decided(3, Decision::KeptHead);
        tally.decided(4, Decision::InitialSwap);
        assert_eq!(
            tally.summary(true),
            "SUBRENDER_A2_FIRST exit enabled=1 split4_waves=4 hit_waves=3 miss_waves=1 \
             initial_swaps=2 dynamic_a2_hoists=1 dynamic_a2_kept_head=1"
        );
    }

    #[test]
    fn a2_first_tally_reports_split_waves_but_no_misses_when_off() {
        let tally = QueueLockedTally::new();
        tally.wave(1);
        tally.wave(2);
        assert_eq!(
            tally.summary(false),
            "SUBRENDER_A2_FIRST exit enabled=0 split4_waves=2 hit_waves=0 miss_waves=0 \
             initial_swaps=0 dynamic_a2_hoists=0 dynamic_a2_kept_head=0"
        );
    }
}
