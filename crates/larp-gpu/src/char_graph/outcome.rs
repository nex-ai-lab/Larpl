use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

macro_rules! outcomes {
    ($($outcome:ident = $name:literal),* $(,)?) => {
        /// What became of one job of the character graph.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Outcome { $($outcome),* }

        const NAMES: [&str; [$($name),*].len()] = [$($name),*];
    };
}

outcomes! {
    Fused = "fused",
    AsyncList = "async_list",
    OtherContext = "other_context",
    TooManyJobs = "too_many_jobs",
    NoModel = "no_model",
    JobAlreadyStarted = "job_already_started",
    MissingJobViews = "missing_job_views",
    WeightIdOutOfRange = "weight_id_out_of_range",
    OtherModelShape = "other_model_shape",
    OverlappingOrAliasedJobs = "overlapping_or_aliased_jobs",
    FirstSightQueued = "first_sight_queued",
    FirstSightShadowMissing = "first_sight_copy_failed.shadow_lookup",
    FirstSightNoReadback = "first_sight_copy_failed.readback_alloc",
    FirstSightListClosed = "first_sight_copy_failed.list_closed",
    WaitingReadback = "waiting_readback",
    WaitingPlan = "waiting_plan",
    ModelLockContended = "model_lock_contended",
    UnrecognisedProgram = "unrecognised_program",
    PipelineCreateFailed = "pipeline_create_failed",
    GpuBufferAllocFailed = "gpu_buffer_alloc_failed",
    ReadbackMapFailed = "readback_map_failed",
    PlanValidationFailed = "plan_validation_failed",
    NoFreeSlot = "no_free_slot",
    BufferTooShortOrMisaligned = "buffer_too_short_or_misaligned",
    ShadowLookupFailed = "shadow_lookup_failed",
    NoDirectList = "no_direct_list",
    TitleRefusedJob = "title_refused_job",
    ListClosed = "list_closed",
}

static JOBS: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];
pub(super) static DISPATCHED: Passes = Passes::new();
pub(super) static DROPPED: Passes = Passes::new();

pub(super) struct Passes {
    passes: AtomicU64,
    jobs: AtomicU64,
}

impl Passes {
    const fn new() -> Self {
        Self { passes: AtomicU64::new(0), jobs: AtomicU64::new(0) }
    }

    pub(super) fn add(&self, jobs: u32) {
        self.passes.fetch_add(1, Relaxed);
        self.jobs.fetch_add(u64::from(jobs), Relaxed);
    }

    pub(super) fn take_back(&self, jobs: u32) {
        self.passes.fetch_sub(1, Relaxed);
        self.jobs.fetch_sub(u64::from(jobs), Relaxed);
    }

    pub(super) fn read(&self) -> [u64; 2] {
        [self.passes.load(Relaxed), self.jobs.load(Relaxed)]
    }
}

/// Counts `jobs` jobs that ended as `outcome`.
pub fn count(outcome: Outcome, jobs: u32) {
    JOBS[outcome as usize].fetch_add(u64::from(jobs), Relaxed);
}

/// Logs the jobs fused, the work recorded for them and every reason a job was left to the title.
pub fn report() {
    let fused = JOBS[Outcome::Fused as usize].load(Relaxed);
    let ([dispatched_passes, dispatched_jobs], [dropped_passes, dropped_jobs]) = (DISPATCHED.read(), DROPPED.read());
    tracing::info!(
        "character graph work, fused={fused} dispatched_jobs={dispatched_jobs} dispatched_passes={dispatched_passes} \
         dropped_deferred_jobs={dropped_jobs} dropped_deferred_passes={dropped_passes}"
    );
    for (name, jobs) in NAMES.iter().zip(&JOBS) {
        tracing::info!("character graph jobs, {name}={}", jobs.load(Relaxed));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_outcome_has_a_counter_of_its_own() {
        let names: std::collections::HashSet<_> = NAMES.iter().collect();
        assert_eq!(names.len(), NAMES.len());
        assert_eq!(NAMES[Outcome::ListClosed as usize], "list_closed");
        assert_eq!(NAMES[Outcome::FirstSightQueued as usize], "first_sight_queued");
        let before: Vec<u64> = JOBS.iter().map(|jobs| jobs.load(Relaxed)).collect();
        count(Outcome::TitleRefusedJob, 3);
        let moved: Vec<_> = JOBS.iter().zip(before).map(|(jobs, before)| jobs.load(Relaxed) - before).collect();
        assert_eq!(moved[Outcome::TitleRefusedJob as usize], 3);
        assert_eq!(moved.iter().sum::<u64>(), 3);
    }
}
