//! Enabled baked callbacks only. Aggregate QPC-based Instant samples as
//! nanoseconds, converting once at shutdown to keep cheap calls visible.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

pub(super) static SUBMITS: AtomicU64 = AtomicU64::new(0);
pub(super) static ALLOCS: AtomicU64 = AtomicU64::new(0);
pub(super) static LISTS: AtomicU64 = AtomicU64::new(0);
pub(super) static VIEW_PARTIAL: AtomicU64 = AtomicU64::new(0);
pub(super) static VIEW_REGIONS: AtomicU64 = AtomicU64::new(0);
pub(super) static VIEW_READS: AtomicU64 = AtomicU64::new(0);
pub(super) static READS: AtomicU64 = AtomicU64::new(0);
pub(super) static READ_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static UPLOADS: AtomicU64 = AtomicU64::new(0);
pub(super) static UPLOAD_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static STAGED: AtomicU64 = AtomicU64::new(0);
pub(super) static READ_COPIES: AtomicU64 = AtomicU64::new(0);
pub(super) static READ_COPY_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOCK_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static READ_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static WAIT_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static UPLOAD_NS: AtomicU64 = AtomicU64::new(0);

pub(crate) struct Timer(Instant, &'static AtomicU64);
impl Timer {
    pub(crate) fn start(counter: &'static AtomicU64) -> Self {
        Self(Instant::now(), counter)
    }
}
impl Drop for Timer {
    fn drop(&mut self) {
        self.1
            .fetch_add(self.0.elapsed().as_nanos() as u64, Relaxed);
    }
}

pub(super) fn upload(bytes: usize) -> Timer {
    UPLOADS.fetch_add(1, Relaxed);
    UPLOAD_BYTES.fetch_add(bytes as u64, Relaxed);
    Timer::start(&UPLOAD_NS)
}

pub fn summary() -> String {
    let wait = WAIT_NS.load(Relaxed);
    format!(
        "upload_calls={} upload_us={} upload_bytes={} readback_calls={} readback_us={} readback_wait_us={} readback_bytes={} cmdlist_submits={} res_allocs={} list_allocs={} submit_lock_us={} view_partial={} view_regions={} view_readback_calls={} upload_staged={} readback_copies={} readback_copy_bytes={}",
        UPLOADS.load(Relaxed),
        UPLOAD_NS.load(Relaxed) / 1000,
        UPLOAD_BYTES.load(Relaxed),
        READS.load(Relaxed),
        (READ_NS.load(Relaxed) + wait) / 1000,
        wait / 1000,
        READ_BYTES.load(Relaxed),
        SUBMITS.load(Relaxed),
        ALLOCS.load(Relaxed),
        LISTS.load(Relaxed),
        LOCK_NS.load(Relaxed) / 1000,
        VIEW_PARTIAL.load(Relaxed),
        VIEW_REGIONS.load(Relaxed),
        VIEW_READS.load(Relaxed),
        STAGED.load(Relaxed),
        READ_COPIES.load(Relaxed),
        READ_COPY_BYTES.load(Relaxed)
    )
}
