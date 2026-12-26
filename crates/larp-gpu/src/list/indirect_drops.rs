//! DropKey attribution for the command list's indirect entry points.

use std::collections::HashMap;
use std::fmt::Write;
use std::sync::{Mutex, TryLockError};
use std::time::{Duration, Instant};

pub(crate) const LOG_TARGET: &str = "larp_gpu::host::indirect_drops";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Reason {
    BeingMade,
    PipelineUnavailable,
    Skipped,
    Builder,
    NoPipeline,
    MeshIndirectUnsupported,
    InvalidSignature,
    UnsupportedSignature,
    InvalidBuffer,
    NoHostList,
    PipelineMismatch,
    ArgumentsOutsideBuffers,
    CountOutsideBuffers,
    NoHostSignature,
    ClampFailed,
    BindFailed,
}

impl Reason {
    fn as_str(self) -> &'static str {
        match self {
            Self::BeingMade => "being_made",
            Self::PipelineUnavailable => "pipeline_unavailable",
            Self::Skipped => "skipped",
            Self::Builder => "builder",
            Self::NoPipeline => "no_pipeline",
            Self::MeshIndirectUnsupported => "mesh_indirect_unsupported",
            Self::InvalidSignature => "invalid_signature",
            Self::UnsupportedSignature => "unsupported_signature",
            Self::InvalidBuffer => "invalid_buffer",
            Self::NoHostList => "no_host_list",
            Self::PipelineMismatch => "pipeline_mismatch",
            Self::ArgumentsOutsideBuffers => "arguments_outside_buffers",
            Self::CountOutsideBuffers => "count_outside_buffers",
            Self::NoHostSignature => "no_host_signature",
            Self::ClampFailed => "clamp_failed",
            Self::BindFailed => "bind_failed",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct DropKey {
    pipeline: Option<u128>,
    first_shader: Option<u64>,
    kind: Option<u32>,
    reason: Reason,
}

#[derive(Default)]
struct Counts {
    keys: HashMap<DropKey, u64>,
    overflow: u64,
    reported: Option<Instant>,
}

const KEY_LIMIT: usize = 128;
const SHOWN: usize = 8;

impl Counts {
    fn add(&mut self, drop: DropKey) {
        if let Some(count) = self.keys.get_mut(&drop) {
            *count += 1;
        } else if self.keys.len() < KEY_LIMIT {
            self.keys.insert(drop, 1);
        } else {
            self.overflow += 1;
        }
    }

    fn take(&mut self, now: Instant) -> Option<(HashMap<DropKey, u64>, u64)> {
        if self.keys.is_empty()
            || self
                .reported
                .is_some_and(|prev| now.duration_since(prev) < Duration::from_secs(1))
        {
            return None;
        }
        self.reported = Some(now);
        Some((
            std::mem::take(&mut self.keys),
            std::mem::take(&mut self.overflow),
        ))
    }
}

static COUNTS: Mutex<Option<Counts>> = Mutex::new(None);

/// Only called after an indirect operation has been dropped.
#[cold]
pub(crate) fn note(
    kind: Option<u32>,
    reason: Reason,
    identify: impl FnOnce() -> (Option<u128>, Option<u64>),
) {
    if !tracing::enabled!(target: LOG_TARGET, tracing::Level::DEBUG) {
        return;
    }
    let (pipeline, first_shader) = identify();
    let mut guard = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(Counts::default).add(DropKey {
        pipeline,
        first_shader,
        kind: kind.map(|kind| if kind == 105 { 2 } else { kind }),
        reason,
    });
}

/// At most one process-wide summary per second, even with multiple swap chains.
pub(crate) fn take_summary() -> Option<String> {
    let (keys, overflow) = {
        let mut guard = match COUNTS.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return None,
        };
        guard.as_mut()?.take(Instant::now())?
    };
    Some(summary(keys, overflow))
}

fn summary(keys: HashMap<DropKey, u64>, overflow: u64) -> String {
    let mut keys: Vec<_> = keys.into_iter().collect();
    keys.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let total = keys.iter().map(|(_, n)| n).sum::<u64>() + overflow;
    let mut line = format!("{total} calls");
    for (drop, count) in keys.iter().take(SHOWN) {
        let pipeline = drop
            .pipeline
            .map_or_else(|| "-".to_owned(), |h| format!("{h:032x}"));
        let shader = drop
            .first_shader
            .map_or_else(|| "-".to_owned(), |h| format!("{h:016x}"));
        let kind = match drop.kind {
            Some(0) => "draw",
            Some(1) => "draw_indexed",
            Some(2) => "dispatch",
            Some(10) => "dispatch_mesh",
            Some(raw) => {
                let _ = write!(
                    line,
                    " kind_{raw}/{}/{pipeline}/{shader}={count}",
                    drop.reason.as_str()
                );
                continue;
            }
            None => "unknown",
        };
        let _ = write!(
            line,
            " {kind}/{}/{pipeline}/{shader}={count}",
            drop.reason.as_str()
        );
    }
    let other: u64 = keys.iter().skip(SHOWN).map(|(_, n)| n).sum();
    if other != 0 || overflow != 0 {
        let _ = write!(line, " other={other} overflow={overflow}");
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drop(pipeline: u128, reason: Reason) -> DropKey {
        DropKey {
            pipeline: Some(pipeline),
            first_shader: Some(0x456),
            kind: Some(2),
            reason,
        }
    }

    #[test]
    fn indirect_drop_summary_separates_pipeline_and_reason_and_drains_on_cadence() {
        let now = Instant::now();
        let mut counts = Counts::default();
        assert!(counts.take(now).is_none());
        counts.add(drop(1, Reason::BeingMade));
        counts.add(drop(1, Reason::BeingMade));
        counts.add(drop(1, Reason::Skipped));
        counts.add(drop(2, Reason::BeingMade));

        let (keys, overflow) = counts.take(now).unwrap();
        assert_eq!(keys.len(), 3);
        let line = summary(keys, overflow);
        assert!(line.starts_with(
            "4 calls dispatch/being_made/00000000000000000000000000000001/0000000000000456=2 "
        ));
        assert!(
            line.contains("dispatch/skipped/00000000000000000000000000000001/0000000000000456=1")
        );
        assert!(
            line.contains(
                "dispatch/being_made/00000000000000000000000000000002/0000000000000456=1"
            )
        );

        counts.add(drop(1, Reason::Skipped));
        assert!(counts.take(now + Duration::from_millis(999)).is_none());
        let (keys, _) = counts.take(now + Duration::from_secs(1)).unwrap();
        assert_eq!(keys[&drop(1, Reason::Skipped)], 1);
        assert!(counts.take(now + Duration::from_secs(2)).is_none());
    }

    #[test]
    fn indirect_drop_summary_bounds_detail_and_preserves_the_total() {
        let mut counts = Counts::default();
        for pipeline in 0..KEY_LIMIT + 2 {
            counts.add(drop(pipeline as u128, Reason::Skipped));
        }
        counts.add(drop(1, Reason::Skipped));
        let (keys, overflow) = counts.take(Instant::now()).unwrap();
        assert_eq!(keys.len(), KEY_LIMIT);
        assert_eq!(overflow, 2);
        let line = summary(keys, overflow);
        assert!(line.starts_with(&format!("{} calls ", KEY_LIMIT + 3)));
        assert_eq!(line.matches("dispatch/skipped/").count(), SHOWN);
        assert!(line.ends_with(&format!("other={} overflow=2", KEY_LIMIT - SHOWN)));
    }
}
