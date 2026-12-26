//! Cached upper bound for the ready-aware queue scan.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use larp_core::thread_tally::ThreadTally;

pub(super) const DYN_HEAVY_US: u32 = 3_000;
const EMA_WRITE_DONE: u64 = 1 << 16;
const STAMP_LIMIT: u64 = 1 << 34;

#[repr(align(64))]
struct CacheLine(AtomicU64);

static WEIGHT_REVISION: CacheLine = CacheLine(AtomicU64::new(0));
static SEGMENT_BOUND: CacheLine = CacheLine(AtomicU64::new(0));

#[derive(Clone, Copy)]
enum PopCount {
    BoundHits,
    MissStamp,
    MissSegment,
    MissHeavy,
    UnreadyHead,
    FullScans,
}

// Updated while holding the queue mutex and read without it at exit.
static POP_COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static REV_BUMPS: ThreadTally<1> = ThreadTally::new();

#[inline]
fn note(count: PopCount) {
    let cell = &POP_COUNTS[count as usize];
    cell.store(cell.load(Ordering::Relaxed) + 1, Ordering::Relaxed);
}

pub(super) fn log_exit(enabled: bool) {
    let [
        bound_hits,
        miss_stamp,
        miss_segment,
        miss_heavy,
        unready_head,
        full_scans,
    ] = POP_COUNTS
        .each_ref()
        .map(|count| count.load(Ordering::Relaxed));
    let [rev_bumps] = REV_BUMPS.totals();
    tracing::info!(
        "SUBRENDER_FAST_POP exit enabled={} bound_hits={bound_hits} miss_stamp={miss_stamp} miss_segment={miss_segment} miss_heavy={miss_heavy} unready_head={unready_head} full_scans={full_scans} rev_bumps={rev_bumps}",
        u8::from(enabled),
    );
}

#[inline]
pub(super) fn store_weight(cell: &AtomicU32, next: u32, enabled: bool) {
    store_weight_at(&WEIGHT_REVISION.0, cell, next, enabled);
}

#[inline]
fn store_weight_at(revision: &AtomicU64, cell: &AtomicU32, next: u32, enabled: bool) {
    if enabled {
        let prior = cell.swap(next, Ordering::AcqRel);
        // Only a heavy rise can invalidate a cached decision to keep the head.
        // The swap compares against the weight this completion actually replaced.
        if next >= DYN_HEAVY_US && next > prior {
            revision.fetch_add(EMA_WRITE_DONE, Ordering::Release);
            REV_BUMPS.add([(0, 1)]);
        }
    } else {
        cell.store(next, Ordering::Relaxed);
    }
}

#[inline]
pub(super) fn revision() -> u64 {
    WEIGHT_REVISION.0.load(Ordering::Acquire)
}

#[inline]
fn stamp(revision: u64, write_idx: u64) -> u64 {
    (revision / EMA_WRITE_DONE) << 7 | write_idx
}

pub(super) fn clear() {
    SEGMENT_BOUND.0.store(0, Ordering::Relaxed);
}

fn segment_prefix_bound(cached: u64, stamp: u64, head: usize) -> Result<u32, PopCount> {
    if cached == 0 || cached >> 30 != stamp {
        return Err(PopCount::MissStamp);
    }
    let start = (cached >> 23) as usize & 127;
    let end = (cached >> 16) as usize & 127;
    let distance = |slot: usize| slot.wrapping_sub(start) & 127;
    if distance(head) < distance(end) {
        Ok((cached & 0xffff) as u32)
    } else {
        Err(PopCount::MissSegment)
    }
}

#[inline]
pub(super) fn can_skip(
    at_revision: u64,
    write_idx: u64,
    slot: usize,
    head_ready: bool,
    head_w: u32,
    favor_a2: bool,
) -> bool {
    if !head_ready {
        note(PopCount::UnreadyHead);
    } else if !favor_a2 {
        let stamp = stamp(at_revision, write_idx);
        let cached = SEGMENT_BOUND.0.load(Ordering::Relaxed);
        match segment_prefix_bound(cached, stamp, slot) {
            Ok(bound) if bound >= DYN_HEAVY_US && bound > head_w => note(PopCount::MissHeavy),
            Ok(_) if revision() == at_revision => {
                note(PopCount::BoundHits);
                return true;
            }
            Ok(_) => note(PopCount::MissStamp),
            Err(miss) => note(miss),
        }
    }
    note(PopCount::FullScans);
    false
}

#[inline]
pub(super) fn publish(at_revision: u64, write_idx: u64, slot: usize, end: usize, bound: u32) {
    let stamp = stamp(at_revision, write_idx);
    if stamp < STAMP_LIMIT
        && revision() == at_revision
        && let Ok(bound) = u16::try_from(bound)
    {
        // A later pop must still be inside the same scanned segment.
        let packed = stamp << 30 | (slot as u64) << 23 | (end as u64) << 16 | u64::from(bound);
        SEGMENT_BOUND.0.store(packed, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_bound_stops_at_a_wrapped_sentinel() {
        let bound = 42 << 30 | 126 << 23 | 3 << 16 | 2900;
        for head in [126, 127, 0, 1, 2] {
            assert_eq!(segment_prefix_bound(bound, 42, head).ok(), Some(2900));
        }
        for head in [125, 3, 4] {
            assert!(matches!(
                segment_prefix_bound(bound, 42, head),
                Err(PopCount::MissSegment)
            ));
        }
        assert!(matches!(
            segment_prefix_bound(bound, 43, 1),
            Err(PopCount::MissStamp)
        ));
    }

    fn check_weight_change(prior: u32, next: u32, enabled: bool, invalidates: bool) {
        let revision = AtomicU64::new(EMA_WRITE_DONE);
        let cell = AtomicU32::new(prior);
        let old_stamp = stamp(revision.load(Ordering::Acquire), 9);
        let bound = old_stamp << 30 | 2 << 23 | 11 << 16 | u64::from(prior);
        assert!(segment_prefix_bound(bound, old_stamp, 3).is_ok());
        store_weight_at(&revision, &cell, next, enabled);
        let new_stamp = stamp(revision.load(Ordering::Acquire), 9);
        assert_eq!(
            segment_prefix_bound(bound, new_stamp, 3).is_err(),
            invalidates,
            "{prior} -> {next}"
        );
        assert_eq!(cell.load(Ordering::Relaxed), next);
    }

    #[test]
    fn heavy_rise_invalidates_the_bound() {
        check_weight_change(2_900, 3_100, true, true);
    }

    #[test]
    fn heavy_seed_invalidates_the_bound() {
        check_weight_change(0, 3_000, true, true);
    }

    #[test]
    fn light_rise_and_heavy_fall_keep_the_bound() {
        check_weight_change(1_000, 2_000, true, false);
        check_weight_change(5_000, 4_000, true, false);
        check_weight_change(4_000, 4_000, true, false);
    }

    #[test]
    fn disabled_fast_pop_updates_weight_without_invalidating() {
        check_weight_change(0, 3_100, false, false);
    }
}
