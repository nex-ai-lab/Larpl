//! Offline pre-render worker. Keep out of LIVE_VERIFIED_WINNERS pending native review.
use crate::xbox_rip::{IMAGE_BASE, ReturnAbi, RipEntry};
use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
use core::sync::atomic::{AtomicU32, Ordering};

const SINGLE_CLAIM_BUCKETS: u32 = 1 << 0x01 | 1 << 0x0d | 1 << 0x10;
const QUEUE_CELLS_RVA: usize = 0x77ae178;
const QUEUE_CELL_STRIDE: usize = 64;
const QUEUE_BUCKETS: usize = 28;

#[inline(always)]
unsafe fn chunked_queue(base: usize, queue: *mut u32) -> bool {
    let cells = unsafe { ((base + QUEUE_CELLS_RVA) as *const usize).read() };
    let Some(offset) = (queue as usize).checked_sub(cells) else {
        return false;
    };
    let bucket = offset / QUEUE_CELL_STRIDE;
    offset.is_multiple_of(QUEUE_CELL_STRIDE)
        && bucket < QUEUE_BUCKETS
        && SINGLE_CLAIM_BUCKETS & (1 << bucket) == 0
}

#[inline(always)]
fn claim(next: &AtomicU32, limit: u32, chunked: bool) -> Option<core::ops::Range<u32>> {
    // A stale load can overestimate what remains. CAS validates every
    // multi-item claim. Each worker exits via exactly one retail XADD(1),
    // preserving end + worker_count even for empty partitions.
    if chunked {
        let mut start = next.load(Ordering::Relaxed);
        loop {
            let size = match limit.saturating_sub(start) {
                128.. => 16,
                32.. => 4,
                _ => break,
            };
            match next.compare_exchange_weak(
                start,
                start + size,
                Ordering::SeqCst,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(start..start + size),
                Err(actual) => start = actual,
            }
        }
    }
    let i = next.fetch_add(1, Ordering::SeqCst);
    (i < limit).then(|| i..i + 1)
}

type Dispatch = unsafe extern "win64" fn(usize, usize, u32, u64);

// SAFETY contract: published 64-byte queue with immutable end, scene and
// records for this pass. The caller owns the lifetime through worker join.
unsafe extern "win64" fn scene(queue: *mut u32) {
    unsafe { scene_at(IMAGE_BASE.load(Ordering::Acquire), queue) }
}

// Use the supplied image for globals so tests never swap the process image.
// The counter is a reservation cursor. Callbacks on separate rows must be
// independent, including when this worker has several outstanding rows.
#[inline(always)]
unsafe fn scene_at(base: usize, queue: *mut u32) {
    unsafe {
        let stamp = ((base + 0x77ae494) as *const u32).read();
        let rows = ((base + 0x77ae168) as *const usize).read();
        let next = AtomicU32::from_ptr(queue);
        let limit = queue.add(1).read();
        let chunked = chunked_queue(base, queue);
        while let Some(range) = claim(next, limit, chunked) {
            let end = range.end;
            for i in range {
                let row = rows + 32 * i as usize;
                if end - i > 2 && ((row + 76) as *const u8).read() & 1 != 0 {
                    let ahead = ((row + 64) as *const usize).read_unaligned();
                    _mm_prefetch::<_MM_HINT_T0>(ahead.wrapping_add(0x110) as *const i8);
                    _mm_prefetch::<_MM_HINT_T0>(ahead.wrapping_add(0xb4) as *const i8);
                }
                // Retail's clear-bit edge zeroes RDX then reads [RDX+40].
                // Keep the hardware fault on an invalid descriptor, without
                // manufacturing a Rust reference to a null pointer.
                let entity = if ((row + 12) as *const u8).read() & 1 != 0 {
                    (row as *const usize).read_unaligned()
                } else {
                    0
                };
                let this: usize;
                core::arch::asm!("mov {}, [{} + 40]", out(reg) this, in(reg) entity, options(nostack, readonly, preserves_flags));
                let arg = ((row + 16) as *const u64).read_unaligned() >> 8;
                let vtable = (this as *const usize).read_unaligned();
                let call: Dispatch = ((vtable + 16) as *const Dispatch).read_unaligned();
                call(this, entity, stamp, arg);
            }
        }
    }
}

pub(super) fn entry() -> RipEntry {
    RipEntry {
        rva: 0x4eea9a0,
        func_key: "GAME+0x4eea9a0",
        group: "wave_w2a",
        name: "sysdep_scene",
        func_ptr: scene as *const () as usize,
        return_abi: ReturnAbi::Void,
        needs_image_base: true,
        live_verified_winner: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[repr(C, align(64))]
    struct QueueCell {
        next: AtomicU32,
        off_stride: AtomicU32,
    }

    impl QueueCell {
        const fn new() -> Self {
            Self {
                next: AtomicU32::new(71),
                off_stride: AtomicU32::new(71),
            }
        }
    }

    fn test_chunked(cells: *const QueueCell, next: &AtomicU32) -> bool {
        let cells = cells as usize;
        let base = (&cells as *const usize as usize) - QUEUE_CELLS_RVA;
        unsafe { chunked_queue(base, next.as_ptr()) }
    }

    fn assert_claim(cells: *const QueueCell, next: &AtomicU32, remaining: u32, expected: u32) {
        let chunked = test_chunked(cells, next);
        next.store(71, Ordering::Relaxed);
        let range = (expected != 0).then_some(71..71 + expected);
        assert_eq!(claim(next, 71 + remaining, chunked), range);
        assert_eq!(next.load(Ordering::Relaxed), 71 + expected.max(1));
    }

    #[test]
    fn producer_buckets_claim_one_row_at_a_time() {
        let cells = [const { QueueCell::new() }; QUEUE_BUCKETS];
        for bucket in [1, 13, 16] {
            for remaining in [1, 32, 128, 4096] {
                assert_claim(cells.as_ptr(), &cells[bucket].next, remaining, 1);
            }
        }
    }

    #[test]
    fn other_buckets_adapt_claims_to_remaining_work() {
        let cells = [const { QueueCell::new() }; QUEUE_BUCKETS];
        for bucket in (0..QUEUE_BUCKETS).filter(|&bucket| !matches!(bucket, 1 | 13 | 16)) {
            for (remaining, expected) in [(0, 0), (1, 1), (31, 1), (32, 4), (127, 4), (128, 16)] {
                assert_claim(cells.as_ptr(), &cells[bucket].next, remaining, expected);
            }
        }
    }

    #[test]
    fn queues_off_the_bucket_stride_or_outside_the_array_use_single_claims() {
        let cells = [const { QueueCell::new() }; QUEUE_BUCKETS + 2];
        let first = &cells[1];
        for next in [
            &cells[0].next,
            &first.off_stride,
            &cells[QUEUE_BUCKETS + 1].next,
        ] {
            assert_claim(first, next, 128, 1);
        }
    }

    #[test]
    fn thirteen_workers_cover_every_row_once_and_preserve_exit_count() {
        const WORKERS: u32 = 13;
        let cells = [const { QueueCell::new() }; QUEUE_BUCKETS];
        for (bucket, start, len) in [
            (0, 0, 0),
            (0, 71, 1),
            (0, 71, 31),
            (0, 71, 32),
            (0, 71, 129),
            (0, 0, 4260),
            (1, 0, 4260),
        ] {
            let end = start + len;
            let next = &cells[bucket].next;
            next.store(start, Ordering::Relaxed);
            let chunked = test_chunked(cells.as_ptr(), next);
            let ready = Barrier::new(WORKERS as usize);
            let mut rows = std::thread::scope(|scope| {
                let workers: Vec<_> = (0..WORKERS)
                    .map(|_| {
                        scope.spawn(|| {
                            let mut owned = Vec::new();
                            ready.wait();
                            while let Some(range) = claim(next, end, chunked) {
                                owned.extend(range);
                            }
                            owned
                        })
                    })
                    .collect();
                workers
                    .into_iter()
                    .flat_map(|w| w.join().unwrap())
                    .collect::<Vec<_>>()
            });
            rows.sort_unstable();
            assert!(rows.into_iter().eq(start..end));
            assert_eq!(next.load(Ordering::Relaxed), end + WORKERS);
        }
    }
}
