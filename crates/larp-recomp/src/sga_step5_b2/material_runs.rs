use std::sync::atomic::{AtomicU32, Ordering};

use super::{claim_run, word_mask};

const CONSTANT_ZONE_EIGHTHS: u32 = 3;
const CONSTANT_SEARCH_WORDS: u32 = 2048;
const RESCANS_AFTER_A_MISS: u32 = 3;
const PACKED_RUNS_PER_SWEEP: u32 = 64;

pub(crate) struct PackedCursor {
    lowest: AtomicU32,
    searches: AtomicU32,
}

impl PackedCursor {
    pub(crate) const fn new() -> Self {
        Self { lowest: AtomicU32::new(0), searches: AtomicU32::new(0) }
    }

    fn highest_run(&self, bitmap: &[AtomicU32], total: u32, units: u32) -> Option<u32> {
        let sweep = self.searches.fetch_add(1, Ordering::Relaxed).is_multiple_of(PACKED_RUNS_PER_SWEEP);
        let below = if sweep { total } else { self.lowest.load(Ordering::Relaxed).min(total) };
        let start = highest_run(bitmap, below, units, Starts::ANY).or_else(|| highest_run(bitmap, total, units, Starts::ANY))?;
        self.lowest.store(start, Ordering::Relaxed);
        Some(start)
    }
}

#[derive(Clone, Copy)]
struct Starts {
    first: u32,
    between: u32,
}

impl Starts {
    const ANY: Self = Self { first: 0, between: 1 };

    fn of_constant_views(base: u64) -> Self {
        Self { first: (base as u32 >> 4).wrapping_neg() & 15, between: 16 }
    }

    fn highest_up_to(self, start: u32) -> Option<u32> {
        let past = start.checked_sub(self.first)?;
        Some(start - (past & (self.between - 1)))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MaterialUse {
    Constants,
    ViewTable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Reservation {
    pub(super) start: Option<u32>,
    pub(super) retries: u64,
}

pub(super) fn starts_a_constant_view(base: u64, start: u32) -> bool {
    (base + u64::from(start) * 16).is_multiple_of(256)
}

fn constant_zone(total: u32) -> u32 {
    (total / 8 * CONSTANT_ZONE_EIGHTHS).next_multiple_of(32).min(total & !31)
}

fn highest_taken(bitmap: &[AtomicU32], start: u32, end: u32) -> Option<u32> {
    let mut top = end;
    while top > start {
        let word = (top - 1) & !31;
        let from = word.max(start);
        let taken = !bitmap[(word / 32) as usize].load(Ordering::Acquire) & word_mask(from, top);
        if taken != 0 {
            return Some(word + 31 - taken.leading_zeros());
        }
        top = from;
    }
    None
}

fn free_run_end(bitmap: &[AtomicU32], below: u32) -> u32 {
    let mut top = below;
    while top > 0 {
        let word = (top - 1) & !31;
        let free = bitmap[(word / 32) as usize].load(Ordering::Relaxed) & word_mask(word, top);
        if free != 0 {
            return word + 32 - free.leading_zeros();
        }
        top = word;
    }
    0
}

fn highest_run(bitmap: &[AtomicU32], below: u32, units: u32, starts: Starts) -> Option<u32> {
    let mut end = free_run_end(bitmap, below);
    while end >= units {
        let start = starts.highest_up_to(end - units)?;
        match highest_taken(bitmap, start, start + units) {
            None => return Some(start),
            Some(taken) => end = free_run_end(bitmap, taken),
        }
    }
    None
}

fn aligned_run(bitmap: &[AtomicU32], zone: u32, base: u64, from: u32, units: u32) -> Result<u32, u32> {
    let words = zone / 32;
    let aligned = 0x0001_0001 << Starts::of_constant_views(base).first;
    let from = if from < zone { from } else { 0 };
    let mut starts = aligned & (u32::MAX << (from & 31));
    let mut word = from / 32;
    for _ in 0..=words.min(CONSTANT_SEARCH_WORDS) {
        if word == words {
            word = 0;
        }
        starts &= bitmap[word as usize].load(Ordering::Relaxed);
        while starts != 0 {
            let start = word * 32 + starts.trailing_zeros();
            if start + units <= zone && highest_taken(bitmap, start, start + units).is_none() {
                return Ok(start);
            }
            starts &= starts - 1;
        }
        starts = aligned;
        word += 1;
    }
    Err(word * 32)
}

pub(super) fn reserve_run(
    bitmap: &[AtomicU32], total: u32, base: u64, cursor: &AtomicU32, packed: &PackedCursor, units: u32,
    wanted: MaterialUse,
) -> Reservation {
    let mut retries = 0;
    if base & 15 != 0 || units == 0 || units > total {
        return Reservation { start: None, retries };
    }
    let zone = constant_zone(total);
    while wanted == MaterialUse::Constants && units <= zone {
        let from = cursor.load(Ordering::Acquire);
        let found = aligned_run(bitmap, zone, base, from, units);
        let next = found.map_or_else(|searched| searched, |start| start + units);
        if cursor.compare_exchange(from, next, Ordering::SeqCst, Ordering::Relaxed).is_ok() {
            match found {
                Err(_) => break,
                Ok(start) if claim_run(bitmap, start, start + units) => {
                    return Reservation { start: Some(start), retries };
                }
                Ok(_) => {}
            }
        }
        retries += 1;
    }
    let mut misses = 0;
    loop {
        let aligned = match wanted {
            MaterialUse::Constants => highest_run(bitmap, total, units, Starts::of_constant_views(base)),
            MaterialUse::ViewTable => None,
        };
        match aligned.or_else(|| packed.highest_run(bitmap, total, units)) {
            Some(start) if claim_run(bitmap, start, start + units) => {
                return Reservation { start: Some(start), retries };
            }
            Some(_) => {}
            None if misses < RESCANS_AFTER_A_MISS => {
                misses += 1;
                std::hint::spin_loop();
            }
            None => return Reservation { start: None, retries },
        }
        retries += 1;
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeSet, VecDeque};

    use super::super::{free_bits, release_run};
    use super::*;

    const UNITS_PER_MIB: u32 = 1 << 16;

    struct Pool {
        bitmap: Vec<AtomicU32>,
        total: u32,
        cursor: AtomicU32,
        packed: PackedCursor,
    }

    impl Pool {
        fn new(total: u32) -> Self {
            Self {
                bitmap: (0..total.div_ceil(32)).map(|_| AtomicU32::new(u32::MAX)).collect(),
                total,
                cursor: AtomicU32::new(0),
                packed: PackedCursor::new(),
            }
        }

        fn take(&self, base: u64, units: u32, wanted: MaterialUse) -> Option<u32> {
            reserve_run(&self.bitmap, self.total, base, &self.cursor, &self.packed, units, wanted).start
        }

        fn in_use(&self) -> u32 {
            self.total - free_bits(&self.bitmap, self.total)
        }
    }

    #[test]
    fn constants_fill_aligned_starts_from_the_bottom_and_tables_pack_from_the_top() {
        let pool = Pool::new(1024 - 3);
        let base = 0x5000_0010;
        let constants: Vec<_> = (0..3).map(|_| pool.take(base, 17, MaterialUse::Constants)).collect();
        assert_eq!(constants, [Some(15), Some(47), Some(79)]);
        let tables: Vec<_> = [1, 4, 3].map(|units| pool.take(base, units, MaterialUse::ViewTable)).into();
        assert_eq!(tables, [Some(1020), Some(1016), Some(1013)]);
        assert_eq!(pool.in_use(), 3 * 17 + 8);
        assert_eq!(pool.take(base + 1, 1, MaterialUse::ViewTable), None);
        assert_eq!(pool.take(base, 1022, MaterialUse::Constants), None);
        assert_eq!(pool.take(base, 0, MaterialUse::Constants), None);
    }

    #[test]
    fn constants_use_any_gap_once_no_aligned_start_is_left() {
        let pool = Pool::new(256);
        for word in &pool.bitmap {
            word.store(0xfff0_fffe, Ordering::Relaxed);
        }
        assert_eq!(pool.take(0, 12, MaterialUse::Constants), Some(244));
        assert_eq!(pool.take(0, 13, MaterialUse::Constants), Some(227));
        pool.bitmap[1].store(0x0000_ffff, Ordering::Relaxed);
        assert_eq!(pool.take(0, 13, MaterialUse::Constants), Some(32));
    }

    #[test]
    fn constants_take_the_highest_aligned_gap_when_their_zone_is_full() {
        let pool = Pool::new(256);
        for word in &pool.bitmap[..3] {
            word.store(0, Ordering::Relaxed);
        }
        assert_eq!(pool.take(0, 3, MaterialUse::ViewTable), Some(253));
        assert_eq!(pool.take(0, 12, MaterialUse::Constants), Some(240));
        assert_eq!(pool.take(0, 13, MaterialUse::Constants), Some(224));
        assert_eq!(pool.take(0, 100, MaterialUse::Constants), Some(112));
        assert_eq!(pool.take(0, 1, MaterialUse::ViewTable), Some(252));
    }

    #[test]
    fn the_highest_run_matches_a_bit_by_bit_scan() {
        let patterns = [
            [0, 0, 0],
            [u32::MAX, u32::MAX, u32::MAX],
            [0x8000_0000, u32::MAX, 1],
            [0xffff_0000, 0x0000_ffff, 0xf0f0_f0f0],
            [0x7fff_ffff, 0xffff_fffe, 0x0000_0001],
            [0x1234_5678, 0x9abc_def0, 0x0f1e_2d3c],
        ];
        for words in patterns {
            let bitmap = words.map(AtomicU32::new);
            let free = |unit: u32| words[(unit / 32) as usize] >> (unit % 32) & 1 != 0;
            for below in 0..=96 {
                for units in 1..=70 {
                    let fits = |&start: &u32| start + units <= below && (start..start + units).all(free);
                    let expected = (0..=below).rev().find(fits);
                    assert_eq!(highest_run(&bitmap, below, units, Starts::ANY), expected, "{words:x?} {below} {units}");
                    for base in (0..256).step_by(16) {
                        let expected = (0..=below).rev().filter(|&start| starts_a_constant_view(base, start)).find(fits);
                        let found = highest_run(&bitmap, below, units, Starts::of_constant_views(base));
                        assert_eq!(found, expected, "{words:x?} {below} {units} {base:#x}");
                    }
                }
            }
        }
    }

    #[test]
    fn racing_constants_and_tables_never_share_a_unit() {
        let pool = Pool::new(4096);
        let take_all = |units, wanted| {
            let mut taken = Vec::new();
            while let Some(start) = pool.take(0x1000, units, wanted) {
                taken.push((start, units));
            }
            taken
        };
        let claimed = std::thread::scope(|scope| {
            let writers: Vec<_> = (0..8)
                .map(|writer| {
                    let take_all = &take_all;
                    scope.spawn(move || {
                        if writer % 2 == 0 { take_all(20, MaterialUse::Constants) } else { take_all(3, MaterialUse::ViewTable) }
                    })
                })
                .collect();
            writers.into_iter().flat_map(|writer| writer.join().unwrap()).collect::<Vec<_>>()
        });
        let units: BTreeSet<_> = claimed.iter().flat_map(|&(start, units)| start..start + units).collect();
        assert_eq!(units.len() as u32, claimed.iter().map(|&(_, units)| units).sum::<u32>());
        assert_eq!(units.len() as u32, pool.in_use());
        assert_eq!(highest_run(&pool.bitmap, pool.total, 3, Starts::ANY), None);
    }

    struct Random(u64);

    impl Random {
        fn below(&mut self, limit: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 16) as usize % limit
        }
    }

    #[derive(Clone, Copy)]
    struct Block {
        start: u32,
        units: u32,
        wanted: MaterialUse,
    }

    struct Churned {
        in_use: u32,
        ran_out: bool,
        unaligned_constants: u32,
    }

    fn churn_materials(pool: &Pool, stop_at: u32) -> Churned {
        const FRAMES_BEFORE_A_FREE: usize = 3;
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        let mut live: Vec<Block> = Vec::new();
        let mut retired = VecDeque::from([const { Vec::new() }; FRAMES_BEFORE_A_FREE]);
        let mut churned = Churned { in_use: 0, ran_out: false, unaligned_constants: 0 };
        loop {
            for Block { start, units, .. } in retired.pop_front().unwrap() {
                release_run(&pool.bitmap, start, start + units);
                churned.in_use -= units;
            }
            let dropped: Vec<Block> = (0..64.min(live.len())).map(|_| live.swap_remove(random.below(live.len()))).collect();
            let rewritten = dropped.iter().step_by(4).map(|block| (block.units, block.wanted));
            let mut requests: Vec<_> = rewritten.collect();
            for _ in 0..48 {
                requests.push((4 + random.below(39) as u32, MaterialUse::Constants));
                requests.push((1 + random.below(4) as u32, MaterialUse::ViewTable));
            }
            retired.push_back(dropped);
            for (units, wanted) in requests {
                let Some(start) = pool.take(0, units, wanted) else {
                    churned.ran_out = true;
                    return churned;
                };
                churned.in_use += units;
                churned.unaligned_constants +=
                    u32::from(wanted == MaterialUse::Constants && !starts_a_constant_view(0, start));
                live.push(Block { start, units, wanted });
            }
            if churned.in_use >= stop_at {
                return churned;
            }
        }
    }

    #[test]
    fn a_churned_stock_pool_holds_fourteen_mib_of_mixed_materials() {
        let pool = Pool::new(18 * UNITS_PER_MIB);
        let churned = churn_materials(&pool, u32::MAX);
        assert!(churned.ran_out);
        assert_eq!(churned.in_use, pool.in_use());
        assert!(churned.in_use >= 14 * UNITS_PER_MIB, "ran out with {} units in use", churned.in_use);
    }

    #[test]
    fn every_constant_block_is_aligned_while_the_default_pool_holds_sixteen_mib() {
        let pool = Pool::new(64 * UNITS_PER_MIB);
        let churned = churn_materials(&pool, 16 * UNITS_PER_MIB);
        assert!(!churned.ran_out);
        assert_eq!(churned.unaligned_constants, 0);
    }

    struct Steady {
        allocated: u32,
        constants_above_the_zone: u32,
        unaligned_fallbacks: u32,
    }

    fn churn_at_a_steady_size(pool: &Pool, live_units: u32, kept_units: u32, lifetime_units: u32) -> Steady {
        const FRAMES_BEFORE_A_FREE: usize = 3;
        let zone = constant_zone(pool.total);
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        let mut replaceable: Vec<Block> = Vec::new();
        let mut retired = VecDeque::from([const { Vec::new() }; FRAMES_BEFORE_A_FREE]);
        let mut in_use = 0;
        let mut steady = Steady { allocated: 0, constants_above_the_zone: 0, unaligned_fallbacks: 0 };
        while steady.allocated < lifetime_units {
            for Block { start, units, .. } in retired.pop_front().unwrap() {
                release_run(&pool.bitmap, start, start + units);
                in_use -= units;
            }
            let full = in_use >= live_units;
            let dropped: Vec<Block> = (0..if full { 64 } else { 0 })
                .map(|_| replaceable.swap_remove(random.below(replaceable.len())))
                .collect();
            let mut wanted: Vec<_> = dropped.iter().map(|block| block.wanted).collect();
            retired.push_back(dropped);
            if !full {
                wanted.extend([MaterialUse::Constants, MaterialUse::ViewTable].repeat(48));
            }
            for wanted in wanted {
                let units = match wanted {
                    MaterialUse::Constants => 4 + random.below(39) as u32,
                    MaterialUse::ViewTable => 1 + random.below(4) as u32,
                };
                let start = pool.take(0, units, wanted).unwrap();
                in_use += units;
                steady.allocated += units;
                if wanted == MaterialUse::Constants {
                    steady.constants_above_the_zone += u32::from(start >= zone);
                    steady.unaligned_fallbacks += u32::from(!starts_a_constant_view(0, start));
                }
                if in_use > kept_units {
                    replaceable.push(Block { start, units, wanted });
                }
            }
        }
        assert_eq!(in_use, pool.in_use());
        steady
    }

    #[test]
    fn a_stock_pool_churned_past_its_constant_zone_keeps_every_constant_aligned() {
        let live = 7 * UNITS_PER_MIB;
        for kept in [0, live / 5 * 3] {
            let pool = Pool::new(18 * UNITS_PER_MIB);
            let steady = churn_at_a_steady_size(&pool, live, kept, 48 * UNITS_PER_MIB);
            assert!(steady.constants_above_the_zone > 1000, "{} left the zone", steady.constants_above_the_zone);
            assert_eq!(steady.unaligned_fallbacks, 0, "{} of {} units kept", kept, steady.allocated);
        }
    }
}
