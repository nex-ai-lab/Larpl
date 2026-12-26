use super::{Bin, Lower, V};

pub(super) fn picks(perm: u32) -> [u32; 4] {
    std::array::from_fn(|p| perm >> (2 * p) & 3)
}

pub(super) fn exchange(pick: [u32; 4]) -> Option<u32> {
    (0..4).find(|&d| pick.iter().zip(0u32..).all(|(&q, p)| q == p ^ d))
}

impl Lower<'_> {
    pub(super) fn quad_perm_source(&mut self, c: usize, lane: V, perm: u32) -> Option<V> {
        if crate::emit::by_hash::keep_quad_perm_tables() {
            return None;
        }
        let pick = picks(perm);
        if pick.iter().all(|&q| q == pick[0]) {
            let not3 = self.s.m.i32(!3);
            let base = self.s.m.bin(c, Bin::And, lane, not3);
            if pick[0] == 0 {
                return Some(base);
            }
            let k = self.s.m.i32(pick[0]);
            return Some(self.s.m.bin(c, Bin::Or, base, k));
        }
        let d = exchange(pick)?;
        if d == 0 {
            return Some(lane);
        }
        let k = self.s.m.i32(d);
        Some(self.s.m.bin(c, Bin::Xor, lane, k))
    }
}

#[cfg(test)]
mod tests {
    use super::{exchange, picks};

    fn table(perm: u32, lane: u32) -> u32 {
        (lane & !3) | (perm >> ((lane & 3) << 1) & 3)
    }

    fn short(perm: u32, lane: u32) -> u32 {
        let pick = picks(perm);
        if pick.iter().all(|&q| q == pick[0]) {
            (lane & !3) | pick[0]
        } else if let Some(d) = exchange(pick) {
            lane ^ d
        } else {
            table(perm, lane)
        }
    }

    #[test]
    fn every_quad_perm_reads_the_lane_of_its_table() {
        for perm in 0..256 {
            for lane in 0..128 {
                assert_eq!(short(perm, lane), table(perm, lane), "perm {perm:#x} lane {lane}");
            }
        }
    }

    #[test]
    fn exchanges_and_broadcasts_are_recognised() {
        assert_eq!(exchange(picks(0xE4)), Some(0));
        assert_eq!(exchange(picks(0xB1)), Some(1));
        assert_eq!(exchange(picks(0x4E)), Some(2));
        assert_eq!(exchange(picks(0x1B)), Some(3));
        for k in 0..4 {
            assert_eq!(picks(k * 0x55), [k; 4]);
        }
    }

    #[test]
    fn other_patterns_keep_the_table() {
        let others = (0..256).filter(|&p| {
            let pick = picks(p);
            exchange(pick).is_none() && pick.iter().any(|&q| q != pick[0])
        });
        assert_eq!(others.count(), 256 - 4 - 4);
        assert_eq!(exchange(picks(0x00E4 ^ 0x03)), None);
    }
}
