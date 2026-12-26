use super::{Candidate, Kind, Live, Raised, Sources, Tick, rules};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

const DEFAULT_TTL_S: u64 = 45;
const EVERY: Duration = Duration::from_secs(1);
const CAP: u64 = 8 << 20;

static EVICTED: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
pub(crate) struct Summary {
    evicted: u64,
    made_again: u64,
}

pub(crate) fn summary() -> Summary {
    Summary {
        evicted: EVICTED.load(Relaxed),
        made_again: super::TOTAL[Kind::Mips as usize][super::MADE_AGAIN].load(Relaxed),
    }
}

impl fmt::Display for Summary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "calm_kept_evicted_mib={:.3} kept_made_again={}", crate::hostmem::mib(self.evicted), self.made_again)
    }
}

pub(super) struct KeptMips {
    idle_ms: Option<u64>,
    last: Instant,
}

impl Default for KeptMips {
    fn default() -> Self {
        Self { idle_ms: ttl_ms(std::env::var("LARP_KEPT_MIP_TTL_S").ok().as_deref()), last: Instant::now() }
    }
}

fn ttl_ms(asked: Option<&str>) -> Option<u64> {
    let seconds = asked.and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(DEFAULT_TTL_S);
    (seconds > 0).then(|| seconds.saturating_mul(1000))
}

fn select(offered: &mut Vec<Candidate>, now: u64, idle_ms: u64) {
    offered.retain(|c| {
        !c.held
            && c.bytes != 0
            && rules::idle(now, c.used, idle_ms, 0)
            && (!c.back || rules::idle(now, c.used, rules::PROTECT_MS, rules::PROTECT_FRAMES))
    });
    offered.sort_unstable_by_key(|c| (c.used, std::cmp::Reverse(c.bytes)));
    let mut left = CAP;
    offered.retain(|c| {
        let fits = c.bytes <= left;
        if fits {
            left -= c.bytes;
        }
        fits
    });
}

impl KeptMips {
    fn due(&self, now: Instant) -> Option<u64> {
        self.idle_ms.filter(|_| now.saturating_duration_since(self.last) >= EVERY)
    }

    pub(super) fn sweep(&mut self, tick: &mut Tick, live: &mut Live, now: Instant) {
        let Some(idle_ms) = self.due(now) else { return };
        tick.passed = true;
        let mut offered = Vec::new();
        {
            let _raised = Raised::enter();
            crate::mips::trim_offer(idle_ms, 0, &mut offered);
        }
        select(&mut offered, live.now(), idle_ms);
        if !offered.is_empty() {
            let gone = live.let_go(Kind::Mips, &offered);
            tick.gone[Kind::Mips as usize] = [gone.objects, gone.bytes];
            EVICTED.fetch_add(gone.bytes, Relaxed);
            if !gone.retired.is_empty() {
                crate::host::retire_release_many(gone.retired);
            }
        }
        self.last = Instant::now();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kept_mips_age_out_after_45_seconds_unless_told_otherwise() {
        for unset in [None, Some(""), Some("x"), Some("-1")] {
            assert_eq!(ttl_ms(unset), Some(45_000), "{unset:?}");
        }
        assert_eq!(ttl_ms(Some("0")), None);
        assert_eq!(ttl_ms(Some(" 7 ")), Some(7_000));
        assert_eq!(ttl_ms(Some("18446744073709551615")), Some(u64::MAX));
    }

    #[test]
    fn early_wakes_do_not_advance_the_schedule() {
        let last = Instant::now();
        let on = KeptMips { idle_ms: Some(7_000), last };
        assert_eq!(on.due(last + EVERY - Duration::from_millis(1)), None);
        assert_eq!(on.due(last + EVERY), Some(7_000));
        assert_eq!(KeptMips { idle_ms: None, last }.due(last + EVERY * 100), None);
    }

    #[test]
    fn strict_ages_and_the_byte_cap_skip_held_and_oversized_textures() {
        let cold = Candidate { kind: Kind::Mips, key: [1, 0], used: 0, bytes: 1 << 20, held: false, back: false };
        let mut offered = vec![
            Candidate { bytes: CAP + 1, ..cold },
            Candidate { held: true, bytes: CAP, ..cold },
            Candidate { used: 1, bytes: CAP, ..cold },
            Candidate { back: true, bytes: CAP, ..cold },
            Candidate { bytes: CAP - cold.bytes, ..cold },
            cold,
            cold,
        ];
        select(&mut offered, 70, 7_000);
        assert_eq!(offered.iter().map(|c| c.bytes).collect::<Vec<_>>(), [CAP - cold.bytes, cold.bytes]);
    }
}
