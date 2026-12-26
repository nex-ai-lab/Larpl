use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(crate) type Key = (u32, u32, u32);

const AGAIN_MS: u64 = 60_000;
const PROTECT_MS: u64 = 300_000;
pub(crate) const PROTECTED_SHARE: (usize, usize) = (3, 4);
const MOST_NAMES: usize = 65_536;

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some(&on) = ON.get() {
        return on;
    }
    let Some(dedicated) = crate::texheap::card_vram() else { return false };
    *ON.get_or_init(|| {
        let on = wanted(std::env::var("LARP_KEPT_AGAIN").ok().as_deref(), dedicated);
        if on {
            tracing::info!(
                "LARP_KEPT_AGAIN=1: a kept texture asked for again within {} s of its drop is protected while it is used \
                 at least every {} s (at most {} of {} of the kept textures): when it comes up to be dropped it is kept \
                 as if new and the next one goes",
                AGAIN_MS / 1000,
                PROTECT_MS / 1000,
                PROTECTED_SHARE.0,
                PROTECTED_SHARE.1
            );
        } else if crate::texheap::compacting_card(dedicated) {
            tracing::info!("LARP_KEPT_AGAIN=0: SLRU/2Q kept-mip protection disabled (FIFO/LRU)");
        }
        on
    })
}

fn wanted(var: Option<&str>, dedicated: u64) -> bool {
    crate::texheap::compacting_card(dedicated) && !var.is_some_and(|v| v.trim() == "0")
}

pub(crate) fn now_ms() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

#[derive(Default)]
pub(crate) struct Guard {
    dropped: HashMap<Key, u64>,
    protected: HashMap<Key, u64>,
    forced: Option<bool>,
}

impl Guard {
    #[cfg(test)]
    pub(crate) fn forced(on: bool) -> Self {
        Self { forced: Some(on), ..Self::default() }
    }

    pub(crate) fn active(&self) -> bool {
        self.forced.unwrap_or_else(on)
    }

    pub(crate) fn hold_to(&mut self, limit: usize) {
        if self.protected.len() <= limit {
            return;
        }
        let mut by_use: Vec<(u64, Key)> = self.protected.iter().map(|(&name, &last)| (last, name)).collect();
        by_use.sort_unstable();
        let over = by_use.len() - limit;
        for (_, name) in by_use.into_iter().take(over) {
            self.protected.remove(&name);
        }
    }

    pub(crate) fn dropped(&mut self, name: Key, now: u64) {
        add(DROPS, 1);
        self.protected.remove(&name);
        if self.dropped.len() >= MOST_NAMES {
            prune(&mut self.dropped, |&at| at);
        }
        self.dropped.insert(name, now);
    }

    pub(crate) fn asked(&mut self, name: Key, now: u64, limit: usize) {
        let Some(at) = self.dropped.remove(&name) else { return };
        add(AGAIN, 1);
        if now.saturating_sub(at) > AGAIN_MS {
            return;
        }
        add(AGAIN_SOON, 1);
        if self.protected.len() >= limit {
            self.protected.retain(|_, &mut last| now.saturating_sub(last) <= PROTECT_MS);
        }
        if self.protected.len() < limit.min(MOST_NAMES) {
            self.protected.insert(name, now);
        }
    }

    pub(crate) fn found(&mut self, name: Key, now: u64) {
        if let Some(last) = self.protected.get_mut(&name) {
            *last = now;
        }
    }

    pub(crate) fn pass_over(&mut self, name: Key, bytes: u64, now: u64) -> bool {
        let Some(&last) = self.protected.get(&name) else { return false };
        if now.saturating_sub(last) > PROTECT_MS {
            self.protected.remove(&name);
            return false;
        }
        add(CHANCES, 1);
        add(CHANCE_BYTES, bytes);
        true
    }

    pub(crate) fn holding(&self) -> usize {
        self.protected.len()
    }
}

pub(crate) fn limit(kept: usize) -> usize {
    kept * PROTECTED_SHARE.0 / PROTECTED_SHARE.1
}

fn prune<V>(map: &mut HashMap<Key, V>, at: impl Fn(&V) -> u64) {
    let mut times: Vec<u64> = map.values().map(&at).collect();
    let mid = times.len() / 2;
    let (_, &mut cut, _) = times.select_nth_unstable(mid);
    let before = map.len();
    map.retain(|_, v| at(v) >= cut);
    if map.len() == before {
        map.clear();
    }
}

const DROPS: usize = 0;
const AGAIN: usize = 1;
const AGAIN_SOON: usize = 2;
const CHANCES: usize = 3;
const CHANCE_BYTES: usize = 4;
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
pub(crate) static HOLDING: AtomicU64 = AtomicU64::new(0);

fn add(at: usize, n: u64) {
    COUNTS[at].fetch_add(n, Relaxed);
}

pub(crate) fn second() {
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    static WAS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
    if !on() {
        return;
    }
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let t = last.get_or_insert_with(std::time::Instant::now);
        if t.elapsed() < std::time::Duration::from_secs(30) {
            return;
        }
        *t = std::time::Instant::now();
    }
    let c: [u64; 5] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
    let d: [u64; 5] = std::array::from_fn(|i| c[i] - WAS[i].swap(c[i], Relaxed));
    if c[DROPS] == 0 {
        return;
    }
    tracing::info!("{}", line(&c, &d, HOLDING.load(Relaxed)));
}

fn per_1000(n: u64, of: u64) -> f64 {
    n as f64 * 1000.0 / of.max(1) as f64
}

fn line(c: &[u64; 5], d: &[u64; 5], holding: u64) -> String {
    format!(
        "kept textures asked again (LARP_KEPT_AGAIN=1): the last 30 s: drops {}, asked again {} ({:.1} per 1000 drops; \
         within {} s {}), drops passed over (protected) {} ({} MB kept); the run: drops {}, asked again {} ({:.1} per \
         1000), passed over {} ({} MB); textures protected now {holding}",
        d[DROPS],
        d[AGAIN],
        per_1000(d[AGAIN], d[DROPS]),
        AGAIN_MS / 1000,
        d[AGAIN_SOON],
        d[CHANCES],
        d[CHANCE_BYTES] >> 20,
        c[DROPS],
        c[AGAIN],
        per_1000(c[AGAIN], c[DROPS]),
        c[CHANCES],
        c[CHANCE_BYTES] >> 20,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: Key = (1, 2, 0);
    const B: Key = (3, 4, 1);

    #[test]
    fn a_texture_asked_again_soon_is_protected_while_used() {
        let mut g = Guard::default();
        g.dropped(A, 1_000);
        g.asked(A, 5_000, 10);
        assert_eq!(g.holding(), 1);
        assert!(g.pass_over(A, 1 << 20, 6_000));
        assert!(g.pass_over(A, 1 << 20, 7_000), "protected, not a one-time chance");
        g.found(A, 100_000);
        assert!(g.pass_over(A, 0, 100_000 + PROTECT_MS));
        assert!(!g.pass_over(A, 0, 100_001 + PROTECT_MS));
        assert_eq!(g.holding(), 0);
    }

    #[test]
    fn a_late_re_ask_or_one_never_dropped_earns_nothing() {
        let mut g = Guard::default();
        g.dropped(A, 0);
        g.asked(A, AGAIN_MS + 1, 10);
        assert!(!g.pass_over(A, 0, AGAIN_MS + 2));
        g.asked(B, 10, 10);
        assert!(!g.pass_over(B, 0, 11));
    }

    #[test]
    fn the_protected_names_are_bounded_and_a_drop_ends_protection() {
        let mut g = Guard::default();
        for i in 0..5u32 {
            g.dropped((i, 0, 0), 0);
            g.asked((i, 0, 0), 10, 3);
        }
        assert_eq!(g.holding(), 3);
        assert!(!g.pass_over((4, 0, 0), 0, 20), "past the limit: not protected");
        g.dropped((0, 0, 0), 30);
        assert_eq!(g.holding(), 2);
        assert_eq!(limit(4), 3);
        assert_eq!(limit(1), 0);
    }

    #[test]
    fn a_cycle_larger_than_the_cache_keeps_its_protected_part() {
        fn run(protect: bool) -> (u64, u64) {
            let mut g = Guard::default();
            let mut kept: std::collections::VecDeque<Key> = std::collections::VecDeque::new();
            let (mut misses, mut asks) = (0u64, 0u64);
            let mut now = 0;
            for _round in 0..50 {
                for i in 0..6u32 {
                    now += 100;
                    let k = (i, 0, 0);
                    asks += 1;
                    if let Some(p) = kept.iter().position(|&x| x == k) {
                        kept.remove(p);
                        g.found(k, now);
                    } else {
                        misses += 1;
                        g.asked(k, now, limit(4));
                    }
                    kept.push_back(k);
                    let mut passes = 0;
                    while kept.len() > 4 {
                        let oldest = kept.pop_front().unwrap();
                        if protect && passes < kept.len() + 1 && g.pass_over(oldest, 0, now) {
                            kept.push_back(oldest);
                            passes += 1;
                            continue;
                        }
                        g.dropped(oldest, now);
                    }
                }
            }
            (misses, asks)
        }
        let (lru, asks) = run(false);
        let (guarded, _) = run(true);
        assert_eq!(lru, asks, "oldest first misses every ask of a cycle past the cache");
        assert!(guarded * 10 < lru * 6, "protection keeps part of the cycle: {guarded} of {asks} missed");
    }

    #[test]
    fn only_a_card_under_ten_gib_protects_and_zero_turns_it_off() {
        assert!(!wanted(None, 32 << 30));
        assert!(!wanted(None, 10 << 30));
        assert!(!wanted(Some("1"), 24 << 30));
        assert!(!wanted(None, 0));
        assert!(wanted(None, (10 << 30) - 1));
        assert!(wanted(Some("1"), 6 << 30));
        assert!(!wanted(Some("0"), 6 << 30));
        assert!(!wanted(Some(" 0 "), 8 << 30));
    }

    #[test]
    fn protections_past_the_share_of_a_shrunk_store_go_least_recently_used_first() {
        let mut g = Guard::forced(true);
        for i in 0..6u32 {
            g.dropped((i, 0, 0), 0);
            g.asked((i, 0, 0), 10 + u64::from(i), limit(8));
        }
        assert_eq!(g.holding(), 6);
        g.found((0, 0, 0), 100);
        g.hold_to(limit(4));
        assert_eq!(g.holding(), 3);
        assert!(g.pass_over((0, 0, 0), 0, 101), "the one found last stays");
        assert!(g.pass_over((5, 0, 0), 0, 101));
        assert!(g.pass_over((4, 0, 0), 0, 101));
        assert!(!g.pass_over((1, 0, 0), 0, 101));
        g.hold_to(limit(1));
        assert_eq!(g.holding(), 0);
        assert!(Guard::forced(true).active());
        assert!(!Guard::forced(false).active());
    }

    #[test]
    fn the_table_is_pruned_to_its_newer_half() {
        let mut m: HashMap<Key, u64> = (0..10u32).map(|i| ((i, 0, 0), u64::from(i))).collect();
        prune(&mut m, |&at| at);
        assert_eq!(m.len(), 5);
        assert!(m.values().all(|&at| at > 4));
    }

    #[test]
    fn the_line_gives_the_rate_per_1000_drops() {
        let c = [1000, 300, 250, 40, 80 << 20];
        let l = line(&c, &c, 12);
        assert!(l.contains("drops 1000, asked again 300 (300.0 per 1000 drops; within 60 s 250)"), "{l}");
        assert!(l.contains("drops passed over (protected) 40 (80 MB kept)"), "{l}");
        assert!(l.ends_with("textures protected now 12"), "{l}");
    }
}
