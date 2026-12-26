use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

const UNREAD: u8 = 0;
const OFF: u8 = 1;
const ON: u8 = 2;

struct Gate {
    var: &'static str,
    default_on: bool,
    state: AtomicU8,
}

impl Gate {
    const fn new(var: &'static str, default_on: bool) -> Self {
        Self {
            var,
            default_on,
            state: AtomicU8::new(UNREAD),
        }
    }

    fn parse(&self, value: Option<&str>) -> bool {
        if self.default_on {
            crate::perf_flags::flag_on_default_on(value)
        } else {
            value.is_some_and(|value| value.trim() == "1")
        }
    }

    #[inline(always)]
    fn on(&self) -> bool {
        match self.state.load(Relaxed) {
            OFF => false,
            ON => true,
            _ => self.read(),
        }
    }

    #[cold]
    #[inline(never)]
    fn read(&self) -> bool {
        let on = self.parse(std::env::var(self.var).ok().as_deref());
        self.state.store(if on { ON } else { OFF }, Relaxed);
        if on {
            tracing::info!(on, "perf: wave 4 lever ({})", self.var);
        }
        on
    }

    #[cfg(test)]
    fn set(&self, on: bool) -> bool {
        let was = self.on();
        self.state.store(if on { ON } else { OFF }, Relaxed);
        was
    }
}

static MEMO_V2_GATE: Gate = Gate::new("LARP_W4_MEMO_V2", false);
static STAGE_ELIDE_GATE: Gate = Gate::new("LARP_W4_STAGE_ELIDE", true);
static PLACED_SRV_CACHE_GATE: Gate = Gate::new("LARP_W4_PLACED_SRV_CACHE", true);
static GUEST_READ_FAST_GATE: Gate = Gate::new("LARP_W4_GUEST_READ_FAST", true);
static TABLE_REUSE_V3_GATE: Gate = Gate::new("LARP_TABLE_REUSE_V3", false);
static STATS_GATE: Gate = Gate::new("LARP_W4_STATS", false);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_on_gates_allow_explicit_disable() {
        for gate in [&STAGE_ELIDE_GATE, &PLACED_SRV_CACHE_GATE, &GUEST_READ_FAST_GATE] {
            assert!(gate.parse(None));
            for value in ["0", " FaLsE ", "\tOFF\n", "no"] {
                assert!(!gate.parse(Some(value)), "{value:?}");
            }
            for value in ["1", "true", "on", "yes", "", "maybe"] {
                assert!(gate.parse(Some(value)), "{value:?}");
            }
        }
    }

    #[test]
    fn default_off_gates_still_require_one() {
        for gate in [&MEMO_V2_GATE, &TABLE_REUSE_V3_GATE, &STATS_GATE] {
            assert!(!gate.parse(None));
            assert!(gate.parse(Some(" 1 ")));
            for value in ["0", "true", "on", "yes", "", "maybe"] {
                assert!(!gate.parse(Some(value)), "{value:?}");
            }
        }
    }
}

#[inline(always)]
pub(crate) fn memo_v2() -> bool {
    MEMO_V2_GATE.on()
}

#[cfg(test)]
pub(crate) fn set_memo_v2(on: bool) -> bool {
    MEMO_V2_GATE.set(on)
}

#[inline(always)]
pub(crate) fn stage_elide() -> bool {
    STAGE_ELIDE_GATE.on()
}

#[cfg(test)]
pub(crate) fn set_stage_elide(on: bool) -> bool {
    STAGE_ELIDE_GATE.set(on)
}

#[inline(always)]
pub(crate) fn placed_srv_cache() -> bool {
    PLACED_SRV_CACHE_GATE.on()
}

#[cfg(test)]
pub(crate) fn set_placed_srv_cache(on: bool) -> bool {
    PLACED_SRV_CACHE_GATE.set(on)
}

#[inline(always)]
pub(crate) fn guest_read_fast() -> bool {
    GUEST_READ_FAST_GATE.on()
}

#[cfg(test)]
pub(crate) fn set_guest_read_fast(on: bool) -> bool {
    GUEST_READ_FAST_GATE.set(on)
}

#[inline(always)]
pub(crate) fn table_reuse_v3() -> bool {
    TABLE_REUSE_V3_GATE.on()
}

#[cfg(test)]
pub(crate) fn set_table_reuse_v3(on: bool) -> bool {
    TABLE_REUSE_V3_GATE.set(on)
}

#[cfg(test)]
pub(crate) static TEST_GATE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
pub(crate) fn set_stats(on: bool) -> bool {
    STATS_GATE.set(on)
}

#[derive(Clone, Copy)]
pub(crate) enum Count {
    MemoReused,
    MemoPlaced,
    MemoSorted,
    StageStood,
    PlacedSrvKept,
    PlacedSrvMade,
    GuestReads,
    GuestReadsFast,
    GuestReadsUnder64,
    GuestReadsUnder256,
    GuestReadBytes,
}

const COUNTS: usize = Count::GuestReadBytes as usize + 1;

static TOTALS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

#[inline(always)]
pub(crate) fn count(what: Count) {
    if STATS_GATE.on() {
        TOTALS[what as usize].fetch_add(1, Relaxed);
    }
}

#[inline(always)]
pub(crate) fn guest_read(len: usize, fast: bool) {
    if STATS_GATE.on() {
        guest_read_counted(len, fast);
    }
}

#[cold]
#[inline(never)]
fn guest_read_counted(len: usize, fast: bool) {
    let add = |what: Count, n: u64| TOTALS[what as usize].fetch_add(n, Relaxed);
    add(Count::GuestReads, 1);
    add(Count::GuestReadsFast, u64::from(fast));
    add(Count::GuestReadBytes, len as u64);
    if len < 64 {
        add(Count::GuestReadsUnder64, 1);
    } else if len < 256 {
        add(Count::GuestReadsUnder256, 1);
    }
}

#[cfg(test)]
pub(crate) fn counted(what: Count) -> u64 {
    TOTALS[what as usize].load(Relaxed)
}

pub(crate) fn line(frames: f64) {
    if !STATS_GATE.on() {
        return;
    }
    let per_frame = |what: Count| TOTALS[what as usize].swap(0, Relaxed) as f64 / frames;
    tracing::info!(
        "wave 4 table memo per frame: reused {:.1}, placed {:.1}, sorted for the walk {:.1}",
        per_frame(Count::MemoReused),
        per_frame(Count::MemoPlaced),
        per_frame(Count::MemoSorted),
    );
    tracing::info!("wave 4 standing tables skipped at bind per frame: {:.1}", per_frame(Count::StageStood));
    tracing::info!(
        "wave 4 views of per-frame memory per frame: kept from an earlier create {:.1}, made {:.1}",
        per_frame(Count::PlacedSrvKept),
        per_frame(Count::PlacedSrvMade),
    );
    tracing::info!(
        "wave 4 copies of title memory in place per frame: {:.1} ({:.1} by the fast routine), {:.1} under 64 bytes, \
         {:.1} of 64 to 255, {:.1} KB",
        per_frame(Count::GuestReads),
        per_frame(Count::GuestReadsFast),
        per_frame(Count::GuestReadsUnder64),
        per_frame(Count::GuestReadsUnder256),
        per_frame(Count::GuestReadBytes) / 1024.0,
    );
}
