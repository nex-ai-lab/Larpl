use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering, fence};

const BUCKETS: usize = 4096;
const RESOURCES: usize = 1 << 16;
const CHANGED: u64 = 1 << 32;
const CHANGING: u64 = 1;

static RECORDS: OnceLock<Box<[AtomicU64]>> = OnceLock::new();
static ENDED: [AtomicU64; BUCKETS] = [const { AtomicU64::new(0) }; BUCKETS];
static RELEASED: [AtomicU64; RESOURCES] = [const { AtomicU64::new(0) }; RESOURCES];
static CHANGES: Alone = Alone(AtomicU64::new(1));

#[repr(align(64))]
struct Alone(AtomicU64);

/// Counts changes of the title's first `records` view records from here on. Before it, nothing is counted and
/// nothing can be watched.
pub(crate) fn open(records: u32) {
    RECORDS.get_or_init(|| (0..records).map(|_| AtomicU64::new(0)).collect());
}

/// Moves before every change of anything watched: while it stands, so does every [`Watched`] taken at it.
pub(crate) fn changes() -> u64 {
    CHANGES.0.load(Ordering::Acquire)
}

/// The index of the view record at `handle`, if its changes are counted.
#[inline]
pub(crate) fn watched_record(handle: u64) -> Option<u32> {
    let records = RECORDS.get()?;
    super::title_census()?.0.index_of(handle).filter(|&index| (index as usize) < records.len())
}

/// A change of something watched, counted before its first write and in progress until this is dropped: nothing taken
/// before it stands from its start on, and nothing can be taken until its end.
#[must_use]
pub(crate) struct Change(&'static AtomicU64);

impl Change {
    #[inline]
    pub(super) fn begin(count: &'static AtomicU64) -> Self {
        count.fetch_add(CHANGED + CHANGING, Ordering::AcqRel);
        CHANGES.0.fetch_add(1, Ordering::AcqRel);
        fence(Ordering::Release);
        Self(count)
    }
}

impl Drop for Change {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_sub(CHANGING, Ordering::AcqRel);
    }
}

/// Record `index`, or what the host shows for it, is about to change.
#[inline]
pub(crate) fn changing_record(index: u32) -> Option<Change> {
    RECORDS.get()?.get(index as usize).map(Change::begin)
}

/// The view record at `handle` is about to change.
#[inline]
pub(crate) fn changing_at(handle: u64) -> Option<Change> {
    changing_record(watched_record(handle)?)
}

/// View table entry `entry` is about to name another view.
#[inline]
pub(crate) fn ending_view(entry: u32) -> Option<Change> {
    RECORDS.get().map(|_| Change::begin(&ENDED[entry as usize % BUCKETS]))
}

/// `resource` is about to be released, and with it every view of it.
#[inline]
pub(crate) fn releasing(resource: usize) -> Option<Change> {
    RECORDS.get().map(|_| Change::begin(released_at(resource)))
}

fn released_at(resource: usize) -> &'static AtomicU64 {
    &RELEASED[((resource as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 48) as usize % RESOURCES]
}

/// The textures placed at `address` are about to be others.
#[inline]
pub(crate) fn evicting(address: u64) -> Change {
    super::placed::PlacedCell::at(address).changing()
}

#[inline]
pub(super) fn changes_begun(state: u64) -> u32 {
    (state / CHANGED) as u32
}

#[inline]
pub(super) fn settled_at(state: u64, begun: u32) -> bool {
    state == u64::from(begun) * CHANGED
}

/// A counter as it was when something was read under it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Watched {
    count: &'static AtomicU64,
    then: u64,
}

impl Watched {
    pub(super) fn over(count: &'static AtomicU64) -> Option<Self> {
        let then = count.load(Ordering::Acquire);
        (then % CHANGED == 0).then_some(Self { count, then })
    }

    /// `None` while the record changes.
    pub(crate) fn record(index: u32) -> Option<Self> {
        RECORDS.get()?.get(index as usize).and_then(Self::over)
    }

    /// `None` while the entry's view ends.
    pub(crate) fn view(entry: u32) -> Option<Self> {
        Self::over(&ENDED[entry as usize % BUCKETS])
    }

    /// `None` while the resource is released.
    pub(crate) fn resource(resource: usize) -> Option<Self> {
        Self::over(released_at(resource))
    }

    /// `None` while textures placed there are evicted.
    pub(crate) fn placed(address: u64) -> Option<Self> {
        super::placed::PlacedCell::at(address).watched()
    }

    #[inline]
    pub(crate) fn stands(&self) -> bool {
        self.count.load(Ordering::Acquire) == self.then
    }
}

/// Whether all of `watched` stand after everything read under them.
pub(crate) fn all_stand(watched: &[Watched]) -> bool {
    fence(Ordering::Acquire);
    watched.iter().all(Watched::stands)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pc_direct_watch_counts_a_change_before_it_and_gives_nothing_out_during_it() {
        static CELL: AtomicU64 = AtomicU64::new(0);
        let before = Watched::over(&CELL).unwrap();
        let changes_before = changes();
        let first = Change::begin(&CELL);
        assert!(!before.stands(), "from the start of the change on");
        assert_ne!(changes(), changes_before);
        assert!(Watched::over(&CELL).is_none(), "nothing can be read under a change");
        let second = Change::begin(&CELL);
        drop(first);
        assert!(Watched::over(&CELL).is_none(), "the other change still runs");
        drop(second);
        assert!(!before.stands());
        let after = Watched::over(&CELL).unwrap();
        assert!(all_stand(&[after]));
        assert!(!all_stand(&[after, before]));
    }
}
