use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Mutex, OnceLock, PoisonError};

use super::watch::{Change, Watched, changes_begun, settled_at};

const HEADS: usize = 1 << 16;
const PAGE_CELLS: usize = 1 << 12;
const PAGES: usize = 1 << 9;
const SHARED: u32 = u32::MAX;

pub(crate) struct PlacedCell {
    key: AtomicU64,
    state: AtomicU64,
    next: AtomicU32,
    id: AtomicU32,
}

struct Cells {
    heads: [AtomicU32; HEADS],
    pages: [OnceLock<Box<[PlacedCell]>>; PAGES],
    made: Mutex<u32>,
    most: u32,
    shared: PlacedCell,
}

static CELLS: Cells = Cells::new((PAGES * PAGE_CELLS) as u32);

const fn blank(id: u32) -> PlacedCell {
    PlacedCell { key: AtomicU64::new(0), state: AtomicU64::new(0), next: AtomicU32::new(0), id: AtomicU32::new(id) }
}

fn head_of(key: u64) -> usize {
    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 48) as usize % HEADS
}

impl Cells {
    const fn new(most: u32) -> Self {
        Self {
            heads: [const { AtomicU32::new(0) }; HEADS],
            pages: [const { OnceLock::new() }; PAGES],
            made: Mutex::new(0),
            most,
            shared: blank(SHARED),
        }
    }

    #[inline]
    fn get(&self, id: u32) -> Option<&PlacedCell> {
        if id == SHARED {
            return Some(&self.shared);
        }
        let at = id.checked_sub(1)? as usize;
        self.pages.get(at / PAGE_CELLS)?.get()?.get(at % PAGE_CELLS)
    }

    fn find(&self, mut id: u32, key: u64) -> Option<&PlacedCell> {
        while let Some(cell) = self.get(id) {
            if cell.key.load(Ordering::Relaxed) == key {
                return Some(cell);
            }
            id = cell.next.load(Ordering::Relaxed);
        }
        None
    }

    fn at(&self, address: u64) -> &PlacedCell {
        let key = crate::mips::any_generation(address);
        let head = &self.heads[head_of(key)];
        if let Some(found) = self.find(head.load(Ordering::Acquire), key) {
            return found;
        }
        let mut made = self.made.lock().unwrap_or_else(PoisonError::into_inner);
        let first = head.load(Ordering::Acquire);
        if let Some(found) = self.find(first, key) {
            return found;
        }
        if *made >= self.most {
            return &self.shared;
        }
        let at = *made as usize;
        let page = self.pages[at / PAGE_CELLS].get_or_init(|| (0..PAGE_CELLS).map(|_| blank(0)).collect());
        let new = &page[at % PAGE_CELLS];
        *made += 1;
        new.key.store(key, Ordering::Relaxed);
        new.next.store(first, Ordering::Relaxed);
        new.id.store(*made, Ordering::Relaxed);
        head.store(*made, Ordering::Release);
        new
    }
}

impl PlacedCell {
    pub(crate) fn at(address: u64) -> &'static Self {
        CELLS.at(address)
    }

    pub(crate) fn carried(id: u32, address: u64) -> Option<&'static Self> {
        CELLS.get(id).filter(|cell| cell.names(address))
    }

    pub(crate) fn id(&self) -> u32 {
        self.id.load(Ordering::Relaxed)
    }

    #[inline]
    fn names(&self, address: u64) -> bool {
        self.key.load(Ordering::Relaxed) == crate::mips::any_generation(address) || self.id() == SHARED
    }

    pub(crate) fn changing(&'static self) -> Change {
        Change::begin(&self.state)
    }

    pub(crate) fn watched(&'static self) -> Option<Watched> {
        Watched::over(&self.state)
    }

    pub(crate) fn stamp(&'static self) -> PlacedStamp {
        let state = self.state.load(Ordering::Acquire);
        let begun = changes_begun(state);
        PlacedStamp(settled_at(state, begun).then_some((self, begun)))
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct PlacedStamp(Option<(&'static PlacedCell, u32)>);

impl PlacedStamp {
    pub(crate) fn bits(self) -> u64 {
        self.0.map_or(0, |(cell, begun)| u64::from(begun) << 32 | u64::from(cell.id()))
    }
}

impl PartialEq for PlacedStamp {
    fn eq(&self, other: &Self) -> bool {
        match (self.0, other.0) {
            (Some((cell, begun)), Some((other, then))) => std::ptr::eq(cell, other) && begun == then,
            (None, None) => true,
            _ => false,
        }
    }
}

impl Eq for PlacedStamp {}

impl std::fmt::Debug for PlacedStamp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("PlacedStamp").field(&self.bits()).finish()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AdmittedView {
    pub(crate) index: u32,
    pub(crate) record: u64,
    pub(crate) placed: Option<(u64, PlacedStamp)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ViewChange {
    Missing { shows: u64 },
    StaleAtAdmission { now: PlacedStamp },
    Moved { now: PlacedStamp },
    Replaced { now: PlacedStamp },
}

#[derive(Default)]
pub(crate) struct MadePlaced {
    cell: AtomicPtr<PlacedCell>,
    stored: AtomicU64,
}

const STORE: u64 = 1 << 32;

impl MadePlaced {
    #[inline]
    pub(crate) fn stands(&self, address: u64) -> bool {
        self.made_from().is_some_and(|(cell, begun)| {
            cell.names(address) && settled_at(cell.state.load(Ordering::Acquire), begun)
        })
    }

    pub(crate) fn fresh_stamp(&self, address: u64) -> Option<PlacedStamp> {
        let made = self.stamp();
        made.0
            .is_some_and(|(cell, begun)| cell.names(address) && settled_at(cell.state.load(Ordering::Acquire), begun))
            .then_some(made)
    }

    pub(crate) fn holds(&self, stamp: PlacedStamp) -> bool {
        match (self.made_from(), stamp.0) {
            (Some((made, begun)), Some((cell, now))) => std::ptr::eq(made, cell) && begun == now,
            _ => false,
        }
    }

    pub(crate) fn stamp(&self) -> PlacedStamp {
        loop {
            let stored = self.stored.load(Ordering::Acquire);
            let cell = Self::live(self.cell.load(Ordering::Acquire));
            if stored & STORE == 0 && self.stored.load(Ordering::Relaxed) == stored {
                return PlacedStamp(cell.map(|cell| (cell, stored as u32)));
            }
            std::hint::spin_loop();
        }
    }

    pub(crate) fn change_since(&self, address: u64, admitted: PlacedStamp) -> Option<ViewChange> {
        if admitted == PlacedStamp::default() {
            return Some(ViewChange::StaleAtAdmission { now: PlacedCell::at(address).stamp() });
        }
        let made = self.stamp();
        if made != admitted {
            return Some(ViewChange::Replaced { now: made });
        }
        self.fresh_stamp(address).is_none().then(|| ViewChange::Moved { now: PlacedCell::at(address).stamp() })
    }

    pub(crate) fn store(&self, stamp: PlacedStamp) {
        let (cell, begun) = stamp.0.map_or((std::ptr::null(), 0), |(cell, begun)| (std::ptr::from_ref(cell), begun));
        let storing = self.stored.load(Ordering::Relaxed) / STORE * STORE | STORE;
        self.stored.store(storing, Ordering::Relaxed);
        fence(Ordering::Release);
        self.cell.store(cell.cast_mut(), Ordering::Relaxed);
        self.stored.store(storing.wrapping_add(STORE) | u64::from(begun), Ordering::Release);
    }

    pub(crate) fn cell(&self, address: u64) -> Option<&'static PlacedCell> {
        Self::live(self.cell.load(Ordering::Acquire)).filter(|cell| cell.names(address))
    }

    #[inline]
    fn made_from(&self) -> Option<(&'static PlacedCell, u32)> {
        let stored = self.stored.load(Ordering::Acquire);
        let cell = Self::live(self.cell.load(Ordering::Acquire))?;
        (stored & STORE == 0 && self.stored.load(Ordering::Relaxed) == stored).then_some((cell, stored as u32))
    }

    #[inline]
    fn live(cell: *mut PlacedCell) -> Option<&'static PlacedCell> {
        unsafe { cell.as_ref() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cells(most: u32) -> &'static Cells {
        Box::leak(Box::new(Cells::new(most)))
    }

    #[test]
    fn an_address_keeps_one_cell_and_no_other_address_shares_it() {
        let cells = cells(1 << 14);
        let base = 0x7_0000_0000u64;
        let addresses: Vec<u64> = (0..5_000u64).map(|page| base + (page << 16)).chain([base + 0x100, base + 0xff00]).collect();
        let ids: Vec<u32> = addresses.iter().map(|&address| cells.at(address).id()).collect();
        assert_eq!(ids.iter().collect::<std::collections::BTreeSet<_>>().len(), addresses.len());
        for (&address, &id) in addresses.iter().zip(&ids) {
            assert_eq!(cells.at(address).id(), id);
            assert!(cells.get(id).unwrap().names(address));
            assert!(!cells.get(id).unwrap().names(address + (4 << 20) + 1));
        }
    }

    #[test]
    fn threads_that_meet_at_one_address_get_one_cell() {
        let cells = cells(1 << 14);
        let seen: Vec<Vec<u32>> = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..8)
                .map(|_| scope.spawn(|| (1..=2_000u64).map(|page| cells.at(page << 16).id()).collect::<Vec<_>>()))
                .collect();
            threads.into_iter().map(|thread| thread.join().unwrap()).collect()
        });
        assert!(seen.iter().all(|ids| *ids == seen[0]));
        assert_eq!(*cells.made.lock().unwrap(), 2_000);
    }

    #[test]
    fn past_the_last_cell_a_change_anywhere_ends_every_unlisted_address() {
        let cells = cells(1);
        let own = cells.at(0x10_0000);
        let [first, second] = [cells.at(0x20_0000), cells.at(0x30_0000)];
        assert_eq!((own.id(), first.id(), second.id()), (1, SHARED, SHARED));
        let [kept, left] = [own, first].map(|cell| {
            let slot = MadePlaced::default();
            slot.store(cell.stamp());
            slot
        });
        assert!(kept.stands(0x10_0000) && left.stands(0x20_0000));
        drop(second.changing());
        assert!(kept.stands(0x10_0000) && kept.holds(own.stamp()));
        assert!(!left.stands(0x20_0000) && !left.holds(first.stamp()));
    }

    #[test]
    fn a_slot_stands_only_on_its_own_address_and_never_on_a_stamp_taken_during_a_change() {
        let address = 0x6_0123_0000u64;
        let slot = MadePlaced::default();
        assert!(!slot.stands(address));
        slot.store(PlacedCell::at(address).stamp());
        assert!(slot.stands(address));
        assert!(!slot.stands(address + (1 << 16)));
        for other in [address + 0x100, address + (1 << 16), address + (4 << 20)] {
            drop(PlacedCell::at(other).changing());
        }
        assert!(slot.stands(address), "changes elsewhere");
        let changing = PlacedCell::at(address).changing();
        assert!(!slot.stands(address));
        let during = PlacedCell::at(address).stamp();
        slot.store(during);
        drop(changing);
        assert!(!slot.stands(address) && !slot.holds(during));
        slot.store(PlacedCell::at(address).stamp());
        assert!(slot.stands(address));
    }

    #[test]
    fn a_slot_made_again_is_told_from_one_that_still_shows_what_was_admitted() {
        let address = 0x6_0458_0000u64;
        let slot = MadePlaced::default();
        slot.store(PlacedCell::at(address).stamp());
        let admitted = slot.fresh_stamp(address).unwrap();
        assert_eq!(slot.change_since(address, admitted), None);
        drop(PlacedCell::at(address).changing());
        let now = PlacedCell::at(address).stamp();
        assert_eq!(slot.change_since(address, admitted), Some(ViewChange::Moved { now }));
        slot.store(now);
        assert!(slot.stands(address), "the slot is fresh again");
        assert_eq!(slot.change_since(address, admitted), Some(ViewChange::Replaced { now }));
        assert_eq!(slot.change_since(address, now), None);
        assert_eq!(
            slot.change_since(address, PlacedStamp::default()),
            Some(ViewChange::StaleAtAdmission { now }),
            "a slot stale at admission is never cleared by a later remake",
        );
    }

    #[test]
    fn a_stamp_read_while_a_slot_is_stored_is_always_one_that_was_stored() {
        let [one, two] = [0x6_0466_0000u64, 0x6_0467_0000].map(PlacedCell::at);
        drop(one.changing());
        let stored = [one, two].map(PlacedCell::stamp);
        assert_eq!(stored.map(|stamp| stamp.bits() as u32), [one.id(), two.id()]);
        assert_eq!(stored[0].bits() >> 32, (stored[1].bits() >> 32) + 1);
        let slot = MadePlaced::default();
        assert_eq!((slot.stamp(), slot.stamp().bits()), (PlacedStamp::default(), 0));
        slot.store(stored[0]);
        let done = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| {
                    while !done.load(Ordering::Relaxed) {
                        assert!(stored.contains(&slot.stamp()));
                    }
                });
            }
            for _ in 0..200_000 {
                slot.store(stored[1]);
                slot.store(stored[0]);
            }
            done.store(true, Ordering::Relaxed);
        });
        assert_eq!(slot.stamp(), stored[0]);
    }

    #[test]
    fn a_slot_moved_between_addresses_never_stands_on_the_other_address_s_count() {
        let [busy, quiet] = [0x6_0456_0000u64, 0x6_0457_0000];
        drop(PlacedCell::at(busy).changing());
        let stale = PlacedCell::at(quiet).stamp();
        drop(PlacedCell::at(quiet).changing());
        let slot = MadePlaced::default();
        let done = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| {
                    while !done.load(Ordering::Relaxed) {
                        assert!(!slot.stands(quiet), "the count is the other cell's");
                    }
                });
            }
            for _ in 0..200_000 {
                slot.store(PlacedCell::at(busy).stamp());
                slot.store(stale);
            }
            done.store(true, Ordering::Relaxed);
        });
        slot.store(PlacedCell::at(quiet).stamp());
        assert!(slot.stands(quiet) && !slot.stands(busy));
    }
}
