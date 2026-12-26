use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};

use super::frame_tails::{self, FrameUse};
use super::ring::{self, UPLOAD_TAIL_BYTES};
use super::tally::{self, Tally};

/// The frame heap whose lists the card writes, and the one whose lists the CPU writes.
pub const CARD_HEAP: usize = 4;
pub const CPU_HEAP: usize = 5;
/// The instance lists one item has at most.
pub const LISTS: usize = 5;
const GRANULE: u32 = 128;

static SPILLS: AtomicU64 = AtomicU64::new(0);
static UNPROVEN_TURNS: AtomicU64 = AtomicU64::new(0);
static UNSEPARATED: AtomicU64 = AtomicU64::new(0);

/// The one allocation an item's lists lie in, with room for a tail after each of the `slices` of a list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Taken {
    pub address: u64,
    pub size: u32,
    pub slices: u32,
}

/// The slices of a list the title makes for `pass`: one for each shadow cascade.
pub const fn slices_of(pass: u32) -> u32 {
    match pass {
        0x16..=0x1c | 0x30 | 0x55 => frame_tails::SLICES as u32,
        _ => 1,
    }
}

#[derive(Clone, Copy)]
enum Building {
    No,
    Waiting(u32),
    Took(Taken),
}

thread_local!(static BUILDING: Cell<Building> = const { Cell::new(Building::No) });

/// Runs `build`, which allocates the lists of one item, each of `slices`, and gives the allocation if it was made with
/// room for tails.
pub fn building<R>(slices: u32, build: impl FnOnce() -> R) -> (R, Option<Taken>) {
    BUILDING.set(Building::Waiting(slices));
    let result = build();
    let taken = match BUILDING.replace(Building::No) {
        Building::Took(taken) => Some(taken),
        _ => None,
    };
    (result, taken)
}

/// The bytes to allocate for the `size` bytes of an item's lists; `None` for any other allocation.
#[inline]
pub fn room(heap: usize, size: u32) -> Option<u32> {
    let Building::Waiting(slices) = BUILDING.get() else { return None };
    if !matches!(heap, CARD_HEAP | CPU_HEAP) || size == 0 {
        return None;
    }
    size.checked_add(LISTS as u32 * slices * UPLOAD_TAIL_BYTES).filter(|_| frame_tails::laid())
}

pub fn took(address: u64, size: u32) {
    if let Building::Waiting(slices) = BUILDING.get() {
        BUILDING.set(Building::Took(Taken { address, size, slices }));
    }
}

/// Moves the slices that lie end to end in `taken` apart, so that each has its own zero tail, and certifies their ends.
/// `false` leaves the item and its record as they are.
///
/// `entries` is the record's count of the entries of a list. With four slices that is also the bytes of one, and it
/// stays the bytes from one slice to the next.
///
/// # Safety
/// `lists` is the item's row of addresses and `offsets` its record's row of the same places; no other thread reads
/// them or `entries` during the call, and the caller owns `taken` with the room [`room`] asked for.
pub unsafe fn separate(lists: *mut [u64; LISTS], offsets: *mut [u32; LISTS], entries: *mut u32, taken: Taken) -> bool {
    let (mut addresses, mut places) = unsafe { (lists.read_unaligned(), offsets.read_unaligned()) };
    let count = addresses.iter().filter(|&&address| address != 0).count() as u32;
    let slices = taken.slices;
    if count == 0
        || !taken.size.is_multiple_of(count * slices * 4)
        || unsafe { entries.read_unaligned() } != taken.size / count / 4
    {
        UNSEPARATED.fetch_add(1, Relaxed);
        return false;
    }
    let bytes = taken.size / count;
    let slice = bytes / slices;
    let pitch = slice + UPLOAD_TAIL_BYTES;
    let mut base = None;
    let mut before = 0;
    for (address, place) in addresses.iter_mut().zip(&mut places) {
        if *address == 0 && *place == u32::MAX {
            continue;
        }
        let start = (*address as u32).wrapping_sub(*place);
        if *address != taken.address + u64::from(before * bytes) || *base.get_or_insert(start) != start {
            UNSEPARATED.fetch_add(1, Relaxed);
            return false;
        }
        let moved = before * slices * UPLOAD_TAIL_BYTES;
        *address += u64::from(moved);
        *place = place.wrapping_add(moved);
        before += 1;
    }
    for &address in addresses.iter().filter(|&&address| address != 0) {
        for before in 0..slices {
            unsafe { frame_tails::publish_list(address + u64::from(before * pitch), slice) };
        }
    }
    unsafe {
        lists.write_unaligned(addresses);
        offsets.write_unaligned(places);
        if slices as usize == frame_tails::SLICES {
            entries.write_unaligned(pitch);
        }
    }
    true
}

const fn cursors(low: u32, high: u32) -> u64 {
    low as u64 | (high as u64) << 32
}

/// Gives the card's one list buffer to the frames by halves, so that a frame never shares its half with the one before.
pub struct CardTurns {
    next: AtomicU32,
    opened: AtomicU64,
    spare: AtomicU64,
    whole: AtomicBool,
}

/// The half a frame allocates in, and whether the frame before left it alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CardTurn {
    pub half: usize,
    pub untouched: bool,
}

impl CardTurns {
    #[allow(clippy::new_without_default)]
    pub const fn new() -> Self {
        Self { next: AtomicU32::new(0), opened: AtomicU64::new(0), spare: AtomicU64::new(0), whole: AtomicBool::new(true) }
    }

    /// The bytes of one half of a buffer of `size` bytes.
    pub const fn half_of(size: u32) -> u32 {
        size / 2 / GRANULE * GRANULE
    }

    /// Opens the next half in `state`, the cursors the flip has just reset for all `size` bytes; `None` when an
    /// allocation came first and the frame keeps the whole buffer.
    pub fn turn(&self, state: &AtomicU64, size: u32) -> Option<CardTurn> {
        let half = Self::half_of(size);
        let halves = [cursors(0, half), cursors(half, 2 * half)];
        let at = self.next.fetch_xor(1, Relaxed) as usize & 1;
        let opened = half != 0 && state.compare_exchange(cursors(0, size), halves[at], AcqRel, Relaxed).is_ok();
        let rest = if opened { halves[1 - at] } else { 0 };
        let last = self.opened.swap(rest, Relaxed);
        let left = self.spare.swap(rest, AcqRel);
        let untouched = !self.whole.swap(!opened, Relaxed) && left == last;
        if !(opened && untouched) {
            UNPROVEN_TURNS.fetch_add(1, Relaxed);
        }
        opened.then_some(CardTurn { half: at, untouched })
    }

    /// The cursors of the half the frame does not have, for an allocation its own has no room for. No list there is
    /// certified any more.
    #[cold]
    pub fn spare(&self, base: u64) -> Option<&AtomicU64> {
        let opened = self.opened.load(Relaxed);
        if opened == 0 {
            return None;
        }
        frame_tails::spoil(base + u64::from(opened as u32));
        SPILLS.fetch_add(1, Relaxed);
        Some(&self.spare)
    }
}

pub static CARD_TURNS: CardTurns = CardTurns::new();

struct FrameViews {
    generation: AtomicU64,
    head: AtomicU64,
}

static VIEWS: [FrameViews; 2] = [const { FrameViews { generation: AtomicU64::new(0), head: AtomicU64::new(0) } }; 2];
static VIEWS_TURN: AtomicU64 = AtomicU64::new(0);

/// Retires the exact list views of the frame before last and collects this frame's in their place.
pub(crate) fn turn_views() {
    let turn = VIEWS_TURN.load(Relaxed) + 1;
    let views = &VIEWS[turn as usize & 1];
    views.generation.store(0, Release);
    let head = views.head.swap(u64::MAX, AcqRel);
    ring::retire_descriptors(if head == u64::MAX { 0 } else { head }, true);
    views.head.store(0, Release);
    views.generation.store(turn, Release);
    VIEWS_TURN.store(turn, Release);
}

/// The reasons a range in a list heap is shown by an exact view, which together count every such view.
const MISSES: [Tally; 7] = [
    Tally::InnerSlice, Tally::Uncertified, Tally::Unaligned, Tally::Typed, Tally::ClearRefused, Tally::Unpublished, Tally::Unfilled,
];

thread_local!(static REFUSED: Cell<(u64, Tally)> = const { Cell::new((0, Tally::Unfilled)) });

/// The slot this thread is filling names the bytes at `address` and `why` keeps it from ending in a zero tail.
#[inline]
pub(crate) fn refused(address: u64, why: Tally) {
    REFUSED.set((address, why));
}

fn miss(address: u64, bytes: u64) -> Tally {
    let (of, why) = REFUSED.replace((0, Tally::Unfilled));
    match if of == address { why } else { Tally::Unfilled } {
        Tally::Uncertified | Tally::Unfilled if frame_tails::is_inner_slice(address, bytes) => Tally::InnerSlice,
        why => why,
    }
}

const NAMED: usize = 16;
const NAMED_BITS: u32 = 28;

struct Named([AtomicU64; NAMED]);

impl Named {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; NAMED])
    }

    fn note(&self, heap: usize, offset: u32, bytes: u64) {
        if self.0[NAMED - 1].load(Relaxed) != 0 {
            return;
        }
        let most = (1 << NAMED_BITS) - 1;
        let key = (heap as u64) << (2 * NAMED_BITS) | u64::from(offset).min(most) << NAMED_BITS | bytes.min(most);
        for cell in &self.0 {
            match cell.compare_exchange(0, key, Relaxed, Relaxed) {
                Err(held) if held != key => {}
                _ => return,
            }
        }
    }

    fn list(&self) -> impl Iterator<Item = (u64, u64, u64)> {
        let low = |key| key & ((1 << NAMED_BITS) - 1);
        self.0.iter().map(|cell| cell.load(Relaxed)).take_while(|&key| key != 0)
            .map(move |key| (key >> (2 * NAMED_BITS), low(key >> NAMED_BITS), low(key)))
    }
}

static UNCERTIFIED: Named = Named::new();

#[cold]
fn name_uncertified(address: u64, bytes: u64) {
    if let Some((used, offset)) = frame_tails::list_place(address) {
        UNCERTIFIED.note(if used == FrameUse::CardLists { CARD_HEAP } else { CPU_HEAP }, offset, bytes);
    }
}

/// Gives `publish` the frame's chain of exact views for a range in a list heap; `false` for a range anywhere else.
pub(crate) fn with_views(address: u64, bytes: u64, publish: &mut dyn FnMut(&AtomicU64, &AtomicU64)) -> bool {
    if !frame_tails::used_at(address).is_some_and(FrameUse::holds_lists) {
        return false;
    }
    let views = &VIEWS[VIEWS_TURN.load(Acquire) as usize & 1];
    publish(&views.head, &views.generation);
    let why = miss(address, bytes);
    tally::add(why);
    if why == Tally::Uncertified {
        name_uncertified(address, bytes);
    }
    true
}

static CLEAR_CARD_TAIL: OnceLock<fn(u64) -> bool> = OnceLock::new();

/// `clear` zeroes the 16 bytes at an address in the card's memory, or gives `false`.
pub fn on_card_tail(clear: fn(u64) -> bool) {
    let _ = CLEAR_CARD_TAIL.set(clear);
}

#[inline]
pub(crate) fn clear_card_tail(address: u64) -> bool {
    CLEAR_CARD_TAIL.get().is_some_and(|clear| clear(address))
}

pub(crate) fn report() {
    let [spills, unproven_turns, unseparated] =
        [&SPILLS, &UNPROVEN_TURNS, &UNSEPARATED].map(|count| count.load(Relaxed));
    let misses = MISSES.map(tally::total);
    let list_views: u64 = misses.iter().sum();
    let [inner_slice, uncertified, unaligned, typed, clear_refused, unpublished, unfilled] = misses;
    tracing::info!(list_views, inner_slice, uncertified, unaligned, typed, clear_refused, unpublished, unfilled,
        spills, unproven_turns, unseparated, "frame heap lists");
    for (heap, offset, bytes) in UNCERTIFIED.list() {
        tracing::info!(heap, offset, bytes, "frame heap lists: uncertified range");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ABSENT: u32 = u32::MAX;
    const HEAP: u64 = 0x7_4000_0000;

    fn tight(present: u32, bytes: u32, address: u64) -> ([u64; LISTS], [u32; LISTS]) {
        let (mut lists, mut offsets, mut at) = ([0; LISTS], [ABSENT; LISTS], address);
        for i in (0..LISTS).filter(|i| present >> i & 1 != 0) {
            (lists[i], offsets[i]) = (at, (at - HEAP) as u32);
            at += u64::from(bytes);
        }
        (lists, offsets)
    }

    #[test]
    fn every_slice_moves_past_its_own_tail_and_the_record_follows_the_item() {
        for (present, slices) in (1..1u32 << LISTS).flat_map(|present| [(present, 1), (present, 4)]) {
            for slice in [4, 12, 16, 64, 1020] {
                let address = HEAP + 0x1280;
                let bytes = slice * slices;
                let (mut lists, mut offsets) = tight(present, bytes, address);
                let mut entries = bytes / 4;
                let size = bytes * present.count_ones();
                assert!(unsafe { separate(&mut lists, &mut offsets, &mut entries, Taken { address, size, slices }) });
                assert_eq!(entries, if slices == 4 { slice + UPLOAD_TAIL_BYTES } else { slice / 4 });
                let mut end = address;
                for i in 0..LISTS {
                    if present >> i & 1 == 0 {
                        assert_eq!((lists[i], offsets[i]), (0, ABSENT));
                        continue;
                    }
                    assert_eq!((lists[i], u64::from(offsets[i])), (end, end - HEAP), "list {i} of {present:#b}");
                    end += u64::from(slices * (slice + UPLOAD_TAIL_BYTES));
                }
                assert_eq!(end, address + u64::from(size + present.count_ones() * slices * UPLOAD_TAIL_BYTES));
            }
        }
    }

    #[test]
    fn the_first_sixteen_distinct_uncertified_ranges_are_named_once() {
        let named = Named::new();
        assert_eq!(named.list().count(), 0);
        let ranges: Vec<(u64, u64, u64)> = (0..20).map(|i| (4 + i % 2, 128 * i, 64 + i)).collect();
        for _ in 0..3 {
            for &(heap, offset, bytes) in &ranges {
                named.note(heap as usize, offset as u32, bytes);
            }
        }
        assert_eq!(named.list().collect::<Vec<_>>(), ranges[..NAMED]);
        let named = Named::new();
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| ranges[..9].iter().for_each(|&(heap, offset, bytes)| named.note(heap as usize, offset as u32, bytes)));
            }
        });
        let mut seen: Vec<_> = named.list().collect();
        seen.sort_unstable_by_key(|&(_, offset, _)| offset);
        assert_eq!(seen, ranges[..9]);
    }

    #[test]
    fn the_passes_of_the_shadow_cascades_have_four_slices() {
        let cascades: Vec<u32> = (0..0x100).filter(|&pass| slices_of(pass) == 4).collect();
        assert_eq!(cascades, [0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x30, 0x55]);
        assert!((0..0x100).all(|pass| matches!(slices_of(pass), 1 | 4)));
    }

    #[test]
    fn a_layout_other_than_the_titles_is_left_as_it_is() {
        let address = HEAP + 0x80;
        let taken = Taken { address, size: 3 * 64, slices: 4 };
        let (lists, offsets) = tight(0b1011, 64, address);
        let whole = (lists, offsets, 16);
        let refused = |change: &dyn Fn(&mut ([u64; LISTS], [u32; LISTS], u32)), taken: Taken| {
            let mut rows = whole;
            change(&mut rows);
            let before = rows;
            assert!(!unsafe { separate(&mut rows.0, &mut rows.1, &mut rows.2, taken) });
            assert_eq!(rows, before);
        };
        refused(&|rows| rows.2 = 4, taken);
        refused(&|rows| rows.2 = 32, taken);
        refused(&|rows| rows.2 = 15, Taken { size: 3 * 60, slices: 4, address });
        refused(&|rows| rows.0[1] += 4, taken);
        refused(&|rows| rows.1[3] += 4, taken);
        refused(&|rows| rows.1[1] = ABSENT, taken);
        refused(&|rows| rows.1[2] = 0, taken);
        refused(&|rows| rows.0 = [0; LISTS], taken);
        refused(&|_| {}, Taken { size: 3 * 64 + 4, ..taken });
        refused(&|_| {}, Taken { address: address + 128, ..taken });
    }

    #[test]
    fn frames_alternate_halves_and_prove_only_what_the_last_one_left_alone() {
        const SIZE: u32 = 4096 + 100;
        let half = CardTurns::half_of(SIZE);
        assert_eq!(half, 2048);
        let fresh = cursors(0, SIZE);
        let turns = CardTurns::new();
        let state = AtomicU64::new(0);
        let turn = |start| {
            state.store(start, Relaxed);
            turns.turn(&state, SIZE)
        };
        let opened = |half, untouched| Some(CardTurn { half, untouched });
        assert!(turns.spare(0).is_none());
        assert_eq!(turn(fresh), opened(0, false));
        assert_eq!(state.load(Relaxed), cursors(0, half));
        assert_eq!(turn(fresh), opened(1, true));
        assert_eq!(state.load(Relaxed), cursors(half, 2 * half));
        assert_eq!(turn(fresh), opened(0, true));

        let spare = turns.spare(0).unwrap();
        assert_eq!(spare.load(Relaxed), cursors(half, 2 * half));
        spare.store(cursors(half, 2 * half - 128), Relaxed);
        assert_eq!(turn(fresh), opened(1, false));
        assert_eq!(turn(fresh), opened(0, true));

        let taken = cursors(0, SIZE - 128);
        assert_eq!(turn(taken), None);
        assert_eq!(state.load(Relaxed), taken);
        assert!(turns.spare(0).is_none());
        assert_eq!(turn(fresh), opened(0, false));
        assert_eq!(turn(fresh), opened(1, true));
        assert_eq!(CardTurns::new().turn(&AtomicU64::new(cursors(0, 128)), 128), None);
    }

    #[test]
    fn an_allocation_racing_a_turn_is_seen_by_that_turn_or_the_next() {
        const SIZE: u32 = 1 << 20;
        const SPILLS: u64 = 20_000;
        let turns = CardTurns::new();
        let state = AtomicU64::new(0);
        let [turned, touched] = [const { AtomicU64::new(0) }; 2];
        let done = AtomicBool::new(false);
        let turn = || {
            state.store(cursors(0, SIZE), Relaxed);
            if !turns.turn(&state, SIZE).unwrap().untouched {
                touched.fetch_add(1, AcqRel);
            }
            turned.fetch_add(1, AcqRel);
        };
        turn();
        turn();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                while !done.load(Acquire) {
                    turn();
                }
            });
            let mut lost = 0;
            for _ in 0..SPILLS {
                let seen = touched.load(Acquire);
                while turns.spare.fetch_update(AcqRel, Acquire, |at| Some(at - (128 << 32))).is_err() {}
                let spilled = turned.load(Acquire);
                while touched.load(Acquire) == seen && turned.load(Acquire) < spilled + 3 {
                    std::hint::spin_loop();
                }
                lost += u64::from(touched.load(Acquire) == seen);
            }
            done.store(true, Release);
            assert_eq!(lost, 0);
        });
    }

    #[test]
    fn only_the_first_list_allocation_of_a_build_is_named() {
        let ((), none) = building(1, || ());
        assert_eq!(none, None);
        let ((), taken) = building(4, || {
            took(HEAP, 64);
            assert_eq!(room(CARD_HEAP, 64), None);
        });
        assert_eq!(taken, Some(Taken { address: HEAP, size: 64, slices: 4 }));
        assert_eq!(room(CARD_HEAP, 64), None);
    }
}
