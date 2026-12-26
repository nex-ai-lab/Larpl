//! The buffer slots the title rewrites for its draws, named as PC records in place of console views: a window of the
//! fed graphics heap and the byte offset of the slot's bytes in it. A slot whose bytes only move keeps its window, so
//! nothing of it but that offset changes.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The first DWORD of a slot record that names bytes. The seven after it: [`DynSlot::kind`], the window, the byte
/// offset in it, the bytes described, the structure stride, and the address in two.
pub const DYN_SLOT_TAG: u32 = u32::from_le_bytes(*b"vDYN");
/// The window of bytes outside the fed heap.
pub const NO_WINDOW: u32 = u32::MAX;
/// Bytes between the starts of two windows.
pub const WINDOW_STEP: u64 = 64 << 20;
/// Bytes a window shows.
pub const WINDOW_BYTES: u64 = 128 << 20;

/// Set in the kind of every record.
pub const KIND_PRESENT: u32 = 1 << 31;
/// The slot is a constant buffer view.
pub const KIND_CONSTANT: u32 = 1 << 30;
/// The view is a raw one, with neither format nor stride.
pub const KIND_RAW: u32 = 1 << 29;
/// The upload owns and cleared 16 bytes beyond the published extent.
pub(crate) const KIND_ZERO_TAIL: u32 = 1 << 28;
/// Where the kind holds the bytes of one element of the view's format, over the format itself.
pub const KIND_TEXEL_SHIFT: u32 = 16;

static TAIL_WINDOWS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static CHECKED_READS: AtomicBool = AtomicBool::new(true);
static ON: AtomicBool = AtomicBool::new(false);
static FED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static TITLE_VIEWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static WRITES: AtomicU64 = AtomicU64::new(0);

/// The bytes one buffer slot shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DynSlot {
    pub kind: u32,
    pub address: u64,
    pub bytes: u32,
    pub stride: u32,
}

impl DynSlot {
    /// A constant buffer view of `bytes` at `address`; `None` for one of nothing.
    #[inline]
    pub fn constant(address: u64, bytes: u32) -> Option<Self> {
        (address != 0 && bytes != 0).then_some(Self { kind: KIND_PRESENT | KIND_CONSTANT, address, bytes, stride: 0 })
    }

    /// A shader view of the buffer of `bytes` at `address`, counted in `stride` or, without one, in `texel` bytes of
    /// `format`; `None` for a view no record holds whole.
    #[inline]
    pub fn buffer(address: u64, bytes: u64, stride: u32, format: u8, texel: u32, raw: bool) -> Option<Self> {
        let bytes = u32::try_from(bytes).ok()?;
        let texel = if stride != 0 { 0 } else { texel };
        let counted = bytes / if stride != 0 { stride } else { texel.max(1) };
        if address == 0 || counted == 0 || (stride == 0 && texel == 0) || texel > 0xff {
            return None;
        }
        let kind = KIND_PRESENT | if raw { KIND_RAW } else { 0 } | texel << KIND_TEXEL_SHIFT | u32::from(format);
        Some(Self { kind, address, bytes, stride })
    }

    #[inline]
    fn words(self) -> [u32; 8] {
        let (window, offset) = window_of(self.address, u64::from(self.bytes));
        let Self { kind, address, bytes, stride } = self;
        [DYN_SLOT_TAG, kind, window, offset, bytes, stride, address as u32, (address >> 32) as u32]
    }
}

#[inline]
fn window_of(address: u64, bytes: u64) -> (u32, u32) {
    let end = FED[1].load(Ordering::Acquire);
    let start = FED[0].load(Ordering::Relaxed);
    if address < start || bytes > WINDOW_BYTES - WINDOW_STEP || address.saturating_add(bytes) > end {
        return (NO_WINDOW, 0);
    }
    let past = address - start;
    ((past / WINDOW_STEP) as u32, (past % WINDOW_STEP) as u32)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TailOwner {
    Ring,
    FrameHeap,
    List,
}

pub(crate) unsafe fn publish_tail(handle: u64, slot: DynSlot, generation: u64, owner: TailOwner) -> bool {
    let Some(reach) = slot.bytes.checked_add(crate::ring::UPLOAD_TAIL_BYTES) else { return false };
    if generation == 0 || window_of(slot.address, u64::from(reach)).0 == NO_WINDOW {
        return false;
    }
    let DynSlot { kind, address, bytes, stride } = slot;
    let words = [
        DYN_SLOT_TAG, kind | KIND_ZERO_TAIL, generation as u32, (generation >> 32) as u32, bytes, stride, address as u32,
        (address >> 32) as u32,
    ];
    let written = unsafe { write_words(handle, words) };
    if written {
        let _ = TAILS_WRITTEN.try_with(|written| written[owner as usize].add());
    }
    written
}

/// Zero-tail records written so far over the upload ring, over the frame heaps and over their instance lists.
pub fn tail_windows() -> [u64; 3] {
    let _ = TAILS_WRITTEN.try_with(|written| written.each_ref().map(Written::flush));
    TAIL_WINDOWS.each_ref().map(|windows| windows.load(Ordering::Relaxed))
}

pub fn allow_checked_reads(checked: bool) {
    CHECKED_READS.store(checked, Ordering::Relaxed);
}

pub fn checked_reads() -> bool {
    CHECKED_READS.load(Ordering::Relaxed)
}

pub fn turn_on(title_views: std::ops::Range<u64>) {
    TITLE_VIEWS[0].store(title_views.start, Ordering::Relaxed);
    TITLE_VIEWS[1].store(title_views.end, Ordering::Relaxed);
    ON.store(true, Ordering::Release);
}

/// The fed heap lies at `start`, `bytes` long, for the rest of the run.
pub fn fed_heap(start: u64, bytes: u64) {
    FED[0].store(start, Ordering::Relaxed);
    FED[1].store(start + bytes, Ordering::Release);
}

#[inline]
pub fn on() -> bool {
    #[cfg(test)]
    if !tests::HERE.get() {
        return false;
    }
    ON.load(Ordering::Acquire)
}

const FLUSHED_WRITES: u64 = 4096;

struct Written {
    count: std::cell::Cell<u64>,
    total: &'static AtomicU64,
}

impl Written {
    const fn to(total: &'static AtomicU64) -> Self {
        Self { count: std::cell::Cell::new(0), total }
    }

    #[inline]
    fn add(&self) {
        let written = self.count.get() + 1;
        self.count.set(written);
        if written == FLUSHED_WRITES {
            self.flush();
        }
    }

    #[cold]
    fn flush(&self) {
        self.total.fetch_add(self.count.take(), Ordering::Relaxed);
    }
}

impl Drop for Written {
    fn drop(&mut self) {
        self.flush();
    }
}

thread_local! {
    static WRITTEN: Written = const { Written::to(&WRITES) };
    static TAILS_WRITTEN: [Written; 3] =
        const { [Written::to(&TAIL_WINDOWS[0]), Written::to(&TAIL_WINDOWS[1]), Written::to(&TAIL_WINDOWS[2])] };
}

/// Slot records written so far.
pub fn writes() -> u64 {
    let _ = WRITTEN.try_with(Written::flush);
    WRITES.load(Ordering::Relaxed)
}

#[inline]
fn count_write() {
    let _ = WRITTEN.try_with(Written::add);
}

/// Writes the record of `slot` at the view slot `handle`, or gives `false` where a console view has to go there.
///
/// # Safety
/// `handle` is null or a view slot of 32 bytes that no other thread reads or writes during the call.
#[inline]
pub unsafe fn write(handle: u64, slot: Option<DynSlot>) -> bool {
    let Some(slot) = slot else { return false };
    unsafe { write_words(handle, slot.words()) }
}

#[inline]
unsafe fn write_words(handle: u64, words: [u32; 8]) -> bool {
    if !on() || handle == 0 {
        return false;
    }
    let titled = TITLE_VIEWS[0].load(Ordering::Relaxed)..TITLE_VIEWS[1].load(Ordering::Relaxed);
    if titled.contains(&handle) {
        return false;
    }
    unsafe { (handle as *mut [u32; 8]).write_unaligned(words) };
    count_write();
    true
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::sync::{Mutex, MutexGuard, PoisonError};

    pub(crate) const HEAP: u64 = 0x10_0000_0000;
    const HEAP_BYTES: u64 = 200 << 20;
    pub(crate) const VIEWS: std::ops::Range<u64> = 0x7000_0000..0x7100_0000;

    thread_local!(pub(super) static HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

    pub(crate) struct Turned(#[allow(dead_code)] MutexGuard<'static, ()>);

    impl Drop for Turned {
        fn drop(&mut self) {
            HERE.set(false);
            ON.store(false, Ordering::Release);
            fed_heap(0, 0);
        }
    }

    pub(crate) fn turned_on() -> Turned {
        static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
        let held = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
        fed_heap(HEAP, HEAP_BYTES);
        turn_on(VIEWS);
        allow_checked_reads(true);
        HERE.set(true);
        Turned(held)
    }

    fn written(slot: Option<DynSlot>) -> Option<[u32; 8]> {
        let mut record = [0xEEEE_EEEE; 8];
        let wrote = unsafe { write((&raw mut record) as u64, slot) };
        assert_eq!(wrote, record != [0xEEEE_EEEE; 8]);
        wrote.then_some(record)
    }

    #[test]
    fn slot_writes_reach_the_shared_count_once_in_4096_and_when_their_thread_ends() {
        let _on = turned_on();
        let before = WRITES.load(Ordering::Relaxed);
        let of_thread = || WRITTEN.with(|written| written.count.get());
        std::thread::spawn(move || {
            (1..FLUSHED_WRITES).for_each(|_| count_write());
            assert_eq!(of_thread(), FLUSHED_WRITES - 1);
            count_write();
            assert_eq!(of_thread(), 0);
            assert!(WRITES.load(Ordering::Relaxed) >= before + FLUSHED_WRITES);
            (0..3).for_each(|_| count_write());
            assert_eq!(of_thread(), 3);
        })
        .join()
        .unwrap();
        assert!(writes() >= before + FLUSHED_WRITES + 3);
    }

    #[test]
    fn a_fed_slot_names_its_window_and_the_offset_in_it() {
        let _on = turned_on();
        for (past, window, offset) in [(0, 0, 0), (0x150, 0, 0x150), (WINDOW_STEP - 16, 0, WINDOW_STEP - 16), (WINDOW_STEP + 48, 1, 48), (HEAP_BYTES - 256, 3, (8 << 20) - 256)] {
            let at = HEAP + past;
            let record = written(DynSlot::constant(at, 256));
            let kind = KIND_PRESENT | KIND_CONSTANT;
            assert_eq!(record, Some([DYN_SLOT_TAG, kind, window, offset as u32, 256, 0, at as u32, (at >> 32) as u32]), "{past:#x}");
        }
    }

    #[test]
    fn bytes_outside_the_fed_heap_keep_their_address_and_name_no_window() {
        let _on = turned_on();
        for at in [HEAP - 256, HEAP + HEAP_BYTES - 16, HEAP + HEAP_BYTES] {
            let record = written(DynSlot::constant(at, 256)).unwrap();
            assert_eq!(record[2..], [NO_WINDOW, 0, 256, 0, at as u32, (at >> 32) as u32], "{at:#x}");
        }
        fed_heap(0, 0);
        assert_eq!(written(DynSlot::constant(HEAP, 256)).unwrap()[2..4], [NO_WINDOW, 0]);
    }

    #[test]
    fn a_shader_view_says_how_its_bytes_are_counted() {
        let _on = turned_on();
        let kind = |slot: Option<DynSlot>| written(slot).map(|record| [record[1], record[4], record[5]]);
        assert_eq!(kind(DynSlot::buffer(HEAP, 480, 48, 0, 0, false)), Some([KIND_PRESENT, 480, 48]));
        assert_eq!(kind(DynSlot::buffer(HEAP, 480, 0, 0x27, 4, true)), Some([KIND_PRESENT | KIND_RAW | 4 << 16 | 0x27, 480, 0]));
        assert_eq!(kind(DynSlot::buffer(HEAP, 480, 0, 2, 16, false)), Some([KIND_PRESENT | 16 << 16 | 2, 480, 0]));
    }

    #[test]
    fn a_view_of_nothing_or_of_an_unknown_element_stays_a_console_view() {
        let _on = turned_on();
        for slot in [
            DynSlot::constant(0, 256),
            DynSlot::constant(HEAP, 0),
            DynSlot::buffer(0, 480, 48, 0, 0, false),
            DynSlot::buffer(HEAP, 16, 48, 0, 0, false),
            DynSlot::buffer(HEAP, 480, 0, 0x47, 0, false),
            DynSlot::buffer(HEAP, 1 << 32, 48, 0, 0, false),
        ] {
            assert_eq!(slot, None);
            assert_eq!(written(slot), None);
        }
    }

    #[test]
    fn nothing_is_written_while_off_nor_into_the_titles_view_heap() {
        let on = turned_on();
        let slot = DynSlot::constant(HEAP, 256);
        assert!(!unsafe { write(VIEWS.start + 64, slot) });
        assert!(!unsafe { write(0, slot) });
        let before = writes();
        assert!(written(slot).is_some());
        assert_eq!(writes(), before + 1);
        drop(on);
        assert_eq!(written(slot), None);
    }
}
