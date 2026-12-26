use std::sync::atomic::{
    AtomicPtr, AtomicU32, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};

use super::frame_lists;
use super::ring::{self, UPLOAD_TAIL_BYTES};

const TAIL: usize = UPLOAD_TAIL_BYTES as usize;
const START_BITS: u32 = 27;
const CLEARED: u64 = 1 << (START_BITS + 4);
/// The slices of a list that has one for each shadow cascade.
pub(crate) const SLICES: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameUse {
    Certified,
    Lists,
    CardLists,
}

impl FrameUse {
    #[inline]
    pub(crate) fn holds_lists(self) -> bool {
        self != Self::Certified
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameSpan {
    pub base: u64,
    pub bytes: u32,
    pub used: FrameUse,
}

pub struct FrameBuffer {
    span: FrameSpan,
    generation: AtomicU32,
    ends: Box<[AtomicU64]>,
}

pub(crate) struct CertifiedEnd {
    pub(crate) generation: u64,
    pub(crate) used: FrameUse,
    cell: &'static AtomicU64,
    held: u64,
}

impl CertifiedEnd {
    #[inline]
    pub(crate) fn is_cleared(&self) -> bool {
        self.held & CLEARED != 0
    }

    #[inline]
    pub(crate) fn note_cleared(&self) {
        let _ = self.cell.compare_exchange(self.held, self.held | CLEARED, Release, Relaxed);
    }
}

impl FrameBuffer {
    fn new(span: FrameSpan) -> Option<Self> {
        if !span.base.is_multiple_of(TAIL as u64) || span.bytes >> START_BITS != 0 {
            return None;
        }
        let ends = unsafe { Box::<[AtomicU64]>::new_zeroed_slice(span.bytes as usize / TAIL).assume_init() };
        Some(Self { span, generation: AtomicU32::new(0), ends })
    }

    #[inline]
    fn offset(&self, address: u64) -> Option<usize> {
        address.checked_sub(self.span.base).filter(|&past| past < u64::from(self.span.bytes)).map(|past| past as usize)
    }

    /// The bytes to allocate so that `size` bytes and a zero tail fit; `None` for an allocation left as it is.
    #[inline]
    pub fn room(&self, size: u32) -> Option<u32> {
        (size != 0 && self.generation.load(Relaxed) != 0).then(|| size.checked_add(UPLOAD_TAIL_BYTES)).flatten()
            .filter(|&room| room <= self.span.bytes)
    }

    /// Clears the tail of the `size` bytes at `address`, unless the bytes are the card's, and certifies their end.
    ///
    /// # Safety
    /// The caller owns `size` bytes and [`UPLOAD_TAIL_BYTES`] more at `address`, inside this buffer.
    #[inline]
    pub unsafe fn publish(&self, address: u64, size: u32) {
        let generation = self.generation.load(Acquire);
        if self.span.used != FrameUse::CardLists {
            unsafe { ring::clear_tail(address as *mut u8, size) };
        }
        let Some(start) = self.offset(address) else { return };
        let end = start + size as usize;
        if let Some(cell) = self.ends.get(end / TAIL) {
            cell.store(u64::from(generation) << 32 | (start as u64) << 4 | (end % TAIL) as u64, Release);
        }
    }

    #[inline]
    fn certified_cell(&self, at: usize) -> Option<(&AtomicU64, u64)> {
        let cell = self.ends.get(at)?;
        let held = cell.load(Acquire);
        let generation = self.generation.load(Acquire);
        (generation != 0 && (held >> 32) as u32 == generation).then_some((cell, held))
    }

    #[inline]
    fn certified_end(&self, at: usize) -> Option<(usize, usize)> {
        self.certified_cell(at).map(|(_, held)| Self::ends_of(at, held))
    }

    #[inline]
    fn ends_of(at: usize, held: u64) -> (usize, usize) {
        (((held & (CLEARED - 1)) >> 4) as usize, at * TAIL + (held & 15) as usize)
    }

    #[inline]
    fn certified(&self, address: u64, bytes: u32) -> Option<(&AtomicU64, u64)> {
        let start = self.offset(address)?;
        let end = start.checked_add(bytes as usize)?;
        let (cell, held) = self.certified_cell(end / TAIL)?;
        let (from, to) = Self::ends_of(end / TAIL, held);
        (bytes != 0 && to == end && from <= start).then_some((cell, held))
    }

    #[inline]
    fn generation(&self, address: u64, bytes: u32) -> Option<u64> {
        self.certified(address, bytes).map(|(_, held)| held >> 32)
    }

    fn is_inner_slice(&self, address: u64, bytes: u64) -> bool {
        let Some((start, bytes)) = self.offset(address).zip(usize::try_from(bytes).ok()).filter(|&(_, bytes)| bytes != 0) else {
            return false;
        };
        (2..=SLICES).any(|slices| {
            let end = start.saturating_add(bytes.saturating_mul(slices));
            self.certified_end(end / TAIL)
                .is_some_and(|(from, to)| to == end && from <= start && (end - from) / bytes <= SLICES && (end - from).is_multiple_of(bytes))
        })
    }

    #[inline]
    fn tail_past(&self, stop: usize) -> usize {
        let at = stop / TAIL;
        let within = stop % TAIL;
        let current = |held: u64| {
            let generation = (held >> 32) as u32;
            generation != 0 && self.generation.load(Acquire) == generation
        };
        if let Some(cell) = self.ends.get(at) {
            let held = cell.load(Acquire);
            let offset = (held & 15) as usize;
            if offset <= within && current(held) {
                return TAIL + offset - within;
            }
        }
        let Some(cell) = self.ends.get(at.wrapping_sub(1)) else { return 0 };
        let held = cell.load(Acquire);
        let offset = (held & 15) as usize;
        if offset > within && current(held) { offset - within } else { 0 }
    }
}

struct FrameTails {
    laid: Box<[FrameSpan]>,
    buffers: Box<[FrameBuffer]>,
    span: std::ops::Range<u64>,
}

impl FrameTails {
    fn new(spans: &[FrameSpan]) -> Self {
        let buffers = spans.iter().map(|&span| FrameBuffer::new(span)).collect::<Option<Box<[_]>>>().unwrap_or_default();
        let start = buffers.iter().map(|buffer| buffer.span.base).min().unwrap_or(0);
        let end = buffers.iter().map(|buffer| buffer.span.base + u64::from(buffer.span.bytes)).max().unwrap_or(0);
        Self { laid: spans.into(), buffers, span: start..end }
    }

    #[inline]
    fn holding(&self, address: u64) -> Option<&FrameBuffer> {
        if !self.span.contains(&address) {
            return None;
        }
        self.buffers.iter().find(|buffer| buffer.offset(address).is_some())
    }

    fn at(&self, base: u64) -> Option<&FrameBuffer> {
        self.buffers.iter().find(|buffer| buffer.span.base == base)
    }

    fn reuse(&self, base: u64) {
        static NEXT: AtomicU32 = AtomicU32::new(1);
        if let Some(buffer) = self.at(base) {
            let next = NEXT.fetch_update(Relaxed, Relaxed, |next| next.checked_add(1)).unwrap_or(0);
            buffer.generation.store(next, Release);
        }
    }
}

static TAILS: AtomicPtr<FrameTails> = AtomicPtr::new(std::ptr::null_mut());

#[inline]
fn tails() -> Option<&'static FrameTails> {
    unsafe { TAILS.load(Acquire).as_ref() }
}

/// The frame heaps lie in `spans` and have just moved on to the buffers at `current`, whose earlier bytes are gone.
pub fn moved_on(spans: &[FrameSpan], current: &[u64]) {
    if !tails().is_some_and(|tails| *tails.laid == *spans) {
        TAILS.swap(Box::into_raw(Box::new(FrameTails::new(spans))), AcqRel);
    }
    if let Some(tails) = tails().filter(|tails| !tails.buffers.is_empty()) {
        for &base in current {
            tails.reuse(base);
        }
        frame_lists::turn_views();
    }
}

/// Forgets every certified end in the buffer that starts at `base` until it is current again.
pub fn spoil(base: u64) {
    if let Some(buffer) = tails().and_then(|tails| tails.at(base)) {
        buffer.generation.store(0, Release);
        ring::retire_descriptors(0, true);
    }
}

#[inline]
pub(crate) fn laid() -> bool {
    tails().is_some_and(|tails| !tails.buffers.is_empty())
}

/// # Safety
/// As for [`FrameBuffer::publish`], in whichever list buffer holds `address`.
pub(crate) unsafe fn publish_list(address: u64, bytes: u32) {
    if let Some(buffer) = tails().and_then(|tails| tails.holding(address)).filter(|buffer| buffer.span.used.holds_lists()) {
        unsafe { buffer.publish(address, bytes) };
    }
}

/// The certified frame heap buffer that starts at `base`.
#[inline]
pub fn buffer_at(base: u64) -> Option<&'static FrameBuffer> {
    tails()?.at(base).filter(|buffer| buffer.span.used == FrameUse::Certified)
}

/// The bytes past `address + bytes` that hold the zero tail of a certified allocation ending in that range.
pub fn tail_past(address: usize, bytes: usize) -> usize {
    let Some(stop) = address.checked_add(bytes).filter(|_| bytes != 0) else { return 0 };
    let Some(buffer) = tails().and_then(|tails| tails.holding(address as u64)) else { return 0 };
    buffer.tail_past(stop - buffer.span.base as usize)
}

/// The generation that certifies zero bytes right past the `bytes` at `address`.
#[inline]
pub fn tail_generation(address: u64, bytes: u32) -> Option<u64> {
    tails()?.holding(address)?.generation(address, bytes)
}

#[inline]
pub(crate) fn certified(address: u64, bytes: u32) -> Option<CertifiedEnd> {
    let buffer = tails()?.holding(address)?;
    let (cell, held) = buffer.certified(address, bytes)?;
    Some(CertifiedEnd { generation: held >> 32, used: buffer.span.used, cell, held })
}

#[inline]
pub(crate) fn stands([first, second]: [Option<u64>; 2], generation: u64) -> bool {
    let Some(arena) = tails().filter(|_| generation != 0) else { return false };
    let stands = |cpu| arena.holding(cpu).is_some_and(|buffer| u64::from(buffer.generation.load(Acquire)) == generation);
    first.is_some_and(stands) || second.is_some_and(stands)
}

/// Whether the `bytes` at `address` are a cascade slice that another slice of the same certified list follows.
pub(crate) fn is_inner_slice(address: u64, bytes: u64) -> bool {
    tails().and_then(|tails| tails.holding(address)).is_some_and(|buffer| buffer.is_inner_slice(address, bytes))
}

pub(crate) fn list_place(address: u64) -> Option<(FrameUse, u32)> {
    let buffer = tails()?.holding(address).filter(|buffer| buffer.span.used.holds_lists())?;
    Some((buffer.span.used, buffer.offset(address)? as u32))
}

pub(crate) fn used_at(address: u64) -> Option<FrameUse> {
    Some(tails()?.holding(address)?.span.used)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(align(64))]
    struct Heap([u8; 4096]);

    fn heap(fill: u8) -> (Box<Heap>, FrameBuffer) {
        let bytes = Box::new(Heap([fill; 4096]));
        let span = FrameSpan { base: bytes.0.as_ptr() as u64, bytes: 4096, used: FrameUse::Certified };
        (bytes, FrameBuffer::new(span).unwrap())
    }

    #[test]
    fn only_ranges_that_reach_a_live_allocations_own_end_are_certified() {
        let (bytes, buffer) = heap(0xee);
        let base = buffer.span.base;
        assert_eq!(buffer.room(20), None);
        unsafe { buffer.publish(base, 20) };
        assert_eq!(buffer.generation(base, 20), None);
        buffer.generation.store(7, Release);
        assert_eq!([20, 0, 4080, 4081, u32::MAX - 15].map(|size| buffer.room(size)), [Some(36), None, Some(4096), None, None]);
        unsafe {
            buffer.publish(base, 20);
            buffer.publish(base + 48, 64);
        }
        for start in 0..160u64 {
            for len in 0..160u32 {
                let end = start + u64::from(len);
                let whole = len != 0 && (end == 20 || start >= 48 && end == 112);
                assert_eq!(buffer.generation(base + start, len), whole.then_some(7), "{start}+{len}");
                if whole {
                    assert_eq!(bytes.0[end as usize..end as usize + 16], [0; 16]);
                }
            }
        }
        assert!(bytes.0[..20].iter().chain(&bytes.0[36..112]).chain(&bytes.0[128..]).all(|&b| b == 0xee));
        assert_eq!(buffer.generation(base - 4, 24), None);
        assert_eq!(buffer.generation(base + 4096, 4), None);
    }

    #[test]
    fn a_slice_is_inner_only_while_its_own_list_goes_on_past_it() {
        for bytes in [4u64, 12, 16, 60, 260] {
            let (_bytes, buffer) = heap(4);
            buffer.generation.store(1, Release);
            let list = buffer.span.base + 128;
            unsafe { buffer.publish(list, 4 * bytes as u32) };
            let inner = |at, len| buffer.is_inner_slice(at, len);
            assert_eq!([0, 1, 2, 3, 4].map(|slice| inner(list + slice * bytes, bytes)), [true, true, true, false, false], "{bytes}");
            assert!(!inner(list - bytes, bytes) && !inner(list, 4 * bytes) && !inner(list, 3 * bytes) && !inner(list, 0));
            assert!(!inner(list + 2, bytes) && !inner(list, bytes + 1) && !inner(list, u64::MAX));
            buffer.generation.store(2, Release);
            assert!(!inner(list, bytes));
        }
    }

    #[test]
    fn a_reused_buffer_forgets_its_ends_and_leaves_the_other_buffers_alone() {
        let ((_a, a), (_b, b)) = (heap(1), heap(2));
        let [first, second] = [a.span.base, b.span.base];
        let tails = FrameTails { laid: Box::default(), span: first.min(second)..first.max(second) + 4096, buffers: Box::new([a, b]) };
        let publish = |base| unsafe { tails.holding(base).unwrap().publish(base, 32) };
        let live = |base| tails.holding(base).unwrap().generation(base, 32);
        tails.reuse(first);
        publish(first);
        tails.reuse(second);
        publish(second);
        let [one, two] = [live(first).unwrap(), live(second).unwrap()];
        assert_ne!(one, two);
        tails.reuse(first);
        assert_eq!((live(first), live(second)), (None, Some(two)));
        publish(first);
        assert!(live(first).is_some_and(|now| now != one && now != two));
        tails.reuse(second);
        assert_eq!(live(second), None);
    }

    #[test]
    fn a_tail_is_noted_clear_until_its_bytes_are_published_again() {
        let (_bytes, buffer) = heap(5);
        let base = buffer.span.base;
        let buffer: &'static FrameBuffer = Box::leak(Box::new(buffer));
        buffer.generation.store(9, Release);
        unsafe { buffer.publish(base + 32, 76) };
        let at = |start: u64, len| buffer.certified(base + start, len)
            .map(|(cell, held)| CertifiedEnd { generation: held >> 32, used: FrameUse::Lists, cell, held });
        let first = at(32, 76).unwrap();
        assert_eq!((first.generation, first.is_cleared()), (9, false));
        first.note_cleared();
        assert!(at(32, 76).unwrap().is_cleared() && at(48, 60).unwrap().is_cleared());
        assert!(at(28, 80).is_none() && at(32, 72).is_none());
        assert_eq!((buffer.tail_past(108), buffer.generation(base + 32, 76)), (16, Some(9)));
        unsafe { buffer.publish(base + 32, 76) };
        let again = at(32, 76).unwrap();
        assert!(!again.is_cleared());
        buffer.generation.store(10, Release);
        unsafe { buffer.publish(base + 36, 72) };
        again.note_cleared();
        assert!(!at(36, 72).unwrap().is_cleared(), "a late note is for the bytes it saw");
    }

    #[test]
    fn a_flushed_range_takes_the_tail_of_the_allocation_it_ends() {
        let (_bytes, buffer) = heap(3);
        let base = buffer.span.base;
        buffer.generation.store(1, Release);
        unsafe {
            buffer.publish(base, 20);
            buffer.publish(base + 48, 64);
        }
        for stop in 0..200usize {
            let expected = if (20..36).contains(&stop) { 36 - stop } else if (112..128).contains(&stop) { 128 - stop } else { 0 };
            assert_eq!(buffer.tail_past(stop), expected, "{stop}");
        }
        buffer.generation.store(2, Release);
        assert_eq!(buffer.tail_past(20), 0);
    }

    #[test]
    fn a_layout_that_cannot_be_certified_is_remembered_and_holds_nothing() {
        let span = |base, used| FrameSpan { base, bytes: 256, used };
        let spans = [span(4096, FrameUse::Certified), span(8192, FrameUse::Lists), span(8448, FrameUse::CardLists)];
        let tails = FrameTails::new(&spans);
        assert_eq!([4096, 8192 + 255, 8448].map(|at| tails.holding(at).map(|b| b.span.used)), spans.map(|s| Some(s.used)));
        for outside in [0, 4095, 4096 + 256, 8191, 8448 + 256] {
            assert!(tails.holding(outside).is_none(), "{outside}");
        }
        for spans in [&[][..], &[spans[0], span(8193, FrameUse::Lists)]] {
            let tails = FrameTails::new(spans);
            assert_eq!((&*tails.laid, tails.buffers.len()), (spans, 0));
            assert!(tails.holding(4096).is_none());
        }
    }
}
