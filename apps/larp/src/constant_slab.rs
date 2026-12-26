use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use larp_game::hooks::FrameHeapGlobals;
use larp_hle::heapfeed::{self, CONSTANT_SLABS};

const HEAP: usize = 1;
const CLASS: usize = 1;
const SLAB_BYTES: usize = 1 << 20;
const LARGEST_HEAP_SHARE: usize = 4;
const GRANULE: usize = 256;

const OFFSET_BITS: u32 = 22;
const INDEX_BITS: u32 = 3;
const ALLOC_BITS: u32 = u64::BITS - 2 * OFFSET_BITS - INDEX_BITS;
const MAX_ALLOCS: u64 = (1 << ALLOC_BITS) - 1;
const _: () = assert!(SLAB_BYTES < 1 << OFFSET_BITS && CONSTANT_SLABS <= 1 << INDEX_BITS);

const fn low_bits(value: u64, bits: u32) -> u64 {
    value & ((1 << bits) - 1)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Slab {
    cursor: u64,
    limit: u64,
    index: u64,
    allocs: u64,
}

impl Slab {
    const fn unpack(packed: u64) -> Self {
        Self {
            cursor: low_bits(packed, OFFSET_BITS),
            limit: low_bits(packed >> OFFSET_BITS, OFFSET_BITS),
            index: low_bits(packed >> (2 * OFFSET_BITS), INDEX_BITS),
            allocs: packed >> (2 * OFFSET_BITS + INDEX_BITS),
        }
    }

    const fn pack(self) -> u64 {
        self.cursor
            | self.limit << OFFSET_BITS
            | self.index << (2 * OFFSET_BITS)
            | self.allocs << (2 * OFFSET_BITS + INDEX_BITS)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Retired {
    base: usize,
    used: usize,
    limit: usize,
}

struct ConstantSlab {
    packed: AtomicU64,
    bases: [AtomicUsize; CONSTANT_SLABS],
}

impl ConstantSlab {
    const fn new() -> Self {
        Self { packed: AtomicU64::new(0), bases: [const { AtomicUsize::new(0) }; CONSTANT_SLABS] }
    }

    #[inline]
    fn take(&self, size: u32, align_up: impl Fn(u64) -> u64) -> Option<u32> {
        if size == 0 {
            return None;
        }
        let grown = |packed| {
            let slab = Slab::unpack(packed);
            let end = align_up(slab.cursor).checked_add(u64::from(size))?;
            let allocs = (slab.allocs + 1).min(MAX_ALLOCS);
            (slab.limit != 0 && end <= slab.limit).then(|| Slab { cursor: end, allocs, ..slab }.pack())
        };
        match self.packed.fetch_update(Ordering::AcqRel, Ordering::Relaxed, grown) {
            Ok(packed) => Some(align_up(Slab::unpack(packed).cursor) as u32),
            Err(packed) => {
                if Slab::unpack(packed).limit != 0 {
                    heapfeed::note_constant_slab_overflow();
                }
                None
            }
        }
    }

    fn arm(&self, index: usize, base: usize, bytes: usize) {
        self.bases[index].store(base, Ordering::Relaxed);
        let slab = Slab { limit: bytes as u64, index: index as u64, ..Slab::default() };
        self.packed.store(slab.pack(), Ordering::Release);
    }

    fn describe(&self, slab: Slab) -> Option<Retired> {
        (slab.limit != 0).then(|| Retired {
            base: self.bases[slab.index as usize].load(Ordering::Relaxed),
            used: slab.cursor as usize,
            limit: slab.limit as usize,
        })
    }

    fn retire(&self) -> Option<Retired> {
        let slab = Slab::unpack(self.packed.swap(0, Ordering::AcqRel));
        let retired = self.describe(slab)?;
        heapfeed::note_constant_slab_retired(slab.allocs, slab.cursor);
        Some(retired)
    }

    fn written_parts(&self, address: usize, len: usize) -> [(usize, usize); 2] {
        match self.describe(Slab::unpack(self.packed.load(Ordering::Acquire))) {
            Some(slab) if slab.base == address && len >= slab.limit => {
                [(address, slab.used), (address + slab.limit, len - slab.limit)]
            }
            _ => [(address, len), (address, 0)],
        }
    }

    unsafe fn after_flip(&self, heaps: &FrameHeapGlobals, image: usize) {
        if !unsafe { self.reserve(heaps, image) } {
            heapfeed::note_constant_slab_unarmed();
        }
    }

    unsafe fn reserve(&self, heaps: &FrameHeapGlobals, image: usize) -> bool {
        let (base, size, count, state) = unsafe {
            (
                ((image + heaps.base + 8 * HEAP) as *const usize).read_volatile(),
                ((image + heaps.sizes + 4 * HEAP) as *const u32).read_volatile() as usize,
                ((image + heaps.counts + 4 * HEAP) as *const u32).read_volatile() as usize,
                &*((image + heaps.state + 8 * HEAP) as *const AtomicU64),
            )
        };
        let buffers = image + heaps.buffers + heaps.buffer_stride * HEAP;
        let index = (0..count.min(heaps.buffer_slots).min(CONSTANT_SLABS))
            .find(|&slot| unsafe { ((buffers + 8 * slot) as *const usize).read_volatile() } == base);
        let bytes = SLAB_BYTES.min(size / LARGEST_HEAP_SHARE) & !(GRANULE - 1);
        let (Some(index), true) = (index, base != 0 && bytes != 0) else { return false };
        let raised = |state: u64| {
            let (low, top) = (state as u32, (state >> 32) as usize);
            (low == 0 && bytes <= top).then_some(state | bytes as u64)
        };
        if state.fetch_update(Ordering::AcqRel, Ordering::Relaxed, raised).is_err() {
            return false;
        }
        heapfeed::publish_constant_slab(index, base as u64, bytes as u64);
        self.arm(index, base, bytes);
        true
    }
}

static SLAB: ConstantSlab = ConstantSlab::new();

#[inline]
pub(crate) const fn serves(heap: usize, class: usize, is_reverse: bool) -> bool {
    heap == HEAP && class == CLASS && !is_reverse
}

#[inline]
pub(crate) fn take(size: u32, align_up: impl Fn(u64) -> u64) -> Option<u32> {
    SLAB.take(size, align_up)
}

pub(crate) fn retire() -> Option<Retired> {
    SLAB.retire()
}

pub(crate) fn written_parts(address: usize, len: usize) -> [(usize, usize); 2] {
    SLAB.written_parts(address, len)
}

pub(crate) fn flipped_parts(
    heap: usize,
    base: usize,
    slab: Option<Retired>,
    (start, end): (usize, usize),
) -> [(usize, usize); 2] {
    match slab.filter(|slab| heap == HEAP && slab.base == base) {
        Some(slab) => [(slab.base, slab.base + slab.used), (start.max(slab.base + slab.limit), end)],
        None => [(start, start), (start, end)],
    }
}

pub(crate) unsafe fn after_flip(heaps: &FrameHeapGlobals, image: usize) {
    unsafe { SLAB.after_flip(heaps, image) }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    static COUNTS: Mutex<()> = Mutex::new(());
    const OVERFLOW: usize = 2;
    const UNARMED: usize = 3;

    fn counted(which: usize) -> u64 {
        heapfeed::constant_slab_counts()[which]
    }

    fn to(align: u64) -> impl Fn(u64) -> u64 {
        move |offset| offset.next_multiple_of(align)
    }

    #[repr(C)]
    struct Image {
        base: [usize; 6],
        state: [u64; 6],
        buffers: [[usize; 3]; 6],
        sizes: [u32; 6],
        counts: [u32; 6],
    }

    const HEAPS: FrameHeapGlobals = FrameHeapGlobals {
        base: std::mem::offset_of!(Image, base),
        state: std::mem::offset_of!(Image, state),
        buffers: std::mem::offset_of!(Image, buffers),
        buffer_stride: 24,
        buffer_slots: 3,
        sizes: std::mem::offset_of!(Image, sizes),
        counts: std::mem::offset_of!(Image, counts),
        written_back: [1, 2, 3],
        cards: [4],
        gpupool: 0,
        gpupool_size: 0,
    };
    const BUFFERS: [usize; 2] = [0x10_0000_0000, 0x10_1000_0000];

    impl Image {
        fn new(size: u32) -> Box<Self> {
            let mut image = Box::new(Self {
                base: [0; 6],
                state: [0; 6],
                buffers: [[0; 3]; 6],
                sizes: [0; 6],
                counts: [0; 6],
            });
            image.buffers[HEAP] = [BUFFERS[0], BUFFERS[1], 0];
            image.sizes[HEAP] = size;
            image.counts[HEAP] = 2;
            image.flip_to(BUFFERS[0]);
            image
        }

        fn flip_to(&mut self, buffer: usize) {
            self.base[HEAP] = buffer;
            self.state[HEAP] = u64::from(self.sizes[HEAP]) << 32;
        }

        fn after_flip(&mut self, slab: &ConstantSlab) {
            unsafe { slab.after_flip(&HEAPS, &raw mut *self as usize) }
        }
    }

    #[test]
    fn a_packed_slab_keeps_every_field_at_its_largest() {
        let largest = Slab {
            cursor: SLAB_BYTES as u64,
            limit: SLAB_BYTES as u64,
            index: CONSTANT_SLABS as u64 - 1,
            allocs: MAX_ALLOCS,
        };
        assert_eq!(Slab::unpack(largest.pack()), largest);
        assert_eq!(Slab::unpack(0), Slab::default());
    }

    #[test]
    fn allocations_follow_each_other_at_the_alignment_asked_for() {
        let slab = ConstantSlab::new();
        assert_eq!(slab.take(16, to(256)), None);
        slab.arm(1, 0x5000, 0x1000);
        assert_eq!(slab.take(16, to(256)), Some(0));
        assert_eq!(slab.take(300, to(256)), Some(0x100));
        assert_eq!(slab.take(8, to(16)), Some(0x230));
        assert_eq!(slab.take(8, to(0x30)), Some(0x240));
        assert_eq!(slab.retire(), Some(Retired { base: 0x5000, used: 0x248, limit: 0x1000 }));
        assert_eq!(slab.take(16, to(256)), None);
        assert_eq!(slab.retire(), None);
    }

    #[test]
    fn threads_never_share_a_byte() {
        let slab = ConstantSlab::new();
        slab.arm(0, 0x5000, SLAB_BYTES);
        let mut taken: Vec<u32> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..4)
                .map(|_| scope.spawn(|| (0..1000).map(|_| slab.take(200, to(256)).unwrap()).collect::<Vec<_>>()))
                .collect();
            workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
        });
        taken.sort_unstable();
        assert!(taken.iter().copied().eq((0..4000).map(|at| 256 * at)));
    }

    #[test]
    fn a_full_slab_refuses_and_counts_while_an_unarmed_one_only_refuses() {
        let _counts = COUNTS.lock().unwrap();
        let slab = ConstantSlab::new();
        let before = counted(OVERFLOW);
        assert_eq!(slab.take(256, to(256)), None);
        assert_eq!(counted(OVERFLOW), before);
        slab.arm(0, 0x5000, 0x400);
        assert_eq!(slab.take(0x300, to(256)), Some(0));
        assert_eq!(slab.take(0x101, to(256)), None);
        assert_eq!(counted(OVERFLOW), before + 1);
        assert_eq!(slab.take(u32::MAX, to(256)), None);
        assert_eq!(counted(OVERFLOW), before + 2);
        assert_eq!(slab.take(0x100, to(256)), Some(0x300));
        assert_eq!(slab.take(1, to(1)), None);
        assert_eq!(counted(OVERFLOW), before + 3);
    }

    #[test]
    fn nothing_is_taken_for_no_bytes_whatever_the_slab_holds() {
        let _counts = COUNTS.lock().unwrap();
        let slab = ConstantSlab::new();
        let before = counted(OVERFLOW);
        let refuses = |held: u64| {
            assert_eq!(slab.take(0, to(256)), None);
            assert_eq!(slab.packed.load(Ordering::Relaxed), held);
        };
        refuses(0);
        slab.arm(1, 0x5000, 0x400);
        refuses(slab.packed.load(Ordering::Relaxed));
        assert_eq!(slab.take(0x400, to(256)), Some(0));
        refuses(slab.packed.load(Ordering::Relaxed));
        assert_eq!(counted(OVERFLOW), before);
        assert_eq!(slab.take(16, |_| u64::MAX), None);
        assert_eq!(counted(OVERFLOW), before + 1);
        assert_eq!(slab.retire(), Some(Retired { base: 0x5000, used: 0x400, limit: 0x400 }));
    }

    #[test]
    fn a_flip_that_does_not_arm_again_leaves_the_next_buffer_to_the_title() {
        let _counts = COUNTS.lock().unwrap();
        let slab = ConstantSlab::new();
        let mut image = Image::new(18_874_368);
        image.after_flip(&slab);
        assert_eq!(slab.take(100, to(256)), Some(0));
        assert!(slab.retire().is_some());
        image.flip_to(BUFFERS[1]);
        assert_eq!(slab.take(100, to(256)), None);
        assert_eq!(slab.written_parts(BUFFERS[1], 0x900), [(BUFFERS[1], 0x900), (BUFFERS[1], 0)]);
        assert_eq!(slab.retire(), None);
        assert_eq!(image.state[HEAP] as u32, 0);
    }

    #[test]
    fn every_flip_reserves_the_bottom_of_the_new_buffer_and_starts_over() {
        let _counts = COUNTS.lock().unwrap();
        let slab = ConstantSlab::new();
        let mut image = Image::new(18_874_368);
        let before = counted(UNARMED);
        for flip in 0..4 {
            let buffer = BUFFERS[flip % 2];
            image.flip_to(buffer);
            image.after_flip(&slab);
            assert_eq!(image.state[HEAP], 18_874_368 << 32 | SLAB_BYTES as u64);
            assert_eq!(slab.take(100, to(256)), Some(0));
            assert_eq!(slab.take(100, to(256)), Some(256));
            assert_eq!(slab.retire(), Some(Retired { base: buffer, used: 356, limit: SLAB_BYTES }));
        }
        assert_eq!(counted(UNARMED), before);
    }

    #[test]
    fn a_small_heap_gives_at_most_a_quarter() {
        let _counts = COUNTS.lock().unwrap();
        let slab = ConstantSlab::new();
        let mut image = Image::new(0x10_0500);
        image.after_flip(&slab);
        assert_eq!(image.state[HEAP] as u32, 0x4_0100);
        assert_eq!(slab.retire().unwrap().limit, 0x4_0100);
    }

    #[test]
    fn a_buffer_already_in_use_or_unknown_stays_unarmed() {
        let _counts = COUNTS.lock().unwrap();
        let changes: [fn(&mut Image); 5] = [
            |image| image.state[HEAP] |= 64,
            |image| image.state[HEAP] = 0x100 << 32,
            |image| image.base[HEAP] = 0x1234_0000,
            |image| image.base[HEAP] = 0,
            |image| image.sizes[HEAP] = 0,
        ];
        for change in changes {
            let slab = ConstantSlab::new();
            let mut image = Image::new(18_874_368);
            change(&mut image);
            let (state, before) = (image.state[HEAP], counted(UNARMED));
            image.after_flip(&slab);
            assert_eq!(image.state[HEAP], state);
            assert_eq!(counted(UNARMED), before + 1);
            assert_eq!(slab.take(16, to(16)), None);
        }
    }

    #[test]
    fn a_flip_writes_the_whole_used_slab_whatever_the_job_wrote() {
        let slab = Some(Retired { base: 0x1000, used: 0x300, limit: 0x800 });
        let end = 0x2400;
        for start in [0x1000, 0x1800] {
            assert_eq!(flipped_parts(HEAP, 0x1000, slab, (start, end)), [(0x1000, 0x1300), (0x1800, end)]);
        }
        assert_eq!(flipped_parts(HEAP, 0x1000, slab, (0x2000, end)), [(0x1000, 0x1300), (0x2000, end)]);
        for heap in [2, HEAP] {
            assert_eq!(flipped_parts(heap, 0x9000, slab, (0x9000, 0x9100)), [(0x9000, 0x9000), (0x9000, 0x9100)]);
        }
        assert_eq!(flipped_parts(HEAP, 0x1000, None, (0x1000, end)), [(0x1000, 0x1000), (0x1000, end)]);
    }

    #[test]
    fn the_job_leaves_out_only_the_unused_tail_of_the_slab() {
        let slab = ConstantSlab::new();
        assert_eq!(slab.written_parts(0x1000, 0x900), [(0x1000, 0x900), (0x1000, 0)]);
        slab.arm(0, 0x1000, 0x800);
        slab.take(0x120, to(256)).unwrap();
        assert_eq!(slab.written_parts(0x1000, 0x900), [(0x1000, 0x120), (0x1800, 0x100)]);
        assert_eq!(slab.written_parts(0x1000, 0x700), [(0x1000, 0x700), (0x1000, 0)]);
        assert_eq!(slab.written_parts(0x3000, 0x900), [(0x3000, 0x900), (0x3000, 0)]);
    }
}
