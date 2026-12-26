//! Clean-room Rust surgical recompilation of the title's per-frame constant
//! ring allocator (target title 1.0.2.1):
//!
//! - `vic_ConstantRingBumpAllocFast` (`+0x4d9d9a0`, 69 B)
//! - `vic_ConstantRingIncPageUsers` (`+0x4d9f420`, 39 B)
//! - `vic_ConstantRingAllocGraphics` (`+0x4d9f3e0`, 30 B)
//! - `vic_ConstantRingAllocCompute` (`+0x4e32420`, 30 B)
//!
//! In the original binary, every per-draw constant buffer allocation traverses
//! five nested calls/thunks and executes a hardware 64-bit `div` instruction
//! to divide `(ptr - ring_base)` by the 256 KiB page size. Here the entire
//! fast path (optional 256-byte CBV alignment raise, top-down bump allocation,
//! and power-of-two shift page-refcount increment) is collapsed into one

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::{Relaxed, Release}};

use super::tally::{self, Tally};
use super::{FunctionTarget, RecompStatus};

// ---------------------------------------------------------------------------
// Image offsets & verified prologue signatures (target title 1.0.2.1).

pub const RING_BUMP_FAST_RVA: usize = 0x4d9_d9a0;
pub const RING_INC_USERS_RVA: usize = 0x4d9_f420;
pub const RING_ALLOC_GFX_RVA: usize = 0x4d9_f3e0;
pub const RING_ALLOC_CMP_RVA: usize = 0x4e3_2420;
pub const RING_RELEASE_PAGE_RVA: usize = 0x4da_9f50;
pub const SET_BOUND_SRV_ENC_RVA: usize = 0x4d9_dcb0;
pub const SET_BOUND_SRV_DIR_RVA: usize = 0x000_4430;
pub const SET_BOUND_CBV_DIR_RVA: usize = 0x000_6b10;

const RING_REFILL_GFX_RVA: usize = 0x000_49b0;
const RING_REFILL_CMP_RVA: usize = 0x003_1b90;
const RING_RETIRE_RVA: usize = 0x4d9_f4f0;
const CHECK_FLUSH_NEEDED_RVA: usize = 0x4e8_8f60;
const SUBMIT_AND_RELEASE_RING_RVA: usize = 0x005_6cb0;
const WAIT_GFX_FLUSH_RVA: usize = 0x003_7a50;

const RING_BASE_GLOBAL_RVA: usize = 0x75d_f1b8;
const RING_RECORDS_GLOBAL_RVA: usize = 0x75d_f1c0;
const RING_PAGE_SIZE_GLOBAL_RVA: usize = 0x75d_f1cc;

const GFX_RING_CTX_OFFSET: usize = 0x12780;
const CMP_RING_CTX_OFFSET: usize = 0x12300;
const BOUND_SRV_TABLE_OFF: usize = 0xe800;
const BOUND_CBV_TABLE_OFF: usize = 0xdb40;
const PAGE_RECORD_STRIDE: usize = 0x58;
const PAGE_RECORD_USERS_OFF: usize = 0x20;

pub(crate) const BUMP_FAST_PROLOGUE: &[u8] = &[
    0x4c, 0x8b, 0x91, 0x90, 0x00, 0x00, 0x00, 0x4c, 0x8b, 0x1d, 0x0a, 0x18,
    0x84, 0x02, 0x89, 0xd0, 0x44, 0x8b, 0x89, 0x98, 0x00, 0x00, 0x00, 0x41,
];

pub(crate) const INC_USERS_PROLOGUE: &[u8] = &[
    0x48, 0x89, 0xc8, 0x48, 0x2b, 0x05, 0x8e, 0xfd, 0x83, 0x02, 0x8b, 0x0d,
    0x9c, 0xfd, 0x83, 0x02, 0x31, 0xd2, 0x48, 0xf7, 0xf1, 0x48, 0x8b, 0x0d,
];

pub(crate) const ALLOC_GFX_PROLOGUE: &[u8] = &[
    0x56, 0x48, 0x83, 0xec, 0x20, 0xe8, 0x16, 0x00, 0x00, 0x00, 0x48, 0x89,
    0xc1, 0x48, 0x89, 0xc6, 0xe8, 0x2b, 0x00, 0x00, 0x00, 0x48, 0x89, 0xf0,
];

pub(crate) const ALLOC_CMP_PROLOGUE: &[u8] = &[
    0x56, 0x48, 0x83, 0xec, 0x20, 0xe8, 0x16, 0x00, 0x00, 0x00, 0x48, 0x89,
    0xc1, 0x48, 0x89, 0xc6, 0xe8, 0xeb, 0xcf, 0xf6, 0xff, 0x48, 0x89, 0xf0,
];

pub(crate) const RELEASE_PAGE_PROLOGUE: &[u8] = &[
    0x48, 0x89, 0xd0, 0x48, 0x2b, 0x05, 0x5e, 0x52, 0x83, 0x02, 0x44, 0x8b,
    0x05, 0x6b, 0x52, 0x83, 0x02, 0x31, 0xd2, 0x49, 0xf7, 0xf0, 0x89, 0xc0,
];

pub(crate) const SET_BOUND_SRV_ENC_PROLOGUE: &[u8] = &[
    0x0f, 0xb7, 0xd2, 0x41, 0xb1, 0x01, 0xc1, 0xea, 0x02, 0xe9, 0x72, 0x67,
    0x26, 0xfb,
];

pub(crate) const SET_BOUND_SRV_DIR_PROLOGUE: &[u8] = &[
    0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89,
    0xd7, 0x48, 0x8b, 0x94, 0xd1, 0x00, 0xe8, 0x00, 0x00, 0x4c, 0x89, 0xc6,
];

pub(crate) const SET_BOUND_CBV_DIR_PROLOGUE: &[u8] = &[
    0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89,
    0xd7, 0x48, 0x8b, 0x94, 0xd1, 0x40, 0xdb, 0x00, 0x00, 0x4c, 0x89, 0xc6,
];

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
static OWNS_ALLOCATORS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static MIN_ALIGN: AtomicU32 = AtomicU32::new(1);
pub(crate) const UPLOAD_TAIL_BYTES: u32 = 16;

struct RingTails {
    base: u64,
    page_bytes: usize,
    page_shift: Option<u32>,
    ends: Box<[AtomicU32]>,
    pages: Box<[RingPage]>,
}

#[repr(C, align(64))]
struct RingPage {
    generation: AtomicU64,
    descriptors: AtomicU64,
    first_written: OwnLine<AtomicU32>,
}

#[repr(align(64))]
struct OwnLine<T>(T);

const FIRST_GENERATION: u64 = 1 << 32;

impl RingTails {
    const EMPTY: u32 = u32::MAX;

    fn new(base: u64, pages: u32, page_bytes: u32) -> Option<Self> {
        if page_bytes == 0 || page_bytes % 16 != 0 || page_bytes >= (u32::MAX >> 4) {
            return None;
        }
        let page_bytes = page_bytes as usize;
        let cells = (pages as usize).checked_mul(page_bytes / 16)?;
        Some(Self {
            base,
            page_bytes,
            page_shift: page_bytes.is_power_of_two().then(|| page_bytes.trailing_zeros()),
            ends: (0..cells).map(|_| AtomicU32::new(Self::EMPTY)).collect(),
            pages: (0..pages).map(|_| RingPage {
                generation: AtomicU64::new(0),
                descriptors: AtomicU64::new(0),
                first_written: OwnLine(AtomicU32::new(Self::EMPTY)),
            }).collect(),
        })
    }

    #[inline]
    fn page(&self, address: u64) -> Option<(&RingPage, usize, usize)> {
        let offset = usize::try_from(address.checked_sub(self.base)?).ok()?;
        let (index, within) = match self.page_shift {
            Some(shift) => (offset >> shift, offset & (self.page_bytes - 1)),
            None => (offset / self.page_bytes, offset % self.page_bytes),
        };
        Some((self.pages.get(index)?, (offset - within) >> 4, within))
    }

    fn reset_page(&self, address: u64) {
        if let Some((page, start, 0)) = self.page(address) {
            let count = self.page_bytes / 16;
            let generation = page.generation.swap(0, std::sync::atomic::Ordering::AcqRel);
            let head = page.descriptors.swap(u64::MAX, std::sync::atomic::Ordering::AcqRel);
            retire_descriptors(if head == u64::MAX { 0 } else { head }, generation != 0);
            let first = page.first_written.0.swap(Self::EMPTY, Relaxed) as usize;
            if first < count {
                for end in &self.ends[start + first..start + count] {
                    end.store(Self::EMPTY, Relaxed);
                }
            }
        }
    }

    fn descriptor_page(&self, address: u64, bytes: u64) -> Option<&RingPage> {
        let (page, _, offset) = self.page(address)?;
        let bytes = usize::try_from(bytes).ok()?;
        (bytes != 0 && offset.checked_add(bytes)? <= self.page_bytes).then_some(page)
    }

    fn publish(&self, address: u64, bytes: u32) {
        if let Some((page, cell, start)) = self.page(address) {
            let end = start + bytes as usize;
            if end + UPLOAD_TAIL_BYTES as usize <= self.page_bytes {
                if page.generation.load(Relaxed) == 0 {
                    static NEXT: AtomicU64 = AtomicU64::new(FIRST_GENERATION);
                    let Ok(next) = NEXT.fetch_update(Relaxed, Relaxed, |next| next.checked_add(1)) else { return };
                    page.descriptors.store(0, Relaxed);
                    page.generation.store(next, Release);
                }
                self.ends[cell + end / 16].store((start as u32) << 4 | (end % 16) as u32, Release);
                page.first_written.0.store((end / 16) as u32, Relaxed);
            }
        }
    }

    #[inline]
    fn tail_generation(&self, address: u64, bytes: u32) -> Option<u64> {
        use std::sync::atomic::Ordering::Acquire;
        let (page, cell, start) = self.page(address)?;
        let end = start as u64 + u64::from(bytes);
        if bytes == 0 || end + u64::from(UPLOAD_TAIL_BYTES) > self.page_bytes as u64 {
            return None;
        }
        let generation = page.generation.load(Acquire);
        if generation == 0 {
            return None;
        }
        let end = end as usize;
        let allocation = self.ends.get(cell + end / 16)?.load(Acquire);
        (allocation != Self::EMPTY && (allocation & 15) == (end % 16) as u32
            && (allocation >> 4) <= start as u32 && page.generation.load(Acquire) == generation)
            .then_some(generation)
    }

    #[inline]
    fn stands(&self, address: u64, generation: u64) -> bool {
        self.page(address).is_some_and(|(page, ..)| page.generation.load(std::sync::atomic::Ordering::Acquire) == generation)
    }
}

#[cfg(not(test))]
static TAILS: std::sync::atomic::AtomicPtr<RingTails> = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

#[cfg(not(test))]
pub(crate) unsafe fn set_tail_arena(base: u64, pages: u32, page_bytes: u32) {
    let new = RingTails::new(base, pages, page_bytes).filter(|_| pages != 0)
        .map_or(std::ptr::null_mut(), |arena| Box::into_raw(Box::new(arena)));
    let old = TAILS.swap(new, std::sync::atomic::Ordering::AcqRel);
    if !old.is_null() {
        let mut retired = unsafe { Box::from_raw(old) };
        for page in &mut retired.pages {
            let head = *page.descriptors.get_mut();
            retire_descriptors(if head == u64::MAX { 0 } else { head }, page.generation.load(Relaxed) != 0);
        }
    }
}

#[cfg(not(test))]
#[inline]
fn tails() -> Option<&'static RingTails> {
    unsafe { TAILS.load(std::sync::atomic::Ordering::Acquire).as_ref() }
}

#[cfg(test)]
thread_local! {
    static TEST_TAILS: std::cell::Cell<Option<&'static RingTails>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn tails() -> Option<&'static RingTails> {
    TEST_TAILS.get()
}

#[cfg(test)]
pub(crate) fn test_tail_arena(base: u64, pages: u32, page_bytes: u32) {
    TEST_TAILS.set(Some(Box::leak(Box::new(RingTails::new(base, pages, page_bytes).unwrap()))));
}

static RETIRE_DESCRIPTORS: std::sync::OnceLock<fn(u64)> = std::sync::OnceLock::new();

pub(crate) fn on_descriptor_retirement(retire: fn(u64)) {
    let _ = RETIRE_DESCRIPTORS.set(retire);
}

pub(crate) fn retire_descriptors(head: u64, certified: bool) {
    if (head != 0 || certified) && let Some(retire) = RETIRE_DESCRIPTORS.get() {
        retire(head);
    }
}

pub(crate) fn with_descriptor_chain(address: u64, bytes: u64, publish: &mut dyn FnMut(&AtomicU64, &AtomicU64)) -> bool {
    let Some(page) = tails().and_then(|arena| arena.descriptor_page(address, bytes)) else { return false };
    publish(&page.descriptors, &page.generation);
    true
}

pub(crate) fn forget_page(base: u64) {
    if let Some(arena) = tails() {
        arena.reset_page(base);
    }
}

#[inline]
pub(crate) fn tail_generation(address: u64, bytes: u32) -> Option<u64> {
    tails()?.tail_generation(address, bytes)
}

#[inline]
pub(crate) fn certifies(generation: u64) -> bool {
    generation >= FIRST_GENERATION
}

#[inline]
pub(crate) fn stands([first, second]: [Option<u64>; 2], generation: u64) -> bool {
    let Some(arena) = tails() else { return false };
    first.is_some_and(|cpu| arena.stands(cpu, generation)) || second.is_some_and(|cpu| arena.stands(cpu, generation))
}

pub(crate) fn holds_start(address: u64) -> bool {
    tails().is_some_and(|arena| arena.page(address).is_some())
}

pub(crate) fn holds_page(address: u64, bytes: u64) -> bool {
    tails().is_some_and(|arena| arena.descriptor_page(address, bytes).is_some())
}

pub(crate) fn ring_stats() -> (u64, u64, u64) {
    (tally::total(Tally::RingFast), tally::total(Tally::RingSlow), tally::total(Tally::RingUsers))
}

// ---------------------------------------------------------------------------
// Pure inlined core operations (exact bit-for-bit semantics of the title).

/// Top-down aligned bump allocation inside a context's current ring page
/// (`ctx + 0x90`: cursor, `ctx + 0x98`: bytes left).
///
/// Exact arithmetic equivalence to `vic_ConstantRingBumpAllocFast`:
/// `next = ((cursor - (size + ring_base)) & !(align - 1)) + ring_base`.
///
/// # Safety
/// `ctx_ring` must be valid for reads/writes at `+0x90` (`u64`) and `+0x98` (`u32`).
#[inline(always)]
pub(crate) unsafe fn bump_alloc_fast_inner(ctx_ring: *mut u8, size: u32, align: u32, ring_base: u64) -> *mut u8 {
    // SAFETY: delegated to caller.
    unsafe {
        let cursor = *(ctx_ring.add(0x90) as *const u64);
        let left = *(ctx_ring.add(0x98) as *const u32);
        let mask = align.wrapping_sub(1) as u64;
        let rel = cursor.wrapping_sub((size as u64).wrapping_add(ring_base));
        let next = (rel & !mask).wrapping_add(ring_base);
        let consumed = (cursor as u32).wrapping_sub(next as u32);
        if left < consumed {
            return std::ptr::null_mut();
        }
        *(ctx_ring.add(0x90) as *mut u64) = next;
        *(ctx_ring.add(0x98) as *mut u32) = left - consumed;
        next as *mut u8
    }
}

#[inline(always)]
pub(crate) unsafe fn bump_upload(ctx: *mut u8, size: u32, align: u32, base: u64) -> *mut u8 {
    let Some(room) = size.checked_add(UPLOAD_TAIL_BYTES) else { return std::ptr::null_mut() };
    let ptr = unsafe { bump_alloc_fast_inner(ctx, room, align, base) };
    if !ptr.is_null() {
        unsafe { clear_tail(ptr, size) };
        if let Some(arena) = tails().filter(|arena| arena.base == base) {
            arena.publish(ptr as u64, size);
        }
    }
    ptr
}

#[inline(always)]
pub(crate) unsafe fn clear_tail(ptr: *mut u8, size: u32) {
    unsafe { ptr.add(size as usize).cast::<[u8; UPLOAD_TAIL_BYTES as usize]>().write([0; UPLOAD_TAIL_BYTES as usize]) };
}

pub(crate) type RingRefillFn = unsafe extern "win64" fn(u64, *mut u64, *mut u64) -> u64;
pub(crate) type RingRetireFn = unsafe extern "win64" fn(u64, u64);

#[cold]
#[inline(never)]
pub(crate) unsafe fn refill_upload(
    ctx: *mut u8, size: u32, align: u32, ring_base: u64, ctx_delta: usize,
    refill: RingRefillFn, retire: RingRetireFn,
) -> *mut u8 {
    unsafe {
        let owner = ctx.wrapping_sub(ctx_delta) as u64;
        let current = ctx.add(0x88).cast::<u64>();
        let old = current.read();
        let (mut page, mut available) = (0, 0);
        let next = refill(owner, &mut page, &mut available);
        if next == 0 {
            return std::ptr::null_mut();
        }
        forget_page(page);
        current.write(next);
        ctx.add(0x90).cast::<u64>().write(page + available);
        ctx.add(0x98).cast::<u32>().write(available as u32);
        let ptr = bump_upload(ctx, size, align, ring_base);
        if old != 0 {
            retire(owner, old);
        }
        ptr
    }
}

/// Increments the page-user count for `ptr` inside the constant ring, replacing
/// the title's 64-bit `div` with a single-cycle shift whenever `page_size` is
/// a power of two (always true for 256 KiB pages).
///
/// # Safety
/// `ptr` must lie within the ring backed by `records_base` with stride `0x58`.
#[inline(always)]
pub(crate) unsafe fn inc_page_users_inner(ptr: *mut u8, ring_base: u64, page_size: u32, records_base: usize) {
    let offset = (ptr as u64).wrapping_sub(ring_base);
    let page_idx = if page_size.is_power_of_two() {
        (offset >> page_size.trailing_zeros()) as u32 as usize
    } else {
        (offset / u64::from(page_size)) as u32 as usize
    };
    // SAFETY: verified against `FUN_144d9f420` (`records + idx * 0x58 + 0x20`).
    unsafe {
        let counter = (records_base + page_idx * PAGE_RECORD_STRIDE + PAGE_RECORD_USERS_OFF) as *mut u32;
        *counter = (*counter).wrapping_add(1);
    }
}

const CONSTANT_ALIGNMENT: u32 = 0x100;

#[inline(always)]
pub(crate) unsafe fn upload_constants(take: SlowAllocFn, context: *mut u8, data: *const u8, bytes: usize) -> *mut u8 {
    let Ok(asked) = u32::try_from(bytes) else { return std::ptr::null_mut() };
    let Some(owned) = asked.checked_next_multiple_of(16) else { return std::ptr::null_mut() };
    unsafe {
        let taken = take_upload(take, context, owned, CONSTANT_ALIGNMENT);
        if !taken.is_null() {
            if bytes != 0 {
                std::ptr::copy(data, taken, bytes);
            }
            std::ptr::write_bytes(taken.add(bytes), 0, (owned - asked) as usize);
        }
        taken
    }
}

type SlowAllocFn = unsafe extern "win64" fn(*mut u8, u32, u32) -> *mut u8;

#[inline]
pub(crate) unsafe fn take_upload(take: SlowAllocFn, ctx: *mut u8, bytes: u32, align: u32) -> *mut u8 {
    if OWNS_ALLOCATORS.load(Relaxed) {
        return unsafe { take(ctx, bytes, align) };
    }
    let Some(room) = bytes.checked_add(UPLOAD_TAIL_BYTES) else { return std::ptr::null_mut() };
    let ptr = unsafe { take(ctx, room, align) };
    if !ptr.is_null() {
        unsafe { clear_tail(ptr, bytes) };
        if let Some(arena) = tails() {
            arena.publish(ptr as u64, bytes);
        }
    }
    ptr
}

#[inline(always)]
unsafe fn ring_alloc_entry(base_ctx: *mut u8, size: u32, align: u32, ctx_offset: usize, refill_rva: usize) -> *mut u8 {
    if size > u32::MAX - UPLOAD_TAIL_BYTES {
        return std::ptr::null_mut();
    }
    let base = IMAGE_BASE.load(Relaxed);
    let eff_align = align.max(MIN_ALIGN.load(Relaxed));
    unsafe {
        let ring_base = *((base + RING_BASE_GLOBAL_RVA) as *const u64);
        let ctx_ring = base_ctx.add(ctx_offset);
        let fast = bump_upload(ctx_ring, size, eff_align, ring_base);
        let slow = fast.is_null();
        let ptr = if slow {
            let refill = std::mem::transmute::<usize, RingRefillFn>(base + refill_rva);
            let retire = std::mem::transmute::<usize, RingRetireFn>(base + RING_RETIRE_RVA);
            refill_upload(ctx_ring, size, eff_align, ring_base, ctx_offset, refill, retire)
        } else {
            fast
        };
        if !ptr.is_null() {
            let page_size = *((base + RING_PAGE_SIZE_GLOBAL_RVA) as *const u32);
            let records_base = *((base + RING_RECORDS_GLOBAL_RVA) as *const usize);
            inc_page_users_inner(ptr, ring_base, page_size, records_base);
            tally::add(Tally::RingUsers);
        }
        tally::add(if slow { Tally::RingSlow } else { Tally::RingFast });
        ptr
    }
}

// ---------------------------------------------------------------------------
// Exported Win64 ABI replacements.

/// Replacement for `vic_ConstantRingBumpAllocFast` (`+0x4d9d9a0`).
unsafe extern "win64" fn recomp_ring_bump_fast(ctx_ring: *mut u8, size: u32, align: u32) -> *mut u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: `IMAGE_BASE` is set before detours are installed.
    unsafe {
        let ring_base = *((base + RING_BASE_GLOBAL_RVA) as *const u64);
        bump_upload(ctx_ring, size, align, ring_base)
    }
}

/// Replacement for `vic_ConstantRingIncPageUsers` (`+0x4d9f420`).
unsafe extern "win64" fn recomp_ring_inc_users(ptr: *mut u8) {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: `IMAGE_BASE` is set before detours are installed.
    unsafe {
        let ring_base = *((base + RING_BASE_GLOBAL_RVA) as *const u64);
        let page_size = *((base + RING_PAGE_SIZE_GLOBAL_RVA) as *const u32);
        let records_base = *((base + RING_RECORDS_GLOBAL_RVA) as *const usize);
        inc_page_users_inner(ptr, ring_base, page_size, records_base);
        tally::add(Tally::RingUsers);
    }
}

/// Replacement for `vic_ConstantRingAllocGraphics` (`+0x4d9f3e0`).
unsafe extern "win64" fn recomp_ring_alloc_gfx(base_ctx: *mut u8, size: u32, align: u32) -> *mut u8 {
    // SAFETY: verified against `+0x4d9f3e0` -> `+0x4d9f400` -> `+0x4d9f410` -> `+0x4d9f450`.
    unsafe { ring_alloc_entry(base_ctx, size, align, GFX_RING_CTX_OFFSET, RING_REFILL_GFX_RVA) }
}

/// Decrements the page-user count for `ptr` inside the constant ring
/// (`MEM_ReleaseConstantRingPageForPtr` `+0x4da9f50` + `MEM_DecConstantRingPageUsers`
/// `+0x4da9f80`), replacing the title's 64-bit hardware `DIV` with a shift when
/// `page_size` is a power of two. Returns `1` iff the page's user count reached
/// zero (and appends the page record to the context's retired list), else `0`.
///
/// # Safety
/// `ctx` and `ptr` must match the contract of `MEM_ReleaseConstantRingPageForPtr`.
#[inline(always)]
pub(crate) unsafe fn release_page_users_inner(
    ctx: *mut u8,
    ptr: *mut u8,
    ring_base: u64,
    page_size: u32,
    records_base: usize,
) -> u8 {
    let offset = (ptr as u64).wrapping_sub(ring_base);
    let page_idx = if page_size.is_power_of_two() {
        (offset >> page_size.trailing_zeros()) as u32 as usize
    } else {
        (offset / u64::from(page_size)) as u32 as usize
    };
    // SAFETY: verified against `+0x4da9f50` and `+0x4da9f80`.
    unsafe {
        let record = (records_base + page_idx * PAGE_RECORD_STRIDE) as *mut u8;
        let counter = record.add(PAGE_RECORD_USERS_OFF) as *mut u32;
        let next = (*counter).wrapping_sub(1);
        *counter = next;
        if next == 0 {
            *(record.add(0x40) as *mut u64) = 0;
            let tail_slot = ctx.add(0x12200) as *mut *mut *mut u8;
            let tail = *tail_slot;
            *tail = record;
            *tail_slot = record.add(0x38) as *mut *mut u8;
            let count_slot = ctx.add(0x12208) as *mut u32;
            *count_slot = (*count_slot).wrapping_add(1);
            1
        } else {
            0
        }
    }
}

#[cold]
#[inline(never)]
unsafe fn maybe_flush_retired_ring_pages(ctx: *mut u8, base: usize) {
    // SAFETY: mirrors `+0x0004462..+0x00044bf` and `+0x0006b42..+0x0006b9f`.
    unsafe {
        let sync_ptr = *(ctx.add(0x12198) as *const *const u32);
        if (*sync_ptr & 0x0c00_0000) != 0 {
            return;
        }
        let check: unsafe extern "win64" fn(*mut u8) -> u8 =
            std::mem::transmute(base + CHECK_FLUSH_NEEDED_RVA);
        if check(ctx) == 0 {
            return;
        }
        let sync_ptr = *(ctx.add(0x12198) as *const *mut u32);
        let sync_word = &*(sync_ptr as *const AtomicU32);
        let wait_fn: unsafe extern "win64" fn(*mut u32, u8, u8) =
            std::mem::transmute(base + WAIT_GFX_FLUSH_RVA);
        while (sync_word.load(std::sync::atomic::Ordering::Acquire) & 0x0e00_0000) != 0x0200_0000 {
            wait_fn(sync_ptr, 0, 1);
        }
        let submit: unsafe extern "win64" fn(*mut u8) =
            std::mem::transmute(base + SUBMIT_AND_RELEASE_RING_RVA);
        submit(ctx);
    }
}

#[inline(always)]
unsafe fn set_bound_ring_ptr_inner(
    ctx: *mut u8,
    slot: usize,
    new_ptr: *mut u8,
    allow_flush: u8,
    table_off: usize,
) {
    // SAFETY: verified against `+0x0004430` (`+0xe800`) and `+0x0006b10` (`+0xdb40`).
    unsafe {
        let entry = (ctx.add(table_off) as *mut *mut u8).add(slot);
        let old_ptr = *entry;
        if !old_ptr.is_null() {
            let base = IMAGE_BASE.load(Relaxed);
            let ring_base = *((base + RING_BASE_GLOBAL_RVA) as *const u64);
            let page_size = *((base + RING_PAGE_SIZE_GLOBAL_RVA) as *const u32);
            let records_base = *((base + RING_RECORDS_GLOBAL_RVA) as *const usize);
            let freed = release_page_users_inner(ctx, old_ptr, ring_base, page_size, records_base);
            if (freed & allow_flush) == 1 {
                maybe_flush_retired_ring_pages(ctx, base);
            }
        }
        *entry = new_ptr;
    }
}

/// Replacement for `vic_ConstantRingAllocCompute` (`+0x4e32420`).
unsafe extern "win64" fn recomp_ring_alloc_cmp(base_ctx: *mut u8, size: u32, align: u32) -> *mut u8 {
    // SAFETY: verified against `+0x4e32420` -> `+0x4e32440` -> `+0x4e32450` -> `+0x4e32460`.
    unsafe { ring_alloc_entry(base_ctx, size, align, CMP_RING_CTX_OFFSET, RING_REFILL_CMP_RVA) }
}

/// Replacement for `MEM_ReleaseConstantRingPageForPtr` (`+0x4da9f50`).
unsafe extern "win64" fn recomp_ring_release_page(ctx: *mut u8, ptr: *mut u8) -> u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: `IMAGE_BASE` is set before detours are installed.
    unsafe {
        let ring_base = *((base + RING_BASE_GLOBAL_RVA) as *const u64);
        let page_size = *((base + RING_PAGE_SIZE_GLOBAL_RVA) as *const u32);
        let records_base = *((base + RING_RECORDS_GLOBAL_RVA) as *const usize);
        release_page_users_inner(ctx, ptr, ring_base, page_size, records_base)
    }
}

/// Replacement for `GFX_SetBoundSrvRingPtrEncoded` (`+0x4d9dcb0`, 1,668 xrefs).
unsafe extern "win64" fn recomp_set_bound_srv_enc(ctx: *mut u8, encoded_slot: u16, new_ptr: *mut u8) {
    // SAFETY: verified against `+0x4d9dcb0` (`(slot & 0xffff) >> 2`, `allow_flush = 1`).
    unsafe { set_bound_ring_ptr_inner(ctx, usize::from(encoded_slot >> 2), new_ptr, 1, BOUND_SRV_TABLE_OFF) }
}

/// Replacement for `GFX_SetBoundSrvRingPtrDirect` (`+0x0004430`).
unsafe extern "win64" fn recomp_set_bound_srv_dir(ctx: *mut u8, slot: usize, new_ptr: *mut u8, allow_flush: u8) {
    // SAFETY: verified against `+0x0004430`.
    unsafe { set_bound_ring_ptr_inner(ctx, slot, new_ptr, allow_flush, BOUND_SRV_TABLE_OFF) }
}

/// Replacement for `GFX_SetBoundCbvRingPtrDirect` (`+0x0006b10`).
unsafe extern "win64" fn recomp_set_bound_cbv_dir(ctx: *mut u8, slot: usize, new_ptr: *mut u8, allow_flush: u8) {
    // SAFETY: verified against `+0x0006b10`.
    unsafe { set_bound_ring_ptr_inner(ctx, slot, new_ptr, allow_flush, BOUND_CBV_TABLE_OFF) }
}

type BumpFn = unsafe extern "win64" fn(*mut u8, u32, u32) -> *mut u8;
type IncFn = unsafe extern "win64" fn(*mut u8);

unsafe fn ring_globals(base: usize) -> (u64, u32, usize) {
    unsafe {
        (
            *((base + RING_BASE_GLOBAL_RVA) as *const u64),
            *((base + RING_PAGE_SIZE_GLOBAL_RVA) as *const u32),
            *((base + RING_RECORDS_GLOBAL_RVA) as *const usize),
        )
    }
}

fn users_counter(ptr: usize, ring_base: u64, page_size: u32, records_base: usize) -> usize {
    let offset = (ptr as u64).wrapping_sub(ring_base);
    let page_idx = if page_size.is_power_of_two() {
        (offset >> page_size.trailing_zeros()) as u32 as usize
    } else {
        (offset / u64::from(page_size.max(1))) as u32 as usize
    };
    records_base + page_idx * PAGE_RECORD_STRIDE + PAGE_RECORD_USERS_OFF
}

unsafe fn shadow_bump(ctx_ring: *mut u8, size: u32, align: u32, ring_base: u64) -> ([u8; 0xa0], usize) {
    let mut shadow = [0u8; 0xa0];
    unsafe {
        std::ptr::copy_nonoverlapping(ctx_ring.add(0x90), shadow.as_mut_ptr().add(0x90), 0x10);
        let got = bump_alloc_fast_inner(shadow.as_mut_ptr(), size, align, ring_base);
        (shadow, got as usize)
    }
}

unsafe fn ring_fields(ctx_ring: *const u8, shadow: &[u8; 0xa0]) -> [(usize, u64, u64); 2] {
    let rd64 = |b: *const u8| unsafe { (b.add(0x90) as *const u64).read_unaligned() };
    let rd32 = |b: *const u8| unsafe { u64::from((b.add(0x98) as *const u32).read_unaligned()) };
    [(0x90, rd64(ctx_ring), rd64(shadow.as_ptr())), (0x98, rd32(ctx_ring), rd32(shadow.as_ptr()))]
}

pub(crate) unsafe fn check_bump_fast(ctx_ring: *mut u8, size: u32, align: u32, base: usize, original: usize) -> *mut u8 {
    unsafe {
        let (ring_base, _, _) = ring_globals(base);
        let (shadow, got) = shadow_bump(ctx_ring, size, align, ring_base);
        let f: BumpFn = std::mem::transmute(original);
        let ret = f(ctx_ring, size, align);
        let [cursor, left] = ring_fields(ctx_ring, &shadow);
        super::check::fields(super::check::BUMP_FAST, &[cursor, left, (super::check::RETURN, ret as u64, got as u64)]);
        ret
    }
}

pub(crate) unsafe fn check_inc_users(ptr: *mut u8, base: usize, original: usize) {
    unsafe {
        let (ring_base, page_size, records_base) = ring_globals(base);
        let counter = users_counter(ptr as usize, ring_base, page_size, records_base) as *const u32;
        let before = counter.read_volatile();
        let f: IncFn = std::mem::transmute(original);
        f(ptr);
        let after = counter.read_volatile();
        let grew = after.wrapping_sub(before) >= 1 && after.wrapping_sub(before) < 0x8000_0000;
        let want = if grew { u64::from(after) } else { u64::from(before.wrapping_add(1)) };
        super::check::fields(
            super::check::INC_USERS,
            &[((counter as usize).wrapping_sub(records_base), want, u64::from(after))],
        );
    }
}

pub(crate) unsafe fn check_alloc(
    site: usize,
    base_ctx: *mut u8,
    size: u32,
    align: u32,
    gfx: bool,
    base: usize,
    original: usize,
) -> *mut u8 {
    unsafe {
        let ctx_ring = base_ctx.wrapping_add(if gfx { GFX_RING_CTX_OFFSET } else { CMP_RING_CTX_OFFSET });
        let (ring_base, page_size, records_base) = ring_globals(base);
        let (shadow, got) = shadow_bump(ctx_ring, size, align, ring_base);
        let counter = (got != 0).then(|| users_counter(got, ring_base, page_size, records_base) as *const u32);
        let before = counter.map(|c| c.read_volatile());
        let f: BumpFn = std::mem::transmute(original);
        let ret = f(base_ctx, size, align);
        match (counter, before) {
            (Some(c), Some(before)) => {
                let after = c.read_volatile();
                let grew = after.wrapping_sub(before).wrapping_sub(1) < 0x8000_0000;
                let [cursor, left] = ring_fields(ctx_ring, &shadow);
                super::check::fields(
                    site,
                    &[
                        cursor,
                        left,
                        (super::check::RETURN, ret as u64, got as u64),
                        ((c as usize).wrapping_sub(records_base), u64::from(grew), 1),
                    ],
                );
            }
            _ => super::check::unverified(site),
        }
        ret
    }
}

// ---------------------------------------------------------------------------
// Installer.

#[cfg(windows)]
fn targets() -> [FunctionTarget; 8] {
    [
        FunctionTarget {
            name: "vic_ConstantRingBumpAllocFast",
            offset: RING_BUMP_FAST_RVA,
            prologue: BUMP_FAST_PROLOGUE,
            replacement: recomp_ring_bump_fast as *const () as usize,
        },
        FunctionTarget {
            name: "vic_ConstantRingIncPageUsers",
            offset: RING_INC_USERS_RVA,
            prologue: INC_USERS_PROLOGUE,
            replacement: recomp_ring_inc_users as *const () as usize,
        },
        FunctionTarget {
            name: "vic_ConstantRingAllocGraphics",
            offset: RING_ALLOC_GFX_RVA,
            prologue: ALLOC_GFX_PROLOGUE,
            replacement: recomp_ring_alloc_gfx as *const () as usize,
        },
        FunctionTarget {
            name: "vic_ConstantRingAllocCompute",
            offset: RING_ALLOC_CMP_RVA,
            prologue: ALLOC_CMP_PROLOGUE,
            replacement: recomp_ring_alloc_cmp as *const () as usize,
        },
        FunctionTarget {
            name: "MEM_ReleaseConstantRingPageForPtr",
            offset: RING_RELEASE_PAGE_RVA,
            prologue: RELEASE_PAGE_PROLOGUE,
            replacement: recomp_ring_release_page as *const () as usize,
        },
        FunctionTarget {
            name: "GFX_SetBoundSrvRingPtrEncoded",
            offset: SET_BOUND_SRV_ENC_RVA,
            prologue: SET_BOUND_SRV_ENC_PROLOGUE,
            replacement: recomp_set_bound_srv_enc as *const () as usize,
        },
        FunctionTarget {
            name: "GFX_SetBoundSrvRingPtrDirect",
            offset: SET_BOUND_SRV_DIR_RVA,
            prologue: SET_BOUND_SRV_DIR_PROLOGUE,
            replacement: recomp_set_bound_srv_dir as *const () as usize,
        },
        FunctionTarget {
            name: "GFX_SetBoundCbvRingPtrDirect",
            offset: SET_BOUND_CBV_DIR_RVA,
            prologue: SET_BOUND_CBV_DIR_PROLOGUE,
            replacement: recomp_set_bound_cbv_dir as *const () as usize,
        },
    ]
}

#[cfg(windows)]
pub(crate) unsafe fn install_baked(base: usize, size: usize, pool: &mut super::DetourPool) -> Result<(), &'static str> {
    let targets = targets();
    let allocations = targets.iter().filter(|target| {
        matches!(target.offset, RING_BUMP_FAST_RVA | RING_ALLOC_GFX_RVA | RING_ALLOC_CMP_RVA)
    });
    for target in allocations.clone() {
        if unsafe { super::verify_target(base, size, target) } != RecompStatus::Done {
            return Err("constant ring allocation entry did not match the supported image");
        }
    }
    IMAGE_BASE.store(base, Release);
    for target in allocations {
        if unsafe { super::install_detour(base, size, pool, target) } != RecompStatus::Done {
            return Err("constant ring allocation detour failed");
        }
    }
    OWNS_ALLOCATORS.store(true, Release);
    Ok(())
}

#[cfg(windows)]
pub(crate) unsafe fn install(
    base: usize,
    size: usize,
    cbv_min_align: u32,
    pool: &mut super::DetourPool,
) -> (usize, bool) {
    IMAGE_BASE.store(base, Release);
    MIN_ALIGN.store(cbv_min_align.max(1), Release);

    let targets = targets();

    let mut replaced = 0usize;
    let mut gfx_ok = false;
    let mut cmp_ok = false;

    for target in &targets {
        // SAFETY: delegated to caller.
        let status = unsafe { super::install_detour(base, size, pool, target) };
        if status == RecompStatus::Done {
            replaced += 1;
            if target.offset == RING_ALLOC_GFX_RVA {
                gfx_ok = true;
            }
            if target.offset == RING_ALLOC_CMP_RVA {
                cmp_ok = true;
            }
            tracing::info!(func = target.name, offset = format_args!("{:#x}", target.offset), "surgical recomp [ring]: replaced");
        } else {
            tracing::warn!(func = target.name, ?status, "surgical recomp [ring]: target left untouched");
        }
    }

    OWNS_ALLOCATORS.store(gfx_ok && cmp_ok, Release);
    (replaced, gfx_ok && cmp_ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact reference model translating the x86-64 instructions of
    /// `vic_ConstantRingBumpAllocFast` verbatim for differential testing.
    fn reference_bump(cursor: u64, left: u32, size: u32, align: u32, ring_base: u64) -> (u64, u64, u32) {
        let r8 = align.wrapping_sub(1) as u64;
        let rax = (size as u64).wrapping_add(ring_base);
        let rdx = cursor.wrapping_sub(rax);
        let next = (!r8 & rdx).wrapping_add(ring_base);
        let consumed = (cursor as u32).wrapping_sub(next as u32);
        let (new_left, borrow) = left.overflowing_sub(consumed);
        if borrow {
            (0, cursor, left)
        } else {
            (next, next, new_left)
        }
    }

    #[test]
    fn bump_alloc_matches_title_instructions_bit_for_bit() {
        let ring_base = 0x34e1_0000u64;
        let page_size = 0x40000u32;
        let mut ctx = vec![0u8; 0x100];
        let mut cursor = ring_base + u64::from(page_size);
        let mut left = page_size;
        unsafe {
            *(ctx.as_mut_ptr().add(0x90) as *mut u64) = cursor;
            *(ctx.as_mut_ptr().add(0x98) as *mut u32) = left;
        }

        for &(size, align) in &[
            (16u32, 16u32),
            (48, 256),
            (1, 256),
            (128, 16),
            (4096, 256),
            (65536, 4096),
            (200_000, 256), // overflows remaining bytes -> must return null and leave state unchanged
        ] {
            let (exp_ret, exp_cursor, exp_left) = reference_bump(cursor, left, size, align, ring_base);
            let got_ret = unsafe { bump_alloc_fast_inner(ctx.as_mut_ptr(), size, align, ring_base) } as u64;
            let got_cursor = unsafe { *(ctx.as_ptr().add(0x90) as *const u64) };
            let got_left = unsafe { *(ctx.as_ptr().add(0x98) as *const u32) };
            assert_eq!((got_ret, got_cursor, got_left), (exp_ret, exp_cursor, exp_left));
            cursor = got_cursor;
            left = got_left;
        }
    }

    #[test]
    fn inc_page_users_matches_division_for_pow2_and_non_pow2() {
        let ring_base = 0x34e1_0000u64;
        let num_pages = 64usize;
        let records = vec![0u8; num_pages * PAGE_RECORD_STRIDE];

        // Power-of-two (256 KiB): shift path.
        for page in [0usize, 1, 17, 63] {
            let ptr = (ring_base + (page as u64) * 0x40000 + 0x1230) as *mut u8;
            unsafe { inc_page_users_inner(ptr, ring_base, 0x40000, records.as_ptr() as usize) };
            let count = unsafe { *(records.as_ptr().add(page * PAGE_RECORD_STRIDE + PAGE_RECORD_USERS_OFF) as *const u32) };
            assert_eq!(count, 1);
        }

        // Non-power-of-two fallback (e.g. 0x30000).
        let ptr = (ring_base + 5 * 0x30000 + 0x40) as *mut u8;
        unsafe { inc_page_users_inner(ptr, ring_base, 0x30000, records.as_ptr() as usize) };
        let count = unsafe { *(records.as_ptr().add(5 * PAGE_RECORD_STRIDE + PAGE_RECORD_USERS_OFF) as *const u32) };
        assert_eq!(count, 1);
    }

    #[test]
    fn ring_wrap_rejects_stale_generations_and_keeps_four_crossing_dwords_zero() {
        let mut memory = [0xaau8; 512];
        let base = memory.as_mut_ptr() as u64;
        test_tail_arena(base, 2, 256);
        let mut context = [0u64; 20];
        for offset in [0, 256, 0] {
            memory[offset..offset + 256].fill(0xab);
            forget_page(base + offset as u64);
            context[18] = base + (offset + 224) as u64;
            context[19] = 224;
            let ctx = context.as_mut_ptr().cast::<u8>();
            let first = unsafe { bump_upload(ctx, 48, 16, base) } as u64;
            let second = unsafe { bump_upload(ctx, 48, 16, base) } as u64;
            let generation = tail_generation(first, 48).unwrap();
            if offset == 0 && context[0] != 0 {
                assert_ne!(generation, context[0]);
            }
            if context[0] == 0 {
                context[0] = generation;
            }
            let index = (first - base) as usize;
            assert_eq!(tail_generation(second, 48), Some(generation));
            assert_eq!(tail_generation(first + 16, 32), Some(generation));
            assert_eq!(tail_generation(first, 44), None);
            assert_eq!(tail_generation(first + 4, 48), None);
            assert_eq!(tail_generation(second, 112), None);
            for outside in 0..=4 {
                let start = index + 48 - 4 * (4 - outside);
                let mut expected = [0xabu8; 16];
                expected[4 * (4 - outside)..].fill(0);
                assert_eq!(&memory[start..start + 16], &expected);
            }
            assert_eq!(memory[index + 64], 0xab);
        }
        forget_page(base);
        assert_eq!(tail_generation(base + 160, 48), None);
    }

    #[test]
    fn reused_pages_detach_only_their_own_descriptor_chain() {
        let arena = RingTails::new(0x1000, 2, 256).unwrap();
        let first = &arena.descriptor_page(0x1040, 48).unwrap().descriptors;
        let second = &arena.descriptor_page(0x1140, 48).unwrap().descriptors;
        arena.publish(0x1040, 48);
        arena.publish(0x1140, 48);
        first.store(11, Relaxed);
        second.store(12, Relaxed);
        assert!(arena.descriptor_page(0x10f0, 32).is_none());
        arena.reset_page(0x1000);
        assert_eq!(first.load(Relaxed), u64::MAX);
        assert_eq!(second.load(Relaxed), 12);
        arena.publish(0x1040, 48);
        assert_eq!(first.load(Relaxed), 0);
        assert_eq!(second.load(Relaxed), 12);
    }

    #[test]
    fn a_record_stands_exactly_as_long_as_its_tail_can_be_proven() {
        const PAGES: usize = 3;
        const PAGE: u64 = 4096;
        const BASE: u64 = 0x10_0000;
        let arena = RingTails::new(BASE, PAGES as u32, PAGE as u32).unwrap();
        let mut cursors = [PAGE; PAGES];
        let mut records: Vec<(u64, u32, u64)> = Vec::new();
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |most: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % most
        };
        let (mut stood, mut ended) = (0, 0);
        for _ in 0..4000 {
            let page = next(PAGES as u64) as usize;
            let base = BASE + page as u64 * PAGE;
            let size = 4 * (1 + next(80)) as u32;
            let room = u64::from(size + UPLOAD_TAIL_BYTES);
            if cursors[page] < room || next(40) == 0 {
                arena.reset_page(base);
                cursors[page] = PAGE;
            }
            cursors[page] = (cursors[page] - room) & !15;
            let address = base + cursors[page];
            arena.publish(address, size);
            for skipped in [0, 4 * next(u64::from(size) / 4) as u32] {
                let (start, len) = (address + u64::from(skipped), size - skipped);
                let generation = arena.tail_generation(start, len).unwrap();
                assert!(certifies(generation));
                records.push((start, len, generation));
            }
            for &(start, len, generation) in &records {
                let stands = arena.stands(start, generation);
                assert_eq!(stands, arena.tail_generation(start, len) == Some(generation), "{start:#x}+{len}");
                *if stands { &mut stood } else { &mut ended } += 1;
            }
            if records.len() > 400 {
                records.drain(..200);
            }
        }
        assert!(stood > 1000 && ended > 1000);
        assert!(!arena.stands(BASE - 1, FIRST_GENERATION) && !arena.stands(BASE + PAGE * PAGES as u64, FIRST_GENERATION));
    }

    #[test]
    fn pages_of_the_ring_share_no_cache_line() {
        let arena = RingTails::new(0x1000, 4, 256).unwrap();
        let line = |at: *const u8| at as usize / 64;
        let mut lines: Vec<usize> = arena.pages.iter()
            .flat_map(|page| [line((&raw const page.generation).cast()), line((&raw const page.first_written.0).cast())]).collect();
        lines.dedup();
        assert_eq!(lines.len(), 8);
    }

    #[test]
    fn tail_lookup_keeps_page_offsets_for_both_geometries() {
        for size in [256, 240] {
            let arena = RingTails::new(0x1000, 3, size).unwrap();
            let base = 0x1000 + u64::from(size);
            arena.publish(base + 32, 64);
            let live = arena.tail_generation(base + 32, 64).unwrap();
            assert_eq!(arena.tail_generation(base + 48, 48), Some(live));
            assert_eq!(arena.tail_generation(base - 1, 64), None);
            assert_eq!(arena.tail_generation(0x1000 + 3 * u64::from(size), 4), None);
            arena.reset_page(0x1000);
            assert_eq!(arena.tail_generation(base + 32, 64), Some(live));
            arena.reset_page(base);
            assert_eq!(arena.tail_generation(base + 32, 64), None);
        }
    }

    #[cfg(windows)]
    #[test]
    fn ring_alloc_entry_pads_graphics_and_compute_fast_and_refill_paths() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};

        static REFILL_PAGE: AtomicUsize = AtomicUsize::new(0);
        static RETIRED: AtomicU64 = AtomicU64::new(0);
        const PAGE: usize = 512;

        unsafe extern "win64" fn refill(_: u64, base: *mut u64, available: *mut u64) -> u64 {
            unsafe {
                base.write(REFILL_PAGE.load(Relaxed) as u64);
                available.write(PAGE as u64);
            }
            2
        }

        unsafe extern "win64" fn retire(_: u64, page: u64) {
            RETIRED.store(page, Relaxed);
        }

        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 0x800_0000, MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
            assert_ne!(base, 0);
            for rva in [RING_REFILL_GFX_RVA, RING_REFILL_CMP_RVA, RING_RETIRE_RVA, RING_BASE_GLOBAL_RVA] {
                let page = (base + rva) & !0xfff;
                assert!(!VirtualAlloc(page as *const _, 0x1000, MEM_COMMIT, PAGE_EXECUTE_READWRITE).is_null());
            }
            for (rva, entry) in [
                (RING_REFILL_GFX_RVA, refill as *const () as usize),
                (RING_REFILL_CMP_RVA, refill as *const () as usize),
                (RING_RETIRE_RVA, retire as *const () as usize),
            ] {
                let stub = super::super::tail_jump_stub(entry);
                std::ptr::copy_nonoverlapping(stub.as_ptr(), (base + rva) as *mut u8, stub.len());
            }

            let mut arena = [0xcdu8; PAGE * 2];
            let ring_base = arena.as_mut_ptr() as u64;
            let mut records = [0u64; 2 * PAGE_RECORD_STRIDE / 8];
            *((base + RING_BASE_GLOBAL_RVA) as *mut u64) = ring_base;
            *((base + RING_RECORDS_GLOBAL_RVA) as *mut usize) = records.as_mut_ptr() as usize;
            *((base + RING_PAGE_SIZE_GLOBAL_RVA) as *mut u32) = PAGE as u32;
            REFILL_PAGE.store(ring_base as usize + PAGE, Relaxed);

            let prev_base = IMAGE_BASE.swap(base, Release);
            let prev_align = MIN_ALIGN.swap(256, Release);
            for (offset, take) in [(GFX_RING_CTX_OFFSET, recomp_ring_alloc_gfx as SlowAllocFn), (CMP_RING_CTX_OFFSET, recomp_ring_alloc_cmp as SlowAllocFn)] {
                arena.fill(0xcd);
                records.fill(0);
                let mut full_ctx = vec![0u64; (offset + 0x100) / 8];
                let ctx = full_ctx.as_mut_ptr().cast::<u8>();
                let ring = ctx.add(offset);
                ring.add(0x88).cast::<u64>().write(1);
                ring.add(0x90).cast::<u64>().write(ring_base + PAGE as u64);
                ring.add(0x98).cast::<u32>().write(PAGE as u32);

                assert_eq!(take(ctx, 48, 16) as u64, ring_base + 256);
                assert_eq!(ring.add(0x98).cast::<u32>().read(), 256);
                assert_eq!(arena[304..320], [0; 16]);
                assert_eq!(arena[320], 0xcd);

                assert_eq!(take(ctx, 256, 16) as u64, ring_base + PAGE as u64);
                assert_eq!(ring.add(0x98).cast::<u32>().read(), 0);
                assert_eq!(arena[PAGE + 256..PAGE + 272], [0; 16]);
                assert_eq!(arena[PAGE + 255], 0xcd);
                assert_eq!(RETIRED.load(Relaxed), 1);
                for page in 0..2 {
                    assert_eq!((records.as_ptr().cast::<u8>().add(PAGE_RECORD_STRIDE * page + PAGE_RECORD_USERS_OFF).cast::<u32>()).read(), 1);
                }
            }
            IMAGE_BASE.store(prev_base, Release);
            MIN_ALIGN.store(prev_align, Release);
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
        }
    }

}
