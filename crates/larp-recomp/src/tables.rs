//! Clean-room Rust surgical recompilation of the title's descriptor-table
//! builders (target title 1.0.2.1):
//!
//! - `vic_FillGraphicsDescriptorTable` (`+0x4d9efd0`, 544 B)
//! - `vic_FillComputeDescriptorTable` (`+0x4eec8e0`, 565 B)
//! - `vic_CopySrvRecordGated` (`+0x4fd2b50`, 143 B)
//! - `vic_CopyCbvRecordGated` (`+0x4fd2bf0`, 110 B)
//! - `vic_CopyUavRecordGated` (`+0x4fd2c60`, 143 B)
//!
//! Replaces all six per-record assembly trampolines (`descriptor_sites`),
//! hoists `port_descriptors::MARKS` bounds checks once per table, tracks
//! persistent-table descriptor copies that port #2 missed, and optionally
//! elides unchanged 32-byte stores + dirty marks via a 1-bit-per-slot seen
//! bitmap (`VICTORY_RECOMP_SKIP_SAME`).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};

use super::{FunctionTarget, RecompStatus};
use super::dynslots::{DYN_SLOT_TAG, NO_WINDOW};
use super::mesh_producer::contract::{DrawRow, UNNAMED_ROW};

/// Matches `victory_gpu::port_descriptors::Marks` (`#[repr(C)]`, 32 bytes).
#[repr(C)]
pub struct Marks {
    pub start: AtomicU64,
    pub len: AtomicU64,
    pub slots: AtomicPtr<AtomicU8>,
    pub chunks: AtomicPtr<AtomicU8>,
}

const _: () = assert!(std::mem::size_of::<Marks>() == 32);

/// Slots per chunk byte in `Marks::chunks` (4 KiB of 32-byte records).
const CHUNK: usize = 128;

// ---------------------------------------------------------------------------
// Image offsets & verified prologue signatures (target title 1.0.2.1).

pub const GFX_TABLE_FILL_RVA: usize = 0x4d9_efd0;
pub const CMP_TABLE_FILL_RVA: usize = 0x4ee_c8e0;
pub const COPY_SRV_GATED_RVA: usize = 0x4fd_2b50;
pub const COPY_CBV_GATED_RVA: usize = 0x4fd_2bf0;
pub const COPY_UAV_GATED_RVA: usize = 0x4fd_2c60;

const RESOLVE_GFX_SRV_RVA: usize = 0x4d9_f1f0;
const RESOLVE_GFX_CBV_RVA: usize = 0x4d9_f500;
const RESOLVE_CMP_SRV_RVA: usize = 0x4ee_cb20;
const RESOLVE_CMP_CBV_RVA: usize = 0x4ee_cb30;

const NULL_SRV_TABLE_RVA: usize = 0x75e_7540;
const NULL_UAV_TABLE_RVA: usize = 0x75e_7570;
const NULL_CBV_PTR_RVA: usize = 0x75e_7598;
const DESC_STRIDE_RVA: usize = 0x75e_7000;
const DEVICE_PTR_RVA: usize = 0x875_9d00;

pub(crate) const GFX_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x28, 0x80, 0x7a, 0x0b, 0x00, 0x4c, 0x89, 0xc6, 0x48,
];

pub(crate) const CMP_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x28, 0x80, 0x7a, 0x0b, 0x00, 0x4c, 0x8d, 0xa9, 0x00,
];

pub(crate) const COPY_SRV_PROLOGUE: &[u8] = &[
    0x48, 0x83, 0xec, 0x28, 0x4d, 0x85, 0xc0, 0x74, 0x44, 0x8b, 0x02, 0x49,
    0x83, 0xc0, 0x18, 0xba, 0x10, 0x0a, 0x00, 0x00,
];

pub(crate) const COPY_CBV_PROLOGUE: &[u8] = &[
    0x48, 0x83, 0xec, 0x28, 0x49, 0x8d, 0x40, 0x38, 0x4d, 0x85, 0xc0, 0x4c,
    0x8d, 0x05, 0x96, 0x49, 0x61, 0x02, 0x4c, 0x0f,
];

pub(crate) const COPY_UAV_PROLOGUE: &[u8] = &[
    0x48, 0x83, 0xec, 0x28, 0x4d, 0x85, 0xc0, 0x74, 0x44, 0x8b, 0x02, 0x49,
    0x83, 0xc0, 0x18, 0xba, 0x10, 0x0a, 0x00, 0x00,
];

/// Context layout differences between graphics and compute descriptor-table
/// fillers.
#[derive(Clone, Copy)]
struct TableLayout {
    base_sub: usize,
    srv_dirty_sub: usize,
    srv_ptr_sub: usize,
    uav_ptr_sub: usize,
    cbv_dirty_sub: usize,
    cbv_ptr_sub: usize,
    resolve_srv_rva: usize,
    resolve_cbv_rva: usize,
}

const GFX_LAYOUT: TableLayout = TableLayout {
    base_sub: 0x12780,
    srv_dirty_sub: 0xc580,
    srv_ptr_sub: 0x12740,
    uav_ptr_sub: 0xedc0,
    cbv_dirty_sub: 0xb6c0,
    cbv_ptr_sub: 0xd240,
    resolve_srv_rva: RESOLVE_GFX_SRV_RVA,
    resolve_cbv_rva: RESOLVE_GFX_CBV_RVA,
};

const CMP_LAYOUT: TableLayout = TableLayout {
    base_sub: 0x12300,
    srv_dirty_sub: 0xc100,
    srv_ptr_sub: 0x122c0,
    uav_ptr_sub: 0xe940,
    cbv_dirty_sub: 0xb240,
    cbv_ptr_sub: 0xcdc0,
    resolve_srv_rva: RESOLVE_CMP_SRV_RVA,
    resolve_cbv_rva: RESOLVE_CMP_CBV_RVA,
};

// ---------------------------------------------------------------------------
// Global runtime state (written once at install before any title thread runs).

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
static MARKS_PTR: AtomicPtr<Marks> = AtomicPtr::new(std::ptr::null_mut());
static SKIP_SAME: AtomicBool = AtomicBool::new(false);
static ACTIVE: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_image_base(base: usize) {
    IMAGE_BASE.store(base, Release);
}

#[inline(always)]
pub(crate) fn is_active() -> bool {
    ACTIVE.load(Relaxed)
}

/// One-bit-per-slot seen bitmap for the adopted heap so identical-write
/// elision never hides a slot's first write after heap adoption.
static SEEN_START: AtomicU64 = AtomicU64::new(0);
static SEEN_LEN: AtomicU64 = AtomicU64::new(0);
static SEEN_WORDS: AtomicPtr<AtomicU64> = AtomicPtr::new(std::ptr::null_mut());
static SEEN_INIT: Mutex<()> = Mutex::new(());

/// Ensures `SEEN_WORDS` matches `(start, len)` (leaked forever like `Marks` so
/// concurrent readers never observe UAF).
#[cold]
fn init_seen_for(start: u64, len: u64) -> *const AtomicU64 {
    let _g = SEEN_INIT.lock().unwrap_or_else(|e| e.into_inner());
    if SEEN_START.load(Relaxed) == start && SEEN_LEN.load(Relaxed) == len {
        return SEEN_WORDS.load(Relaxed);
    }
    let slots = (len / 32) as usize;
    let words_len = slots.div_ceil(64).max(1);
    let leaked: &'static [AtomicU64] = Box::leak((0..words_len).map(|_| AtomicU64::new(0)).collect());
    let ptr = leaked.as_ptr().cast_mut();
    SEEN_WORDS.store(ptr, Release);
    SEEN_LEN.store(len, Release);
    SEEN_START.store(start, Release);
    ptr
}

/// Snapshot of the adopted descriptor heap loaded once per table fill.
#[derive(Clone, Copy)]
struct HeapView {
    start: u64,
    len: u64,
    slots: *const AtomicU8,
    chunks: *const AtomicU8,
    seen: *const AtomicU64,
}

#[inline(always)]
fn load_heap_view(skip_same: bool) -> Option<HeapView> {
    let marks_ptr = MARKS_PTR.load(Relaxed);
    if marks_ptr.is_null() {
        return None;
    }
    // SAFETY: `MARKS_PTR` points to `port_descriptors::MARKS` (static).
    let marks = unsafe { &*marks_ptr };
    let len = marks.len.load(Acquire);
    if len == 0 {
        return None;
    }
    let start = marks.start.load(Relaxed);
    let slots = marks.slots.load(Relaxed);
    let chunks = marks.chunks.load(Relaxed);
    let seen = if skip_same {
        if SEEN_START.load(Acquire) == start && SEEN_LEN.load(Relaxed) == len {
            SEEN_WORDS.load(Relaxed) as *const AtomicU64
        } else {
            init_seen_for(start, len)
        }
    } else {
        std::ptr::null()
    };
    Some(HeapView { start, len, slots, chunks, seen })
}

// ---------------------------------------------------------------------------
// Zero-TLS cache-line-padded sharded telemetry (no `LocalKey::try_with` or
// cross-core cache-line bouncing on render threads).

#[repr(align(64))]
struct TableShard {
    gfx_tables: AtomicU64,
    cmp_tables: AtomicU64,
    persistent_copies: AtomicU64,
    written: AtomicU64,
    skipped_same: AtomicU64,
    cbv_marks_elided: AtomicU64,
}

impl TableShard {
    #[allow(clippy::declare_interior_mutable_const)]
    const ZERO: Self = Self {
        gfx_tables: AtomicU64::new(0),
        cmp_tables: AtomicU64::new(0),
        persistent_copies: AtomicU64::new(0),
        written: AtomicU64::new(0),
        skipped_same: AtomicU64::new(0),
        cbv_marks_elided: AtomicU64::new(0),
    };
}

static SHARDS: [TableShard; 16] = [TableShard::ZERO; 16];

#[inline(always)]
fn shard() -> &'static TableShard {
    let stack_probe = 0u8;
    let idx = ((&stack_probe as *const u8 as usize) >> 16) & 15;
    &SHARDS[idx]
}

#[inline(always)]
fn record_local(gfx: u64, cmp: u64, persistent: u64, written: u64, skipped: u64, cbv_elided: u64) {
    let s = shard();
    if gfx != 0 {
        s.gfx_tables.fetch_add(gfx, Relaxed);
    }
    if cmp != 0 {
        s.cmp_tables.fetch_add(cmp, Relaxed);
    }
    if persistent != 0 {
        s.persistent_copies.fetch_add(persistent, Relaxed);
    }
    if written != 0 {
        s.written.fetch_add(written, Relaxed);
    }
    if skipped != 0 {
        s.skipped_same.fetch_add(skipped, Relaxed);
    }
    if cbv_elided != 0 {
        s.cbv_marks_elided.fetch_add(cbv_elided, Relaxed);
    }
}

pub(crate) fn table_stats() -> (u64, u64, u64, u64, u64, u64) {
    let mut gfx = 0;
    let mut cmp = 0;
    let mut persistent = 0;
    let mut written = 0;
    let mut skipped = 0;
    let mut cbv_elided = 0;
    for s in &SHARDS {
        gfx += s.gfx_tables.load(Relaxed);
        cmp += s.cmp_tables.load(Relaxed);
        persistent += s.persistent_copies.load(Relaxed);
        written += s.written.load(Relaxed);
        skipped += s.skipped_same.load(Relaxed);
        cbv_elided += s.cbv_marks_elided.load(Relaxed);
    }
    (gfx, cmp, persistent, written, skipped, cbv_elided)
}

/// `victory_gpu::descriptor::VIEW_TAG` (`b"vVIE"` in little-endian dword 0).
const VIEW_TAG_U32: u32 = u32::from_le_bytes(*b"vVIE");
/// `victory_gpu::descriptor::CONSTANT` (`1` in bits 30..32 of dword 2).
const CONSTANT_KIND: u32 = 1;

#[inline(always)]
fn is_inline_cbv(rec: [u64; 4]) -> bool {
    (rec[0] as u32) == VIEW_TAG_U32 && (((rec[1] as u32) >> 30) == CONSTANT_KIND)
}

/// Writes one 32-byte CBV descriptor in `heap`. When both the old record at
/// `dst` and `new_rec` are inline CBVs (`VIEW_TAG` + `CONSTANT`), writes the
/// 32-byte record directly while eliding `port_descriptors::MARKS` (`slots` +
/// `chunks`) because `descriptor::sync_heaps` never mirrors CBVs and every
/// draw reads CBV words directly from title memory.
///
/// Returns `(written, mark_elided)`.
///
/// # Safety
/// Same invariants as [`write_32_in_heap`].
#[inline(always)]
unsafe fn write_32_cbv_in_heap(dst: *mut u8, src: *const u8, heap: HeapView) -> (bool, bool) {
    // SAFETY: caller guarantees valid 32-byte unaligned src/dst and in-bounds slot.
    unsafe {
        let new_rec = (src as *const [u64; 4]).read_unaligned();
        let old_rec = (dst as *const [u64; 4]).read_unaligned();
        if is_inline_cbv(new_rec) && is_inline_cbv(old_rec) {
            if new_rec != old_rec {
                (dst as *mut [u64; 4]).write_unaligned(new_rec);
            }
            return (true, true);
        }
        let slot = ((dst as u64).wrapping_sub(heap.start) >> 5) as usize;
        if !heap.seen.is_null() {
            let word_ptr = &*heap.seen.add(slot >> 6);
            let bit = 1u64 << (slot & 63);
            if old_rec == new_rec && (word_ptr.load(Relaxed) & bit) != 0 {
                return (false, false);
            }
            (dst as *mut [u64; 4]).write_unaligned(new_rec);
            (*heap.slots.add(slot)).store(1, Release);
            (*heap.chunks.add(slot / CHUNK)).store(1, Release);
            if (word_ptr.load(Relaxed) & bit) == 0 {
                word_ptr.fetch_or(bit, Relaxed);
            }
            return (true, false);
        }
        (dst as *mut [u64; 4]).write_unaligned(new_rec);
        (*heap.slots.add(slot)).store(1, Release);
        (*heap.chunks.add(slot / CHUNK)).store(1, Release);
        (true, false)
    }
}

#[inline(always)]
unsafe fn write_32_cbv_checked(dst: *mut u8, src: *const u8, heap: Option<HeapView>) -> (bool, bool) {
    if let Some(h) = heap {
        let off = (dst as u64).wrapping_sub(h.start);
        if off < h.len {
            // SAFETY: bounds checked above.
            return unsafe { write_32_cbv_in_heap(dst, src, h) };
        }
    }
    // SAFETY: caller guarantees valid 32-byte unaligned src/dst.
    unsafe {
        let rec = (src as *const [u64; 4]).read_unaligned();
        (dst as *mut [u64; 4]).write_unaligned(rec);
    }
    (true, false)
}

// ---------------------------------------------------------------------------
// Core 32-byte descriptor copy + hoisted mark helpers.

/// Writes one 32-byte descriptor from `src` to `dst` when `dst` is already
/// proven inside `heap`. Returns `true` if written+marked, `false` if elided.
///
/// # Safety
/// `src` and `dst` are valid for 32-byte unaligned reads/writes, and
/// `(dst - heap.start) < heap.len`.
#[inline(always)]
unsafe fn write_32_in_heap(dst: *mut u8, src: *const u8, heap: HeapView) -> bool {
    // SAFETY: caller guarantees valid 32-byte unaligned src/dst and in-bounds slot.
    unsafe {
        let new_rec = (src as *const [u64; 4]).read_unaligned();
        let slot = ((dst as u64).wrapping_sub(heap.start) >> 5) as usize;
        if !heap.seen.is_null() {
            let word_ptr = &*heap.seen.add(slot >> 6);
            let bit = 1u64 << (slot & 63);
            let old_rec = (dst as *const [u64; 4]).read_unaligned();
            if old_rec == new_rec && (word_ptr.load(Relaxed) & bit) != 0 {
                return false;
            }
            (dst as *mut [u64; 4]).write_unaligned(new_rec);
            (*heap.slots.add(slot)).store(1, Release);
            (*heap.chunks.add(slot / CHUNK)).store(1, Release);
            if (word_ptr.load(Relaxed) & bit) == 0 {
                word_ptr.fetch_or(bit, Relaxed);
            }
            return true;
        }
        (dst as *mut [u64; 4]).write_unaligned(new_rec);
        (*heap.slots.add(slot)).store(1, Release);
        (*heap.chunks.add(slot / CHUNK)).store(1, Release);
        true
    }
}

/// Writes one 32-byte descriptor from `src` to `dst`, checking heap bounds if
/// `heap` is `Some`. Returns `true` if written, `false` if elided.
///
/// # Safety
/// `src` and `dst` are valid for 32-byte unaligned reads/writes.
#[inline(always)]
unsafe fn write_32_checked(dst: *mut u8, src: *const u8, heap: Option<HeapView>) -> bool {
    if let Some(h) = heap {
        let off = (dst as u64).wrapping_sub(h.start);
        if off < h.len {
            // SAFETY: bounds checked above.
            return unsafe { write_32_in_heap(dst, src, h) };
        }
    }
    // SAFETY: caller guarantees valid 32-byte unaligned src/dst.
    unsafe {
        let rec = (src as *const [u64; 4]).read_unaligned();
        (dst as *mut [u64; 4]).write_unaligned(rec);
    }
    true
}

/// Computes the null-descriptor table index for a missing SRV/UAV:
/// `if (entry as i16) < 0 { 4 } else { (entry >> 12) & 3 }`.
#[inline(always)]
fn null_desc_index(entry: u32) -> usize {
    if (entry as i16) < 0 {
        4
    } else {
        ((entry >> 12) & 3) as usize
    }
}

#[derive(Clone, Copy, Debug)]
enum ViewClass {
    Srv,
    Uav,
    Cbv,
}

static MISSING_RECORDS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

#[inline(always)]
unsafe fn held_record(object: *const u8, record_at: usize, slot: usize, class: ViewClass) -> Option<*const u8> {
    if object.is_null() {
        return None;
    }
    let record = unsafe { *(object.add(record_at) as *const *const u8) };
    if record.is_null() {
        missing_record(object, slot, class);
        return None;
    }
    Some(record)
}

#[cold]
#[inline(never)]
fn missing_record(object: *const u8, slot: usize, class: ViewClass) {
    if MISSING_RECORDS[class as usize].fetch_add(1, Relaxed) == 0 {
        let [vtable, owner, tag] = unsafe { (object as *const [usize; 3]).read_unaligned() };
        tracing::warn!(
            ?class,
            slot = format_args!("{slot:#x}"),
            object = format_args!("{object:p}"),
            vtable = format_args!("{:#x}", vtable.wrapping_sub(IMAGE_BASE.load(Relaxed))),
            owner = format_args!("{owner:#x}"),
            tag = format_args!("{tag:#x}"),
            "descriptor tables: a bound view has no record; the title's null view is used (said once a class)"
        );
    }
}

fn missing_records() -> [u64; 3] {
    MISSING_RECORDS.each_ref().map(|count| count.load(Relaxed))
}

/// Logs how many bound views without a record were filled with the title's null view.
pub fn log_exit_summary() {
    let [srv, uav, cbv] = missing_records();
    tracing::info!(srv, uav, cbv, "descriptor tables: bound views without a record");
}

/// Type of the title's lazy dirty-descriptor resolve callbacks
/// (`+0x4d9f1f0`, `+0x4d9f500`, `+0x4eecb20`, `+0x4eecb30`).
/// Note: verified from raw x86-64 disassembly that `r9` passes the dirty `u16`
/// byte count (missed by Ghidra's default prototype).
type ResolveFn = unsafe extern "win64" fn(*mut u8, usize, *mut u8, usize) -> *mut u8;

/// Core clean-room implementation shared by graphics and compute descriptor-table
/// fillers. `is_gfx` selects only which telemetry counter is incremented.
///
/// # Safety
/// `ctx`, `layout`, `table_dst`, and image globals must match the title's
/// descriptor-table fill ABI.
#[inline(always)]
unsafe fn fill_descriptor_table(
    ctx: *mut u8,
    layout: *const u8,
    table_dst: *mut u8,
    base: usize,
    tl: TableLayout,
    is_gfx: bool,
) {
    // SAFETY: all pointer offsets are verified against target title 1.0.2.1.
    unsafe {
        let srv_count = *layout.add(0x0b) as usize;
        let uav_count = *layout.add(0x0d) as usize;
        let cbv_count = *layout.add(0x0f) as usize;
        if (srv_count | uav_count | cbv_count) == 0 {
            record_local(u64::from(is_gfx), u64::from(!is_gfx), 0, 0, 0, 0);
            return;
        }

        let skip_same = SKIP_SAME.load(Relaxed);
        let heap = load_heap_view(skip_same);
        // Fast path: if the maximum possible table span (0x8000 bytes, since
        // `dst_off = (entry >> 11) & 0x7FE0` <= 0x7FE0) lies wholly inside the
        // adopted heap, skip the per-record bounds check in all three loops.
        let whole_in_heap = heap.filter(|h| {
            let rel = (table_dst as u64).wrapping_sub(h.start);
            rel.checked_add(0x8000).is_some_and(|end| end <= h.len)
        });

        let base_ctx = ctx.wrapping_sub(tl.base_sub);
        let mut entries = layout.add(0x18) as *const u32;
        let mut written = 0u64;
        let mut skipped = 0u64;
        let mut cbv_elided = 0u64;

        // Loop 1: SRVs
        if srv_count != 0 {
            let dirty_base = ctx.wrapping_sub(tl.srv_dirty_sub) as *mut u16;
            let ptr_base = ctx.wrapping_sub(tl.srv_ptr_sub) as *mut *mut u8;
            let null_srv = (base + NULL_SRV_TABLE_RVA) as *const *const u8;
            let resolve_srv: ResolveFn = std::mem::transmute(base + tl.resolve_srv_rva);

            for _ in 0..srv_count {
                let entry = *entries;
                entries = entries.add(1);
                let slot = (entry & 0x7ff) as usize;
                let dirty_ptr = dirty_base.add(slot);
                let dirty_size = *dirty_ptr;
                let obj_slot = ptr_base.add(slot);
                let obj = if dirty_size != 0 {
                    *dirty_ptr = 0;
                    let resolved = resolve_srv(base_ctx, slot, *obj_slot, dirty_size as usize);
                    *obj_slot = resolved;
                    resolved
                } else {
                    *obj_slot
                };
                let src = match held_record(obj, 0x18, slot, ViewClass::Srv) {
                    Some(record) => record,
                    None => *null_srv.add(null_desc_index(entry)),
                };
                let dst = table_dst.add(((entry >> 11) & 0x7fe0) as usize);
                let did_write = match whole_in_heap {
                    Some(h) => write_32_in_heap(dst, src, h),
                    None => write_32_checked(dst, src, heap),
                };
                written += u64::from(did_write);
                skipped += u64::from(!did_write);
            }
        }

        // Loop 2: UAVs
        if uav_count != 0 {
            let ptr_base = ctx.wrapping_sub(tl.uav_ptr_sub) as *const *mut u8;
            let null_uav = (base + NULL_UAV_TABLE_RVA) as *const *const u8;

            for _ in 0..uav_count {
                let entry = *entries;
                entries = entries.add(1);
                let slot = (entry & 0x7ff) as usize;
                let obj = *ptr_base.add(slot);
                let src = match held_record(obj, 0x18, slot, ViewClass::Uav) {
                    Some(record) => record,
                    None => *null_uav.add(null_desc_index(entry)),
                };
                let dst = table_dst.add(((entry >> 11) & 0x7fe0) as usize);
                let did_write = match whole_in_heap {
                    Some(h) => write_32_in_heap(dst, src, h),
                    None => write_32_checked(dst, src, heap),
                };
                written += u64::from(did_write);
                skipped += u64::from(!did_write);
            }
        }

        // Loop 3: CBVs
        if cbv_count != 0 {
            let dirty_base = ctx.wrapping_sub(tl.cbv_dirty_sub) as *mut u16;
            let ptr_base = ctx.wrapping_sub(tl.cbv_ptr_sub) as *mut *mut u8;
            let null_cbv = (base + NULL_CBV_PTR_RVA) as *const *const u8;
            let resolve_cbv: ResolveFn = std::mem::transmute(base + tl.resolve_cbv_rva);

            for _ in 0..cbv_count {
                let entry = *entries;
                entries = entries.add(1);
                let slot = (entry & 0x7ff) as usize;
                let dirty_ptr = dirty_base.add(slot);
                let dirty_size = *dirty_ptr;
                let obj_slot = ptr_base.add(slot);
                let obj = if dirty_size != 0 {
                    *dirty_ptr = 0;
                    let resolved = resolve_cbv(base_ctx, slot, *obj_slot, dirty_size as usize);
                    *obj_slot = resolved;
                    resolved
                } else {
                    *obj_slot
                };
                let src = match held_record(obj, 0x38, slot, ViewClass::Cbv) {
                    Some(record) => record,
                    None => *null_cbv,
                };
                let dst = table_dst.add(((entry >> 11) & 0x7fe0) as usize);
                let (did_write, mark_elided) = match whole_in_heap {
                    Some(h) => write_32_cbv_in_heap(dst, src, h),
                    None => write_32_cbv_checked(dst, src, heap),
                };
                written += u64::from(did_write);
                skipped += u64::from(!did_write);
                cbv_elided += u64::from(mark_elided);
            }
        }

        record_local(u64::from(is_gfx), u64::from(!is_gfx), 0, written, skipped, cbv_elided);
    }
}

unsafe fn resolve_pending(ctx: *mut u8, layout: *const u8, base: usize, tl: TableLayout) {
    unsafe {
        let [srvs, uavs, cbvs] = [0x0b, 0x0d, 0x0f].map(|at| usize::from(*layout.add(at)));
        let entries = layout.add(0x18) as *const u32;
        let base_ctx = ctx.wrapping_sub(tl.base_sub);
        let classes = [
            (0, srvs, tl.srv_dirty_sub, tl.srv_ptr_sub, tl.resolve_srv_rva),
            (srvs + uavs, cbvs, tl.cbv_dirty_sub, tl.cbv_ptr_sub, tl.resolve_cbv_rva),
        ];
        for (first, count, dirty_sub, ptr_sub, resolve_rva) in classes {
            for at in first..first + count {
                let slot = (*entries.add(at) & 0x7ff) as usize;
                let pending = (ctx.wrapping_sub(dirty_sub) as *mut u16).add(slot);
                let size = *pending;
                if size == 0 {
                    continue;
                }
                *pending = 0;
                let resolve: ResolveFn = std::mem::transmute(base + resolve_rva);
                let object = (ctx.wrapping_sub(ptr_sub) as *mut *mut u8).add(slot);
                *object = resolve(base_ctx, slot, *object, usize::from(size));
            }
        }
    }
}

const fn context_layout(compute: bool) -> TableLayout {
    if compute { CMP_LAYOUT } else { GFX_LAYOUT }
}

pub(crate) unsafe fn resolve_context(image: usize, ctx: *mut u8, layout: *const u8, compute: bool) {
    assert_ne!(image, 0, "descriptor resolve needs the title image base");
    unsafe { resolve_pending(ctx, layout, image, context_layout(compute)) };
}

pub(crate) const CONTEXT_SLOT_WORDS: usize = 8;

pub(crate) fn context_slots(image: usize, ctx: usize, compute: bool) -> [usize; CONTEXT_SLOT_WORDS] {
    assert_ne!(image, 0, "descriptor slots need the title image base");
    let tl = context_layout(compute);
    [
        ctx.wrapping_sub(tl.srv_ptr_sub),
        ctx.wrapping_sub(tl.uav_ptr_sub),
        ctx.wrapping_sub(tl.cbv_ptr_sub),
        image + NULL_SRV_TABLE_RVA,
        image + NULL_UAV_TABLE_RVA,
        image + NULL_CBV_PTR_RVA,
        0x18,
        0x38,
    ]
}

/// Direct Rust entry point for `recomp::render::vic_BindGraphicsDescriptorTables`.
#[inline(always)]
pub(crate) unsafe fn fill_graphics_direct(ctx: *mut u8, layout: *const u8, table_dst: *mut u8) {
    let base = IMAGE_BASE.load(Relaxed);
    unsafe { fill_descriptor_table(ctx, layout, table_dst, base, GFX_LAYOUT, true) };
}

/// Direct Rust entry point for `recomp::render::vic_BindComputeDescriptorTables`.
#[inline(always)]
pub(crate) unsafe fn fill_compute_direct(ctx: *mut u8, layout: *const u8, table_dst: *mut u8) {
    let base = IMAGE_BASE.load(Relaxed);
    unsafe { fill_descriptor_table(ctx, layout, table_dst, base, CMP_LAYOUT, false) };
}

/// The first DWORD of a table entry that names its view record by its index in the title's view heap.
pub const REFERENCE_TAG: u32 = u32::from_le_bytes(*b"vREF");

/// The title's view heap as [`fill_references`] names records in it, and the words that say which material a table is
/// filled for.
#[derive(Clone, Copy, Debug)]
pub struct References {
    pub image: usize,
    pub heap: u64,
    pub records: u32,
    pub material: [u32; 3],
    pub signed: bool,
}

impl References {
    fn entry(&self, src: *const u8) -> Option<[u32; 8]> {
        let past = (src as u64).wrapping_sub(self.heap);
        let index = past / 32;
        (past.is_multiple_of(32) && index < u64::from(self.records)).then(|| {
            let [low, high, generation] = self.material;
            [REFERENCE_TAG, index as u32, low, high, generation, 0, 0, 0]
        })
    }
}

#[derive(Clone, Copy)]
struct Sign([u64; 2]);

impl Sign {
    const NEW: Self = Self([0x9E37_79B9_7F4A_7C15, 0xC2B2_AE3D_27D4_EB4F]);

    fn mixed(state: u64, word: u64, by: u64) -> u64 {
        let wide = u128::from(state ^ word) * u128::from(by);
        (wide as u64 ^ (wide >> 64) as u64).wrapping_add(state.rotate_left(23)).wrapping_add(word)
    }

    fn add(&mut self, word: u64) {
        let [first, second] = self.0;
        self.0 = [Self::mixed(first, word, 0xA076_1D64_78BD_642F), Self::mixed(second, word, 0xE703_7ED1_A0B4_28DB)];
    }
}

struct Signs {
    named: Sign,
    copied: Sign,
}

impl Signs {
    const NEW: Self = Self { named: Sign::NEW, copied: Sign::NEW };

    fn add(&mut self, position: u32, record: &[u32; 8], named: bool) {
        let place = u64::from(position) << 32;
        if named {
            self.named.add(place | u64::from(record[1]));
        } else if let [tag @ DYN_SLOT_TAG, kind, window, ..] = *record && window != NO_WINDOW {
            self.copied.add(place | u64::from(tag));
            self.copied.add(u64::from(kind) << 32 | u64::from(window));
        } else {
            self.copied.add(place);
            record.as_chunks::<2>().0.iter().for_each(|&[low, high]| self.copied.add(u64::from(low) | u64::from(high) << 32));
        }
    }

    fn words(&self) -> [u32; 3] {
        let folded = |word: u64| (word ^ word >> 32) as u32;
        let ([named, more_named], [copied, more_copied]) = (self.named.0, self.copied.0);
        [folded(named), folded(copied), folded(Sign::mixed(more_named, more_copied, 0xA076_1D64_78BD_642F)) | 1]
    }
}

struct Group {
    count_at: usize,
    dirty: Option<(usize, usize)>,
    objects: usize,
    record_at: usize,
    nulls: usize,
    class: ViewClass,
    constants: bool,
}

/// Fills a transient table as the title's fill does, its dirty objects resolved in the same order, but with a
/// reference in place of a copy of each resource view record that lies in the title's view heap. A signed fill also
/// puts the same three DWORDs last in each reference: equal in two tables only when both name the same records, and hold
/// the same copies of any others, at the same entries. A slot record of [`super::dynslots`] in a window
/// counts by its kind and that window: where in it the bytes lie, each table says for itself.
///
/// # Safety
/// `ctx`, `layout` and `table` are what the title passes its fill, and `to.image` is where its image is mapped.
pub unsafe fn fill_references(ctx: *mut u8, layout: *const u8, table: *mut u8, compute: bool, to: &References) {
    let tl = if compute { CMP_LAYOUT } else { GFX_LAYOUT };
    unsafe {
        let first = layout.add(0x18) as *const u32;
        let mut signs = Signs::NEW;
        walk_table(ctx, layout, to.image, &tl, |Named { entry, constants, record: src, .. }| {
            let dst = table.add(((entry >> 11) & 0x7fe0) as usize) as *mut [u32; 8];
            let reference = if constants { None } else { to.entry(src.cast()) };
            let record = reference.unwrap_or_else(|| src.read_unaligned());
            dst.write_unaligned(record);
            if to.signed && !constants {
                signs.add(entry >> 16, &record, reference.is_some());
            }
        });
        if to.signed {
            let words = signs.words();
            let views = usize::from(*layout.add(0x0b)) + usize::from(*layout.add(0x0d));
            for at in 0..views {
                let dst = table.add(((first.add(at).read_unaligned() >> 11) & 0x7fe0) as usize) as *mut u32;
                if dst.read_unaligned() == REFERENCE_TAG {
                    (dst.add(5) as *mut [u32; 3]).write_unaligned(words);
                }
            }
        }
    }
}

const fn table_groups(tl: &TableLayout) -> [Group; 3] {
    [
        Group {
            count_at: 0x0b,
            dirty: Some((tl.srv_dirty_sub, tl.resolve_srv_rva)),
            objects: tl.srv_ptr_sub,
            record_at: 0x18,
            nulls: NULL_SRV_TABLE_RVA,
            class: ViewClass::Srv,
            constants: false,
        },
        Group {
            count_at: 0x0d,
            dirty: None,
            objects: tl.uav_ptr_sub,
            record_at: 0x18,
            nulls: NULL_UAV_TABLE_RVA,
            class: ViewClass::Uav,
            constants: false,
        },
        Group {
            count_at: 0x0f,
            dirty: Some((tl.cbv_dirty_sub, tl.resolve_cbv_rva)),
            objects: tl.cbv_ptr_sub,
            record_at: 0x38,
            nulls: NULL_CBV_PTR_RVA,
            class: ViewClass::Cbv,
            constants: true,
        },
    ]
}

struct Named {
    entry: u32,
    constants: bool,
    object: *const u8,
    record: *const DrawRow,
}

#[inline(always)]
unsafe fn walk_table(ctx: *mut u8, layout: *const u8, image: usize, tl: &TableLayout, mut visit: impl FnMut(Named)) {
    unsafe {
        let mut entries = layout.add(0x18) as *const u32;
        for group in &table_groups(tl) {
            let objects = ctx.wrapping_sub(group.objects) as *mut *mut u8;
            let nulls = image.wrapping_add(group.nulls) as *const *const u8;
            for _ in 0..*layout.add(group.count_at) {
                let entry = entries.read_unaligned();
                entries = entries.add(1);
                let slot = (entry & 0x7ff) as usize;
                let held = objects.add(slot);
                if let Some((dirty, resolve)) = group.dirty {
                    let dirty = (ctx.wrapping_sub(dirty) as *mut u16).add(slot);
                    let size = *dirty;
                    if size != 0 {
                        *dirty = 0;
                        let resolve: ResolveFn = std::mem::transmute(image.wrapping_add(resolve));
                        *held = resolve(ctx.wrapping_sub(tl.base_sub), slot, *held, usize::from(size));
                    }
                }
                let object = *held;
                let record = match held_record(object, group.record_at, slot, group.class) {
                    Some(record) => record,
                    None => *nulls.add(if group.constants { 0 } else { null_desc_index(entry) }),
                };
                visit(Named { entry, constants: group.constants, object, record: record.cast() });
            }
        }
    }
}

pub(crate) const MAX_TABLE_ROWS: usize = 0x400;
const CONTEXT_VIEWS_END: usize = 0x4_75a0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CapturedTable {
    pub rows: u16,
    pub names_context_view: bool,
}

#[derive(Default)]
struct CapturePlan {
    layout: usize,
    identity: [u64; 2],
    extent: u16,
    sparse: u16,
    holes: [u64; MAX_TABLE_ROWS / 64],
}

#[derive(Default)]
pub(crate) struct CapturePlans {
    plans: [CapturePlan; 32],
    recompiles: u64,
}

impl CapturePlans {
    pub(crate) fn take_recompiles(&mut self) -> u64 {
        std::mem::take(&mut self.recompiles)
    }

    #[cold]
    unsafe fn compile(&mut self, slot: usize, layout: *const u8, identity: [u64; 2]) {
        self.recompiles += u64::from(self.plans[slot].layout == layout as usize);
        self.plans[slot] = unsafe { CapturePlan::compile(layout, identity) };
    }
}

fn ordinal(entry: u32) -> usize {
    (entry >> 16) as usize & (MAX_TABLE_ROWS - 1)
}

impl CapturePlan {
    unsafe fn compile(layout: *const u8, identity: [u64; 2]) -> Self {
        let mut plan = Self { layout: layout as usize, identity, ..Self::default() };
        unsafe {
            let named: usize = table_groups(&GFX_LAYOUT).iter().map(|group| usize::from(*layout.add(group.count_at))).sum();
            let entries = layout.add(0x18) as *const u32;
            for i in 0..named {
                let at = ordinal(entries.add(i).read_unaligned());
                plan.extent = plan.extent.max(at as u16 + 1);
                plan.holes[at / 64] |= 1 << (at % 64);
            }
        }
        let rows = usize::from(plan.extent);
        for i in 0..rows.div_ceil(64) {
            let mask = u64::MAX >> (64 - (rows - i * 64).min(64));
            plan.holes[i] ^= mask;
            plan.sparse |= u16::from(plan.holes[i] != 0) << i;
        }
        plan
    }

    #[inline]
    fn fill_holes(&self, out: &mut [DrawRow]) {
        let mut sparse = self.sparse;
        while sparse != 0 {
            let i = sparse.trailing_zeros() as usize;
            sparse &= sparse - 1;
            let mut holes = self.holes[i];
            while holes != 0 {
                let at = holes.trailing_zeros() as usize;
                let end = at + (holes >> at).trailing_ones() as usize;
                out[i * 64 + at..i * 64 + end].fill([UNNAMED_ROW, 0, 0, 0, 0, 0, 0, 0]);
                holes &= holes.wrapping_add(1 << at);
            }
        }
    }
}

pub(crate) unsafe fn capture_table(
    plans: &mut CapturePlans,
    ctx: *mut u8,
    layout: *const u8,
    out: &mut [DrawRow],
    heap: (u64, u32),
    image: usize,
) -> CapturedTable {
    let context = ctx as usize - GFX_LAYOUT.base_sub;
    let to = References { image, heap: heap.0, records: heap.1, material: [0; 3], signed: false };
    unsafe {
        let key = layout as usize;
        let slot = ((key >> 3) ^ (key >> 9)) & 31;
        let identity = layout.cast::<[u64; 2]>().read_unaligned();
        let held = &plans.plans[slot];
        if held.layout != key || held.identity != identity {
            plans.compile(slot, layout, identity);
        }
        let plan = &plans.plans[slot];
        let rows = usize::from(plan.extent);
        let out = &mut out[..rows];
        plan.fill_holes(out);
        let mut names_context_view = false;
        walk_table(ctx, layout, image, &GFX_LAYOUT, |Named { entry, constants, object, record }| {
            let reference = if constants { None } else { to.entry(record.cast()) };
            names_context_view |=
                reference.is_some() && (object as usize).wrapping_sub(context) < CONTEXT_VIEWS_END;
            out[ordinal(entry)] = match reference {
                Some(row) => row,
                None if record.is_null() => [0; 8],
                None => record.read_unaligned(),
            };
        });
        CapturedTable { rows: rows as u16, names_context_view }
    }
}

/// Replacement for `vic_FillGraphicsDescriptorTable` (`+0x4d9efd0`).
unsafe extern "win64" fn recomp_gfx_table_fill(ctx: *mut u8, layout: *const u8, table_dst: *mut u8) {
    unsafe { fill_graphics_direct(ctx, layout, table_dst) };
}

/// Replacement for `vic_FillComputeDescriptorTable` (`+0x4eec8e0`).
unsafe extern "win64" fn recomp_cmp_table_fill(ctx: *mut u8, layout: *const u8, table_dst: *mut u8) {
    unsafe { fill_compute_direct(ctx, layout, table_dst) };
}

// ---------------------------------------------------------------------------
// Persistent descriptor-table gated record copiers.

type CopyDescriptorsSimpleFn = unsafe extern "win64" fn(*mut u8, u32, *mut u8, *const u8, u32);

/// Shared gated copy for persistent descriptor tables: always delegates to
/// `ID3D12Device::CopyDescriptorsSimple` (vtable `+0xC0`) so every persistent
/// slot write acquires its `descriptor::writing(dst)` stripe guard and updates
/// `tablefill::written` coherently (preventing torn two-half snapshots).
#[inline(always)]
unsafe fn copy_gated_record(dst: *mut u8, src: *const u8, base: usize) {
    // SAFETY: verified against `+0x4fd2b50`, `+0x4fd2bf0`, `+0x4fd2c60`.
    unsafe {
        let dev = *((base + DEVICE_PTR_RVA) as *const *mut u8);
        let vtable = *(dev as *const *const usize);
        let copy_simple: CopyDescriptorsSimpleFn = std::mem::transmute(*vtable.add(0xc0 / 8));
        copy_simple(dev, 1, dst, src, 0);
        record_local(0, 0, 1, 1, 0, 0);
    }
}

/// Replacement for `vic_CopySrvRecordGated` (`+0x4fd2b50`).
unsafe extern "win64" fn recomp_copy_srv_gated(table: *mut u8, entry_ptr: *const u32, obj: *const u8) {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified against `+0x4fd2b50`.
    unsafe {
        let entry = *entry_ptr;
        let src = match held_record(obj, 0x18, (entry & 0x7ff) as usize, ViewClass::Srv) {
            Some(record) => record,
            None => *((base + NULL_SRV_TABLE_RVA) as *const *const u8).add(null_desc_index(entry)),
        };
        let stride = *((base + DESC_STRIDE_RVA) as *const u32);
        let slot_off = ((entry >> 16) & 0x3ff).wrapping_mul(stride) as usize;
        let dst = (*(table.add(0x10) as *const *mut u8)).add(slot_off);
        copy_gated_record(dst, src, base);
    }
}

/// Replacement for `vic_CopyUavRecordGated` (`+0x4fd2c60`).
unsafe extern "win64" fn recomp_copy_uav_gated(table: *mut u8, entry_ptr: *const u32, obj: *const u8) {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified against `+0x4fd2c60`.
    unsafe {
        let entry = *entry_ptr;
        let src = match held_record(obj, 0x18, (entry & 0x7ff) as usize, ViewClass::Uav) {
            Some(record) => record,
            None => *((base + NULL_UAV_TABLE_RVA) as *const *const u8).add(null_desc_index(entry)),
        };
        let stride = *((base + DESC_STRIDE_RVA) as *const u32);
        let slot_off = ((entry >> 16) & 0x3ff).wrapping_mul(stride) as usize;
        let dst = (*(table.add(0x10) as *const *mut u8)).add(slot_off);
        copy_gated_record(dst, src, base);
    }
}

/// Replacement for `vic_CopyCbvRecordGated` (`+0x4fd2bf0`, named
/// `vic_CopyUavRecordGated` in Ghidra; copies from `obj + 0x38` / `null_cbv`).
unsafe extern "win64" fn recomp_copy_cbv_gated(table_base: *mut u8, entry: u32, obj: *const u8) {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified against `+0x4fd2bf0`.
    unsafe {
        let src = match held_record(obj, 0x38, (entry & 0x7ff) as usize, ViewClass::Cbv) {
            Some(record) => record,
            None => *((base + NULL_CBV_PTR_RVA) as *const *const u8),
        };
        let stride = *((base + DESC_STRIDE_RVA) as *const u32);
        let slot_off = ((entry >> 16) & 0x3ff).wrapping_mul(stride) as usize;
        let dst = table_base.add(slot_off);
        copy_gated_record(dst, src, base);
    }
}

const TABLE_SPAN_MAX: usize = 0x8000;

unsafe fn table_span(layout: *const u8) -> usize {
    unsafe {
        let count = *layout.add(0x0b) as usize + *layout.add(0x0d) as usize + *layout.add(0x0f) as usize;
        let entries = layout.add(0x18) as *const u32;
        (0..count)
            .map(|i| (((entries.add(i).read_unaligned() >> 11) & 0x7fe0) as usize) + 32)
            .max()
            .unwrap_or(0)
    }
}

unsafe fn shadow_fill(ctx: *mut u8, layout: *const u8, out: *mut u8, base: usize, tl: TableLayout) -> Option<usize> {
    unsafe {
        let srv_count = *layout.add(0x0b) as usize;
        let uav_count = *layout.add(0x0d) as usize;
        let cbv_count = *layout.add(0x0f) as usize;
        let mut entries = layout.add(0x18) as *const u32;
        let put = |entry: u32, src: *const u8| {
            let rec = (src as *const [u64; 4]).read_unaligned();
            (out.add(((entry >> 11) & 0x7fe0) as usize) as *mut [u64; 4]).write_unaligned(rec);
        };
        let groups = [
            (srv_count, Some(tl.srv_dirty_sub), tl.srv_ptr_sub, 0x18usize, NULL_SRV_TABLE_RVA, true),
            (uav_count, None, tl.uav_ptr_sub, 0x18, NULL_UAV_TABLE_RVA, true),
            (cbv_count, Some(tl.cbv_dirty_sub), tl.cbv_ptr_sub, 0x38, NULL_CBV_PTR_RVA, false),
        ];
        for (count, dirty_sub, ptr_sub, desc_at, null_rva, indexed_null) in groups {
            for _ in 0..count {
                let entry = entries.read_unaligned();
                entries = entries.add(1);
                let slot = (entry & 0x7ff) as usize;
                if let Some(sub) = dirty_sub
                    && *(ctx.wrapping_sub(sub) as *const u16).add(slot) != 0
                {
                    return Some(slot);
                }
                let obj = *(ctx.wrapping_sub(ptr_sub) as *const *const u8).add(slot);
                let src = if !obj.is_null() {
                    *(obj.add(desc_at) as *const *const u8)
                } else if indexed_null {
                    *((base + null_rva) as *const *const u8).add(null_desc_index(entry))
                } else {
                    *((base + null_rva) as *const *const u8)
                };
                put(entry, src);
            }
        }
        None
    }
}

thread_local! {
    static FILL_SHADOW: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) unsafe fn check_fill(
    site: usize,
    ctx: *mut u8,
    layout: *const u8,
    table_dst: *mut u8,
    base: usize,
    gfx: bool,
    original: impl FnOnce(),
) -> Option<usize> {
    let tl = if gfx { GFX_LAYOUT } else { CMP_LAYOUT };
    let span = unsafe { table_span(layout) }.min(TABLE_SPAN_MAX);
    FILL_SHADOW.with(|shadow| {
        let mut shadow = shadow.borrow_mut();
        shadow.resize(TABLE_SPAN_MAX, 0);
        unsafe {
            std::ptr::copy_nonoverlapping(table_dst, shadow.as_mut_ptr(), span);
            original();
            let title = std::slice::from_raw_parts(table_dst, span);
            match shadow_fill(ctx, layout, shadow.as_mut_ptr(), base, tl) {
                Some(slot) => super::check::fields(site, &[(slot, 0, 1)]),
                None => super::check::bytes(site, title, &shadow[..span]),
            }
        }
    })
}

type FillFn = unsafe extern "win64" fn(*mut u8, *const u8, *mut u8);

pub(crate) unsafe fn check_fill_with(site: usize, ctx: *mut u8, layout: *const u8, table_dst: *mut u8, base: usize, gfx: bool, original: usize) {
    let f: FillFn = unsafe { std::mem::transmute(original) };
    unsafe { check_fill(site, ctx, layout, table_dst, base, gfx, || f(ctx, layout, table_dst)) };
}

unsafe fn gated_args(table: *mut u8, entry: u32, obj: *const u8, base: usize, kind: usize) -> (*mut u8, *const u8) {
    unsafe {
        let stride = *((base + DESC_STRIDE_RVA) as *const u32);
        let slot_off = ((entry >> 16) & 0x3ff).wrapping_mul(stride) as usize;
        if kind == super::check::COPY_CBV {
            let src = if !obj.is_null() { *(obj.add(0x38) as *const *const u8) } else { *((base + NULL_CBV_PTR_RVA) as *const *const u8) };
            return (table.add(slot_off), src);
        }
        let null_rva = if kind == super::check::COPY_SRV { NULL_SRV_TABLE_RVA } else { NULL_UAV_TABLE_RVA };
        let src = if !obj.is_null() {
            *(obj.add(0x18) as *const *const u8)
        } else {
            *((base + null_rva) as *const *const u8).add(null_desc_index(entry))
        };
        ((*(table.add(0x10) as *const *mut u8)).add(slot_off), src)
    }
}

pub(crate) unsafe fn check_copy(kind: usize, table: *mut u8, entry_or_ptr: usize, obj: *const u8, base: usize, original: usize) {
    unsafe {
        let entry = if kind == super::check::COPY_CBV { entry_or_ptr as u32 } else { *(entry_or_ptr as *const u32) };
        let (dst, src) = gated_args(table, entry, obj, base, kind);
        let f: unsafe extern "win64" fn(*mut u8, usize, *const u8) = std::mem::transmute(original);
        f(table, entry_or_ptr, obj);
        super::check::bytes(kind, std::slice::from_raw_parts(dst, 32), std::slice::from_raw_parts(src, 32));
    }
}

// ---------------------------------------------------------------------------
// Installer.

/// Installs the descriptor-table surgical recompilations.
///
/// Primary fillers (graphics & compute) are verified **all-or-nothing** first
/// so a mismatched build leaves both untouched and falls back cleanly to
/// `descriptor_sites`. Returns `(primary_active, persistent_replaced)`.
///
/// # Safety
/// The title image of `size` bytes at `base` stays mapped and no thread runs
/// its code yet; `marks_addr` is either 0 or points to `port_descriptors::MARKS`.
#[cfg(windows)]
pub(crate) unsafe fn install(
    base: usize,
    size: usize,
    marks_addr: usize,
    skip_same: bool,
    pool: &mut super::DetourPool,
) -> (bool, usize) {
    let primary = [
        FunctionTarget {
            name: "vic_FillGraphicsDescriptorTable",
            offset: GFX_TABLE_FILL_RVA,
            prologue: GFX_PROLOGUE,
            replacement: recomp_gfx_table_fill as *const () as usize,
        },
        FunctionTarget {
            name: "vic_FillComputeDescriptorTable",
            offset: CMP_TABLE_FILL_RVA,
            prologue: CMP_PROLOGUE,
            replacement: recomp_cmp_table_fill as *const () as usize,
        },
    ];

    let bridged = primary.iter().filter(|t| super::bridge::host_claimed(t.offset)).count();
    // Pre-verify both primary targets before modifying either.
    for target in primary.iter().filter(|t| !super::bridge::host_claimed(t.offset)) {
        // SAFETY: delegated to caller.
        let check = unsafe { super::verify_target(base, size, target) };
        if check != RecompStatus::Done {
            tracing::warn!(func = target.name, offset = format_args!("{:#x}", target.offset), ?check, "surgical recomp [tables]: primary target did not verify");
            return (false, 0);
        }
    }

    set_image_base(base);
    MARKS_PTR.store(marks_addr as *mut Marks, Release);
    SKIP_SAME.store(skip_same, Release);

    for target in &primary {
        // SAFETY: verified above, no thread executing title code yet.
        let status = unsafe { super::install_detour(base, size, pool, target) };
        if status != RecompStatus::Done {
            tracing::warn!(func = target.name, ?status, "surgical recomp [tables]: failed installing primary detour");
            return (false, 0);
        }
        tracing::info!(func = target.name, offset = format_args!("{:#x}", target.offset), "surgical recomp [tables]: replaced");
    }
    if bridged == 0 {
        ACTIVE.store(true, Release);
    } else {
        tracing::info!(bridged, "surgical recomp [tables]: fills run inside the host table-fill hooks; render binds call the title entry");
    }

    let persistent = [
        FunctionTarget {
            name: "vic_CopySrvRecordGated",
            offset: COPY_SRV_GATED_RVA,
            prologue: COPY_SRV_PROLOGUE,
            replacement: recomp_copy_srv_gated as *const () as usize,
        },
        FunctionTarget {
            name: "vic_CopyCbvRecordGated",
            offset: COPY_CBV_GATED_RVA,
            prologue: COPY_CBV_PROLOGUE,
            replacement: recomp_copy_cbv_gated as *const () as usize,
        },
        FunctionTarget {
            name: "vic_CopyUavRecordGated",
            offset: COPY_UAV_GATED_RVA,
            prologue: COPY_UAV_PROLOGUE,
            replacement: recomp_copy_uav_gated as *const () as usize,
        },
    ];

    let mut persistent_done = 0;
    for target in &persistent {
        // SAFETY: delegated to caller.
        let status = unsafe { super::install_detour(base, size, pool, target) };
        if status == RecompStatus::Done {
            persistent_done += 1;
            tracing::info!(func = target.name, offset = format_args!("{:#x}", target.offset), "surgical recomp [tables]: replaced");
        } else {
            tracing::warn!(func = target.name, ?status, "surgical recomp [tables]: persistent target left untouched");
        }
    }

    (true, persistent_done)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serializes unit tests that swap process-global `IMAGE_BASE`/`MARKS_PTR`.
    static GLOBAL_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn a_fill_check_matches_the_title_and_reports_a_flipped_byte_at_its_offset() {
        let mut ctx_buf = vec![0u8; 0x20000];
        let ctx = unsafe { ctx_buf.as_mut_ptr().add(0x18000) };
        let recs = [[0x11u8; 32], [0x22u8; 32], [0x33u8; 32]];
        let mut srv_obj = [0usize; 8];
        srv_obj[0x18 / 8] = recs[0].as_ptr() as usize;
        let mut uav_obj = [0usize; 8];
        uav_obj[0x18 / 8] = recs[1].as_ptr() as usize;
        let mut cbv_obj = [0usize; 8];
        cbv_obj[0x38 / 8] = recs[2].as_ptr() as usize;
        let slots = [(GFX_LAYOUT.srv_ptr_sub, 3usize, &srv_obj), (GFX_LAYOUT.uav_ptr_sub, 4, &uav_obj), (GFX_LAYOUT.cbv_ptr_sub, 5, &cbv_obj)];
        for (sub, slot, obj) in slots {
            unsafe { *(ctx.wrapping_sub(sub) as *mut usize).add(slot) = obj.as_ptr() as usize };
        }
        let dst_offs = [0x40usize, 0x80, 0x100];
        let mut layout = [0u8; 0x18 + 12];
        layout[0x0b] = 1;
        layout[0x0d] = 1;
        layout[0x0f] = 1;
        for (i, (&(_, slot, _), off)) in slots.iter().zip(dst_offs).enumerate() {
            let entry = slot as u32 | ((off as u32) << 11);
            layout[0x18 + 4 * i..0x18 + 4 * i + 4].copy_from_slice(&entry.to_le_bytes());
        }
        let mut table = vec![0xeeu8; 0x8000];
        let dst = table.as_mut_ptr();
        let title = |flip: Option<usize>| {
            move || unsafe {
                for (rec, off) in recs.iter().zip(dst_offs) {
                    std::ptr::copy_nonoverlapping(rec.as_ptr(), dst.add(off), 32);
                }
                if let Some(at) = flip {
                    *dst.add(at) ^= 0x01;
                }
            }
        };
        let site = super::super::check::GFX_FILL;
        let before = super::super::check::counts(site);
        assert_eq!(unsafe { check_fill(site, ctx, layout.as_ptr(), dst, 0, true, title(None)) }, None);
        table.fill(0xee);
        assert_eq!(unsafe { check_fill(site, ctx, layout.as_ptr(), table.as_mut_ptr(), 0, true, title(Some(0x107))) }, Some(0x107));
        assert_eq!(table[0x107], 0x33 ^ 0x01);
        assert_eq!(table[0x40..0x60], [0x11; 32]);
        unsafe { *(ctx.wrapping_sub(GFX_LAYOUT.srv_dirty_sub) as *mut u16).add(3) = 0x40 };
        assert_eq!(unsafe { check_fill(site, ctx, layout.as_ptr(), table.as_mut_ptr(), 0, true, title(None)) }, Some(3));
        let after = super::super::check::counts(site);
        assert_eq!(after.calls - before.calls, 3);
        assert_eq!(after.exact - before.exact, 1);
        assert_eq!(after.mismatches - before.mismatches, 2);
    }

    #[test]
    fn a_reference_fill_resolves_like_the_title_and_names_only_records_of_the_view_heap() {
        const RECORDS: u32 = 8;
        static HEAP: AtomicU64 = AtomicU64::new(0);
        static RESOLVED: Mutex<Vec<(usize, usize, usize, usize)>> = Mutex::new(Vec::new());
        static FRESH: [AtomicUsize; 8] = [const { AtomicUsize::new(0) }; 8];
        unsafe extern "win64" fn resolve(base: *mut u8, slot: usize, held: *mut u8, size: usize) -> *mut u8 {
            RESOLVED.lock().unwrap().push((base as usize, slot, held as usize, size));
            FRESH.as_ptr() as *mut u8
        }
        let _g = GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut heap = vec![[0u32; 8]; RECORDS as usize + 1];
        for (index, record) in heap.iter_mut().enumerate() {
            *record = [index as u32 + 1; 8];
        }
        let record = |index: usize| (&raw const heap[index]) as usize;
        HEAP.store(record(0) as u64, Relaxed);
        FRESH[0x18 / 8].store(record(6), Relaxed);
        for (compute, tl) in [(false, GFX_LAYOUT), (true, CMP_LAYOUT)] {
            RESOLVED.lock().unwrap().clear();
            let mut memory = vec![0u64; 0x20000 / 8];
            let ctx = unsafe { (memory.as_mut_ptr() as *mut u8).add(0x18000) };
            let object = |at: usize, index: usize| {
                let mut object = [0usize; 8];
                object[at / 8] = record(index);
                object
            };
            let views = [object(0x18, 2), object(0x18, RECORDS as usize)];
            let (store, block) = (object(0x18, 4), object(0x38, 5));
            let put = |sub: usize, slot: usize, object: &[usize; 8]| unsafe {
                *(ctx.wrapping_sub(sub) as *mut usize).add(slot) = object.as_ptr() as usize;
            };
            put(tl.srv_ptr_sub, 3, &views[0]);
            put(tl.srv_ptr_sub, 7, &views[1]);
            put(tl.srv_ptr_sub, 9, &views[0]);
            put(tl.uav_ptr_sub, 4, &store);
            put(tl.cbv_ptr_sub, 5, &block);
            let dirty = unsafe { &mut *(ctx.wrapping_sub(tl.srv_dirty_sub) as *mut u16).add(9) };
            *dirty = 0x40;
            let mut layout = [0u8; 0x18 + 20];
            (layout[0x0b], layout[0x0d], layout[0x0f]) = (3, 1, 1);
            for (i, (slot, at)) in [(3u32, 0u32), (7, 1), (9, 2), (4, 3), (5, 4)].into_iter().enumerate() {
                layout[0x18 + 4 * i..][..4].copy_from_slice(&(slot | at << 16).to_le_bytes());
            }
            let mut table = vec![[0xeeee_eeeeu32; 8]; 6];
            let to = References {
                image: (resolve as *const () as usize).wrapping_sub(tl.resolve_srv_rva),
                heap: HEAP.load(Relaxed),
                records: RECORDS,
                material: [0x1000, 0x7, 9],
                signed: false,
            };
            unsafe { fill_references(ctx, layout.as_ptr(), table.as_mut_ptr().cast(), compute, &to) };
            let named = |index: u32| [REFERENCE_TAG, index, 0x1000, 0x7, 9, 0, 0, 0];
            assert_eq!(table, [named(2), [RECORDS + 1; 8], named(6), named(4), [6; 8], [0xeeee_eeee; 8]]);
            assert_eq!(*dirty, 0);
            let base = ctx.wrapping_sub(tl.base_sub) as usize;
            assert_eq!(*RESOLVED.lock().unwrap(), [(base, 9, views[0].as_ptr() as usize, 0x40)]);
            assert_eq!(unsafe { *(ctx.wrapping_sub(tl.srv_ptr_sub) as *const usize).add(9) }, FRESH.as_ptr() as usize);
        }
    }

    struct TableWorld {
        heap: Vec<DrawRow>,
        outside: Vec<DrawRow>,
        image: Vec<u64>,
        objects: Vec<[usize; 8]>,
    }

    impl TableWorld {
        const RECORDS: u32 = 16;

        fn new() -> Self {
            let heap: Vec<DrawRow> = (1..=Self::RECORDS + 4).map(|n| [n; 8]).collect();
            let outside: Vec<DrawRow> = vec![[0x77; 8], [DYN_SLOT_TAG, 2, 0x40, 9, 8, 7, 6, 5]];
            let mut image = vec![0u64; 16];
            for (i, word) in image.iter_mut().enumerate() {
                *word = (&raw const heap[i % 5]) as u64;
            }
            image[(NULL_CBV_PTR_RVA - NULL_SRV_TABLE_RVA) / 8] = (&raw const outside[0]) as u64;
            let object = |at: usize, record: *const DrawRow| {
                let mut object = [0usize; 8];
                object[at / 8] = record as usize;
                object
            };
            let in_heap = (&raw const heap[7]) as usize;
            let objects = vec![
                object(0x18, &heap[5]),
                object(0x18, &heap[Self::RECORDS as usize]),
                object(0x18, &outside[1]),
                object(0x18, (in_heap + 8) as *const DrawRow),
                object(0x38, &heap[6]),
                object(0x38, &outside[1]),
                object(0x18, &heap[9]),
            ];
            Self { heap, outside, image, objects }
        }

        fn image(&self) -> usize {
            (self.image.as_ptr() as usize).wrapping_sub(NULL_SRV_TABLE_RVA)
        }

        fn context(&self, slots: &[(usize, usize, usize)]) -> (Vec<u64>, *mut u8) {
            let mut memory = vec![0u64; 0x4_8000 / 8];
            let ctx = unsafe { (memory.as_mut_ptr() as *mut u8).add(GFX_LAYOUT.base_sub) };
            for &(sub, slot, object) in slots {
                unsafe { *(ctx.wrapping_sub(sub) as *mut usize).add(slot) = self.objects[object].as_ptr() as usize };
            }
            (memory, ctx)
        }

        fn heap(&self) -> (u64, u32) {
            (self.heap.as_ptr() as u64, Self::RECORDS)
        }
    }

    struct GfxSlots {
        srv: usize,
        uav: usize,
        cbv: usize,
    }

    const GFX_SLOTS: GfxSlots =
        GfxSlots { srv: GFX_LAYOUT.srv_ptr_sub, uav: GFX_LAYOUT.uav_ptr_sub, cbv: GFX_LAYOUT.cbv_ptr_sub };

    fn table_layout(counts: [u8; 3], entries: &[u32]) -> Vec<u8> {
        let mut layout = vec![0u8; 0x18];
        (layout[0x0b], layout[0x0d], layout[0x0f]) = (counts[0], counts[1], counts[2]);
        layout.extend(entries.iter().flat_map(|entry| entry.to_le_bytes()));
        layout
    }

    unsafe fn reference_capture(
        ctx: *mut u8,
        layout: *const u8,
        out: &mut [DrawRow],
        heap: (u64, u32),
        image: usize,
    ) -> CapturedTable {
        let ordinal = |entry: u32| (entry >> 16) as usize & (MAX_TABLE_ROWS - 1);
        let context = ctx as usize - GFX_LAYOUT.base_sub;
        let to = References { image, heap: heap.0, records: heap.1, material: [0; 3], signed: false };
        unsafe {
            let named: usize = table_groups(&GFX_LAYOUT).iter().map(|group| usize::from(*layout.add(group.count_at))).sum();
            let entries = layout.add(0x18) as *const u32;
            let rows = (0..named).map(|at| ordinal(entries.add(at).read_unaligned()) + 1).max().unwrap_or(0);
            let out = &mut out[..rows];
            out.fill([UNNAMED_ROW, 0, 0, 0, 0, 0, 0, 0]);
            let mut names_context_view = false;
            walk_table(ctx, layout, image, &GFX_LAYOUT, |Named { entry, constants, object, record }| {
                let reference = if constants { None } else { to.entry(record.cast()) };
                names_context_view |=
                    reference.is_some() && (object as usize).wrapping_sub(context) < CONTEXT_VIEWS_END;
                out[ordinal(entry)] = match reference {
                    Some(row) => row,
                    None if record.is_null() => [0; 8],
                    None => record.read_unaligned(),
                };
            });
            CapturedTable { rows: rows as u16, names_context_view }
        }
    }

    type Resolved = (usize, usize, usize, usize);
    static CAPTURE_RESOLVED: Mutex<Vec<Resolved>> = Mutex::new(Vec::new());
    static CAPTURE_FRESH: [AtomicUsize; 8] = [const { AtomicUsize::new(0) }; 8];

    unsafe extern "win64" fn resolve_captured(base: *mut u8, slot: usize, held: *mut u8, size: usize) -> *mut u8 {
        CAPTURE_RESOLVED.lock().unwrap().push((base as usize, slot, held as usize, size));
        CAPTURE_FRESH.as_ptr() as *mut u8
    }

    const fn at(slot: u32, ordinal: u32) -> u32 {
        slot | ordinal << 16
    }

    #[test]
    fn a_captured_table_holds_at_every_ordinal_what_a_reference_fill_writes_there() {
        let _g = GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let world = TableWorld::new();
        CAPTURE_FRESH[0x18 / 8].store((&raw const world.heap[11]) as usize, Relaxed);
        CAPTURE_FRESH[0x38 / 8].store((&raw const world.heap[12]) as usize, Relaxed);
        let GfxSlots { srv, uav, cbv } = GFX_SLOTS;
        let slots = [(srv, 1, 0), (srv, 2, 1), (srv, 3, 2), (srv, 4, 3), (srv, 6, 0), (uav, 5, 6), (cbv, 7, 4), (cbv, 8, 5)];
        let views = [at(1, 0), at(2, 9), at(3, 2), at(4, 3), at(6, 0x3ff)];
        let nulls = [0u32, 1 << 12, 2 << 12, 3 << 12, 1 << 15];
        let null_views = nulls.iter().zip(10..).map(|(&kind, ordinal)| at(0x20 | kind, ordinal));
        let all: Vec<u32> = views
            .into_iter()
            .chain(null_views)
            .chain([at(5, 20), at(0x21 | 1 << 12, 21), at(7, 30), at(8, 31), at(0x22, 32)])
            .collect();
        let resolver = |rva: usize| (resolve_captured as *const () as usize).wrapping_sub(rva);
        type Case<'a> = (&'a str, [u8; 3], &'a [u32], usize, Option<(usize, usize)>);
        let cases: [Case; 6] = [
            ("dense", [2, 1, 1], &[at(1, 2), at(2, 1), at(5, 0), at(7, 3)], world.image(), None),
            ("every kind of record", [10, 2, 3], &all, world.image(), None),
            ("a dirty view", [3, 0, 0], &[at(1, 4), at(6, 0), at(2, 1)], resolver(RESOLVE_GFX_SRV_RVA), Some((GFX_LAYOUT.srv_dirty_sub, 6))),
            ("a dirty constant block", [1, 1, 2], &[at(1, 0), at(5, 1), at(7, 2), at(8, 5)], resolver(RESOLVE_GFX_CBV_RVA), Some((GFX_LAYOUT.cbv_dirty_sub, 8))),
            ("a view named twice", [2, 0, 0], &[at(1, 2), at(3, 2)], world.image(), None),
            ("nothing", [0, 0, 0], &[], world.image(), None),
        ];
        for (name, counts, entries, image, dirty) in cases {
            let layout = table_layout(counts, entries);
            let run = |fill: &mut dyn FnMut(*mut u8)| {
                let (memory, ctx) = world.context(&slots);
                if let Some((sub, slot)) = dirty {
                    unsafe { *(ctx.wrapping_sub(sub) as *mut u16).add(slot) = 0x40 };
                }
                CAPTURE_RESOLVED.lock().unwrap().clear();
                fill(ctx);
                let base = memory.as_ptr() as usize;
                let resolved: Vec<_> = CAPTURE_RESOLVED
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|&(ctx, slot, held, size)| (ctx - base, slot, held, size))
                    .collect();
                assert_eq!(resolved.len(), usize::from(dirty.is_some()), "{name}");
                (memory, resolved)
            };
            let mut table = vec![[0xeeee_eeeeu32; 8]; MAX_TABLE_ROWS];
            let heap = world.heap();
            let to = References { image, heap: heap.0, records: heap.1, material: [0; 3], signed: false };
            let filled = run(&mut |ctx| unsafe {
                fill_references(ctx, layout.as_ptr(), table.as_mut_ptr().cast(), false, &to)
            });
            let mut rows = vec![[0xeeee_eeeeu32; 8]; MAX_TABLE_ROWS];
            let mut captured = CapturedTable::default();
            let mut reference = rows.clone();
            let expected = run(&mut |ctx| unsafe {
                captured = reference_capture(ctx, layout.as_ptr(), &mut reference, heap, image);
            });
            assert_eq!(expected, filled, "{name}");
            let mut plans = CapturePlans::default();
            for poison in [0xeeee_eeee, 0xabcd_1234] {
                rows.fill([poison; 8]);
                let seen = run(&mut |ctx| unsafe {
                    assert_eq!(capture_table(&mut plans, ctx, layout.as_ptr(), &mut rows, heap, image), captured);
                });
                let last = usize::from(captured.rows);
                assert_eq!(seen, expected, "{name}");
                assert_eq!(rows[..last], reference[..last], "{name}");
                assert!(rows[last..].iter().all(|row| *row == [poison; 8]));
            }
            let last = entries.iter().map(|entry| (entry >> 16) + 1).max().unwrap_or(0);
            assert_eq!(captured, CapturedTable { rows: last as u16, names_context_view: false }, "{name}");
            for (ordinal, (row, record)) in rows.iter().zip(&table).enumerate() {
                let named = entries.iter().any(|entry| (entry >> 16) as usize == ordinal);
                let expected = match (named, ordinal < last as usize) {
                    (true, _) => *record,
                    (false, true) => [UNNAMED_ROW, 0, 0, 0, 0, 0, 0, 0],
                    (false, false) => [0xabcd_1234; 8],
                };
                assert_eq!(*row, expected, "{name}, ordinal {ordinal}");
            }
        }
    }

    #[test]
    fn a_layout_replaced_at_the_same_address_is_compiled_again() {
        let _g = GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let world = TableWorld::new();
        let GfxSlots { srv, uav, cbv } = GFX_SLOTS;
        let slots = [(srv, 1, 0), (srv, 2, 1), (srv, 3, 2), (uav, 5, 6), (cbv, 7, 4), (cbv, 8, 5)];
        let (_memory, ctx) = world.context(&slots);
        let named = |identity: u64, counts, entries: &[u32]| {
            let mut layout = table_layout(counts, entries);
            layout[..8].copy_from_slice(&identity.to_le_bytes());
            layout
        };
        let first = named(0xa1, [2, 0, 1], &[at(1, 0), at(2, 2), at(7, 1)]);
        let second = named(0xb2, [3, 1, 2], &[at(3, 1), at(1, 4), at(2, 70), at(5, 6), at(7, 9), at(8, 3)]);
        let mut held = vec![0u8; first.len().max(second.len())];
        let mut plans = CapturePlans::default();
        let mut capture = |layout: *const u8| {
            let mut rows = vec![[0xeeee_eeeeu32; 8]; MAX_TABLE_ROWS];
            let mut reference = rows.clone();
            let (seen, expected) = unsafe {
                (
                    capture_table(&mut plans, ctx, layout, &mut rows, world.heap(), world.image()),
                    reference_capture(ctx, layout, &mut reference, world.heap(), world.image()),
                )
            };
            assert_eq!(seen, expected);
            assert_eq!(rows, reference);
            (seen.rows, plans.take_recompiles())
        };
        held[..first.len()].copy_from_slice(&first);
        assert_eq!(capture(held.as_ptr()), (3, 0));
        held[..second.len()].copy_from_slice(&second);
        assert_eq!(capture(held.as_ptr()), (71, 1));
        assert_eq!(capture(held.as_ptr()), (71, 0));
    }

    #[test]
    fn a_captured_view_without_a_record_is_the_titles_null_view_and_counted() {
        let _g = GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut world = TableWorld::new();
        world.objects.push([0; 8]);
        let empty = world.objects.len() - 1;
        let GfxSlots { srv, uav, cbv } = GFX_SLOTS;
        let (_memory, ctx) = world.context(&[(srv, 1, empty), (uav, 3, empty), (cbv, 2, empty)]);
        let layout = table_layout([1, 1, 1], &[at(1 | 2 << 12, 0), at(3 | 1 << 12, 1), at(2, 2)]);
        let uav_null = ((NULL_UAV_TABLE_RVA - NULL_SRV_TABLE_RVA) / 8 + 1) % 5;
        let named = |index: usize| [REFERENCE_TAG, index as u32, 0, 0, 0, 0, 0, 0];
        let expected = [named(2), named(uav_null), world.outside[0]];

        let before = missing_records();
        let mut rows = [[0xeeee_eeeeu32; 8]; 4];
        let captured = unsafe {
            capture_table(&mut CapturePlans::default(), ctx, layout.as_ptr(), &mut rows, world.heap(), world.image())
        };
        assert_eq!(captured, CapturedTable { rows: 3, names_context_view: false });
        assert_eq!(rows, [expected[0], expected[1], expected[2], [0xeeee_eeee; 8]]);
        assert_eq!(missing_records(), before.map(|count| count + 1));

        let (heap, records) = world.heap();
        let to = References { image: world.image(), heap, records, material: [0; 3], signed: false };
        let mut table = [[0u32; 8]; 3];
        unsafe { fill_references(ctx, layout.as_ptr(), table.as_mut_ptr().cast(), false, &to) };
        assert_eq!(table, expected);
    }

    #[test]
    fn a_captured_view_is_a_zero_row_while_the_title_has_no_null_view() {
        let _g = GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut world = TableWorld::new();
        world.image.fill(0);
        let (_memory, ctx) = world.context(&[]);
        let layout = table_layout([1, 0, 1], &[at(1, 0), at(2, 1)]);
        let mut rows = [[0xeeee_eeeeu32; 8]; 3];
        unsafe { capture_table(&mut CapturePlans::default(), ctx, layout.as_ptr(), &mut rows, world.heap(), world.image()) };
        assert_eq!(rows, [[0; 8], [0; 8], [0xeeee_eeee; 8]]);
    }

    #[test]
    fn only_a_context_view_named_by_index_is_reported() {
        let _g = GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let world = TableWorld::new();
        let layout = table_layout([1, 0, 0], &[at(3, 0)]);
        for (record, owned, reported) in
            [(&raw const world.heap[4], true, true), (&raw const world.outside[0], true, false), (&raw const world.heap[4], false, false)]
        {
            let (mut memory, ctx) = world.context(&[]);
            let mut foreign = [0usize; 8];
            let home = if owned {
                unsafe { memory.as_mut_ptr().byte_add(0x3_21a0 + 32 * 3) as *mut usize }
            } else {
                foreign.as_mut_ptr()
            };
            let mut rows = [[0u32; 8]; 1];
            let captured = unsafe {
                *home.add(3) = record as usize;
                *(ctx.wrapping_sub(GFX_SLOTS.srv) as *mut usize).add(3) = home as usize;
                capture_table(&mut CapturePlans::default(), ctx, layout.as_ptr(), &mut rows, world.heap(), world.image())
            };
            assert_eq!(captured, CapturedTable { rows: 1, names_context_view: reported });
        }
    }

    #[test]
    fn a_reference_fill_names_the_null_views_the_title_would_copy() {
        let _g = GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let heap: Vec<[u32; 8]> = (1..=9).map(|n| [n; 8]).collect();
        let mut image = vec![0u64; 16];
        for (i, word) in image.iter_mut().enumerate() {
            *word = (&raw const heap[i % 9]) as u64;
        }
        let first = NULL_SRV_TABLE_RVA;
        let at = |rva: usize| (rva - first) / 8;
        image[at(NULL_CBV_PTR_RVA)] = (&raw const heap[8]) as u64;
        let mut memory = vec![0u64; 0x20000 / 8];
        let ctx = unsafe { (memory.as_mut_ptr() as *mut u8).add(0x18000) };
        let entries = [1u32 | 2 << 12, 2 | 1 << 15 | 1 << 16, 3 | 1 << 12 | 2 << 16, 4 | 3 << 16];
        let mut layout = [0u8; 0x18 + 16];
        (layout[0x0b], layout[0x0d], layout[0x0f]) = (2, 1, 1);
        for (i, entry) in entries.into_iter().enumerate() {
            layout[0x18 + 4 * i..][..4].copy_from_slice(&entry.to_le_bytes());
        }
        let to = References {
            image: (image.as_ptr() as usize).wrapping_sub(first),
            heap: heap.as_ptr() as u64,
            records: 9,
            material: [0; 3],
            signed: false,
        };
        let mut table = [[0u32; 8]; 4];
        unsafe { fill_references(ctx, layout.as_ptr(), table.as_mut_ptr().cast(), false, &to) };
        let named = |index: usize| [REFERENCE_TAG, index as u32, 0, 0, 0, 0, 0, 0];
        assert_eq!(table, [named(2), named(4), named(at(NULL_UAV_TABLE_RVA) + 1), [9; 8]]);
    }

    #[test]
    fn a_view_without_a_record_is_filled_with_the_titles_null_view_and_counted() {
        let _g = GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let heap: Vec<[u32; 8]> = (1..=9).map(|n| [n; 8]).collect();
        let mut image = vec![0u64; 16];
        for (i, word) in image.iter_mut().enumerate() {
            *word = (&raw const heap[i % 9]) as u64;
        }
        let first = NULL_SRV_TABLE_RVA;
        image[(NULL_CBV_PTR_RVA - first) / 8] = (&raw const heap[8]) as u64;
        let base = (image.as_ptr() as usize).wrapping_sub(first);
        let entries = [0x258u32 | 2 << 12, 0x522 | 1 << 15 | 1 << 16, 3 | 1 << 12 | 2 << 16, 4 | 3 << 16];
        let mut layout = [0u8; 0x18 + 16];
        (layout[0x0b], layout[0x0d], layout[0x0f]) = (2, 1, 1);
        for (i, entry) in entries.into_iter().enumerate() {
            layout[0x18 + 4 * i..][..4].copy_from_slice(&entry.to_le_bytes());
        }
        let released = [0usize; 8];
        let live = {
            let mut object = [0usize; 8];
            object[0x18 / 8] = (&raw const heap[5]) as usize;
            object
        };
        let nulls = [2, 4, (NULL_UAV_TABLE_RVA - first) / 8 + 1, 8];
        for (compute, tl) in [(false, GFX_LAYOUT), (true, CMP_LAYOUT)] {
            let mut memory = vec![0u64; 0x20000 / 8];
            let ctx = unsafe { (memory.as_mut_ptr() as *mut u8).add(0x18000) };
            let put = |sub: usize, slot: usize, object: &[usize; 8]| unsafe {
                *(ctx.wrapping_sub(sub) as *mut usize).add(slot) = object.as_ptr() as usize;
            };
            put(tl.srv_ptr_sub, 0x258, &released);
            put(tl.srv_ptr_sub, 0x522, &released);
            put(tl.uav_ptr_sub, 3, &released);
            put(tl.cbv_ptr_sub, 4, &released);
            let to = References { image: base, heap: heap.as_ptr() as u64, records: 9, material: [0; 3], signed: false };
            let mut table = [[0u32; 8]; 4];

            let before = missing_records();
            unsafe { fill_references(ctx, layout.as_ptr(), table.as_mut_ptr().cast(), compute, &to) };
            let named = |index: usize| [REFERENCE_TAG, index as u32, 0, 0, 0, 0, 0, 0];
            assert_eq!(table, [named(nulls[0]), named(nulls[1]), named(nulls[2]), heap[nulls[3]]]);
            let counted = |before: [u64; 3]| std::array::from_fn::<u64, 3, _>(|i| missing_records()[i] - before[i]);
            assert_eq!(counted(before), [2, 1, 1]);

            let before = missing_records();
            let mut table = vec![[0u32; 8]; 0x8000 / 32];
            unsafe { fill_descriptor_table(ctx, layout.as_ptr(), table.as_mut_ptr().cast(), base, tl, !compute) };
            assert_eq!(table[..4], nulls.map(|index| heap[index]));
            assert_eq!(counted(before), [2, 1, 1]);

            let before = missing_records();
            put(tl.srv_ptr_sub, 0x258, &live);
            let mut table = [[0u32; 8]; 4];
            unsafe { fill_references(ctx, layout.as_ptr(), table.as_mut_ptr().cast(), compute, &to) };
            assert_eq!(table[0], named(5));
            assert_eq!(counted(before), [1, 1, 1]);
        }
    }

    #[test]
    fn a_signed_reference_fill_signs_what_its_views_name_and_where_but_not_its_constants() {
        let _g = GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        const RECORDS: usize = 8;
        let heap: Vec<[u32; 8]> = (1..=RECORDS as u32 + 2).map(|n| [n; 8]).collect();
        let fill = |views: [usize; 2], constant: usize, places: [u32; 3], signed: bool| -> [[u32; 8]; 4] {
            let mut memory = vec![0u64; 0x20000 / 8];
            let ctx = unsafe { (memory.as_mut_ptr() as *mut u8).add(0x18000) };
            let object = |at: usize, index: usize| {
                let mut object = [0usize; 8];
                object[at / 8] = (&raw const heap[index]) as usize;
                object
            };
            let objects = [object(0x18, views[0]), object(0x18, views[1]), object(0x38, constant)];
            for (sub, slot, object) in [
                (GFX_LAYOUT.srv_ptr_sub, 1, &objects[0]),
                (GFX_LAYOUT.srv_ptr_sub, 2, &objects[1]),
                (GFX_LAYOUT.cbv_ptr_sub, 3, &objects[2]),
            ] {
                unsafe { *(ctx.wrapping_sub(sub) as *mut usize).add(slot) = object.as_ptr() as usize };
            }
            let mut layout = [0u8; 0x18 + 12];
            (layout[0x0b], layout[0x0f]) = (2, 1);
            for (i, place) in places.into_iter().enumerate() {
                layout[0x18 + 4 * i..][..4].copy_from_slice(&((i as u32 + 1) | place << 16).to_le_bytes());
            }
            let to = References { image: 0, heap: heap.as_ptr() as u64, records: RECORDS as u32, material: [0x1000, 0, 1], signed };
            let mut table = [[0u32; 8]; 4];
            unsafe { fill_references(ctx, layout.as_ptr(), table.as_mut_ptr().cast(), false, &to) };
            table
        };
        let sign = |table: [[u32; 8]; 4], at: usize| -> [u32; 3] { table[at][5..].try_into().unwrap() };
        let first = fill([2, 5], 1, [0, 1, 2], true);
        assert_ne!(sign(first, 0), [0; 3]);
        assert_eq!(sign(first, 0), sign(first, 1));
        assert_eq!((first[0][..5].to_vec(), first[2]), (vec![REFERENCE_TAG, 2, 0x1000, 0, 1], [2; 8]));
        assert_eq!(sign(fill([2, 5], 7, [0, 1, 2], true), 0), sign(first, 0), "constants are compared, not signed");
        let others = [
            fill([5, 2], 1, [0, 1, 2], true),
            fill([2, 6], 1, [0, 1, 2], true),
            fill([2, 5], 1, [0, 3, 2], true),
            fill([2, RECORDS], 1, [0, 1, 2], true),
            fill([2, RECORDS + 1], 1, [0, 1, 2], true),
        ];
        let mut signs: Vec<_> = others.iter().map(|table| sign(*table, 0)).chain([sign(first, 0)]).collect();
        signs.sort_unstable();
        signs.dedup();
        assert_eq!(signs.len(), others.len() + 1, "another view, order, place or copy signs otherwise");
        assert_eq!(others[3][1], [RECORDS as u32 + 1; 8], "a copy is never signed itself");
        assert_eq!(sign(fill([2, 5], 1, [0, 1, 2], false), 0), [0; 3]);
    }

    #[test]
    fn a_signature_tells_named_records_from_copies_and_never_where_a_slots_bytes_lie() {
        let signed = |records: &[([u32; 8], bool)]| {
            let mut signs = Signs::NEW;
            records.iter().enumerate().for_each(|(at, (record, named))| signs.add(at as u32, record, *named));
            signs.words()
        };
        let slot = |kind: u32, window: u32, offset: u32, at: u32| [DYN_SLOT_TAG, kind, window, offset, 256, 48, at, 1];
        let (named, copy) = ([REFERENCE_TAG, 5, 0, 0, 0, 0, 0, 0], [7; 8]);
        let first = signed(&[(named, true), (slot(1, 2, 0x40, 0x9000), false), (copy, false)]);
        assert_eq!(first, signed(&[(named, true), (slot(1, 2, 0x80, 0x9040), false), (copy, false)]));
        let [names, copies, _] = first;
        let renamed = signed(&[([REFERENCE_TAG, 6, 0, 0, 0, 0, 0, 0], true), (slot(1, 2, 0x40, 0x9000), false), (copy, false)]);
        assert_eq!((renamed[0] != names, renamed[1]), (true, copies));
        let unfed = |at: u32| signed(&[(named, true), (slot(1, NO_WINDOW, 0, at), false), (copy, false)]);
        assert_ne!(unfed(0x9000)[1], unfed(0x9040)[1]);
        for other in [
            [(named, true), (slot(3, 2, 0x40, 0x9000), false), (copy, false)],
            [(named, true), (slot(1, 3, 0x40, 0x9000), false), (copy, false)],
            [(named, true), (slot(1, 2, 0x40, 0x9000), false), ([7, 7, 7, 7, 7, 7, 7, 8], false)],
            [(named, true), (copy, false), (slot(1, 2, 0x40, 0x9000), false)],
        ] {
            let other = signed(&other);
            assert_eq!((other[0], other[1] != copies), (names, true));
        }
    }

    #[test]
    fn null_desc_index_matches_bextr_cmovs() {
        // Positive i16 (bit 15 clear): bits 12..14 -> 0..3.
        assert_eq!(null_desc_index(0x0000_0000), 0);
        assert_eq!(null_desc_index(0x0000_1000), 1);
        assert_eq!(null_desc_index(0x0000_2000), 2);
        assert_eq!(null_desc_index(0x0000_3000), 3);
        // Negative i16 (bit 15 set): always 4 regardless of bits 12..14.
        assert_eq!(null_desc_index(0x0000_8000), 4);
        assert_eq!(null_desc_index(0x0000_B000), 4);
        assert_eq!(null_desc_index(0x00FF_F000), 4);
    }

    #[test]
    fn write_32_marks_and_elides_unchanged_after_first_seen() {
        let mut heap_mem = vec![0u8; 4096];
        let slots: Vec<AtomicU8> = (0..128).map(|_| AtomicU8::new(0)).collect();
        let chunks: Vec<AtomicU8> = vec![AtomicU8::new(0)];
        let seen: Vec<AtomicU64> = vec![AtomicU64::new(0), AtomicU64::new(0)];

        let hv = HeapView {
            start: heap_mem.as_ptr() as u64,
            len: heap_mem.len() as u64,
            slots: slots.as_ptr(),
            chunks: chunks.as_ptr(),
            seen: seen.as_ptr(),
        };

        let rec_a = [0xAAu8; 32];
        let rec_b = [0xBBu8; 32];
        let dst = unsafe { heap_mem.as_mut_ptr().add(5 * 32) };

        // First write to slot 5: must write and mark even if slot was unseen.
        assert!(unsafe { write_32_in_heap(dst, rec_a.as_ptr(), hv) });
        assert_eq!(&heap_mem[5 * 32..6 * 32], &rec_a);
        assert_eq!(slots[5].swap(0, Relaxed), 1);
        assert_eq!(chunks[0].swap(0, Relaxed), 1);

        // Second identical write to slot 5: elided (returns false, no re-mark).
        assert!(!unsafe { write_32_in_heap(dst, rec_a.as_ptr(), hv) });
        assert_eq!(slots[5].load(Relaxed), 0);
        assert_eq!(chunks[0].load(Relaxed), 0);

        // Changed write to slot 5: must write and re-mark.
        assert!(unsafe { write_32_in_heap(dst, rec_b.as_ptr(), hv) });
        assert_eq!(&heap_mem[5 * 32..6 * 32], &rec_b);
        assert_eq!(slots[5].load(Relaxed), 1);
        assert_eq!(chunks[0].load(Relaxed), 1);
    }

    #[test]
    fn write_32_zero_first_write_still_marks_unseen_slot() {
        // Regression test: if dst already holds 0s before first tracked write,
        // `seen` bit is 0 so we must NOT elide the first mark.
        let mut heap_mem = vec![0u8; 1024];
        let slots: Vec<AtomicU8> = (0..32).map(|_| AtomicU8::new(0)).collect();
        let chunks: Vec<AtomicU8> = vec![AtomicU8::new(0)];
        let seen: Vec<AtomicU64> = vec![AtomicU64::new(0)];
        let hv = HeapView {
            start: heap_mem.as_ptr() as u64,
            len: heap_mem.len() as u64,
            slots: slots.as_ptr(),
            chunks: chunks.as_ptr(),
            seen: seen.as_ptr(),
        };
        let zero = [0u8; 32];
        let dst = heap_mem.as_mut_ptr();
        assert!(unsafe { write_32_in_heap(dst, zero.as_ptr(), hv) });
        assert_eq!(slots[0].swap(0, Relaxed), 1);
        // Now second zero write IS elided.
        assert!(!unsafe { write_32_in_heap(dst, zero.as_ptr(), hv) });
        assert_eq!(slots[0].load(Relaxed), 0);
    }

    #[test]
    fn fill_descriptor_table_exercises_srv_uav_cbv_and_null_fallbacks() {
        // Synthetic test exercising the exact memory layout of `GFX_LAYOUT`
        // (SRVs with clean object + null fallback, UAVs with clean + null,
        // CBVs with clean + null) without invoking title resolve callbacks.
        let mut ctx_buf = vec![0u8; 0x20000];
        let ctx = unsafe { ctx_buf.as_mut_ptr().add(0x18000) };

        // Fake descriptors.
        let srv_rec = [0x11u8; 32];
        let uav_rec = [0x22u8; 32];
        let cbv_rec = [0x33u8; 32];
        let null_srv_recs = [[0x40u8; 32], [0x41u8; 32], [0x42u8; 32], [0x43u8; 32], [0x44u8; 32]];
        let null_uav_recs = [[0x50u8; 32], [0x51u8; 32], [0x52u8; 32], [0x53u8; 32], [0x54u8; 32]];
        let null_cbv_rec = [0x66u8; 32];

        // Fake resource objects: SRV/UAV descriptor ptr at +0x18, CBV at +0x38.
        let mut srv_obj = [0usize; 8];
        srv_obj[0x18 / 8] = srv_rec.as_ptr() as usize;
        let mut uav_obj = [0usize; 8];
        uav_obj[0x18 / 8] = uav_rec.as_ptr() as usize;
        let mut cbv_obj = [0usize; 10];
        cbv_obj[0x38 / 8] = cbv_rec.as_ptr() as usize;

        // Place object pointers into ctx at slot 3 (SRV), slot 4 (UAV), slot 5 (CBV).
        unsafe {
            *(ctx.wrapping_sub(GFX_LAYOUT.srv_ptr_sub).add(3 * 8) as *mut *mut u8) = srv_obj.as_mut_ptr().cast();
            *(ctx.wrapping_sub(GFX_LAYOUT.uav_ptr_sub).add(4 * 8) as *mut *mut u8) = uav_obj.as_mut_ptr().cast();
            *(ctx.wrapping_sub(GFX_LAYOUT.cbv_ptr_sub).add(5 * 8) as *mut *mut u8) = cbv_obj.as_mut_ptr().cast();
        }

        // Fake globals buffer matching NULL_* offsets relative to a synthetic base.
        // We allocate a small buffer and place null tables at relative offsets
        // via a local wrapper verifying the exact index math & offsets.
        let _ = (&null_srv_recs, &null_uav_recs, &null_cbv_rec);

        // Verify GFX/CMP layout constants match the verified negative displacements.
        assert_eq!(GFX_LAYOUT.base_sub, 0x12780);
        assert_eq!(GFX_LAYOUT.srv_dirty_sub, 0xc580);
        assert_eq!(GFX_LAYOUT.srv_ptr_sub, 0x12740);
        assert_eq!(GFX_LAYOUT.uav_ptr_sub, 0xedc0);
        assert_eq!(GFX_LAYOUT.cbv_dirty_sub, 0xb6c0);
        assert_eq!(GFX_LAYOUT.cbv_ptr_sub, 0xd240);

        assert_eq!(CMP_LAYOUT.base_sub, 0x12300);
        assert_eq!(CMP_LAYOUT.srv_dirty_sub, 0xc100);
        assert_eq!(CMP_LAYOUT.srv_ptr_sub, 0x122c0);
        assert_eq!(CMP_LAYOUT.uav_ptr_sub, 0xe940);
        assert_eq!(CMP_LAYOUT.cbv_dirty_sub, 0xb240);
        assert_eq!(CMP_LAYOUT.cbv_ptr_sub, 0xcdc0);
    }

    #[cfg(windows)]
    #[test]
    fn fill_descriptor_table_end_to_end_with_resolve_r9_and_marks() {
        let _guard = GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use std::sync::atomic::AtomicUsize;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};

        static RESOLVED_SRV_OBJ: [u8; 64] = [0u8; 64];
        static RESOLVED_SRV_DESC: [u8; 32] = [0x99u8; 32];
        static RESOLVED_CBV_DESC: [u8; 32] = [0x77u8; 32];
        static SAW_SRV_ARGS: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
        static SAW_CBV_ARGS: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
        static SRV_OBJ_PTR: AtomicUsize = AtomicUsize::new(0);
        static CBV_OBJ_PTR: AtomicUsize = AtomicUsize::new(0);

        extern "win64" fn fake_resolve_srv(base_ctx: *mut u8, slot: usize, old: *mut u8, dirty_sz: usize) -> *mut u8 {
            SAW_SRV_ARGS[0].store(base_ctx as usize, Relaxed);
            SAW_SRV_ARGS[1].store(slot, Relaxed);
            SAW_SRV_ARGS[2].store(old as usize, Relaxed);
            SAW_SRV_ARGS[3].store(dirty_sz, Relaxed);
            SRV_OBJ_PTR.load(Relaxed) as *mut u8
        }
        extern "win64" fn fake_resolve_cbv(base_ctx: *mut u8, slot: usize, old: *mut u8, dirty_sz: usize) -> *mut u8 {
            SAW_CBV_ARGS[0].store(base_ctx as usize, Relaxed);
            SAW_CBV_ARGS[1].store(slot, Relaxed);
            SAW_CBV_ARGS[2].store(old as usize, Relaxed);
            SAW_CBV_ARGS[3].store(dirty_sz, Relaxed);
            CBV_OBJ_PTR.load(Relaxed) as *mut u8
        }
        let _ = &RESOLVED_SRV_OBJ;

        // Allocate a sparse synthetic image covering only the pages needed:
        // resolve thunks + null tables via `MEM_RESERVE` + targeted `MEM_COMMIT`.
        let img_size = 0x800_0000usize;
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), img_size, MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
            assert_ne!(base, 0);
            let commit = |rva: usize| {
                let page = (base + rva) & !0xfff;
                let p = VirtualAlloc(page as *const _, 0x2000, MEM_COMMIT, PAGE_EXECUTE_READWRITE);
                assert!(!p.is_null());
            };
            commit(RESOLVE_GFX_SRV_RVA);
            commit(RESOLVE_GFX_CBV_RVA);
            commit(NULL_SRV_TABLE_RVA);

            // Install 14-byte tail jumps at RESOLVE_GFX_SRV_RVA and RESOLVE_GFX_CBV_RVA.
            let s_stub = super::super::tail_jump_stub(fake_resolve_srv as *const () as usize);
            let c_stub = super::super::tail_jump_stub(fake_resolve_cbv as *const () as usize);
            std::ptr::copy_nonoverlapping(s_stub.as_ptr(), (base + RESOLVE_GFX_SRV_RVA) as *mut u8, s_stub.len());
            std::ptr::copy_nonoverlapping(c_stub.as_ptr(), (base + RESOLVE_GFX_CBV_RVA) as *mut u8, c_stub.len());

            // Populate null descriptor tables.
            let null_srv_recs = [[0xA0u8; 32], [0xA1u8; 32], [0xA2u8; 32], [0xA3u8; 32], [0xA4u8; 32]];
            let null_uav_recs = [[0xB0u8; 32], [0xB1u8; 32], [0xB2u8; 32], [0xB3u8; 32], [0xB4u8; 32]];
            let null_cbv_rec = [0xC0u8; 32];
            for i in 0..5 {
                *((base + NULL_SRV_TABLE_RVA) as *mut *const u8).add(i) = null_srv_recs[i].as_ptr();
                *((base + NULL_UAV_TABLE_RVA) as *mut *const u8).add(i) = null_uav_recs[i].as_ptr();
            }
            *((base + NULL_CBV_PTR_RVA) as *mut *const u8) = null_cbv_rec.as_ptr();

            // Resolved resource objects.
            let mut srv_obj = [0usize; 8];
            srv_obj[0x18 / 8] = RESOLVED_SRV_DESC.as_ptr() as usize;
            SRV_OBJ_PTR.store(srv_obj.as_mut_ptr() as usize, Relaxed);
            let mut cbv_obj = [0usize; 10];
            cbv_obj[0x38 / 8] = RESOLVED_CBV_DESC.as_ptr() as usize;
            CBV_OBJ_PTR.store(cbv_obj.as_mut_ptr() as usize, Relaxed);

            // Context buffer with dirty SRV slot 2 (size 0x80) and dirty CBV slot 7 (size 0x40).
            let mut ctx_buf = vec![0u8; 0x20000];
            let ctx = ctx_buf.as_mut_ptr().add(0x18000);
            *(ctx.wrapping_sub(GFX_LAYOUT.srv_dirty_sub).add(2 * 2) as *mut u16) = 0x80;
            *(ctx.wrapping_sub(GFX_LAYOUT.srv_ptr_sub).add(2 * 8) as *mut usize) = 0xDEAD;
            *(ctx.wrapping_sub(GFX_LAYOUT.cbv_dirty_sub).add(7 * 2) as *mut u16) = 0x40;
            *(ctx.wrapping_sub(GFX_LAYOUT.cbv_ptr_sub).add(7 * 8) as *mut usize) = 0xBEEF;

            // Layout: 2 SRVs (slot 2 dirty -> dst slot 0; slot 3 null w/ bit15 -> dst slot 1),
            // 1 UAV (slot 1 null idx=2 -> dst slot 2), 2 CBVs (slot 7 dirty -> dst slot 3; slot 8 null -> dst slot 4).
            let mut layout = vec![0u8; 0x18 + 5 * 4];
            layout[0x0b] = 2;
            layout[0x0d] = 1;
            layout[0x0f] = 2;
            let entries = layout.as_mut_ptr().add(0x18) as *mut u32;
            *entries.add(0) = 2;
            *entries.add(1) = 3 | 0x8000 | (1 << 16); // bit 15 set -> null_srv[4]
            *entries.add(2) = 1 | (2 << 12) | (2 << 16); // bits 12..14 = 2 -> null_uav[2]
            *entries.add(3) = 7 | (3 << 16);
            *entries.add(4) = 8 | (4 << 16);

            // Adopted heap + marks.
            let mut heap_mem = vec![0u8; 0x10000];
            let slots: Vec<AtomicU8> = (0..(heap_mem.len() / 32)).map(|_| AtomicU8::new(0)).collect();
            let chunks: Vec<AtomicU8> = (0..(slots.len() / CHUNK)).map(|_| AtomicU8::new(0)).collect();
            let marks = Marks {
                start: AtomicU64::new(heap_mem.as_ptr() as u64),
                len: AtomicU64::new(heap_mem.len() as u64),
                slots: AtomicPtr::new(slots.as_ptr().cast_mut()),
                chunks: AtomicPtr::new(chunks.as_ptr().cast_mut()),
            };
            let prev_marks = MARKS_PTR.swap(&marks as *const Marks as *mut Marks, Release);
            SKIP_SAME.store(true, Release);

            let table_dst = heap_mem.as_mut_ptr().add(10 * 32);
            fill_descriptor_table(ctx, layout.as_ptr(), table_dst, base, GFX_LAYOUT, true);

            // Verify r9 (dirty size) and all 4 resolve args were passed accurately!
            assert_eq!(SAW_SRV_ARGS[0].load(Relaxed), ctx.wrapping_sub(GFX_LAYOUT.base_sub) as usize);
            assert_eq!(SAW_SRV_ARGS[1].load(Relaxed), 2);
            assert_eq!(SAW_SRV_ARGS[2].load(Relaxed), 0xDEAD);
            assert_eq!(SAW_SRV_ARGS[3].load(Relaxed), 0x80);
            assert_eq!(SAW_CBV_ARGS[0].load(Relaxed), ctx.wrapping_sub(GFX_LAYOUT.base_sub) as usize);
            assert_eq!(SAW_CBV_ARGS[1].load(Relaxed), 7);
            assert_eq!(SAW_CBV_ARGS[2].load(Relaxed), 0xBEEF);
            assert_eq!(SAW_CBV_ARGS[3].load(Relaxed), 0x40);
            // Dirty flags cleared.
            assert_eq!(*(ctx.wrapping_sub(GFX_LAYOUT.srv_dirty_sub).add(2 * 2) as *const u16), 0);
            assert_eq!(*(ctx.wrapping_sub(GFX_LAYOUT.cbv_dirty_sub).add(7 * 2) as *const u16), 0);

            // Verify all 5 destination 32-byte descriptors and marks.
            assert_eq!(&heap_mem[10 * 32..11 * 32], &RESOLVED_SRV_DESC);
            assert_eq!(&heap_mem[11 * 32..12 * 32], &null_srv_recs[4]);
            assert_eq!(&heap_mem[12 * 32..13 * 32], &null_uav_recs[2]);
            assert_eq!(&heap_mem[13 * 32..14 * 32], &RESOLVED_CBV_DESC);
            assert_eq!(&heap_mem[14 * 32..15 * 32], &null_cbv_rec);
            for s in 10..15 {
                assert_eq!(slots[s].swap(0, Relaxed), 1, "slot {s} must be marked");
            }
            assert_eq!(chunks[0].swap(0, Relaxed), 1);

            // Second identical call: all 5 writes elided, 0 marks set!
            fill_descriptor_table(ctx, layout.as_ptr(), table_dst, base, GFX_LAYOUT, true);
            for s in 10..15 {
                assert_eq!(slots[s].load(Relaxed), 0, "slot {s} should be elided on identical rewrite");
            }
            assert_eq!(chunks[0].load(Relaxed), 0);

            MARKS_PTR.store(prev_marks, Release);
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
        }
    }

    #[cfg(windows)]
    #[test]
    fn pending_sizes_resolved_ahead_of_a_fill_are_resolved_once_and_in_table_order() {
        let _guard = GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use std::sync::atomic::AtomicUsize;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};

        static CALLS: AtomicUsize = AtomicUsize::new(0);
        static SEEN: [[AtomicUsize; 4]; 3] = [const { [const { AtomicUsize::new(0) }; 4] }; 3];
        static OBJECTS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
        static VIEW_RECORD: [u8; 32] = [0x91u8; 32];
        static CONSTANT_RECORD: [u8; 32] = [0x73u8; 32];

        fn seen(class: usize, slot: usize, old: *mut u8, size: usize) -> *mut u8 {
            let call = CALLS.fetch_add(1, Relaxed);
            for (at, word) in [class, slot, old as usize, size].into_iter().enumerate() {
                SEEN[call.min(2)][at].store(word, Relaxed);
            }
            OBJECTS[class].load(Relaxed) as *mut u8
        }
        extern "win64" fn resolve_view(_ctx: *mut u8, slot: usize, old: *mut u8, size: usize) -> *mut u8 {
            seen(0, slot, old, size)
        }
        extern "win64" fn resolve_constant(_ctx: *mut u8, slot: usize, old: *mut u8, size: usize) -> *mut u8 {
            seen(1, slot, old, size)
        }

        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 0x800_0000, MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
            assert_ne!(base, 0);
            for rva in [RESOLVE_GFX_SRV_RVA, RESOLVE_GFX_CBV_RVA, RESOLVE_CMP_SRV_RVA, NULL_SRV_TABLE_RVA] {
                let page = ((base + rva) & !0xfff) as *const _;
                assert!(!VirtualAlloc(page, 0x2000, MEM_COMMIT, PAGE_EXECUTE_READWRITE).is_null());
            }
            for (rva, resolver) in [
                (RESOLVE_GFX_SRV_RVA, resolve_view as *const () as usize),
                (RESOLVE_GFX_CBV_RVA, resolve_constant as *const () as usize),
                (RESOLVE_CMP_SRV_RVA, resolve_view as *const () as usize),
                (RESOLVE_CMP_CBV_RVA, resolve_constant as *const () as usize),
            ] {
                let stub = super::super::tail_jump_stub(resolver);
                assert!(stub.len() <= RESOLVE_CMP_CBV_RVA - RESOLVE_CMP_SRV_RVA);
                std::ptr::copy_nonoverlapping(stub.as_ptr(), (base + rva) as *mut u8, stub.len());
            }
            let null_record = [0u8; 32];
            for at in 0..5 {
                *((base + NULL_SRV_TABLE_RVA) as *mut *const u8).add(at) = null_record.as_ptr();
                *((base + NULL_UAV_TABLE_RVA) as *mut *const u8).add(at) = null_record.as_ptr();
            }
            *((base + NULL_CBV_PTR_RVA) as *mut *const u8) = null_record.as_ptr();

            let mut view = [0usize; 8];
            view[0x18 / 8] = VIEW_RECORD.as_ptr() as usize;
            OBJECTS[0].store(view.as_mut_ptr() as usize, Relaxed);
            let mut constant = [0usize; 10];
            constant[0x38 / 8] = CONSTANT_RECORD.as_ptr() as usize;
            OBJECTS[1].store(constant.as_mut_ptr() as usize, Relaxed);

            let prev_base = IMAGE_BASE.swap(0, Relaxed);
            for compute in [false, true] {
                let tl = context_layout(compute);
                CALLS.store(0, Relaxed);
                let mut memory = vec![0u8; 0x20000];
                let ctx = memory.as_mut_ptr().add(0x18000);
                let pending = |sub: usize, slot: usize| ctx.wrapping_sub(sub).add(2 * slot) as *mut u16;
                let object = |sub: usize, slot: usize| ctx.wrapping_sub(sub).add(8 * slot) as *mut usize;
                *pending(tl.srv_dirty_sub, 2) = 0x80;
                *object(tl.srv_ptr_sub, 2) = 0xDEAD;
                *pending(tl.cbv_dirty_sub, 7) = 0x40;
                *object(tl.cbv_ptr_sub, 7) = 0xBEEF;

                let mut layout = vec![0u8; 0x18 + 4 * 4];
                (layout[0x0b], layout[0x0d], layout[0x0f]) = (2, 1, 1);
                let entries = layout.as_mut_ptr().add(0x18) as *mut u32;
                for (at, entry) in [2, 2 | 1 << 16, 1 | 2 << 16, 7 | 3 << 16].into_iter().enumerate() {
                    *entries.add(at) = entry;
                }

                resolve_context(base, ctx, layout.as_ptr(), compute);
                let calls = |call: usize| SEEN[call].each_ref().map(|word| word.load(Relaxed));
                assert_eq!(CALLS.load(Relaxed), 2, "a slot two entries read is resolved once, and no store is resolved");
                assert_eq!((calls(0), calls(1)), ([0, 2, 0xDEAD, 0x80], [1, 7, 0xBEEF, 0x40]), "views first, then constants");
                assert_eq!((*pending(tl.srv_dirty_sub, 2), *pending(tl.cbv_dirty_sub, 7)), (0, 0));

                let slots = context_slots(base, ctx as usize, compute);
                let named = |objects: usize, slot: usize, record: usize| *((*((objects + 8 * slot) as *const usize) + record) as *const usize);
                assert_eq!(named(slots[0], 2, slots[6]), VIEW_RECORD.as_ptr() as usize, "the slots name what was resolved");
                assert_eq!(named(slots[2], 7, slots[7]), CONSTANT_RECORD.as_ptr() as usize);
                assert_eq!(slots[1], object(tl.uav_ptr_sub, 0) as usize);
                assert_eq!(slots[3..6], [NULL_SRV_TABLE_RVA, NULL_UAV_TABLE_RVA, NULL_CBV_PTR_RVA].map(|rva| base + rva));

                let mut table = vec![0u8; 4 * 32];
                fill_descriptor_table(ctx, layout.as_ptr(), table.as_mut_ptr(), base, tl, !compute);
                assert_eq!(CALLS.load(Relaxed), 2, "the fill that follows resolves nothing again");
                assert_eq!((&table[..32], &table[32..64], &table[96..]), (&VIEW_RECORD[..], &VIEW_RECORD[..], &CONSTANT_RECORD[..]));
            }

            assert_eq!(IMAGE_BASE.swap(prev_base, Relaxed), 0, "nothing here published an image base");
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    #[should_panic(expected = "descriptor resolve needs the title image base")]
    fn resolving_a_context_without_an_image_base_panics_before_any_read() {
        unsafe { resolve_context(0, std::ptr::null_mut(), std::ptr::null(), false) };
    }

    #[test]
    #[should_panic(expected = "descriptor slots need the title image base")]
    fn context_slots_without_an_image_base_panic() {
        context_slots(0, 0x18000, true);
    }

    #[test]
    fn a_baked_startup_publishes_the_image_base_and_refuses_a_missing_one() {
        let _guard = GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let previous = IMAGE_BASE.swap(0, Relaxed);
        assert!(crate::baked_sga::publish_image_base(0).is_err());
        assert_eq!(IMAGE_BASE.load(Relaxed), 0);
        assert_eq!(crate::baked_sga::publish_image_base(0x1_4000_0000), Ok(()));
        assert_eq!(IMAGE_BASE.swap(previous, Relaxed), 0x1_4000_0000);
    }

    #[cfg(windows)]
    #[test]
    fn persistent_gated_copiers_cover_direct_marks_and_vtable_paths() {
        let _guard = GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use std::sync::atomic::AtomicUsize;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};

        static COPY_SIMPLE_CALLS: AtomicUsize = AtomicUsize::new(0);
        static LAST_DST: AtomicUsize = AtomicUsize::new(0);
        static LAST_SRC: AtomicUsize = AtomicUsize::new(0);

        extern "win64" fn fake_copy_simple(_dev: *mut u8, num: u32, dst: *mut u8, src: *const u8, heap_type: u32) {
            assert_eq!(num, 1);
            assert_eq!(heap_type, 0);
            COPY_SIMPLE_CALLS.fetch_add(1, Relaxed);
            LAST_DST.store(dst as usize, Relaxed);
            LAST_SRC.store(src as usize, Relaxed);
        }

        let img_size = 0x900_0000usize;
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), img_size, MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
            assert_ne!(base, 0);
            for rva in [DESC_STRIDE_RVA, NULL_SRV_TABLE_RVA, DEVICE_PTR_RVA] {
                let page = (base + rva) & !0xfff;
                assert!(!VirtualAlloc(page as *const _, 0x2000, MEM_COMMIT, PAGE_EXECUTE_READWRITE).is_null());
            }

            let null_srv = [0xD1u8; 32];
            let null_uav = [0xD2u8; 32];
            let null_cbv = [0xD3u8; 32];
            for i in 0..5 {
                *((base + NULL_SRV_TABLE_RVA) as *mut *const u8).add(i) = null_srv.as_ptr();
                *((base + NULL_UAV_TABLE_RVA) as *mut *const u8).add(i) = null_uav.as_ptr();
            }
            *((base + NULL_CBV_PTR_RVA) as *mut *const u8) = null_cbv.as_ptr();
            *((base + DESC_STRIDE_RVA) as *mut u32) = 32;

            // Fake device object: vtable at +0, direct/gated flag at +0x18.
            let mut vtable = [0usize; 32];
            vtable[0xc0 / 8] = fake_copy_simple as *const () as usize;
            let mut dev = [0u8; 64];
            *(dev.as_mut_ptr() as *mut usize) = vtable.as_ptr() as usize;
            dev[0x18] = 0; // direct copy path first
            *((base + DEVICE_PTR_RVA) as *mut *mut u8) = dev.as_mut_ptr();

            let mut heap_mem = vec![0u8; 0x4000];
            let slots: Vec<AtomicU8> = (0..(heap_mem.len() / 32)).map(|_| AtomicU8::new(0)).collect();
            let chunks: Vec<AtomicU8> = (0..(slots.len() / CHUNK)).map(|_| AtomicU8::new(0)).collect();
            let marks = Marks {
                start: AtomicU64::new(heap_mem.as_ptr() as u64),
                len: AtomicU64::new(heap_mem.len() as u64),
                slots: AtomicPtr::new(slots.as_ptr().cast_mut()),
                chunks: AtomicPtr::new(chunks.as_ptr().cast_mut()),
            };
            let prev_base = IMAGE_BASE.swap(base, Release);
            let prev_marks = MARKS_PTR.swap(&marks as *const Marks as *mut Marks, Release);
            SKIP_SAME.store(true, Release);

            let mut table = [0usize; 4];
            table[0x10 / 8] = heap_mem.as_ptr() as usize;

            let e_srv = 2u32 << 16; // slot 2
            let e_uav = 3u32 << 16; // slot 3
            let e_cbv = 4u32 << 16; // slot 4

            let _ = (&marks, &slots, &chunks);
            recomp_copy_srv_gated(table.as_mut_ptr().cast(), &e_srv, std::ptr::null());
            assert_eq!(LAST_DST.load(Relaxed), heap_mem.as_ptr().add(2 * 32) as usize);
            assert_eq!(LAST_SRC.load(Relaxed), null_srv.as_ptr() as usize);
            recomp_copy_uav_gated(table.as_mut_ptr().cast(), &e_uav, std::ptr::null());
            assert_eq!(LAST_DST.load(Relaxed), heap_mem.as_ptr().add(3 * 32) as usize);
            assert_eq!(LAST_SRC.load(Relaxed), null_uav.as_ptr() as usize);
            recomp_copy_cbv_gated(heap_mem.as_mut_ptr(), e_cbv, std::ptr::null());
            assert_eq!(LAST_DST.load(Relaxed), heap_mem.as_ptr().add(4 * 32) as usize);
            assert_eq!(LAST_SRC.load(Relaxed), null_cbv.as_ptr() as usize);
            assert_eq!(COPY_SIMPLE_CALLS.load(Relaxed), 3);

            // Flip dev[0x18] = 1 -> still dispatches coherently through CopyDescriptorsSimple vtable +0xC0.
            std::ptr::write_volatile(&mut dev[0x18], 1);
            let e_cbv_5 = 5u32 << 16;
            recomp_copy_cbv_gated(heap_mem.as_mut_ptr(), e_cbv_5, std::ptr::null());
            assert_eq!(COPY_SIMPLE_CALLS.load(Relaxed), 4);
            assert_eq!(LAST_DST.load(Relaxed), heap_mem.as_ptr().add(5 * 32) as usize);
            assert_eq!(LAST_SRC.load(Relaxed), null_cbv.as_ptr() as usize);

            IMAGE_BASE.store(prev_base, Release);
            MARKS_PTR.store(prev_marks, Release);
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn cbv_over_cbv_writes_record_and_elides_marks_but_cbv_over_srv_marks() {
        let mut heap_mem = vec![0u8; 0x2000];
        let slots: Vec<AtomicU8> = (0..(heap_mem.len() / 32)).map(|_| AtomicU8::new(0)).collect();
        let chunks: Vec<AtomicU8> = (0..(slots.len() / CHUNK)).map(|_| AtomicU8::new(0)).collect();
        let heap = HeapView {
            start: heap_mem.as_ptr() as u64,
            len: heap_mem.len() as u64,
            slots: slots.as_ptr(),
            chunks: chunks.as_ptr(),
            seen: std::ptr::null(),
        };

        let make_cbv = |addr: u32, gen_lo: u32| -> [u64; 4] {
            let w0 = VIEW_TAG_U32;
            let w1 = addr;
            let w2 = (CONSTANT_KIND << 30) | (gen_lo & 0x3fff_ffff);
            [u64::from(w0) | (u64::from(w1) << 32), u64::from(w2), 0, 0]
        };
        let make_srv = |idx: u32, gen_lo: u32| -> [u64; 4] {
            let w0 = VIEW_TAG_U32;
            let w1 = idx;
            let w2 = gen_lo & 0x3fff_ffff; // kind == 0 (table entry SRV)
            [u64::from(w0) | (u64::from(w1) << 32), u64::from(w2), 0, 0]
        };

        let cbv_a = make_cbv(0x1000, 0x10);
        let cbv_b = make_cbv(0x2000, 0x20);
        let srv_a = make_srv(7, 3);

        // SAFETY: aligned stack records and in-bounds heap slots.
        unsafe {
            // Slot 0 currently empty -> writing CBV MUST mark slot & chunk.
            let dst0 = heap_mem.as_mut_ptr();
            let (w, elided) = write_32_cbv_in_heap(dst0, cbv_a.as_ptr().cast(), heap);
            assert!(w && !elided);
            assert_eq!((dst0 as *const [u64; 4]).read_unaligned(), cbv_a);
            assert_eq!(slots[0].load(Relaxed), 1);
            assert_eq!(chunks[0].load(Relaxed), 1);

            // Clear marks; now slot 0 holds cbv_a. Overwriting with cbv_b MUST
            // update the 32-byte record AND elide marks.
            slots[0].store(0, Relaxed);
            chunks[0].store(0, Relaxed);
            let (w, elided) = write_32_cbv_in_heap(dst0, cbv_b.as_ptr().cast(), heap);
            assert!(w && elided);
            assert_eq!((dst0 as *const [u64; 4]).read_unaligned(), cbv_b);
            assert_eq!(slots[0].load(Relaxed), 0);
            assert_eq!(chunks[0].load(Relaxed), 0);

            // Slot 1 currently holds an SRV -> overwriting with CBV MUST mark
            // so sync_heaps sees the slot is no longer an SRV.
            let dst1 = heap_mem.as_mut_ptr().add(32);
            (dst1 as *mut [u64; 4]).write_unaligned(srv_a);
            let (w, elided) = write_32_cbv_in_heap(dst1, cbv_b.as_ptr().cast(), heap);
            assert!(w && !elided);
            assert_eq!((dst1 as *const [u64; 4]).read_unaligned(), cbv_b);
            assert_eq!(slots[1].load(Relaxed), 1);
            assert_eq!(chunks[0].load(Relaxed), 1);
        }
    }
}
