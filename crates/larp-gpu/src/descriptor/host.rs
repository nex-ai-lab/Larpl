//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). A view heap holds the title's slots in the title's order
//! (slot `i` made from what the title wrote at slot `i`, when it writes it:
//! view creation and descriptor copies), for the indices shaders compute
//! into the heap; then the slots of the lists a draw's view tables are read
//! through (`crate::draw`, `table_lists`): a null slot, the single slots lists and root views take, and the
//! staged views (`super::stage`). A sampler heap holds the title's samplers
//! in the title's order, made again when a draw reads one through a table
//! and finds the slot changed.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, v2_fast, view_at};
use crate::host::host;
use crate::residency::{Publication, PublicationFence};

#[derive(Default)]
pub(crate) struct RecordRead<'a> {
    key: u64,
    decoded: Option<(u64, &'a View)>,
    pub(crate) reused: bool,
    pub(crate) differs: bool,
}

impl<'a> RecordRead<'a> {
    pub(crate) fn decoded(record: u64, view: &'a View) -> Self {
        let named_whole = super::lifetime(record as u32, (record >> 32) as u32) == super::Lifetime::Record;
        Self { decoded: named_whole.then_some((record, view)), ..Self::default() }
    }

    #[inline]
    fn view(&mut self, i: u32, generation: u32) -> Option<View> {
        let key = u64::from(generation) << 32 | u64::from(i);
        let Some((_, view)) = self.decoded.filter(|(record, _)| *record == key) else {
            return view_at(i, generation);
        };
        self.reused = true;
        if crate::perf_flags::pc_material_verify() {
            self.differs |= super::peek_at_record(i, generation).as_ref() != Some(view);
        }
        Some(view.clone())
    }
}

mod identity;
mod rawviews;
#[cfg(test)]
pub(crate) use identity::rig;
pub(crate) use identity::static_view_losses;
pub use rawviews::use_range_sources;
pub(crate) use rawviews::{RawViews, exact_producer_counts, raw_record_counts, raw_view_losses, stable_hits, stable_sources};
pub(crate) use identity::{
    IdentityHeap, ListSlots, PcView, RAW_MISSES, SIDE_SHIFT, SIDE_STRIDE, TitleCbv, view_extent,
};
mod stripes;
use crate::pc_bindless::placed::{AdmittedView, MadePlaced, PlacedCell, PlacedStamp, ViewChange};
use stripes::Stripes;

#[repr(align(64))]
struct MadeStripe(Mutex<()>);

/// Compact tag for the null descriptor kind currently resident in a title slot
/// (`0` = non-null or texture-specific null, `1` = null CBV, `2` = null buffer
/// SRV, `3` = null typed buffer UAV of unsigned channels, `4` = default null
/// 2D SRV, `5` = null raw buffer UAV, `6` = null typed buffer UAV of float
/// channels).
const NULL_KIND_OTHER: u8 = 0;
const NULL_KIND_CBV: u8 = 1;
const NULL_KIND_BUF_SRV: u8 = 2;
const NULL_KIND_BUF_UAV: u8 = 3;
const NULL_KIND_DEFAULT_SRV: u8 = 4;
const NULL_KIND_BUF_UAV_RAW: u8 = 5;
const NULL_KIND_BUF_UAV_FLOAT: u8 = 6;
/// A structure view is tracked separately from ordinary shader views.
const SLOT_KIND_STRUCTURE: u8 = 7;

fn null_kind_for(view: &View) -> u8 {
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    match view {
        View::Constant(..) => NULL_KIND_CBV,
        View::Placed(false, resource, _) if resource[0] == 1 => NULL_KIND_BUF_SRV,
        View::Shader(r, desc) if is_buffer(r) || desc.as_ref().is_some_and(|d| d[1] == 1) => NULL_KIND_BUF_SRV,
        View::Placed(true, resource, _) if resource[0] == 1 => null_kind_buf_uav(view),
        View::Unordered(r, _, desc) if is_buffer(r) || desc.as_ref().is_some_and(|d| d[1] == 1) => null_kind_buf_uav(view),
        _ => NULL_KIND_OTHER,
    }
}

/// The null kind of a null unordered buffer view: a raw one, a typed one of
/// float channels and a typed one of unsigned channels are different nulls
/// (`null_uav_buffer_desc`).
fn null_kind_buf_uav(view: &View) -> u8 {
    if null_uav_buffer_raw(view) {
        NULL_KIND_BUF_UAV_RAW
    } else if null_uav_format(unordered_format(view)) == DXGI_FORMAT_R32_FLOAT {
        NULL_KIND_BUF_UAV_FLOAT
    } else {
        NULL_KIND_BUF_UAV
    }
}

fn null_kind_placed_buffer(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> u8 {
    if !unordered {
        return NULL_KIND_BUF_SRV;
    }
    let elems = view_elements_placed(true, desc);
    let raw = !matches!(elems, Some((0, false, format)) if format != 0);
    if raw {
        NULL_KIND_BUF_UAV_RAW
    } else {
        let format = if desc[0] == 0 { resource[8] } else { desc[0] };
        if null_uav_format((format != 0).then_some(format)) == DXGI_FORMAT_R32_FLOAT {
            NULL_KIND_BUF_UAV_FLOAT
        } else {
            NULL_KIND_BUF_UAV
        }
    }
}

type SlotsByEntry = crate::host::FastMap<u32, crate::host::FastSet<(u32, u64)>>;

pub(crate) struct HostHeap {
    paging_id: u64,
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    /// The heap's first shader-visible handle (`GetGPUDescriptorHandleForHeapStart`).
    gpu: u64,
    step: u32,
    /// Slots mirroring the title's.
    count: u32,
    /// Dynamic slots from `dynamic_base` on: [`SINGLES`] in view heaps,
    /// none in sampler heaps.
    dynamic: u32,
    /// The first dynamic slot: the slot after the null slot that ends the
    /// title's ([`HostHeap::title_null`]).
    dynamic_base: u32,
    ring: Option<std::sync::Arc<crate::host::PlaneRing>>,
    sampler: bool,
    /// View heaps: the title memory the raw view at the first dynamic slot
    /// shows, its first address and its end (both 0: no view), and under
    /// the lock whether its making was tried ([`HostHeap::heap_view`]).
    heap_view: ([std::sync::atomic::AtomicU64; 2], Mutex<bool>),
    /// The record (view index and generation) each slot was last made from
    /// ([`HostHeap::make_from`]). Writers use the heap's fixed stripe mapping.
    /// A nonzero made key publishes the completed descriptor and metadata.
    stripes: Stripes,
    made_locks: Box<[MadeStripe]>,
    made: Box<[std::sync::atomic::AtomicU64]>,
    made_placed: Box<[MadePlaced]>,
    /// Reverse index from `VIEWS` table entry index (`key as u32`) to the
    /// shader-visible `(slot_index, key)` pairs written from that entry (#2640).
    by_table_entry: Mutex<SlotsByEntry>,
    /// Deduplicated `(slot_index, expected_key)` pairs waiting for their
    /// readers or texture linger to finish.
    deferred_ended: Mutex<Vec<(u32, u64)>>,
    /// Last end log entry examined for this heap. Busy heaps retain their
    /// cursor without copying or rechecking any candidates.
    ended_through: std::sync::atomic::AtomicU64,
    /// Last submission on each queue that can index the title slots. A
    /// bindless list can compute any index, so each slot inherits these
    /// stamps. A submission that uses other heaps leaves them alone.
    readers: [std::sync::atomic::AtomicU64; 2],
    /// Per-slot null descriptor kind (protected by the same stripe)
    /// so repeated `By::Write` buffer views skip redundant `null_for` driver calls.
    null_kind: Box<[std::sync::atomic::AtomicU8]>,
    /// Per-slot null descriptor kind recorded when a non-null view is mirrored
    /// so `unmake_displaced()` on an ended `VIEWS` entry (whose `view_at` already returns
    /// `None`) writes the exact matching CBV/buffer SRV/buffer UAV null instead
    /// of a mismatched 2D texture SRV null (AMD TDR hazard, larp-rdna2 75e58a00f).
    slot_null_kind: Box<[std::sync::atomic::AtomicU8]>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    kept: Vec<Mutex<Option<ID3D12Resource>>>,
    /// Pointer identity only. The refusal probe never dereferences this value.
    /// Per-slot `directslab` view leases held by title heap slots so retired slices
    /// stay reusable instead of leaking permanently as `exported = true`.
    has_direct_leases: std::sync::atomic::AtomicBool,
    direct_leases: Mutex<crate::host::FastMap<u32, std::sync::Arc<crate::directslab::DirectLease>>>,
    preserved: Box<[AtomicU64]>,
    preserved_nulls: Mutex<crate::host::FastMap<u32, (NullDesc, u8)>>,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset).
    next: Mutex<(u32, Vec<bool>)>,
    /// Presence fixes the allocation mode for the entire lifetime of the heap.
    fast_pool: Option<v2_fast::AtomicSlotPool>,
    /// How many dynamic slots are free (changed under `next`'s lock): with
    /// fewer than a taker needs, the search is not made.
    free: std::sync::atomic::AtomicU32,
    /// The shortest run that found no free slots since slots were last
    /// given back (changed under `next`'s lock; `u32::MAX`: none). Until
    /// something is given back the free runs only shrink, so a run of that
    /// length or longer is refused without the search, which walks the
    /// whole ring under the lock every taker needs. (A free run that lies
    /// across the place the search starts from is seen by neither.)
    too_long: std::sync::atomic::AtomicU32,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`larp_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address and its mapping.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// Shadow copy of `strides` in normal RAM so no-op writes skip touching
    /// write-combined GPU memory (avoiding PCIe WC buffer flushes on subsequent locks).
    strides_held: Box<[std::sync::atomic::AtomicU32]>,
    /// View heaps: the bytes (0, 4, 8 or 12) by which the raw buffer view
    /// at each host slot begins before the console's view it was made from
    /// (`larp_shader::emit::SLOT_SHIFTS`; 0 for any other view), written
    /// with the slot's descriptor ([`HostHeap::set_shift`]): as the
    /// stride table, `SLOT_STRIDES_COUNT` dwords, its GPU address and its
    /// mapping ([`Shifts`]). Every slot of the heap lies below that count.
    shifts: Option<(ID3D12Resource, u64, std::sync::Arc<Shifts>)>,
    /// Lock-free 2-level `AtomicU64` bitsets tracking title slots holding buffer
    /// views and those written or freed since [`HostHeap::buffer_changes`] last
    /// drained them.
    buffer_bits: BufferBitsets,
    /// Per-heap buffer-view picks state ([`crate::draw::Picks`]), cleared
    /// eagerly on [`super::Heap::drop`] before fence retirement.
    picks: Mutex<Option<Box<crate::draw::Picks>>>,
    /// Diagnostics: per slot (the title's, then the dynamic ones), why the
    /// placed texture view it was last made from reads nothing
    /// (`crate::nullviews`; 0: it reads its texture, or is no such view).
    #[cfg(feature = "diagnostics")]
    null_why: Vec<std::sync::atomic::AtomicU8>,
    pub(super) sampler_registration: Option<crate::sampler::Registration>,
    identity: Option<Box<IdentityHeap>>,
}

/// Called with the submission lock held, before either queue can execute
/// these recordings. Title bind paths keep every shader-visible heap they
/// bound, even if a later command replaced it.
#[inline(never)]
pub(crate) fn stamp_view_heap_readers(runs: &[&crate::host::HostList], queue: usize, stamp: u64) {
    let heaps = super::SHADER_HEAPS.read();
    for (_, _, title) in heaps.iter() {
        if let Some(Some(host)) = title.host.get() {
            host.stamp_readers(runs, queue, stamp);
        }
    }
}

fn ended_slot_readers_finished(current: u64, expected: u64, readers: [u64; 2], finished: u64) -> Option<bool> {
    (current == expected).then(|| readers.into_iter().all(|stamp| stamp <= finished))
}

/// A title release can end a view after the maker looked it up but before
/// the reverse index contains the slot. A second stream wakes the sweep
/// for any such late publications.
static LATE_ENDED_PUBLICATIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn late_ended_publications() -> u64 {
    LATE_ENDED_PUBLICATIONS.load(std::sync::atomic::Ordering::Acquire)
}

/// Called at the same submission boundary as the ended-view pass. A raw title
/// record can go away without another write reaching the host descriptor.
pub(crate) fn sweep_stale_structure_slots(candidates: &[(u64, u64, u64, u64)]) {
    if candidates.is_empty() {
        return;
    }
    let (started, finished) = crate::host::submissions();
    let per_slot = crate::host::per_slot_view_sweep();
    if !per_slot && started > finished {
        return;
    }
    let retired = {
        let heaps = super::SHADER_HEAPS.read();
        candidates.iter().filter_map(|&(heap_id, handle, title, token)| {
            let (_, _, heap) = heaps.iter().find(|&&(lo, hi, _)| (lo..hi).contains(&handle))?;
            let index = heap.index(handle)?;
            let host = heap.host.get()?.as_ref()?;
            if host.paging_id != heap_id || index >= host.count
                || host.last_readers().into_iter().any(|stamp| stamp > finished)
            {
                return None;
            }
            let _stripe = host.made_locks[host.stripes.at(index)].0.lock().unwrap_or_else(|e| e.into_inner());
            let [tag, entry, generation] = super::read_record::<3>(handle);
            if tag == VIEW_TAG && view_at(entry, generation).as_ref().and_then(super::structure_address).is_some() {
                return None;
            }
            if !crate::texevents::linger_over(handle) {
                return None;
            }
            let shown = crate::rt::take_stale_shown(heap_id, handle, title, token)?;
            let displaced = if host.is_structure_slot(index) {
                host.unmake_displaced(index)
            } else {
                None
            };
            (shown.is_some() || displaced.is_some()).then_some((shown, displaced))
        }).collect::<Vec<_>>()
    };
    for old in retired {
        crate::host::reap_now(0, old);
    }
}

pub(crate) fn sweep_ended_structure_slots(
    candidates: impl IntoIterator<Item = (crate::rt::EndedShown, Option<u64>)>,
) -> Vec<(crate::rt::EndedShown, Option<u64>)> {
    let (started, finished) = crate::host::submissions();
    if !crate::host::per_slot_view_sweep() && started > finished {
        return candidates.into_iter().collect();
    }
    let mut deferred = Vec::new();
    let mut retired = Vec::new();
    {
        let heaps = super::SHADER_HEAPS.read();
        for (ended, last_reader) in candidates {
            let last_reader = last_reader.unwrap_or(started + 1);
            if last_reader > finished {
                deferred.push((ended, Some(last_reader)));
                continue;
            }
            let Some((_, _, heap)) = heaps.iter().find(|&&(lo, hi, _)| (lo..hi).contains(&ended.handle)) else {
                continue;
            };
            let Some((index, host)) = heap.index(ended.handle).zip(heap.host.get().and_then(Option::as_ref)) else {
                continue;
            };
            if host.paging_id != ended.heap || index >= host.count {
                continue;
            }
            match host.apart(index, || host.replace_ended_structure(index, ended)) {
                Some(old) => retired.push(old),
                None => deferred.push((ended, Some(last_reader))),
            }
        }
    }
    for old in retired {
        crate::host::retire(old);
    }
    deferred
}

impl Drop for HostHeap {
    fn drop(&mut self) {
        // The title heap has left the registry and retired through the host
        // fence queue. Check heap identity in case its handles were reused.
        crate::rt::drop_heap_shown(self.paging_id);
    }
}


/// Lock-free 2-level `AtomicU64` bitsets for `HostHeap` buffer-slot membership
/// (`is_buffer` + monotonic `is_buffer_l1` non-empty word summary) and dirty
/// buffer-slot notifications (`changed_bits` + drained `changed_l1` summary).
struct BufferBitsets {
    count: u32,
    is_buffer: Box<[std::sync::atomic::AtomicU64]>,
    is_buffer_l1: Box<[std::sync::atomic::AtomicU64]>,
    changed_bits: Box<[std::sync::atomic::AtomicU64]>,
    changed_l1: Box<[std::sync::atomic::AtomicU64]>,
}

impl BufferBitsets {
    fn new(count: u32, sampler: bool) -> Self {
        use std::sync::atomic::AtomicU64;
        let l0_len = if sampler { 0 } else { (count as usize).div_ceil(64) };
        let l1_len = l0_len.div_ceil(64);
        let zeros = |n: usize| -> Box<[AtomicU64]> { (0..n).map(|_| AtomicU64::new(0)).collect() };
        Self {
            count: if sampler { 0 } else { count },
            is_buffer: zeros(l0_len),
            is_buffer_l1: zeros(l1_len),
            changed_bits: zeros(l0_len),
            changed_l1: zeros(l1_len),
        }
    }

    #[inline]
    fn is_buffer(&self, index: u32) -> bool {
        use std::sync::atomic::Ordering::Acquire;
        if index >= self.count {
            return false;
        }
        let word = (index as usize) >> 6;
        let bit = 1u64 << (index & 63);
        self.is_buffer[word].load(Acquire) & bit != 0
    }

    #[inline]
    fn mark_changed(&self, index: u32) {
        use std::sync::atomic::Ordering::SeqCst;
        let word = (index as usize) >> 6;
        let bit = 1u64 << (index & 63);
        // Set L0 before L1 under SeqCst so `take_changes` (which swaps L1 before L0)
        // can never clear L1 while missing the corresponding L0 bit.
        self.changed_bits[word].fetch_or(bit, SeqCst);
        self.changed_l1[word >> 6].fetch_or(1u64 << (word & 63), SeqCst);
    }

    #[inline]
    fn mark_changed_if_buffer(&self, index: u32) -> bool {
        if !self.is_buffer(index) {
            return false;
        }
        self.mark_changed(index);
        true
    }

    #[inline]
    fn note_slot(&self, index: u32, is_buf: bool, opt_fast_skip: bool) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed};
        if index >= self.count {
            return;
        }
        let word = (index as usize) >> 6;
        let bit = 1u64 << (index & 63);
        let w = &self.is_buffer[word];
        if !is_buf && opt_fast_skip && (w.load(Relaxed) & bit == 0) {
            return;
        }
        let changed = if is_buf {
            // `is_buffer_l1` is monotonic (0 -> 1 only): publish L1 before L0 so
            // any non-zero L0 word is always covered by its L1 summary bit.
            let l1_idx = word >> 6;
            let l1_bit = 1u64 << (word & 63);
            if self.is_buffer_l1[l1_idx].load(Acquire) & l1_bit == 0 {
                self.is_buffer_l1[l1_idx].fetch_or(l1_bit, AcqRel);
            }
            w.fetch_or(bit, AcqRel);
            true
        } else {
            (w.fetch_and(!bit, AcqRel) & bit) != 0
        };
        if changed {
            self.mark_changed(index);
        }
    }

    fn slots(&self) -> Vec<u32> {
        use std::sync::atomic::Ordering::Acquire;
        let mut out = Vec::new();
        for (l1_idx, l1_word) in self.is_buffer_l1.iter().enumerate() {
            let mut l1_bits = l1_word.load(Acquire);
            while l1_bits != 0 {
                let b1 = l1_bits.trailing_zeros() as usize;
                l1_bits &= l1_bits - 1;
                let word_idx = (l1_idx << 6) + b1;
                let Some(w) = self.is_buffer.get(word_idx) else {
                    break;
                };
                let mut bits = w.load(Acquire);
                let base = (word_idx << 6) as u32;
                while bits != 0 {
                    let b0 = bits.trailing_zeros();
                    bits &= bits - 1;
                    let slot = base + b0;
                    if slot < self.count {
                        out.push(slot);
                    }
                }
            }
        }
        out
    }

    #[cfg(feature = "diagnostics")]
    fn slots_from(&self, from: u32, most: usize) -> Vec<u32> {
        use std::sync::atomic::Ordering::Acquire;
        if most == 0 || from >= self.count {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(most.min(256));
        let start_word = (from as usize) >> 6;
        let start_l1 = start_word >> 6;
        for l1_idx in start_l1..self.is_buffer_l1.len() {
            let mut l1_bits = self.is_buffer_l1[l1_idx].load(Acquire);
            if l1_idx == start_l1 {
                l1_bits &= !0u64 << (start_word & 63);
            }
            while l1_bits != 0 {
                let b1 = l1_bits.trailing_zeros() as usize;
                l1_bits &= l1_bits - 1;
                let word_idx = (l1_idx << 6) + b1;
                let Some(w) = self.is_buffer.get(word_idx) else {
                    break;
                };
                let mut bits = w.load(Acquire);
                if word_idx == start_word {
                    bits &= !0u64 << (from & 63);
                }
                let base = (word_idx << 6) as u32;
                while bits != 0 {
                    let b0 = bits.trailing_zeros();
                    bits &= bits - 1;
                    let slot = base + b0;
                    if slot < self.count {
                        out.push(slot);
                        if out.len() == most {
                            return out;
                        }
                    }
                }
            }
        }
        out
    }

    #[cfg(feature = "diagnostics")]
    fn slot_count(&self) -> usize {
        use std::sync::atomic::Ordering::Acquire;
        let mut total = 0usize;
        for (l1_idx, l1_word) in self.is_buffer_l1.iter().enumerate() {
            let mut l1_bits = l1_word.load(Acquire);
            while l1_bits != 0 {
                let b1 = l1_bits.trailing_zeros() as usize;
                l1_bits &= l1_bits - 1;
                let word_idx = (l1_idx << 6) + b1;
                let Some(w) = self.is_buffer.get(word_idx) else {
                    break;
                };
                total += w.load(Acquire).count_ones() as usize;
            }
        }
        total
    }

    fn take_changes(&self) -> Vec<u32> {
        use std::sync::atomic::Ordering::SeqCst;
        let mut out = Vec::new();
        for (l1_idx, l1_word) in self.changed_l1.iter().enumerate() {
            if l1_word.load(SeqCst) == 0 {
                continue;
            }
            let mut l1_bits = l1_word.swap(0, SeqCst);
            while l1_bits != 0 {
                let b1 = l1_bits.trailing_zeros() as usize;
                l1_bits &= l1_bits - 1;
                let word_idx = (l1_idx << 6) + b1;
                let Some(w) = self.changed_bits.get(word_idx) else {
                    break;
                };
                let mut bits = w.swap(0, SeqCst);
                let base = (word_idx << 6) as u32;
                while bits != 0 {
                    let b0 = bits.trailing_zeros();
                    bits &= bits - 1;
                    let slot = base + b0;
                    if slot < self.count {
                        out.push(slot);
                    }
                }
            }
        }
        out
    }

    #[cfg(feature = "diagnostics")]
    fn is_changed(&self, index: u32) -> bool {
        use std::sync::atomic::Ordering::Acquire;
        if index >= self.count {
            return false;
        }
        let word = (index as usize) >> 6;
        let bit = 1u64 << (index & 63);
        self.changed_bits[word].load(Acquire) & bit != 0
    }
}

/// The key in `made` of a slot that shows a view made from its record while
/// that record names another texture now ([`HostHeap::make_from`]): a key
/// no record has (generation 0, which no record of a table entry carries
/// and no record of another kind can: their generations carry the kind's
/// bits), and not 0, which is a slot that shows nothing.
const REMADE_AWAY: u64 = u32::MAX as u64;

/// Who makes a title slot's host slot ([`HostHeap::mirror_by`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum By {
    /// The title's write of the slot's record (a device call that makes or
    /// copies a view), on the thread that writes.
    Write,
    /// A draw that reads the slot through a table, or a pass for one.
    Draw,
    /// A submission's drain, after the fills it sends ahead of its lists
    /// (`super::mirror_now`).
    Drain,
}

/// Whether a making of a title slot takes the slot's record for changed
/// ([`HostHeap::make_from`]).
#[derive(Clone, Copy)]
enum Again<'a> {
    /// Only if the record is not the one the slot was last made from.
    No,
    /// Whether it is or not ([`HostHeap::remake`]).
    Yes,
    /// As `Yes`, for a slot that has to let go of a resource placed in one
    /// of these heaps of replaced layouts of the alias pool
    /// ([`HostHeap::lets_go`]); nothing is made of any other.
    Placed(&'a [usize]),
    Paging(&'a PendingSlot),
}

type PagingKey = (u64, u32);

/// Max transient re-queues of a preserved `Again::Paging` slot when placed-texture
/// resolution misses transiently before giving up the preserved view.
const MAX_TRANSIENT_PAGING_RETRIES: u8 = 4;

#[derive(Clone)]
struct PendingSlot {
    ticket: u64,
    handle: u64,
    record: [u32; 3],
    fence: PublicationFence,
    source: Option<usize>,
    retries: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PagingRetryMiss {
    Requeue,
    GiveUp,
}

/// Decides whether a failed `Again::Paging` resolution should preserve the live
/// resident view and re-queue a retry or drop the preserved view to null.
fn paging_miss_action(has_preserved: bool, contended: bool, retries: u8) -> PagingRetryMiss {
    if contended || (has_preserved && retries < MAX_TRANSIENT_PAGING_RETRIES) {
        PagingRetryMiss::Requeue
    } else {
        PagingRetryMiss::GiveUp
    }
}

pub(crate) static PAGING_COUNT: AtomicUsize = AtomicUsize::new(0);
pub(crate) static PAGING_BLOCKED_KEPT_PRESERVED: AtomicU64 = AtomicU64::new(0);
pub(crate) static PAGING_BLOCKED_COLD_NULL: AtomicU64 = AtomicU64::new(0);

fn note_paging_cold_null() {
    PAGING_BLOCKED_COLD_NULL.fetch_add(1, Ordering::Relaxed);
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::info!(
            "views: a slot whose texture is still paging in, with no resident view of the same record to keep, reads null until the texture lands (said once)"
        );
    });
}
static PAGING_SLOTS: LazyLock<Mutex<HashMap<PagingKey, PendingSlot>>> = LazyLock::new(Mutex::default);

#[inline(never)]
fn queue_paging_slot_with_retries(
    key: PagingKey,
    handle: u64,
    record: [u32; 3],
    fence: PublicationFence,
    source: Option<usize>,
    retries: u8,
) {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let mut slots = PAGING_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    slots.insert(key, PendingSlot {
        ticket: NEXT.fetch_add(1, Ordering::Relaxed),
        handle, record, fence, source, retries,
    });
    PAGING_COUNT.store(slots.len(), Ordering::Release);
}

fn queue_paging_slot(
    key: PagingKey,
    handle: u64,
    record: [u32; 3],
    fence: PublicationFence,
    source: Option<usize>,
) {
    queue_paging_slot_with_retries(key, handle, record, fence, source, 0);
}

#[inline(never)]
fn remove_paging_slot(key: PagingKey, ticket: u64) -> bool {
    let mut slots = PAGING_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    if slots.get(&key).is_none_or(|pending| pending.ticket != ticket) {
        return false;
    }
    slots.remove(&key);
    PAGING_COUNT.store(slots.len(), Ordering::Release);
    true
}

/// Max `Publication::Ready` paging retries processed per submission so a
/// streaming residency spike does not stall a single `Host::texture_send`
/// while holding `SHADER_HEAPS.read()`. `Publication::Lost` entries are
/// always drained immediately.
const RETRY_PAGING_CAP: usize = 64;

fn select_paging_entries<'a, K: Copy, V: Clone + 'a>(
    entries: impl IntoIterator<Item = (K, &'a V, Publication)>,
    ready_cap: usize,
) -> Vec<(K, V, Publication)> {
    let mut selected = Vec::new();
    let mut ready_count = 0usize;
    for (key, value, status) in entries {
        match status {
            Publication::Waiting => {}
            Publication::Lost => selected.push((key, value.clone(), status)),
            Publication::Ready => {
                if ready_count < ready_cap {
                    ready_count += 1;
                    selected.push((key, value.clone(), status));
                }
            }
        }
    }
    selected
}

#[inline(never)]
pub(crate) fn retry_paging_slots() {
    let ready: Vec<_> = {
        let slots = PAGING_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        select_paging_entries(
            slots.iter().map(|(&key, pending)| (key, pending, pending.fence.status())),
            RETRY_PAGING_CAP,
        )
    };
    if ready.is_empty() {
        return;
    }
    let heaps = super::SHADER_HEAPS.read();
    for (key @ (id, index), pending, status) in ready {
        if status == Publication::Ready
            && let Some((_, _, heap)) = heaps.iter().find(|&&(start, end, _)| (start..end).contains(&pending.handle))
        {
            match heap.host.get() {
                None => continue,
                Some(Some(host)) if host.paging_id == id => {
                    host.make_from(index, pending.handle, By::Drain, Again::Paging(&pending));
                    continue;
                }
                _ => {}
            }
        }
        remove_paging_slot(key, pending.ticket);
    }
}

#[derive(Default)]
struct PagingAttempt {
    nonblocking: bool,
    source: Option<usize>,
    fence: Option<PublicationFence>,
    blocked: bool,
}

impl PagingAttempt {
    #[inline(never)]
    fn settle(&mut self, texture: &ID3D12Resource, source: Option<usize>) -> bool {
        match crate::residency::settle(texture, self.nonblocking) {
            Ok(()) => true,
            Err(fence) => {
                self.blocked = true;
                self.fence = fence;
                self.source = source;
                crate::flicker::binding_event("residency_null_fallback", source.unwrap_or(0) as u64);
                false
            }
        }
    }
}

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// Whether a slot made from a record that names `view`, and has not changed
/// since, shows what `view` names now. A view of an object does until the
/// title releases the object, which ends the view. One of an address never
/// ends, whatever comes to lie there: `copied` and `written` tell whether the
/// resource the slot shows is still the host copy of a title buffer at an
/// address, and of the texture the host writes there.
fn still_shows(view: &View, copied: impl FnOnce(u64) -> bool, written: impl FnOnce(u64) -> bool) -> bool {
    const BUFFER: u32 = 1;
    match view {
        View::Shader(..) | View::Unordered(..) => true,
        &View::Constant(address, _) => copied(address),
        View::Placed(_, resource, _) if resource[0] == BUFFER => {
            buffer_range(view).is_some_and(|(address, _)| copied(address))
        }
        View::Placed(_, _, desc) => written(u64::from(desc[10]) | u64::from(desc[11]) << 32),
        View::Sampler(_) | View::ConsoleSampler(_) => false,
    }
}

/// Whether the making of a slot from `view` looks at an object of the
/// title's: a view of an object, or of a texture placed in memory, which is
/// made as a view of the title texture that lies there (`placed_texture`).
/// Such a making is safe only where the title cannot release the object
/// meanwhile (its own write of the record, a draw that reads the slot).
fn names_title_texture(view: &View) -> bool {
    const BUFFER: u32 = 1;
    match view {
        View::Shader(..) | View::Unordered(..) => true,
        View::Placed(_, resource, _) => resource[0] != BUFFER,
        View::Constant(..) | View::Sampler(_) | View::ConsoleSampler(_) => false,
    }
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static PLACED_EPOCH_REMAKES: AtomicU64 = AtomicU64::new(0);

/// Slots of a view heap the title gave back to its pool
/// ([`HostHeap::buffer_slot_freed`]), and those of them that held a buffer
/// view, since the last frame-rate line.
pub(crate) static FREED_SLOTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Bytes per element of a buffer view, as the console's descriptor holds
/// them for indexed reads (structured: the stride; raw: 1, the index is the
/// byte; typed: the format's); `None` if `view` is not a buffer view.
fn view_stride_elements((stride, raw, format): (u32, bool, u32)) -> u32 {
    if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
    }
}

fn view_stride(view: &View) -> Option<u32> {
    view_elements(view).map(view_stride_elements)
}

pub(crate) fn typed_buffer_stride(view: &View) -> Option<u32> {
    typed_stride_elements(view_elements(view)?)
}

fn typed_stride_elements(elements: (u32, bool, u32)) -> Option<u32> {
    let (stride, raw, format) = elements;
    (stride == 0 && !raw && format != 0).then(|| view_stride_elements(elements))
}

fn view_kind_elements(elems: (u32, bool, u32)) -> u32 {
    use larp_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    match elems {
        // R32G32B32A32, R32G32B32, R16G16B16A16, R32G32, R10G10B10A2,
        // R8G8B8A8, R16G16, R32, R8G8, R16, R8: UINT, then SINT.
        (0, false, 3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62) => VIEW_INTEGER,
        (0, false, 4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64) => VIEW_INTEGER | VIEW_SIGNED,
        _ => 0,
    }
}

/// What else the table of strides says of a view: a typed buffer view of an
/// integer format (`larp_shader::emit::VIEW_INTEGER`, `VIEW_SIGNED`), or a
/// constant buffer view (`larp_shader::emit::VIEW_CONSTANT`), OR'ed into the
/// stride; 0 for textures, ray-tracing structures, and non-integer buffers.
/// (Upstream integer view fix.)
fn view_kind(view: &View) -> u32 {
    view_elements(view).map_or(0, view_kind_elements)
}

fn view_elements_words(words: &[u32; 10], unordered: bool) -> (u32, bool, u32) {
    // SAFETY: buffer views' union members.
    unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        }
    }
}

fn view_elements_placed(unordered: bool, desc: &[u32; 16]) -> Option<(u32, bool, u32)> {
    let words: &[u32; 10] = desc[..10].try_into().ok()?;
    Some(view_elements_words(words, unordered))
}

/// A buffer view's structure stride, whether it is raw, and its format;
/// `None` if `view` is not a buffer view.
fn view_elements(view: &View) -> Option<(u32, bool, u32)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    Some(view_elements_words(words, unordered))
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let Some(ranges) = crate::host::try_lock_for_report(&GPU_RANGES) else {
        return "; the host descriptor heaps' ranges were held by another thread".to_owned();
    };
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

#[cfg(test)]
mod near_heaps_tests {
    #[test]
    fn near_heaps_never_waits_for_the_ranges() {
        let held = super::GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        let text = super::near_heaps(0x1000);
        drop(held);
        assert!(text.contains("held by another thread"), "{text}");
        assert!(!super::near_heaps(0x1000).contains("held by another thread"));
    }
}

/// The portable shader-visible heap limit across resource binding tiers.
const PORTABLE_VIEWS: u32 = D3D12_MAX_SHADER_VISIBLE_DESCRIPTOR_HEAP_SIZE_TIER_1;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus the lists' slots ([`SINGLES`],
/// [`STAGED`]) fits, and the last slot is the null slot every view index at
/// or past it reads.
const UNCAPPED_VIEWS: u32 = 1 << 21;

fn view_heap_limit(
    reported_max: Option<u32>,
    wide_variants_ready: bool,
    mut fits: impl FnMut(u32) -> bool,
) -> u32 {
    let cap = reported_max.filter(|&max| max > 0).unwrap_or(PORTABLE_VIEWS);
    // The wide shader variants use UNCAPPED_VIEWS. Keep the portable fallback
    // when the whole wide heap is unavailable.
    if wide_variants_ready && UNCAPPED_VIEWS <= cap && fits(UNCAPPED_VIEWS) {
        UNCAPPED_VIEWS
    } else {
        PORTABLE_VIEWS.min(cap)
    }
}

#[test]
fn probe_candidates_capped_by_device_limit() {
    for reported in [None, Some(0), Some(PORTABLE_VIEWS), Some(UNCAPPED_VIEWS - 1)] {
        assert_eq!(
            view_heap_limit(reported, true, |_| panic!("probe exceeds device cap")),
            PORTABLE_VIEWS,
        );
    }
    assert_eq!(
        view_heap_limit(Some(UNCAPPED_VIEWS), false, |_| panic!("wide variants unavailable")),
        PORTABLE_VIEWS,
    );
    assert_eq!(view_heap_limit(Some(PORTABLE_VIEWS - 1), true, |_| unreachable!()), PORTABLE_VIEWS - 1);
    for fits in [true, false] {
        let mut attempted = Vec::new();
        let limit = view_heap_limit(Some(UNCAPPED_VIEWS), true, |count| {
            attempted.push(count);
            fits
        });
        assert_eq!(attempted, [UNCAPPED_VIEWS]);
        assert_eq!(limit, if fits { UNCAPPED_VIEWS } else { PORTABLE_VIEWS });
    }
}

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            made.is_ok()
        };
        let missing_wide_variants = crate::shader_replace::missing_wide_variants();
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
        // SAFETY: the feature and output structure match.
        let reported_max = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS19,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        }
        .ok()
        .map(|()| options.MaxViewDescriptorHeapSize);
        let views = view_heap_limit(reported_max, crate::pc_bindless::cut_mode().is_none() && missing_wide_variants == 0, fits);
        tracing::info!(
            views,
            missing_wide_variants,
            "host view heaps: hold {views} views, view indices are clamped to the null slot at the end from the first \
             shader on"
        );
        larp_shader::emit::set_view_heap_limit(views - 1);
        let end = title_end(views);
        tracing::debug!(
            title_slots = end,
            "descriptor tables as lists of view slots: the title's slots end at {end}, a null slot; {SINGLES} single \
             slots and {STAGED} staged views follow"
        );
        larp_shader::emit::set_view_title_limit(end);
    });
}

/// The dynamic slots of a view heap: single slots a list takes for a constant view or a view that is not
/// staged, the views of the scratch chunks that hold lists, the root
/// UAVs' one-view tables and the runs of title memory's copies
/// (`crate::memory`). A list holds the slots it took until its submissions
/// have run, or it is reset or released.
const SINGLES: u32 = 1 << 17;

/// The slots of the view heap made first that hold the staged views
/// (`super::stage`), past the single slots.
const STAGED: u32 = 1 << 18;

fn split_singles(planes: bool) -> (u32, Option<u32>) {
    if planes {
        let handed_out = SINGLES - crate::host::PLANE_VIEWS;
        (handed_out, Some(handed_out))
    } else {
        (SINGLES, None)
    }
}

/// Where the title's slots end in a host view heap of
/// `size` slots whose last one is null. The slot there is null too, what
/// an index a shader computes into the heap past the title's reads
/// (`larp_shader::emit::set_view_title_limit`); the single slots and
/// the staged views follow it.
pub(super) fn title_end(size: u32) -> u32 {
    size.saturating_sub(2 + SINGLES + STAGED)
}

/// Diagnostics: the highest title slot a device call wrote (plus one; 0:
/// none), and the writes at or past the host's title slots.
#[cfg(feature = "diagnostics")]
pub(crate) static DEVICE_WRITES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The most samplers a host sampler heap takes, and what shaders clamp a
/// computed sampler index to.
const SAMPLERS: u32 = 2048;

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // (A view heap's memory is in no pool of the account: the
            // system's figures around its making say what it takes.)
            if !sampler {
                host.log_video_memory(&format!("right before a view heap of {count} is made"));
            }
            // SAFETY: plain heap creation.
            let heap = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            if !sampler {
                host.log_video_memory("right after that view heap is made");
                if heap.is_ok() {
                    static FIRST: std::sync::Once = std::sync::Once::new();
                    FIRST.call_once(|| crate::host::log_startup_commit("first shader-visible view heap created"));
                }
            }
            heap
        };
        // A view heap: a null slot, the single slots and the staged views
        // past the title's.
        let extra = if sampler { 0 } else { 1 + SINGLES + STAGED };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the lists' ones, then null up to and with that slot.
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            0
        } else {
            larp_shader::emit::view_heap_limit()
        };
        let mut sampler_registration = None;
        let (heap, count, size) = if sampler {
            // A sampler heap of the most a host takes, whatever the title's
            // count: shaders that pick a sampler by an index they compute
            // clamp it to 2,047 (`larp_shader::emit::Shader::heap_handle`),
            // and an index past a smaller heap read what the host had after
            // it. Under vkd3d-proton that stopped the card (an MMU fault in
            // the draw of PS_DecorationBlend, whose title heap has 128
            // samplers; its breadcrumbs named the draw). The slots past the
            // title's hold a plain sampler.
            let size = count.max(SAMPLERS);
            match make(size) {
                Ok(heap) => {
                    // SAFETY: a live heap; slots inside it.
                    unsafe {
                        let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
                        let step = host.device.GetDescriptorHandleIncrementSize(kind) as usize;
                        let plain = D3D12_SAMPLER_DESC {
                            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                            MaxLOD: f32::MAX,
                            MaxAnisotropy: 1,
                            ..Default::default()
                        };
                        for i in count..size {
                            host.device.CreateSampler(
                                &plain,
                                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + i as usize * step },
                            );
                        }
                        sampler_registration = Some(crate::sampler::note_heap(&host.device, &heap, start, size as usize, step));
                    }
                    (heap, count, size)
                }
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "host descriptor heap: not made");
                    return None;
                }
            }
        } else if null == 0 {
            match make(count + extra) {
                Ok(heap) => (heap, count, count + extra),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "host descriptor heap: not made");
                    return None;
                }
            }
        } else {
            let size = null + 1;
            // The title's slots end where the translator was told.
            let end = title_end(size);
            if count > end {
                tracing::warn!(count, end, "host view heap: title slots past {end} read a null slot");
            }
            let fitted = count.min(end);
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "host view heap: not made");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap: made");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let table = |what: &'static str| {
            (!sampler)
                .then(|| {
                    let bytes = u64::from(larp_shader::emit::SLOT_STRIDES_COUNT) * 4;
                    // Read by shaders, only written by the CPU: in the card's
                    // memory, as the lists' scratch memory.
                    let made = host.card_mapped_buffer(crate::hostmem::Pool::Bind, bytes);
                    let (buffer, data) = match made {
                        Some(made) => made,
                        None => host.upload_buffer(crate::hostmem::Pool::Bind, bytes)?,
                    };
                    // SAFETY: the buffer's whole mapping; a live buffer.
                    let gpu = unsafe {
                        std::ptr::write_bytes(data, 0, bytes as usize);
                        buffer.GetGPUVirtualAddress()
                    };
                    crate::host::name(&buffer, || what.to_owned());
                    Some((buffer, gpu, data as usize))
                })
                .flatten()
        };
        let strides = table("element strides by view heap slot");
        let shifts = table("raw view shifts by view heap slot")
            .map(|(buffer, gpu, data)| (buffer, gpu, std::sync::Arc::new(Shifts::new(data as *mut u32))));
        // A view heap: [0, count) the title's, `title_null` null, the single
        // slots, the staged views, null to the end.
        let (dynamic, dynamic_base, planes) = if sampler {
            (0, count, 0)
        } else {
            let end = if null == 0 { count } else { title_end(size) };
            let (dynamic, ring) = split_singles(crate::perf_flags::plane_main_heap());
            (dynamic, end + 1, ring.map_or(0, |at| end + 1 + at))
        };
        let ring = (planes != 0).then(|| {
            crate::host::PlaneRing::new(
                heap.clone(),
                cpu + planes as usize * step as usize,
                gpu + u64::from(planes) * u64::from(step),
            )
        });
        let slots_end = if sampler { count } else { dynamic_base + SINGLES + STAGED };
        // The dynamic slots that are never handed out.
        let fixed = if cfg!(feature = "diagnostics") && larp_shader::emit::loop_report() { 2 } else { 1 };
        let fast_pool = (!sampler && dynamic != 0 && v2_fast::enabled()).then(|| {
            let pool = v2_fast::AtomicSlotPool::new(dynamic);
            let fixed = fixed.min(dynamic);
            if fixed != 0 {
                assert_eq!(pool.alloc(fixed), Some(0));
            }
            pool
        });
        let mode = descriptor_stripes_mode();
        let stripes = Stripes::new(count as usize, mode);
        static NEXT_HEAP: AtomicU64 = AtomicU64::new(1);
        let h = HostHeap {
            paging_id: NEXT_HEAP.fetch_add(1, Ordering::Relaxed),
            heap,
            cpu,
            gpu,
            step,
            count,
            dynamic,
            dynamic_base,
            ring,
            sampler,
            heap_view: Default::default(),
            made_locks: (0..stripes.len()).map(|_| MadeStripe(Mutex::new(()))).collect(),
            stripes,
            made: (0..count as usize)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            made_placed: (0..count as usize).map(|_| MadePlaced::default()).collect(),
            by_table_entry: Mutex::new(crate::host::FastMap::default()),
            deferred_ended: Mutex::new(Vec::new()),
            ended_through: std::sync::atomic::AtomicU64::new(super::ended_count()),
            readers: Default::default(),
            null_kind: (0..count as usize)
                .map(|_| std::sync::atomic::AtomicU8::new(if sampler { NULL_KIND_OTHER } else { NULL_KIND_DEFAULT_SRV }))
                .collect(),
            slot_null_kind: (0..if sampler { 0 } else { count as usize })
                .map(|_| std::sync::atomic::AtomicU8::new(NULL_KIND_OTHER))
                .collect(),
            kept: (0..slots_end).map(|_| Mutex::new(None)).collect(),
            has_direct_leases: std::sync::atomic::AtomicBool::new(false),
            direct_leases: Mutex::new(crate::host::FastMap::default()),
            preserved: (0..count as usize).map(|_| AtomicU64::new(0)).collect(),
            preserved_nulls: Mutex::new(crate::host::FastMap::default()),
            // (A view heap's first dynamic slot is the heap view's for good:
            // `HostHeap::heap_view`; with the loop report its second is
            // the report's, `crate::loopreport`.)
            next: Mutex::new((0, if fast_pool.is_none() {
                (0..dynamic).map(|at| at < fixed).collect()
            } else {
                Vec::new()
            })),
            fast_pool,
            free: std::sync::atomic::AtomicU32::new(dynamic.saturating_sub(fixed)),
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            strides_held: if strides.is_some() && crate::perf_flags::opt_view_mirror() {
                let len = (count as usize).min(larp_shader::emit::SLOT_STRIDES_COUNT as usize);
                (0..len).map(|_| std::sync::atomic::AtomicU32::new(0)).collect()
            } else {
                Box::new([])
            },
            strides,
            shifts,
            buffer_bits: BufferBitsets::new(count, sampler),
            picks: Mutex::new(None),
            #[cfg(feature = "diagnostics")]
            null_why: (0..if sampler { 0 } else { slots_end })
                .map(|_| std::sync::atomic::AtomicU8::new(0))
                .collect(),
            sampler_registration,
            identity: None,
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every title slot
        // starts null instead (a sampler heap keeps the linear samplers
        // written past the title's slots above).
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, null_fill_count(sampler, count, size)) {
            tracing::warn!(error = %e, "host descriptor heap: its slots not made null");
        }
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap: its slots made null");
        if !sampler {
            let shifts = h.shifts.as_ref().map(|s| s.2.clone());
            super::stage::use_region(&h.heap, h.cpu, h.step, dynamic_base + SINGLES, STAGED, shifts);
            #[cfg(feature = "diagnostics")]
            crate::shows::heap(h.cpu, h.step, [dynamic_base, dynamic_base + SINGLES, slots_end]);
            #[cfg(feature = "diagnostics")]
            crate::loopreport::show(&h, dynamic_base);
        }
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        fill_null_slots(kind, self.cpu(0), self.step as usize, total)
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.cpu(index));
    }
}

fn fill_null_slots(
    kind: D3D12_DESCRIPTOR_HEAP_TYPE,
    first: D3D12_CPU_DESCRIPTOR_HANDLE,
    step: usize,
    total: u32,
) -> windows::core::Result<()> {
    let block_size = null_fill_block_size(total);
    if block_size == 0 {
        return Ok(());
    }
    let Some(host) = host() else { return Ok(()) };
    // SAFETY: plain heap creation and copies inside live heaps.
    unsafe {
        let block: ID3D12DescriptorHeap =
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: block_size,
                ..Default::default()
            })?;
        let start = block.GetCPUDescriptorHandleForHeapStart();
        let at = |start: usize, i: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + i as usize * step };
        if kind == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER {
            null_sampler(start);
        } else {
            null_view(start);
        }
        let mut filled = 1;
        while filled < block_size {
            let n = filled.min(block_size - filled);
            host.device.CopyDescriptorsSimple(n, at(start.ptr, filled), start, kind);
            filled += n;
        }
        let mut done = 0;
        while done < total {
            let n = block_size.min(total - done);
            host.device.CopyDescriptorsSimple(n, at(first.ptr, done), start, kind);
            done += n;
        }
    }
    Ok(())
}

/// How many slots from the first `fill_null` makes null: a view heap's
/// every slot; a sampler heap's title slots only, as `count..size` already
/// holds the linear samplers written when the heap is made.
fn null_fill_count(sampler: bool, count: u32, size: u32) -> u32 {
    if sampler { count.min(size) } else { size }
}

/// The slots of `fill_null`'s CPU-side block: at most 64K, and no more than
/// it fills (a 2,048-slot sampler heap gets a 2,048-slot block).
fn null_fill_block_size(total: u32) -> u32 {
    total.min(1 << 16)
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

/// Diagnostics: what recording a draw's table entries costs, per frame
/// ([`drawstat::line`]). Counted on the recording thread with no shared
/// write (a thread's counts join the totals every 256 binds,
/// [`drawstat::flush`]: a list's tables are given back on another thread);
/// times are processor ticks, two reads a span, so that the counting does
/// not show in the frame time.
#[cfg(feature = "diagnostics")]
pub(crate) mod drawstat {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// Binds of a stage's tables (one per stage of a draw or dispatch),
    /// and ticks in them.
    pub(crate) const TABLES: usize = 0;
    pub(crate) const TABLES_T: usize = 1;
    /// Entries looked at in the title's own slots (`HostHeap::mirror` for
    /// a draw), those made anew, buffer views among them, ticks making.
    pub(crate) const LOOKED: usize = 2;
    pub(crate) const MADE: usize = 3;
    pub(crate) const MADE_BUFFERS: usize = 4;
    pub(crate) const MADE_T: usize = 5;
    /// Times the heap's lock was held by another thread, ticks blocked.
    pub(crate) const LOCK_WAITS: usize = 6;
    pub(crate) const LOCK_T: usize = 7;
    /// Asks that a view's memory be readable (`crate::draw`, `readable`),
    /// ticks.
    pub(crate) const READABLE: usize = 8;
    pub(crate) const READABLE_T: usize = 9;
    /// The asks by what they found: a buffer view of a copy whose card
    /// buffer is the layer's (its copy held, nothing else), a buffer view
    /// with a refresh step recorded, a buffer view with no host copy, a
    /// texture view, an unordered texture view, none of these (14 unused).
    pub(crate) const BUFFER_OWNED: usize = 10;
    pub(crate) const BUFFER_REFRESH: usize = 11;
    pub(crate) const BUFFER_NONE: usize = 12;
    pub(crate) const TEXTURE: usize = 13;
    pub(crate) const TEXTURE_UNORDERED: usize = 15;
    pub(crate) const OTHER: usize = 16;
    /// Finds made for root shader resource views (with [`FINDS`]).
    pub(crate) const FIND_ROOT_SRV: usize = 17;
    /// Dynamic slots taken by the one-view tables of root UAVs.
    pub(crate) const SLOTS_ROOT_UAVS: usize = 18;
    /// Stage binds through lists (`crate::draw`, `table_lists`) and their
    /// ticks; binds of stages that name table entries and read none through
    /// lists; binds dropped (a table nothing described, no scratch memory,
    /// no single slot).
    pub(crate) const LIST_BINDS: usize = 19;
    pub(crate) const LIST_T: usize = 20;
    pub(crate) const LIST_NONE: usize = 21;
    pub(crate) const LIST_DROPPED: usize = 22;
    /// View tables bound at those binds.
    pub(crate) const LIST_TABLES: usize = 23;
    /// Entries built or walked again: a staged view's slot, a constant
    /// view's place, another single slot, the null slot; and the staged
    /// views of a view heap without the staged region (made at a single
    /// slot).
    pub(crate) const LIST_STAGED: usize = 24;
    pub(crate) const LIST_CONSTANT: usize = 25;
    pub(crate) const LIST_SINGLE: usize = 26;
    pub(crate) const LIST_NULL: usize = 27;
    pub(crate) const LIST_ELSEWHERE: usize = 28;
    /// Single slots taken.
    pub(crate) const LIST_SINGLES: usize = 29;
    /// Host copies the bind path asked for by address (`crate::draw`'s
    /// `Asker`): finds made, [`FIND_KINDS`] kinds from
    /// here (a vertex buffer, an index buffer, a root constant view, a root
    /// view's bias, a table's constant view, indirect arguments or count, a
    /// table's buffer view resolved again: one or two finds; a buffer view
    /// staged: its making's find).
    pub(crate) const FINDS: usize = 30;
    pub(crate) const FIND_KINDS: usize = 8;
    /// Answers taken from a staged view's resolved copy, and from a draw
    /// state's memo, in place of a find; and asks for bytes of the fed
    /// heap, answered with its one copy ([`RESOLVED_FED`]).
    pub(crate) const RESOLVED_STAGED: usize = 38;
    pub(crate) const RESOLVED_MEMO: usize = 39;
    /// The check: those answers compared with a find,
    /// and those different: with no change told since the answer's stamp
    /// that could account for it (a staged view's: none met its range; a
    /// memo's: none at all), and after one.
    pub(crate) const CHECK_COMPARED: usize = 40;
    pub(crate) const CHECK_DIFFERENT: usize = 41;
    pub(crate) const CHECK_DIFFERENT_TOLD: usize = 42;
    /// Texture reads (`crate::draw`'s `readable`) whose host side was found
    /// (asked once, or kept by their staged view); the check:
    /// staged views' kept textures (`super::TextureUse`) compared with what
    /// a use finds now, and those different; draws whose targets were noted
    /// as used, and those that skipped the note (the list's last uses
    /// unchanged); the check: textures of skipped notes
    /// looked up in the list's last uses, and those last used otherwise.
    /// Asks of `readable` answered by a staged view's kept texture, of any
    /// kind ([`TEXTURE_KEPT`]).
    pub(crate) const TEXTURE_RESOLVED: usize = 43;
    pub(crate) const TEXTURE_CHECK_COMPARED: usize = 44;
    pub(crate) const TEXTURE_CHECK_DIFFERENT: usize = 45;
    pub(crate) const TARGETS_NOTED: usize = 46;
    pub(crate) const TARGETS_SKIPPED: usize = 47;
    pub(crate) const TARGETS_COMPARED: usize = 48;
    pub(crate) const TARGETS_DIFFERENT: usize = 49;
    /// Views at a bind (`crate::draw`'s `list_entry`, `Seen`; 50 to 52
    /// unused): refresh steps asked by `readable`; host copies held by a
    /// list (`HostList::hold_copy`,
    /// every asker), first and again; the check: entries
    /// named with no more work checked, and those whose refresh, copy hold
    /// or open-lock note the list does not have.
    pub(crate) const REFRESHES: usize = 53;
    pub(crate) const COPIES_HELD: usize = 54;
    pub(crate) const COPIES_HELD_AGAIN: usize = 55;
    pub(crate) const REPEAT_COMPARED: usize = 56;
    pub(crate) const REPEAT_DIFFERENT: usize = 57;
    /// Staged entries by `crate::draw`'s `Sight`: answered by the kept
    /// views' table, by a carried slot, by the fallback, made now; first
    /// and later sights in a list.
    pub(crate) const SIGHTS: usize = 58;
    /// Tables' constant views (`crate::draw`'s `table_constants`): of those
    /// read in the heap view by offset, the ones not on 256 bytes; those in
    /// the fed heap that the heap view does not show (or off 16 bytes) and
    /// that are not bound in its card buffer; filled into
    /// the list's scratch memory at submission; raw views made at a single
    /// slot (every one not read in the heap view).
    pub(crate) const CONSTANTS_OFF_256: usize = 64;
    pub(crate) const CONSTANTS_NOT_VIEWED: usize = 65;
    pub(crate) const CONSTANTS_FILLED: usize = 66;
    pub(crate) const CONSTANTS_MADE: usize = 67;
    /// Tables' entries built whose record and the kind the layout names them
    /// as do not agree on constants: named as constants with another view's
    /// record (the stage reads that view's slot as a raw view of constants);
    /// a constant view's record in the heap view named as another kind (the
    /// stage reads the null slot).
    pub(crate) const CONSTANTS_OTHER_RECORD: usize = 68;
    pub(crate) const CONSTANTS_OTHER_KIND: usize = 69;
    /// Tables' constant views with no address or no bytes (the title's
    /// null constant view), read through a raw view that reads zeros.
    pub(crate) const CONSTANTS_NULL: usize = 70;
    /// `crate::draw`'s `readable` asked for a buffer view of a copy whose
    /// card buffer is the layer's (a table's entry once per list and view,
    /// standing while the list does; an unordered view whose writes are
    /// declared, and a view outside a list, at every use): with the list's
    /// hold of the copy new, and held already; of them, reads of a buffer
    /// object's copy (a table's entry asked again after a write lock on an
    /// object opens). Unordered views through a copy whose shader writes do
    /// not stay (asked at every use), of any copy.
    pub(crate) const OWNED_FIRST: usize = 71;
    pub(crate) const OWNED_AGAIN: usize = 72;
    pub(crate) const OWNED_OBJECT: usize = 73;
    pub(crate) const UNORDERED_DECLARED: usize = 74;
    pub(crate) const RESOLVED_FED: usize = 75;
    pub(crate) const TEXTURE_KEPT: usize = 76;
    pub(crate) const HELD_LATELY_HITS: usize = 77;
    pub(crate) const HELD_LATELY_MISSES: usize = 78;
    const N: usize = 79;

    static TOTAL: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
    /// The fewest dynamic slots free after some were taken (`u64::MAX`:
    /// none taken), since the last report.
    static FEWEST_FREE: AtomicU64 = AtomicU64::new(u64::MAX);
    thread_local! {
        static LOCAL: [Cell<u64>; N] = const { [const { Cell::new(0) }; N] };
    }
    /// A moment to measure ticks against.
    static BASE: std::sync::OnceLock<(std::time::Instant, u64)> = std::sync::OnceLock::new();

    /// The processor's tick count.
    pub(crate) fn ticks() -> u64 {
        // SAFETY: reads the time stamp counter.
        unsafe {
            core::arch::x86_64::_rdtsc()
        }
    }

    pub(crate) fn add(what: usize, n: u64) {
        LOCAL.with(|l| l[what].set(l[what].get() + n));
    }

    /// `free` dynamic slots are left after some were taken.
    pub(crate) fn free_left(free: u32) {
        FEWEST_FREE.fetch_min(u64::from(free), Relaxed);
    }

    /// A span of the thread's time: counted once and its ticks added when
    /// dropped.
    pub(crate) struct Span(usize, usize, u64);

    pub(crate) fn span(count: usize, time: usize) -> Span {
        Span(count, time, ticks())
    }

    impl Drop for Span {
        fn drop(&mut self) {
            let t = ticks().wrapping_sub(self.2);
            add(self.0, 1);
            add(self.1, t);
            if self.0 == TABLES && LOCAL.with(|l| l[TABLES].get()) >= 256 {
                flush();
            }
        }
    }

    /// The thread's counts into the totals.
    fn flush() {
        BASE.get_or_init(|| (std::time::Instant::now(), ticks()));
        LOCAL.with(|l| {
            for (cell, total) in l.iter().zip(&TOTAL) {
                let n = cell.replace(0);
                if n != 0 {
                    total.fetch_add(n, Relaxed);
                }
            }
        });
    }

    /// The lines, per frame.
    pub(crate) fn line(frames: f64) {
        let v: Vec<f64> = TOTAL.iter().map(|c| c.swap(0, Relaxed) as f64 / frames).collect();
        // Milliseconds per tick, from the ticks since the first flush.
        let per_tick = BASE.get().map_or(0.0, |(at, t)| {
            let ticks = ticks().wrapping_sub(*t).max(1) as f64;
            at.elapsed().as_secs_f64() * 1e3 / ticks
        });
        let ms = |i: usize| v[i] * per_tick;
        tracing::debug!(
            "  views for draws per frame, all recording threads: {:.0} binds' tables {:.1} ms; {:.0} entries looked at in the title's slots, {:.0} of them made anew ({:.0} buffer views, {:.1} ms), {:.0} waits for the heap's lock {:.1} ms; {:.0} asks that a view's memory be readable {:.1} ms: buffer views of memory the layer owns {:.0}, with a refresh step {:.0}, with no host copy {:.0}, texture views {:.0}, unordered texture views {:.0}, others {:.0}",
            v[TABLES],
            ms(TABLES_T),
            v[LOOKED],
            v[MADE],
            v[MADE_BUFFERS],
            ms(MADE_T),
            v[LOCK_WAITS],
            ms(LOCK_T),
            v[READABLE],
            ms(READABLE_T),
            v[BUFFER_OWNED],
            v[BUFFER_REFRESH],
            v[BUFFER_NONE],
            v[TEXTURE],
            v[TEXTURE_UNORDERED],
            v[OTHER],
        );
        tracing::debug!(
            "  texture reads on the bind path per frame: {:.0} with their host side found; {:.0} asks answered by a \
             staged view's kept texture; check: {:.0} kept textures \
             compared with what a use finds now, {:.1} different; targets noted as used at {:.0} draws, not at {:.0} \
             (their list's last uses unchanged); check: {:.0} compared, {:.1} different",
            v[TEXTURE_RESOLVED],
            v[TEXTURE_KEPT],
            v[TEXTURE_CHECK_COMPARED],
            v[TEXTURE_CHECK_DIFFERENT],
            v[TARGETS_NOTED],
            v[TARGETS_SKIPPED],
            v[TARGETS_COMPARED],
            v[TARGETS_DIFFERENT],
        );
        let fewest = match FEWEST_FREE.swap(u64::MAX, Relaxed) {
            u64::MAX => "none were taken".to_owned(),
            free => format!("the fewest free were {free}"),
        };
        tracing::debug!(
            "  dynamic slots taken per frame: {:.0} by the one-view tables of root UAVs; since the last report {fewest}",
            v[SLOTS_ROOT_UAVS],
        );
        tracing::debug!(
            "  descriptor tables as lists of view slots per frame: {:.0} stage binds through lists {:.1} ms, {:.0} binds of \
             stages that name table entries and read none through lists, {:.0} binds dropped (a table nothing described, \
             no scratch memory or single slot); {:.0} view tables bound at them; entries built or walked again: {:.0} \
             staged views, {:.0} constant views, {:.0} other single slots, {:.0} null ({:.0} staged views of a view heap \
             without the staged region); {:.0} single slots taken",
            v[LIST_BINDS],
            ms(LIST_T),
            v[LIST_NONE],
            v[LIST_DROPPED],
            v[LIST_TABLES],
            v[LIST_STAGED],
            v[LIST_CONSTANT],
            v[LIST_SINGLE],
            v[LIST_NULL],
            v[LIST_ELSEWHERE],
            v[LIST_SINGLES],
        );
        crate::tablefill::line(frames);
        tracing::debug!(
            "  tables' constant views per frame: {:.0} entries built or walked again; {:.0} with no address or no bytes, read as zeros; \
             {:.0} read by a raw view made at a single slot ({:.0} of them filled into scratch memory at submission, the \
             rest read in a copy on the card), the others in the heap view by offset, {:.0} of those not on 256 bytes; \
             {:.0} in the fed heap that the heap view does not show or off 16 bytes; entries named as constants with \
             another view's record {:.1}, constant views in the heap view named as another kind {:.1}",
            v[LIST_CONSTANT],
            v[CONSTANTS_NULL],
            v[CONSTANTS_MADE],
            v[CONSTANTS_FILLED],
            v[CONSTANTS_OFF_256],
            v[CONSTANTS_NOT_VIEWED],
            v[CONSTANTS_OTHER_RECORD],
            v[CONSTANTS_OTHER_KIND],
        );
        let finds = &v[FINDS..FINDS + FIND_KINDS];
        tracing::debug!(
            "  host copies by address on the bind path per frame: {:.0} answered by a staged view's resolved copy, {:.0} by \
             a draw state's memo, {:.0} by the fed heap's one copy; {:.0} asked of the copies' table (vertex buffers {:.0}, index \
             buffers {:.0}, root constant views {:.0}, root shader resource views {:.0}, root view biases {:.0}, tables' \
             constant views {:.0}, indirect \
             arguments and counts {:.0}, tables' buffer views resolved again {:.0} and buffer views staged {:.0}, one to \
             three finds each); check: {:.0} compared, {:.1} different with no change told \
             since the answer's stamp that meets it, {:.1} different after such a change",
            v[RESOLVED_STAGED],
            v[RESOLVED_MEMO],
            v[RESOLVED_FED],
            finds.iter().sum::<f64>() + v[FIND_ROOT_SRV],
            finds[0],
            finds[1],
            finds[2],
            v[FIND_ROOT_SRV],
            finds[3],
            finds[4],
            finds[5],
            finds[6],
            finds[7],
            v[CHECK_COMPARED],
            v[CHECK_DIFFERENT],
            v[CHECK_DIFFERENT_TOLD],
        );
        let sights = &v[SIGHTS..SIGHTS + 6];
        tracing::debug!(
            "  views at a bind per frame (staged entries of tables' lists): {:.0} answered by the kept views' table, {:.0} \
             by the slot their record carried, {:.0} by the fallback (the thread's views of per-frame memory made at a \
             bind, views of placed memory kept by address), {:.0} made now; {:.0} first sights in their list, {:.0} \
             repeat sights; refresh steps asked {:.0} (asked again after the list's refreshes are emptied); asks for a \
             buffer view of \
             memory the layer owns (a table's entry once per list and view) {:.0} with the list's hold of their copy \
             new, {:.0} with it held already, {:.0} of them reads of a buffer object's copy (a table's entry again \
             after a write lock on an object opens); {:.0} unordered views through a copy whose writes do not stay \
             (asked at every use); host copies held by lists (every asker) {:.0} first, \
             {:.0} again; check: {:.0} entries named with no more work compared, {:.1} \
             whose refresh, copy hold or open-lock note the list did not have",
            sights[0],
            sights[1],
            sights[2],
            sights[3],
            sights[4],
            sights[5],
            v[REFRESHES],
            v[OWNED_FIRST],
            v[OWNED_AGAIN],
            v[OWNED_OBJECT],
            v[UNORDERED_DECLARED],
            v[COPIES_HELD],
            v[COPIES_HELD_AGAIN],
            v[REPEAT_COMPARED],
            v[REPEAT_DIFFERENT],
        );
        tracing::debug!(
            hits_per_frame = v[HELD_LATELY_HITS],
            misses_per_frame = v[HELD_LATELY_MISSES],
            "held descriptor buffer copies"
        );
        let [highest, past] = super::DEVICE_WRITES.each_ref().map(|c| c.load(Relaxed));
        tracing::debug!(
            "  title slots device calls wrote, since the start: the highest {} (the host's title slots end at {}), {past} writes at or past that end",
            highest.saturating_sub(1),
            larp_shader::emit::view_title_limit(),
        );
    }
}

// Keep the refusal count (high half) and lowest observed free count together
// so the five-second meter cannot split a refusal from its sample.
struct DynamicStats(AtomicU64);

impl DynamicStats {
    const EMPTY: u64 = u32::MAX as u64;

    fn record(&self, free: u32, refused: bool) {
        use Ordering::Relaxed;
        let _ = self.0.fetch_update(Relaxed, Relaxed, |old| {
            let lowest = (old as u32).min(free);
            let count = ((old >> 32) as u32).saturating_add(u32::from(refused));
            let next = (u64::from(count) << 32) | u64::from(lowest);
            (next != old).then_some(next)
        });
    }

    fn take(&self) -> (u32, u32) {
        let stats = self.0.swap(Self::EMPTY, Ordering::Relaxed);
        ((stats >> 32) as u32, stats as u32)
    }
}

static DYNAMIC_STATS: DynamicStats = DynamicStats(AtomicU64::new(DynamicStats::EMPTY));

pub(crate) fn log_dynamic_stats() {
    let (refused, lowest_free) = DYNAMIC_STATS.take();
    if refused > 0 {
        tracing::info!(refused, lowest_free, "dynamic descriptor slots");
    }
}

#[test]
fn dynamic_stats_keep_the_lowest_sample_and_reset_each_interval() {
    let stats = DynamicStats(AtomicU64::new(DynamicStats::EMPTY));
    stats.record(15, false);
    stats.record(30, true);
    stats.record(22, true);
    assert_eq!(stats.take(), (2, 15));
    stats.record(47, true);
    assert_eq!(stats.take(), (1, 47));
    assert_eq!(stats.take(), (0, u32::MAX));
}

impl HostHeap {
    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        let _zone = larp_tracy::zone_fine!("tables: take dynamic slots");
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let found = if let Some(pool) = &self.fast_pool {
            pool.alloc(n)
        } else {
            self.dynamic_locked(n)
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
        let free = self.fast_pool.as_ref().map_or_else(
            || self.free.load(Ordering::Relaxed),
            v2_fast::AtomicSlotPool::free,
        );
        DYNAMIC_STATS.record(free, found.is_none());
        if let Some(first) = found {
            #[cfg(feature = "diagnostics")]
            drawstat::free_left(free);
            Some(self.dynamic_base + first)
        } else {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(n, "dynamic descriptor slots: no free run, what asked for it is not made"));
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::DynamicRefused, 1);
            None
        }
    }

    fn dynamic_locked(&self, n: u32) -> Option<u32> {
        use std::sync::atomic::Ordering::Relaxed;
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let (next, taken) = &mut *guard;
        if self.free.load(Relaxed) < n || n >= self.too_long.load(Relaxed) {
            return None;
        }
        let Some(first) = free_run(taken, *next as usize, n as usize) else {
            self.too_long.fetch_min(n, Relaxed);
            return None;
        };
        let end = first + n as usize;
        taken[first..end].fill(true);
        self.free.fetch_sub(n, Relaxed);
        *next = (end % self.dynamic as usize) as u32;
        Some(first as u32)
    }

    /// Where the `size` bytes at title address `address` (a table's
    /// constant view's constants, a buffer view's bytes) lie in the heap
    /// view, in units of 16 bytes, if they lie in it on 16 bytes: what a
    /// list's dword names with `larp_shader::emit::CONSTANTS_IN_HEAP`
    /// or `BYTES_IN_HEAP`.
    ///
    /// The heap view is a raw view of the title's graphics heap fed in the
    /// card's memory (`crate::heapfeed`: its card buffer, from the heap's
    /// title buffer's start), at the first dynamic slot of a view heap
    /// (`larp_shader::emit::heap_view_slot`, the same number in every
    /// translated shader). It is made once, at the first ask after the card
    /// buffer is made, and never made again or let go: an offset a list
    /// names stands for the run. Memory outside it has no offset (none),
    /// nor has any memory before the card buffer is made, when the heap is
    /// not fed, or when the slot is not the one shaders know.
    pub(crate) fn heap_view(&self, address: u64, size: u32) -> Option<u32> {
        use std::sync::atomic::Ordering::{Acquire, Release};
        let (range, tried) = &self.heap_view;
        let within = |start: u64, end: u64| {
            (address >= start && address + u64::from(size) <= end && (address - start).is_multiple_of(16))
                .then(|| ((address - start) / 16) as u32)
        };
        // (The end is stored last: with it, the start is there.)
        let end = range[1].load(Acquire);
        let start = range[0].load(Acquire);
        if end != 0 {
            return within(start, end);
        }
        // (Tried and not made.)
        if start == u64::MAX {
            return None;
        }
        if self.sampler || self.dynamic == 0 {
            return None;
        }
        if self.dynamic_base != larp_shader::emit::heap_view_slot() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    "heap view: none in a view heap whose first dynamic slot {} is not the slot shaders read it at ({}), \
                     its tables' constants are read through views made at each bind",
                    self.dynamic_base,
                    larp_shader::emit::heap_view_slot()
                );
            });
            return None;
        }
        let mut tried = tried.lock().unwrap_or_else(|e| e.into_inner());
        if *tried {
            let (end, start) = (range[1].load(Acquire), range[0].load(Acquire));
            return if end != 0 { within(start, end) } else { None };
        }
        // The heap fed in the card's memory (`crate::heapfeed`): a raw view
        // of its card buffer, from the heap's title buffer's start. Its
        // callers ask only for bytes of a fed copy, so the card buffer is
        // made; none if it is not (a later ask makes the view).
        let Some((buffer, from, len)) = crate::heapfeed::card_buffer() else {
            return None;
        };
        *tried = true;
        let len = len.min(larp_shader::emit::CONSTANTS_REACH);
        self.raw_at(self.dynamic_base, &buffer, 0, len);
        tracing::debug!(
            "heap view: a raw view of {from:#x}+{len:#x} of the title's graphics heap fed in the card's memory at \
             view heap slot {}; tables' constants there are read through it by offset",
            self.dynamic_base
        );
        range[0].store(from, Release);
        range[1].store(from + len, Release);
        within(from, from + len)
    }

    /// The null slot that ends the title's slots in a view heap, what a
    /// list's entry of no view names.
    pub(crate) fn title_null(&self) -> u32 {
        self.dynamic_base - 1
    }

    /// Monotonic identifier of this host heap allocation (guards against title heap pointer ABA).
    #[inline]
    pub(crate) fn paging_id(&self) -> u64 {
        self.paging_id
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    #[inline]
    pub(crate) fn dynamic_base(&self) -> u32 {
        self.dynamic_base
    }

    #[inline]
    pub(crate) fn dynamic_count(&self) -> u32 {
        self.dynamic
    }

    /// Valid descriptor slots in `[0, total_slots)` guaranteed within the D3D12 heap.
    #[inline]
    pub(crate) fn total_slots(&self) -> u32 {
        self.kept.len() as u32
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    /// The GPU address of the table of raw view shifts by host slot (view
    /// heaps; see the field).
    pub(crate) fn shifts_gpu(&self) -> Option<u64> {
        self.shifts.as_ref().map(|s| s.1)
    }

    /// The table of raw view shifts by host slot (see the field).
    pub(crate) fn shifts_buffer(&self) -> Option<&ID3D12Resource> {
        self.shifts.as_ref().map(|s| &s.0)
    }

    /// Host slot `index` now holds a view that begins `shift` bytes before
    /// the console's view it was made from (0: any view but a raw buffer
    /// view made so; see the field). Written with the slot's descriptor,
    /// before any list that reads it is submitted.
    pub(crate) fn set_shift(&self, index: u32, shift: u32) {
        write_shift(self.shifts.as_ref().map(|s| &*s.2), index, shift);
        if let Some(pc) = &self.identity {
            pc.set_shift(index, shift);
        }
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }

    /// The shift in bytes currently recorded for host slot `slot` in this
    /// heap's shift table (0 for non-raw views, out-of-range slots, or heaps
    /// without a shift table; 0, 4, 8 or 12 for raw buffer views;
    /// `SHIFT_STRUCTURE` for acceleration-structure views).
    #[inline]
    pub(crate) fn shift_of(&self, slot: u32) -> u32 {
        self.shifts
            .as_ref()
            .and_then(|s| s.2.held.get(slot as usize))
            .map_or(0, |h| u32::from(h.load(std::sync::atomic::Ordering::Acquire)))
    }

    /// Makes host slot `index` (title slot `handle`) null again if it shows
    /// `texture` (a texture of `crate::texevents` whose memory the title
    /// released), at the end of its linger. True if it did.
    ///
    /// The linger's end is decided without this lock
    /// (`crate::texevents::lingered`), and a making on a recording thread
    /// may come between that and this: one that begins a hold of the slot
    /// on the released texture it shows, or makes the slot again of that
    /// texture. Made null after it, the slot would read null to every bind
    /// until the hold ends. Every making holds this lock from its read of
    /// the record to the end of its judgement, so the registry is asked
    /// again under it whether the linger is still over
    /// (`crate::texevents::linger_over`), and the slot is made null only
    /// then: the decision and the null are one step to every making.
    pub(crate) fn unmake_shown(&self, index: u32, handle: u64, texture: &ID3D12Resource) -> bool {
        use windows::core::Interface;
        let _stripe = self.made_locks[self.stripes.at(index)]
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let shows = self.kept.get(index as usize).is_some_and(|k| {
            k.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|kept| kept.as_raw() == texture.as_raw())
        });
        if !shows {
            return false;
        }
        if !crate::texevents::linger_over(handle) {
            #[cfg(feature = "diagnostics")]
            super::RECORDS[super::LINGER_REFUSED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return false;
        }
        #[cfg(feature = "diagnostics")]
        {
            let [tag, i, generation] = super::read_record::<3>(handle);
            crate::texevents::nulled_naming((tag == VIEW_TAG).then(|| view_at(i, generation)).flatten().as_ref());
        }
        let displaced = self.unmake_displaced(index);
        drop(_stripe);
        if let Some(old) = displaced {
            crate::host::retire_release(0, old);
        }
        true
    }

    /// Whether title slot `index` holds a host resource for what it shows.
    pub(crate) fn keeps(&self, index: u32) -> bool {
        self.kept.get(index as usize).is_some_and(|k| k.lock().unwrap_or_else(|e| e.into_inner()).is_some())
    }

    /// What title slot `index` keeps alive.
    pub(crate) fn kept_by(&self, index: u32) -> Option<ID3D12Resource> {
        self.kept[index as usize].lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// The title slots that have to let go of a resource placed in one of
    /// `heaps` ([`HostHeap::lets_go`]). Reads every slot: for a pass made
    /// after the title replaced its alias pool (`crate::poolheap`).
    pub(crate) fn slots_placed_in(&self, heaps: &[usize], handle: impl Fn(u32) -> u64) -> Vec<u32> {
        if self.sampler {
            return Vec::new();
        }
        // Many slots show the same few resources: each is asked about once.
        // (An address another resource has by the time it is met again gives
        // a wrong answer, which the next look, or the making, sets right.)
        let mut asked: crate::host::FastMap<usize, bool> = Default::default();
        let mut slots = Vec::new();
        for index in 0..self.count {
            let placed = self.kept[index as usize].lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|kept| {
                *asked
                    .entry(windows::core::Interface::as_raw(kept) as usize)
                    .or_insert_with(|| crate::poolheap::heap_of(kept).is_some_and(|heap| heaps.contains(&heap)))
            });
            if !placed {
                continue;
            }
            let _stripe = self.made_locks[self.stripes.at(index)].0.lock().unwrap_or_else(|e| e.into_inner());
            let made = self.made[index as usize].load(std::sync::atomic::Ordering::Relaxed);
            let [tag, i, generation] = super::read_record::<3>(handle(index));
            let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
            if self.lets_go(index, made == u64::from(generation) << 32 | u64::from(i), view.as_ref(), heaps).is_some() {
                slots.push(index);
            }
        }
        slots
    }

    /// Makes title slot `index` again from its record at `handle`, if it
    /// still has to let go of a resource placed in one of `heaps`
    /// ([`HostHeap::lets_go`]): which heap's it let go of. No submission in
    /// flight may read the slot.
    pub(crate) fn remake_placed_in(&self, index: u32, handle: u64, heaps: &[usize]) -> Option<usize> {
        let shown = || self.kept[index as usize].lock().unwrap_or_else(|e| e.into_inner()).clone();
        let before = shown()?;
        let heap = crate::poolheap::heap_of(&before)?;
        let which = heaps.iter().position(|&h| h == heap)?;
        let _ = self.make_from(index, handle, By::Drain, Again::Placed(heaps));
        (shown().as_ref() != Some(&before)).then_some(which)
    }

    /// Whether title slot `index`, whose record names `view` (none: no view,
    /// or one that has ended), has to let go of the resource it shows: one
    /// placed in one of `heaps`, those of replaced layouts of the alias pool
    /// (`crate::poolheap`), that the record no longer names. Which heap it
    /// is. `unchanged`: the slot was made from this very record. Called under
    /// the slot's stripe; of the title's objects only those are looked at
    /// that cannot end meanwhile, for the title may release one on any thread.
    fn lets_go(&self, index: u32, unchanged: bool, view: Option<&View>, heaps: &[usize]) -> Option<usize> {
        let kept = self.kept.get(index as usize)?.lock().unwrap_or_else(|e| e.into_inner()).clone()?;
        let heap = crate::poolheap::heap_of(&kept)?;
        let which = heaps.iter().position(|&h| h == heap)?;
        let stays = unchanged
            && view.is_some_and(|view| {
                still_shows(
                    view,
                    |address| crate::shadow::copies(address, &kept),
                    |address| crate::resource::written_is(address, &kept),
                )
            });
        (!stays).then_some(which)
    }

    fn update_reverse_index(
        map: &Mutex<SlotsByEntry>,
        index: u32,
        prev_key: u64,
        new_key: u64,
    ) {
        if prev_key == new_key {
            return;
        }
        let tracked = |key: u64| {
            key != 0 && key != REMADE_AWAY && super::is_table_generation((key >> 32) as u32)
        };
        let prev_tracked = tracked(prev_key);
        let new_tracked = tracked(new_key);
        if !prev_tracked && !new_tracked {
            return;
        }
        let mut map = map.lock().unwrap_or_else(|e| e.into_inner());
        if prev_tracked {
            let bucket_key = prev_key as u32;
            if let Some(slots) = map.get_mut(&bucket_key) {
                slots.remove(&(index, prev_key));
                if slots.is_empty() {
                    map.remove(&bucket_key);
                }
            }
        }
        if new_tracked {
            map.entry(new_key as u32).or_default().insert((index, new_key));
        }
    }

    fn take_ended_candidates(
        map: &Mutex<SlotsByEntry>,
        ended_entries: Option<&[u32]>,
        filter: impl FnOnce(&[(u32, u32, u32)]) -> Vec<(u32, u64)>,
    ) -> Vec<(u32, u64)> {
        let tracked: Vec<(u32, u32, u32)> = {
            let map = map.lock().unwrap_or_else(|e| e.into_inner());
            match ended_entries {
                Some(entries) => {
                    if entries.is_empty() {
                        return Vec::new();
                    }
                    let mut seen_buckets =
                        crate::host::FastSet::with_capacity_and_hasher(entries.len(), Default::default());
                    let mut out = Vec::new();
                    for &entry in entries {
                        if seen_buckets.insert(entry)
                            && let Some(slots) = map.get(&entry)
                        {
                            out.extend(slots.iter().map(|&(slot, key)| (slot, key as u32, (key >> 32) as u32)));
                        }
                    }
                    out
                }
                None => map
                    .values()
                    .flat_map(|v| v.iter().copied())
                    .map(|(slot, key)| (slot, key as u32, (key >> 32) as u32))
                    .collect(),
            }
        };
        if tracked.is_empty() {
            return Vec::new();
        }
        filter(&tracked)
    }

    fn process_ended_candidates(
        deferred_queue: &Mutex<Vec<(u32, u64)>>,
        newly_ended: Vec<(u32, u64)>,
        mut try_unmake: impl FnMut(u32, u64) -> Option<bool>,
    ) -> (usize, bool) {
        let mut candidates = {
            let mut q = deferred_queue.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *q)
        };
        if !newly_ended.is_empty() {
            let mut seen: crate::host::FastSet<(u32, u64)> = candidates.iter().copied().collect();
            for pair in newly_ended {
                if seen.insert(pair) {
                    candidates.push(pair);
                }
            }
        }
        if candidates.is_empty() {
            return (0, false);
        }
        let mut count = 0;
        let mut still_deferred = Vec::new();
        for (index, expected_key) in candidates {
            match try_unmake(index, expected_key) {
                Some(true) => count += 1,
                Some(false) => still_deferred.push((index, expected_key)),
                None => {}
            }
        }
        let has_deferred = !still_deferred.is_empty();
        if has_deferred {
            let mut q = deferred_queue.lock().unwrap_or_else(|e| e.into_inner());
            let mut seen: crate::host::FastSet<(u32, u64)> = q.iter().copied().collect();
            for pair in still_deferred {
                if seen.insert(pair) {
                    q.push(pair);
                }
            }
        }
        (count, has_deferred)
    }

    pub(crate) fn unmake_ended_views(&self, base: u64, step: u64, ended_entries: Option<&[u32]>) -> (usize, bool) {
        if self.sampler {
            return (0, false);
        }
        let finished = crate::host::finished();
        if crate::host::per_slot_view_sweep() {
            self.sweep_ended_heap(base, step, finished, super::ended_count(), super::ended_in)
        } else {
            self.sweep_ended_slots(base, step, ended_entries, finished)
        }
    }

    /// Run under the submission lock. On overflow `ended_in` returns None
    /// and only this heap falls back to a scan of its reverse index.
    fn sweep_ended_heap(
        &self, base: u64, step: u64, finished: u64, ended_now: u64,
        ended_in: impl FnOnce(u64, u64) -> Option<Vec<u32>>,
    ) -> (usize, bool) {
        use std::sync::atomic::Ordering::Relaxed;
        let after = self.ended_through.load(Relaxed);
        if self.last_readers().into_iter().any(|stamp| stamp > finished) {
            let needs_sweep = after < ended_now
                || !self.deferred_ended.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
            return (0, needs_sweep);
        }
        let entries = ended_in(after, ended_now);
        let result = self.sweep_ended_slots(base, step, entries.as_deref(), finished);
        self.ended_through.store(ended_now, Relaxed);
        result
    }

    fn sweep_ended_slots(&self, base: u64, step: u64, ended_entries: Option<&[u32]>, finished: u64) -> (usize, bool) {
        use std::sync::atomic::Ordering::Relaxed;
        // The submission lock keeps these stamps fixed until all candidate
        // checks and writes finish. FINISHED covers both queues.
        let readers = self.last_readers();
        let newly_ended = Self::take_ended_candidates(&self.by_table_entry, ended_entries, super::filter_ended_entries);
        Self::process_ended_candidates(&self.deferred_ended, newly_ended, |index, expected_key| {
            let slot = self.made.get(index as usize)?;
            if !ended_slot_readers_finished(slot.load(Relaxed), expected_key, readers, finished)? {
                return Some(false);
            }
            let handle = base + u64::from(index) * step;
            let _stripe = self.made_locks[self.stripes.at(index)]
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if slot.load(Relaxed) != expected_key {
                return None;
            }
            if !crate::texevents::linger_over(handle) {
                return Some(false);
            }
            let shown = self.is_structure_slot(index);
            let displaced = self.unmake_displaced(index);
            let shown = shown.then(|| crate::rt::displaced_shown(self.paging_id, handle)).flatten();
            crate::texevents::not_shown(handle);
            crate::texevents::nulled();
            drop(_stripe);
            // The slot's last readers finished. Newer flights using other
            // heaps should not prolong either hold.
            if displaced.is_some() || shown.is_some() {
                crate::host::reap_now(0, (displaced, shown));
            }
            Some(true)
        })
    }

    /// Runs `f`, a write of a slot's record, under the lock every making
    /// holds over its read of the record and its judgement
    /// (`super::event_record`).
    pub(crate) fn apart<R>(&self, index: u32, f: impl FnOnce() -> R) -> R {
        let lock = &self.made_locks[self.stripes.at(index)].0;
        let _made = match lock.try_lock() {
            Ok(made) => made,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                #[cfg(feature = "diagnostics")]
                super::RECORDS[super::EVENT_WRITES_WAITED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                lock.lock().unwrap_or_else(|e| e.into_inner())
            }
        };
        f()
    }

    fn finish_slots_being_made(&self) {
        for lock in &self.made_locks {
            drop(lock.0.lock().unwrap_or_else(|e| e.into_inner()));
        }
    }

    fn note_made_pt_slot(&self, index: u32) {
        use std::sync::atomic::Ordering::Acquire;
        let Some(made) = self.made.get(index as usize).filter(|made| made.load(Acquire) != 0) else { return };
        self.apart(index, || {
            let key = made.load(Acquire);
            let kept = self
                .kept
                .get(index as usize)
                .is_some_and(|kept| kept.lock().unwrap_or_else(|e| e.into_inner()).is_some());
            if key != 0 && kept {
                let view = view_at(key as u32, (key >> 32) as u32);
                let shift = self.shift_of(index);
                let host_bytes = view.as_ref().and_then(|v| host_buffer_bytes(v, shift));
                self.note_pt_slot_meta(index, view.as_ref(), shift, host_bytes, self.is_structure_slot(index));
            }
        });
    }

    /// Makes host slot `index` null again, as it is before its view is
    /// made: a null view of the kind it held.
    fn unmake_displaced(&self, index: u32) -> Option<ID3D12Resource> {
        let slot = self.made.get(index as usize)?;
        if slot.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return None;
        }
        let _changing = self.changing(index);
        let key = slot.swap(0, std::sync::atomic::Ordering::AcqRel);
        if key == 0 {
            return None;
        }
        Self::update_reverse_index(&self.by_table_entry, index, key, 0);
        let saved_kind = self
            .slot_null_kind
            .get(index as usize)
            .map_or(NULL_KIND_OTHER, |k| k.swap(NULL_KIND_OTHER, std::sync::atomic::Ordering::Relaxed));
        match view_at(key as u32, (key >> 32) as u32) {
            Some(view) => {
                null_for(&view, self.title_cpu(index));
                self.null_kind[index as usize]
                    .store(null_kind_for(&view), std::sync::atomic::Ordering::Relaxed);
            }
            None if sweepable_null_kind(saved_kind) => {
                null_of_kind(saved_kind, self.title_cpu(index));
                self.null_kind[index as usize].store(saved_kind, std::sync::atomic::Ordering::Relaxed);
            }
            None => {
                null_view(self.title_cpu(index));
                self.null_kind[index as usize]
                    .store(NULL_KIND_DEFAULT_SRV, std::sync::atomic::Ordering::Relaxed);
            }
        }
        self.publish_title(index);
        self.note_pt_slot_meta(index, None, 0, None, false);
        self.set_shift(index, 0);
        self.note_buffer(index, None);
        self.replace_kept(index, None)
    }

    fn replace_ended_structure(&self, index: u32, ended: crate::rt::EndedShown) -> Option<impl Send + use<>> {
        let [tag, entry, generation] = super::read_record::<3>(ended.handle);
        let title = (tag == VIEW_TAG).then(|| view_at(entry, generation)).flatten()
            .as_ref().and_then(super::structure_address);
        let named = title == Some(ended.title);
        if !named && crate::rt::still_shows(ended) && !crate::texevents::linger_over(ended.handle) {
            return None;
        }
        let shown = crate::rt::take_ended_shown(ended);
        let displaced = if shown.is_none() || !self.is_structure_slot(index) {
            None
        } else if named {
            let _changing = self.changing(index);
            let kept = crate::rt::show(ended.heap, ended.handle, ended.title, self.title_cpu(index));
            self.publish_title(index);
            self.replace_kept(index, kept)
        } else {
            self.unmake_displaced(index)
        };
        Some((shown, displaced))
    }

    fn is_structure_slot(&self, index: u32) -> bool {
        self.slot_null_kind.get(index as usize).is_some_and(|kind| {
            kind.load(std::sync::atomic::Ordering::Relaxed) == SLOT_KIND_STRUCTURE
        })
    }

    #[cfg(test)]
    pub(crate) fn test_kept_resource(&self, index: usize) -> Option<ID3D12Resource> {
        self.kept.get(index)?.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn last_readers(&self) -> [u64; 2] {
        self.readers.each_ref().map(|stamp| stamp.load(std::sync::atomic::Ordering::Relaxed))
    }

    fn stamp_readers(&self, runs: &[&crate::host::HostList], queue: usize, stamp: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let shown = [Some(&self.heap), self.identity().map(|pc| &pc.heap)];
        let reads = |list: &&crate::host::HostList| shown.iter().flatten().any(|heap| list.keeps_view_heap(heap));
        if !self.sampler && runs.iter().any(reads) {
            if self.last_readers() == [0; 2]
                && (self.ended_through.load(Relaxed) < super::ended_count()
                    || !self.deferred_ended.lock().unwrap_or_else(|e| e.into_inner()).is_empty())
            {
                // A new heap can have pending writes replayed just before the
                // title publishes it. A prior pass could not yet see it.
                super::HAS_DEFERRED_ENDED.store(true, Relaxed);
            }
            self.readers[queue].store(stamp, Relaxed);
        }
    }

    #[inline]
    pub(crate) fn picks(&self) -> &Mutex<Option<Box<crate::draw::Picks>>> {
        &self.picks
    }

    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        self.buffer_bits.slots()
    }

    /// Up to `most` of the title slots that hold buffer views, from slot
    /// `from` up, in order.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_slots_from(&self, from: u32, most: usize) -> Vec<u32> {
        self.buffer_bits.slots_from(from, most)
    }

    /// How many title slots hold buffer views.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_slot_count(&self) -> usize {
        self.buffer_bits.slot_count()
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        self.buffer_bits.take_changes()
    }

    /// Whether title slot `index` is among those the next
    /// [`HostHeap::buffer_changes`] gives.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_changed(&self, index: u32) -> bool {
        self.buffer_bits.is_changed(index)
    }

    #[inline(never)]
    pub(super) fn forget_paging_slots(&self) {
        let mut slots = PAGING_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        slots.retain(|&(id, _), _| id != self.paging_id);
        PAGING_COUNT.store(slots.len(), Ordering::Release);
    }

    /// The title gave title slot `index` back to its view pool
    /// (`super::view_slot_freed`): if the slot is among those holding
    /// buffer views, the next [`HostHeap::buffer_changes`] gives it, as it
    /// does a slot written, and whatever looks at it then finds no view
    /// there. Counted.
    pub(crate) fn buffer_slot_freed(&self, index: u32) {
        use std::sync::atomic::Ordering::Relaxed;
        FREED_SLOTS[0].fetch_add(1, Relaxed);
        if self.buffer_bits.mark_changed_if_buffer(index) {
            FREED_SLOTS[1].fetch_add(1, Relaxed);
        }
    }

    /// Publishes `stride_val` into the GPU-visible `SLOT_STRIDES` table for
    /// heap slot `index`.
    fn write_stride(&self, index: u32, stride_val: u32) {
        if self.sampler {
            return;
        }
        if let Some(pc) = &self.identity {
            pc.set_stride(index, stride_val);
        }
        let opt = crate::perf_flags::opt_view_mirror();
        if let Some((_, _, data)) = &self.strides
            && index < larp_shader::emit::SLOT_STRIDES_COUNT
        {
            let write_wc = if opt
                && let Some(held) = self.strides_held.get(index as usize)
            {
                held.swap(stride_val, std::sync::atomic::Ordering::Relaxed) != stride_val
            } else {
                true
            };
            if write_wc {
                // SAFETY: inside the mapping; shaders read it while we write (a
                // dword, either value is one the slot had).
                unsafe { (*data as *mut u32).add(index as usize).write_volatile(stride_val) };
            }
        }
    }

    /// Updates CPU-side buffer-slot tracking for `index` and returns the
    /// `SLOT_STRIDES` word to publish (0 for textures/structures/nulls).
    fn note_buffer_tracking(&self, index: u32, view: Option<&View>) -> u32 {
        if self.sampler {
            return 0;
        }
        // Counted: slots written with a placed texture view, and with a
        // view of a texture object.
        match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            Some(View::Shader(r, _)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            _ => {}
        }
        let opt = crate::perf_flags::opt_view_mirror();
        let stride = view.and_then(view_stride);
        // The stride, and in the bits above `VIEW_STRIDE_BITS` whether the
        // view is a typed one of an integer format or a constant buffer view;
        // readers of the stride mask them off.
        let kind = view.map_or(0, view_kind);
        let stride_val = stride.unwrap_or(0) | kind;
        self.buffer_bits.note_slot(index, stride.is_some(), opt);
        stride_val
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    fn note_buffer(&self, index: u32, view: Option<&View>) {
        let stride_val = self.note_buffer_tracking(index, view);
        self.write_stride(index, stride_val);
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned).
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, first: u32, n: u32) {
        let Some(at) = first.checked_sub(self.dynamic_base) else {
            return;
        };
        if let Some(pool) = &self.fast_pool {
            let mut inline: [Option<ID3D12Resource>; 8] = Default::default();
            let mut inline_len = 0usize;
            let mut spilled: Vec<ID3D12Resource> = Vec::new();
            pool.release_with(at, n, |slot| {
                let index = (self.dynamic_base + slot) as usize;
                if let Some(resource) = self.kept[index].lock().unwrap_or_else(|e| e.into_inner()).take() {
                    if !spilled.is_empty() {
                        spilled.push(resource);
                    } else if inline_len < inline.len() {
                        inline[inline_len] = Some(resource);
                        inline_len += 1;
                    } else {
                        spilled.reserve((n as usize).max(inline.len() + 1));
                        for prev in &mut inline {
                            if let Some(r) = prev.take() {
                                spilled.push(r);
                            }
                        }
                        spilled.push(resource);
                    }
                }
            });
            crate::host::retire_release_many(
                inline[..inline_len]
                    .iter_mut()
                    .filter_map(Option::take)
                    .chain(spilled)
                    .map(|old| (0, old)),
            );
            return;
        }
        let old = give_back(&self.next, &self.kept, self.dynamic_base, self.dynamic, at, n, |given| {
            self.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
            self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
        });
        crate::host::retire_release_many(old.into_iter().map(|old| (0, old)));
    }

    /// Why slot `index` reads nothing although made from a placed texture
    /// view or a buffer view, or that its buffer view is structured and
    /// read raw (`crate::nullviews`; 0: it does not, or holds no such view).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn null_why(&self, index: u32) -> u8 {
        self.null_why.get(index as usize).map_or(0, |w| w.load(std::sync::atomic::Ordering::Relaxed))
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn set_null_why(&self, index: u32, why: u8) {
        if let Some(w) = self.null_why.get(index as usize) {
            w.store(why, std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn forget_preserved(&self, index: u32) {
        if let Some(preserved) = self.preserved.get(index as usize)
            && preserved.load(Ordering::Relaxed) != 0
            && preserved.swap(0, Ordering::Relaxed) != 0
        {
            self.take_preserved_null(index);
        }
    }

    fn preserve(&self, index: u32, key: u64, view: &View) {
        let null = (null_desc_for(view), null_kind_for(view));
        self.preserved_nulls.lock().unwrap_or_else(|e| e.into_inner()).insert(index, null);
        self.preserved[index as usize].store(key, Ordering::Relaxed);
    }

    fn take_preserved_null(&self, index: u32) -> Option<(NullDesc, u8)> {
        self.preserved_nulls.lock().unwrap_or_else(|e| e.into_inner()).remove(&index)
    }

    // Both callers are in make_from_in, which holds the producer stripe for
    // index through this write to title_cpu (including via give_up_preserved).
    fn drop_preserved(&self, index: u32) -> Option<ID3D12Resource> {
        if self.preserved.get(index as usize)?.swap(0, Ordering::Relaxed) == 0 {
            return None;
        }
        let (null, kind) = self
            .take_preserved_null(index)
            .unwrap_or((NullDesc::Shader(null_view_desc()), NULL_KIND_DEFAULT_SRV));
        self.null_kind[index as usize].store(kind, Ordering::Relaxed);
        self.make_null_displaced_as(index, &null)
    }

    fn give_up_preserved(&self, index: u32, stripe: std::sync::MutexGuard<'_, ()>) -> Option<View> {
        let displaced = self.drop_preserved(index);
        drop(stripe);
        if let Some(old) = displaced {
            crate::host::retire_release(0, old);
        }
        None
    }

    fn keeps_resident(&self, index: u32) -> bool {
        let kept = self.kept.get(index as usize).and_then(|k| k.lock().unwrap_or_else(|e| e.into_inner()).clone());
        kept.is_some_and(|kept| crate::residency::settle(&kept, true).is_ok())
    }

    /// Makes slot `index` read nothing (a null view, or a plain sampler) and
    /// returns any displaced resource so callers holding a descriptor stripe
    /// lock can retire it after releasing the lock.
    fn make_null_displaced(&self, index: u32) -> Option<ID3D12Resource> {
        self.make_null_displaced_as(index, &NullDesc::Shader(null_view_desc()))
    }

    fn make_null_displaced_as(&self, index: u32, null: &NullDesc) -> Option<ID3D12Resource> {
        if self.sampler {
            self.null_sampler(index);
        } else {
            write_null(null, self.title_cpu(index));
            self.publish_title(index);
            self.note_pt_slot_meta(index, None, 0, None, false);
            if let Some(sk) = self.slot_null_kind.get(index as usize) {
                sk.store(NULL_KIND_OTHER, std::sync::atomic::Ordering::Relaxed);
            }
        }
        self.set_shift(index, 0);
        #[cfg(feature = "diagnostics")]
        self.set_null_why(index, 0);
        if !self.held_by_lists(index) {
            self.replace_kept(index, None)
        } else {
            None
        }
    }

    /// Whether slot `index` keeps nothing itself: a slot past the title's.
    /// What a list's single slot shows is held by the list, and what
    /// another user kept in the slot went when the slot was given back
    /// ([`HostHeap::release`]).
    fn held_by_lists(&self, index: u32) -> bool {
        index >= self.count
    }

    /// Replaces or clears slot `index`'s captured `directslab` view lease without
    /// dropping the previous lease under the map lock. Zero-lock fast path when no
    /// direct leases have ever been attached on this heap (e.g. >=16 GiB adapters).
    fn replace_direct_lease(
        &self,
        index: u32,
        next: Option<std::sync::Arc<crate::directslab::DirectLease>>,
    ) -> Option<std::sync::Arc<crate::directslab::DirectLease>> {
        if next.is_none() && !self.has_direct_leases.load(std::sync::atomic::Ordering::Acquire) {
            return None;
        }
        let mut leases = self.direct_leases.lock().unwrap_or_else(|e| e.into_inner());
        match next {
            Some(lease) => {
                if leases.get(&index).is_some_and(|old| std::sync::Arc::ptr_eq(old, &lease)) {
                    return None;
                }
                self.has_direct_leases.store(true, std::sync::atomic::Ordering::Release);
                leases.insert(index, lease)
            }
            None => leases.remove(&index),
        }
    }

    /// Makes slot `index` (a single slot of a list) from `view`, a null view if the host cannot: the host resource
    /// (plus any captured `directslab` slice lease) it shows, for the list to hold.
    pub(crate) fn make_held(
        &self,
        index: u32,
        view: &View,
    ) -> Option<(ID3D12Resource, Option<std::sync::Arc<crate::directslab::DirectLease>>)> {
        #[cfg(feature = "diagnostics")]
        {
            crate::nullviews::clear();
            crate::nullviews::path(crate::nullviews::PATH_LIST);
        }
        // A sampler's record in a view heap is never made (`sampler_in_views`):
        // the null-view path below covers it.
        let (kept, view_lease) = if !self.sampler && sampler_in_views(view, "a slot made for a list") {
            (None, None)
        } else {
            crate::directslab::capture_view_lease(|| make(view, self.cpu(index)))
        };
        if kept.is_none() {
            null_for(view, self.cpu(index));
        }
        self.set_shift(index, kept.as_ref().map_or(0, |k| k.1));
        let kept = kept.map(|k| k.0);
        #[cfg(feature = "diagnostics")]
        self.set_null_why(index, crate::nullviews::last());
        #[cfg(feature = "diagnostics")]
        if let Some(Some(resource)) = &kept {
            crate::host::shown_after_let_go(resource, index, "held by a list");
        }
        kept.flatten().map(|resource| (resource, view_lease))
    }

    /// Makes slot `index` (as [`HostHeap::make_held`]) a null view of the
    /// kind `view` is.
    pub(crate) fn make_null_for(&self, index: u32, view: &View) {
        null_for(view, self.cpu(index));
        self.set_shift(index, 0);
    }

    /// Makes slot `index` a null SRV or UAV matching the DXIL declaration
    /// `(uav, shape, comp_ty)` of a promoted `space4` static view.
    pub(crate) fn make_null_static(&self, index: u32, uav: bool, shape: u8, comp_ty: u8) {
        if let (Some(h), Some(src)) = (host(), null_static_cpu(uav, shape, comp_ty)) {
            // SAFETY: `src` is a pre-built CPU-only null descriptor; `self.cpu(index)` is in bounds.
            unsafe {
                h.device.CopyDescriptorsSimple(
                    1,
                    self.cpu(index),
                    src,
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                );
            }
            crate::shows::wrote(self.cpu(index), None, "null");
        } else {
            null_static_view(uav, shape, comp_ty, self.cpu(index));
        }
        self.set_shift(index, 0);
    }

    /// Makes slot `index` of a `space4` static-view table from `view`, falling
    /// back to a null view matching the DXIL declaration `(uav, shape, comp_ty)`
    /// whenever `make()` fails or a `shape == 11` raw view is given a non-buffer.
    pub(crate) fn make_held_static(
        &self,
        index: u32,
        view: &View,
        uav: bool,
        shape: u8,
        comp_ty: u8,
    ) -> Option<(ID3D12Resource, Option<std::sync::Arc<crate::directslab::DirectLease>>)> {
        let shape_mismatch = shape == 11
            && match view {
                View::Placed(_, resource, _) => resource[0] != 1,
                View::Shader(r, _) | View::Unordered(r, _, _) => {
                    crate::resource::buffer_bytes(*r as crate::object::This).is_none()
                }
                _ => true,
            };
        let (kept, view_lease) = if shape_mismatch
            || (!self.sampler && sampler_in_views(view, "a slot made for a list"))
        {
            (None, None)
        } else {
            crate::directslab::capture_view_lease(|| make(view, self.cpu(index)))
        };
        if kept.is_none() {
            null_static_view(uav, shape, comp_ty, self.cpu(index));
        }
        self.set_shift(index, kept.as_ref().map_or(0, |k| k.1));
        kept.and_then(|k| k.0).map(|resource| (resource, view_lease))
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    /// Skips retiring when the slot already holds the same COM pointer (as in
    /// [`keep_shown`]) and drops the slot lock before `retire`.
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        if let Some(old) = self.replace_kept(index, resource) {
            crate::host::retire_release(0, old);
        }
    }

    /// Install the new hold before publishing the slot. A running submission
    /// may still read the displaced resource, so the caller must retire it
    /// (preferably after dropping any descriptor stripe lock).
    fn replace_kept(&self, index: u32, resource: Option<ID3D12Resource>) -> Option<ID3D12Resource> {
        use windows::core::Interface;
        self.forget_preserved(index);
        if resource.is_none() {
            drop(self.replace_direct_lease(index, None));
        }
        #[cfg(feature = "diagnostics")]
        if let Some(resource) = &resource {
            crate::host::shown_after_let_go(resource, index, "kept by the slot");
        }
        if let Some(slot) = self.kept.get(index as usize) {
            let mut kept = slot.lock().unwrap_or_else(|e| e.into_inner());
            match (&*kept, &resource) {
                (Some(k), Some(r)) if k.as_raw() == r.as_raw() => return None,
                (None, None) => return None,
                _ => {}
            }
            let old = std::mem::replace(&mut *kept, resource);
            if let Some(pool) = &self.fast_pool && let Some(slot) = index.checked_sub(self.dynamic_base) {
                if kept.is_some() {
                    pool.mark_kept(slot);
                } else {
                    pool.clear_kept(slot);
                }
            }
            drop(kept);
            return old;
        }
        None
    }

    /// Like [`HostHeap::keep_shown`], returning any displaced resource so callers
    /// holding a descriptor stripe lock can retire it after releasing the lock.
    fn replace_kept_shown(&self, index: u32, resource: &ID3D12Resource) -> Option<ID3D12Resource> {
        use windows::core::Interface;
        self.forget_preserved(index);
        #[cfg(feature = "diagnostics")]
        crate::host::shown_after_let_go(resource, index, "kept by the slot");
        if let Some(slot) = self.kept.get(index as usize) {
            let mut kept = slot.lock().unwrap_or_else(|e| e.into_inner());
            if kept.as_ref().is_some_and(|k| k.as_raw() == resource.as_raw()) {
                return None;
            }
            let old = kept.replace(resource.clone());
            if let Some(pool) = &self.fast_pool && let Some(slot) = index.checked_sub(self.dynamic_base) {
                pool.mark_kept(slot);
            }
            drop(kept);
            return old;
        }
        None
    }

    /// Slot `index` now views `resource`. A slot that held it already is
    /// left as it is: the views made at a bind are nearly all of one buffer
    /// (the fed heap's), and a reference taken and the old one
    /// retired for each is a count all recording threads write, and with a
    /// submission running a lock they share and an allocation.
    fn keep_shown(&self, index: u32, resource: &ID3D12Resource) {
        if let Some(old) = self.replace_kept_shown(index, resource) {
            crate::host::retire_release(0, old);
        }
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        self.raw_at_fast(index, buffer, offset, len, true);
    }

    pub(crate) fn raw_at_fast(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64, keep_in_slot: bool) {
        write_raw_srv_at(self.cpu(index), buffer, offset, len);
        self.set_shift(index, 0);
        if keep_in_slot {
            self.keep_shown(index, buffer);
        } else {
            self.forget_preserved(index);
        }
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        null_buffer_view(self.cpu(index));
        self.set_shift(index, 0);
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.cpu(index),
            );
            crate::shows::wrote(self.cpu(index), Some(buffer), "as a root view's raw buffer view")
        };
        self.set_shift(index, 0);
        self.keep_shown(index, buffer);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        self.keep(index, None);
        self.set_shift(index, 0);
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.cpu(index),
            )
        };
        crate::shows::wrote(self.cpu(index), None, "null");
    }

    pub(crate) fn plane_ring(&self) -> Option<std::sync::Arc<crate::host::PlaneRing>> {
        self.ring.clone()
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu + u64::from(index) * u64::from(self.step),
        }
    }

    pub(crate) fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// again, changed or not (`super::remake`), as `by` makes it: as
    /// [`HostHeap::mirror_by`], with the record taken for changed
    /// ([`HostHeap::make_from`]'s `again`).
    pub(crate) fn remake(&self, index: u32, handle: u64, by: By) {
        #[cfg(feature = "diagnostics")]
        super::RECORDS[super::REMADE].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let _ = self.make_from(index, handle, by, Again::Yes);
    }

    pub(super) fn remake_in_batch(&self, index: u32, handle: u64, by: By, batch: &mut RemakeBatch) {
        #[cfg(feature = "diagnostics")]
        super::RECORDS[super::REMADE].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let _ = self.make_from_in(index, handle, by, Again::Yes, Some(batch), &mut RecordRead::default());
    }

    /// Zero-`Arc` fast path for placed buffer writes (`resource[0] == 1`) under
    /// `LARP_PLACED_BUFFER_FAST=1`. Matches every invariant of
    /// `remake(index, handle, By::Write)` without re-reading the record or
    /// materializing a `View`.
    pub(crate) fn note_placed_buffer_write(
        &self,
        index: u32,
        handle: u64,
        unordered: bool,
        resource: &[u32; 14],
        desc: &[u32; 16],
        fed_bytes: bool,
    ) {
        let _zone = larp_tracy::zone_fine!("views: mirror a title slot");
        #[cfg(feature = "diagnostics")]
        {
            use std::sync::atomic::Ordering::Relaxed;
            super::RECORDS[super::REMADE].fetch_add(1, Relaxed);
            DEVICE_WRITES[0].fetch_max(u64::from(index) + 1, Relaxed);
            if index >= self.count {
                DEVICE_WRITES[1].fetch_add(1, Relaxed);
            }
        }
        if index >= self.count {
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw = false,
                    "host view heap: a title slot past its end, not made"
                );
            }
            return;
        }
        if let Some(pc) = &self.identity
            && pc.holds(index)
        {
            pc.verify(index, handle);
        }
        self.rewritten(index);
        let stripe = &self.made_locks[self.stripes.at(index)].0;
        let _made_guard = stripe.lock().unwrap_or_else(|e| e.into_inner());
        let prev_made = self.made[index as usize].load(std::sync::atomic::Ordering::Relaxed);
        let prev_was_structure = self.is_structure_slot(index);
        if prev_made == 0 {
            crate::texevents::not_held(handle);
        } else {
            crate::texevents::not_shown(handle);
        }
        crate::texevents::freed_written(handle);
        let _changing = if prev_made != 0 { self.changing(index) } else { None };
        let prev_key = if prev_made != 0 {
            self.made[index as usize].swap(0, std::sync::atomic::Ordering::AcqRel)
        } else {
            0
        };
        let preserved_key = self.preserved[index as usize].swap(0, Ordering::Relaxed);
        if preserved_key != 0 {
            self.take_preserved_null(index);
        }
        let stride_val = if self.sampler {
            0
        } else {
            let opt = crate::perf_flags::opt_view_mirror();
            let elems = view_elements_placed(unordered, desc);
            let stride = elems.map(view_stride_elements);
            let kind = elems.map_or(0, view_kind_elements);
            self.buffer_bits.note_slot(index, stride.is_some(), opt);
            stride.unwrap_or(0) | kind
        };
        if stride_val == 0 {
            self.write_stride(index, 0);
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        }
        if !fed_bytes
            && crate::bufahead::on()
            && let Some((address, len)) = buffer_extent_placed(unordered, resource, desc)
            && !crate::heapfeed::holds(address, len)
        {
            crate::bufahead::written(address, len);
        }
        let wanted = null_kind_placed_buffer(unordered, resource, desc);
        let fast_elide = !self.sampler
            && prev_made == 0
            && preserved_key == 0
            && !prev_was_structure
            && self.null_kind[index as usize].load(std::sync::atomic::Ordering::Relaxed) == wanted;
        if fast_elide {
            if let Some(sk) = self.slot_null_kind.get(index as usize) {
                sk.store(NULL_KIND_OTHER, std::sync::atomic::Ordering::Relaxed);
            }
            if stride_val != 0 {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                self.write_stride(index, stride_val);
            }
            #[cfg(feature = "diagnostics")]
            self.set_null_why(index, 0);
            return;
        }
        if !self.sampler {
            null_buffer_at(unordered, resource, desc, self.title_cpu(index));
            self.publish_title(index);
            self.note_pt_slot_meta(index, None, 0, None, false);
            self.null_kind[index as usize].store(wanted, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(sk) = self.slot_null_kind.get(index as usize) {
            sk.store(NULL_KIND_OTHER, std::sync::atomic::Ordering::Relaxed);
        }
        self.set_shift(index, 0);
        let retired_shown = if prev_was_structure {
            crate::rt::displaced_shown(self.paging_id, handle)
        } else {
            None
        };
        if stride_val != 0 {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            self.write_stride(index, stride_val);
        }
        #[cfg(feature = "diagnostics")]
        self.set_null_why(index, 0);
        let displaced = self.replace_kept(index, None);
        Self::update_reverse_index(&self.by_table_entry, index, prev_key, 0);
        drop(_made_guard);
        if let Some(old) = retired_shown {
            crate::host::retire(old);
        }
        if let Some(old) = displaced {
            crate::host::retire_release(0, old);
        }
    }

    #[cfg(test)]
    pub(crate) fn test_slot_state(&self, index: u32) -> (u64, u32, bool, u8, u8, u32) {
        use std::sync::atomic::Ordering::Relaxed;
        let i = index as usize;
        let made = self.made[i].load(Relaxed);
        let stride = self.strides_held.get(i).map_or(0, |s| s.load(Relaxed));
        let is_buf = self.buffer_bits.is_buffer(index);
        let nk = self.null_kind[i].load(Relaxed);
        let sk = self.slot_null_kind.get(i).map_or(0, |s| s.load(Relaxed));
        let shift = self.shift_of(index);
        (made, stride, is_buf, nk, sk, shift)
    }

    #[cfg(test)]
    pub(crate) fn test_seed_slot_state(
        &self,
        index: u32,
        made: u64,
        is_structure: bool,
        stride_val: u32,
        null_kind: u8,
        slot_null_kind: u8,
    ) {
        use std::sync::atomic::Ordering::Relaxed;
        let i = index as usize;
        self.made[i].store(made, Relaxed);
        self.null_kind[i].store(null_kind, Relaxed);
        if let Some(sk) = self.slot_null_kind.get(i) {
            sk.store(if is_structure { SLOT_KIND_STRUCTURE } else { slot_null_kind }, Relaxed);
        }
        self.set_shift(index, if is_structure { larp_shader::emit::SHIFT_STRUCTURE } else { 0 });
        self.write_stride(index, stride_val);
        self.buffer_bits.note_slot(index, stride_val != 0, false);
    }

    /// [`HostHeap::mirror_by`] for a draw (`for_draw`), else as at the
    /// title's write of the record.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        self.mirror_by(index, handle, if for_draw { By::Draw } else { By::Write })
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws ([`By::Draw`]), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror_by(&self, index: u32, handle: u64, by: By) -> Option<View> {
        self.make_from(index, handle, by, Again::No)
    }

    fn mirror_with_key(&self, index: u32, handle: u64, read: &mut RecordRead<'_>) -> (u64, Option<View>) {
        let view = self.make_from_in(index, handle, By::Draw, Again::No, None, read);
        (read.key, view)
    }

    /// [`HostHeap::mirror_by`]; `again`: whether the record is taken for
    /// changed though it is not ([`Again`]).
    ///
    /// A draw can reuse a published key it finds on both sides of the
    /// record lookup. A making reads and judges the record under the slot's
    /// lock, which also guards writes of the slot's own texture event record
    /// (`super::event_record`).
    ///
    /// `made` keeps the key of the record each slot was last made from: 0
    /// for a slot null or left for later, [`REMADE_AWAY`] for one that
    /// shows a view made from its record although that record names
    /// another texture now (kept on it by a hold, `crate::texevents::hold`):
    /// any making of the record makes the slot, and a record of no view
    /// makes it null.
    fn make_from(&self, index: u32, handle: u64, by: By, again: Again) -> Option<View> {
        self.make_from_in(index, handle, by, again, None, &mut RecordRead::default())
    }

    fn make_from_in(
        &self, index: u32, handle: u64, by: By, again: Again, mut batch: Option<&mut RemakeBatch>, read: &mut RecordRead<'_>,
    ) -> Option<View> {
        let _zone = larp_tracy::zone_fine!("views: mirror a title slot");
        let for_draw = by == By::Draw;
        // Diagnostics: the title slots device calls write (they must lie
        // below the host's own regions).
        #[cfg(feature = "diagnostics")]
        if !for_draw {
            use std::sync::atomic::Ordering::Relaxed;
            DEVICE_WRITES[0].fetch_max(u64::from(index) + 1, Relaxed);
            if index >= self.count {
                DEVICE_WRITES[1].fetch_add(1, Relaxed);
            }
        }
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "host view heap: a title slot past its end, not made"
                );
            }
            return None;
        }
        if for_draw && matches!(again, Again::No) && v2_fast::enabled() {
            use std::sync::atomic::Ordering::Acquire;
            let made = &self.made[index as usize];
            let prev_made = made.load(Acquire);
            if prev_made != 0 && prev_made != REMADE_AWAY {
                let [tag, i, generation] = super::read_record::<3>(handle);
                let key = u64::from(generation) << 32 | u64::from(i);
                if tag == VIEW_TAG && prev_made == key
                    && let Some(view) = read.view(i, generation)
                    && made.load(Acquire) == key
                    && placed_texture_of(&view).is_none_or(|address| self.placed_fresh(index, address))
                {
                    #[cfg(feature = "diagnostics")]
                    drawstat::add(drawstat::LOOKED, 1);
                    read.key = key;
                    return Some(view);
                }
            }
        }
        if let Some(pc) = &self.identity
            && pc.holds(index)
        {
            pc.verify(index, handle);
        }
        if !for_draw {
            self.rewritten(index);
        }
        // `LARP_BUFFER_AHEAD`: mark draw-time making for buffer-fetch accounting.
        let _drawing = if for_draw { crate::bufahead::drawing() } else { None };
        let stripe = &self.made_locks[self.stripes.at(index)].0;
        #[cfg(not(feature = "diagnostics"))]
        let _made_guard = stripe.lock().unwrap_or_else(|e| e.into_inner());
        // For a draw, the wait is timed only when another thread holds
        // the lock.
        #[cfg(feature = "diagnostics")]
        let _made_guard = {
            let free = if for_draw {
                drawstat::add(drawstat::LOOKED, 1);
                stripe.try_lock().ok()
            } else {
                None
            };
            free.unwrap_or_else(|| {
                let _blocked = for_draw.then(|| drawstat::span(drawstat::LOCK_WAITS, drawstat::LOCK_T));
                stripe.lock().unwrap_or_else(|e| e.into_inner())
            })
        };
        let prev_made = self.made[index as usize].load(Ordering::Relaxed);
        let prev_was_structure = self.is_structure_slot(index);
        let retry = match again {
            Again::Paging(pending) => {
                if !remove_paging_slot((self.paging_id, index), pending.ticket) || prev_made != 0 {
                    return None;
                }
                Some(pending)
            }
            _ => None,
        };
        // Read the title record without holding `super::writing(handle)` across
        // D3D12 COM calls (which previously stalled unrelated Subrender threads
        // sharing the descriptor seqlock stripe for hundreds of microseconds).
        // `_made_guard` already serializes concurrent title overwrites (`mirror`
        // / `apart_from_makings`) and `slotfree` return-time cleanup; a free
        // landing mid-retry must keep the published view until `slotfree::send`
        // (`freed_held` / `NULLED_WAITING == 0`).
        let record = super::read_record::<3>(handle);
        if retry.is_some_and(|pending| pending.record != record) {
            return None;
        }
        read.key = super::view_key(record);
        let [tag, i, generation] = record;
        let end_before_lookup = (tag == VIEW_TAG && super::is_table_generation(generation)).then(super::ended_count);
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        let mut view = (tag == VIEW_TAG).then(|| read.view(i, generation)).flatten();
        let placed_stamp = view.as_ref().and_then(placed_texture_of).map(|address| self.placed_stamp(index, handle, address));
        let retry_event = retry.map(|_| view.as_ref().is_some_and(crate::texevents::takes));
        let (resolved, source_guard) = if let Some(pending) = retry {
            let Some(view) = view.as_ref() else {
                return self.give_up_preserved(index, _made_guard);
            };
            if unsafe { host()?.device.GetDeviceRemovedReason() }.is_err() {
                return None;
            }
            let has_preserved = self
                .preserved
                .get(index as usize)
                .is_some_and(|p| p.load(Ordering::Relaxed) != 0);
            match view {
                View::Placed(false, resource, _) if resource[0] != 1 && retry_event == Some(false) => {
                    let Some((resolved, guard)) = resolve_placed_retry(view) else {
                        if paging_miss_action(has_preserved, false, pending.retries) == PagingRetryMiss::Requeue {
                            queue_paging_slot_with_retries(
                                (self.paging_id, index),
                                handle,
                                record,
                                pending.fence.clone(),
                                pending.source,
                                pending.retries.saturating_add(1),
                            );
                            return None;
                        }
                        return self.give_up_preserved(index, _made_guard);
                    };
                    (Some(resolved), guard)
                }
                View::Shader(..) | View::Unordered(..) if let Some(source) = pending.source => {
                    match crate::resource::try_lock_live_texture(source) {
                        crate::resource::LiveTextureLock::Live(guard) => (None, Some(guard)),
                        crate::resource::LiveTextureLock::Busy => {
                            // Transient `TEXTURES` lock contention: keep any preserved resident
                            // view in place and re-queue retry instead of writing a null SRV.
                            queue_paging_slot_with_retries(
                                (self.paging_id, index),
                                handle,
                                record,
                                pending.fence.clone(),
                                pending.source,
                                pending.retries,
                            );
                            return None;
                        }
                        crate::resource::LiveTextureLock::Missing => {
                            return self.give_up_preserved(index, _made_guard);
                        }
                    }
                }
                _ => (None, None),
            }
        } else {
            (None, None)
        };
        if let Again::Placed(heaps) = again {
            // (Asked under the lock: the slot may have been made again, by
            // the title's write or a draw, since it was found.)
            self.lets_go(index, prev_made == key, view.as_ref(), heaps)?;
            // No slot is made here of a record that names a texture of the
            // title's ([`names_title_texture`]): the title may release it on
            // another thread meanwhile, which a draw that reads the slot
            // rules out and this pass does not. The slot is made null and
            // left, as one not made yet, for what reads it next.
            view = view.filter(|view| !names_title_texture(view));
        }
        // (The pass after a replaced pool: no draw or write of the title's
        // stands behind it, so what it says names no object of the title's.)
        let pass = matches!(again, Again::Placed(_));
        let again = !matches!(again, Again::No);
        // A slot the title freed while it showed a texture of
        // `crate::texevents`' registry keeps showing it until the title's
        // pool has it back, for the lists that may pick it by an index from
        // before the free (`crate::texevents::freed_held`; made null then
        // by `crate::slotfree`). Asked only of a making that would change
        // the slot.
        let current = if view.is_some() { key } else { 0 };
        if (again || prev_made != current) && crate::texevents::freed_held(handle, view.as_ref(), for_draw) {
            return view;
        }
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if prev_made != 0 {
                #[cfg(feature = "diagnostics")]
                {
                    let buffer = self.buffer_bits.is_buffer(index);
                    let was = prev_made;
                    let what = || match view_at(was as u32, (was >> 32) as u32) {
                        _ if was == REMADE_AWAY => "a record that named another texture since".to_string(),
                        // The title makes views of no resource (null views): nothing to describe.
                        Some(View::Shader(0, _)) | Some(View::Unordered(0, _, _)) => {
                            "a view of no resource (a null view of the title's)".to_string()
                        }
                        // (A view in the table is of a resource the title has not released;
                        // it may release it under the pass, which does not look at it.)
                        Some(View::Shader(..)) | Some(View::Unordered(..)) if pass => "a view of an object".to_string(),
                        Some(View::Shader(r, _)) | Some(View::Unordered(r, _, _)) => {
                            format!("a view of an object, {}", crate::resource::shape(r as crate::object::This))
                        }
                        Some(View::Placed(_, resource, _)) => format!(
                            "a placed view: resource dimension {} {}x{} format {}",
                            resource[0], resource[4], resource[6], resource[8]
                        ),
                        Some(_) => "a view of another kind".to_string(),
                        None => "a view that has ended".to_string(),
                    };
                    let showed = crate::slotfree::nulled(handle, buffer, what, || {
                        let kept =
                            self.kept.get(index as usize).is_some_and(|k| k.lock().unwrap_or_else(|e| e.into_inner()).is_some());
                        let from = match view_at(was as u32, (was >> 32) as u32) {
                            _ if was == REMADE_AWAY => "a record that named another texture since".to_string(),
                            Some(View::Placed(buffer, resource, desc)) => {
                                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                                format!(
                                    "a placed view (buffer {buffer}, resource dimension {}, view dimension {}) at {at:#x}, \
                                     a mip handle {}",
                                    resource[0],
                                    desc[1],
                                    crate::mips::is_handle(at)
                                )
                            }
                            Some(View::Shader(_, desc)) => {
                                format!("a view of an object, view dimension {:?}", desc.as_ref().map(|d| d[1]))
                            }
                            Some(_) => "a view of another kind".to_string(),
                            None => "a view that has ended".to_string(),
                        };
                        format!(
                            "by {by:?}{}, made from {from}; a host resource kept {kept}; its null reason before {}",
                            if again { " (made again)" } else { "" },
                            self.null_why(index)
                        )
                    });
                    // The texture the slot lets go of with this null
                    // (`crate::host::let_go_at_null`).
                    let kept = self
                        .kept
                        .get(index as usize)
                        .and_then(|k| k.lock().unwrap_or_else(|e| e.into_inner()).clone());
                    if let (Some(showed), Some(texture)) = (showed, kept) {
                        crate::host::let_go_at_null(&texture, index, handle, &showed, || {
                            use windows::core::Interface;
                            let mut first = Vec::new();
                            let mut n = 0;
                            for (i, k) in self.kept.iter().enumerate() {
                                if i != index as usize
                                    && k.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|k| k.as_raw() == texture.as_raw())
                                {
                                    n += 1;
                                    if first.len() < 8 {
                                        first.push(i as u32);
                                    }
                                }
                            }
                            (n, first)
                        });
                    }
                }
                let _changing = self.changing(index);
                self.made[index as usize].store(0, std::sync::atomic::Ordering::Release);
                Self::update_reverse_index(&self.by_table_entry, index, prev_made, 0);
                self.null_kind[index as usize].store(
                    if self.sampler { NULL_KIND_OTHER } else { NULL_KIND_DEFAULT_SRV },
                    std::sync::atomic::Ordering::Relaxed,
                );
                let displaced = self.make_null_displaced(index);
                let shown = prev_was_structure.then(|| crate::rt::displaced_shown(self.paging_id, handle)).flatten();
                self.note_buffer(index, None);
                crate::texevents::not_shown(handle);
                drop(_made_guard);
                if let Some(old) = shown {
                    crate::host::retire(old);
                }
                if let Some(old) = displaced {
                    crate::host::retire_release(0, old);
                }
            } else if let Some(old) = self.drop_preserved(index) {
                crate::texevents::not_shown(handle);
                drop(_made_guard);
                crate::host::retire_release(0, old);
            } else if for_draw {
                // Left for later and stale since: out of the sets and the stride table.
                self.note_buffer(index, None);
            } else {
                // (A slot made null meanwhile whose record names no view now:
                // a hold of it is over; the title's write ends it, not a bind.)
                crate::texevents::not_held(handle);
            }
            return None;
        };
        let placed_moved = placed_stamp.filter(|&stamp| !self.made_placed[index as usize].holds(stamp));
        let placed_stale = prev_made == key
            && placed_moved.is_some()
            && !(crate::texevents::takes(&view) && crate::texevents::owns_slot(handle));
        if !again && prev_made == key && !placed_stale {
            // The title wrote back the view the slot shows: a hold of the
            // slot for another record is over.
            if !for_draw {
                crate::texevents::record_as_made(handle);
            }
            if let Some(stamp) = placed_moved {
                self.made_placed[index as usize].store(stamp);
            }
            self.publish_again(index, key, &view);
        } else {
            // A record of `crate::texevents` whose texture's copy may not
            // have run before a list that reads this slot: the slot keeps
            // showing the same texture at its old levels until it has
            // (`crate::texevents::hold`; made then by the drain).
            let event = retry_event.unwrap_or_else(|| crate::texevents::takes(&view));
            let mut making = None;
            // (What the registry had for the record when that was decided:
            // the slot is made of it.)
            let mut judged = None;
            if event {
                use crate::texevents::HoldFor;
                let reason = match (by, batch.as_deref()) {
                    (By::Drain, Some(batch)) => HoldFor::Drain {
                        same_key: prev_made == key
                            && self.preserved.get(index as usize).is_some_and(|p| p.load(Ordering::Relaxed) == 0),
                        force_level_refresh: batch.force_level_refresh,
                    },
                    (By::Draw, _) => HoldFor::Draw,
                    _ => HoldFor::Write,
                };
                match crate::texevents::hold(handle, key, &view, reason) {
                    crate::texevents::Hold::Unchanged => return Some(view),
                    crate::texevents::Hold::Keep => {
                        // Made again and kept: the slot shows what it was
                        // made of from this record, which names another
                        // texture now; the making that ends the hold makes
                        // it ([`REMADE_AWAY`]).
                        if again && prev_made == key {
                            Self::update_reverse_index(&self.by_table_entry, index, prev_made, REMADE_AWAY);
                            let _changing = self.changing(index);
                            self.made[index as usize].store(REMADE_AWAY, std::sync::atomic::Ordering::Release);
                            #[cfg(feature = "diagnostics")]
                            super::RECORDS[super::REMADE_KEPT].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        return Some(view);
                    }
                    crate::texevents::Hold::Make(m, found) => (making, judged) = (m, Some(found)),
                }
            } else {
                // A record that is not the registry's (a buffer view, a
                // structure view, another texture's): the slot shows no
                // texture of the registry from here on, and a hold of it
                // is over. (A buffer view in a slot made from nothing, as
                // buffer views written are, showed no texture: the registry
                // is not asked.)
                if view.is_buffer() && prev_made == 0 {
                    crate::texevents::not_held(handle);
                } else {
                    crate::texevents::not_shown(handle);
                }
            }
            // Withdraw the publication before touching its descriptor metadata.
            let _changing = self.changing(index);
            let prev_key = self.made[index as usize].swap(0, std::sync::atomic::Ordering::AcqRel);
            let preserved_key = self.preserved[index as usize].swap(0, Ordering::Relaxed);
            if preserved_key != 0 {
                self.take_preserved_null(index);
            }
            let stride_val = self.note_buffer_tracking(index, Some(&view));
            // When transitioning to a non-buffer/non-CBV slot (e.g. a live
            // Texture T# or RT structure), clear SLOT_STRIDES to 0 BEFORE
            // writing the descriptor into the shader-visible heap so no
            // in-flight compute wave can read the new T# as a V# buffer/CBV.
            if stride_val == 0 {
                self.write_stride(index, 0);
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            }
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture gets its copy (`super::make_waiting`), or
            // here when a draw reads the slot through a table. One the
            // title fills and has stated written does not wait: the copy
            // is made here, and its making queues its fill from the
            // statement ahead of the next submission's lists
            // (`crate::texevents` `object_made`); until then the copy holds
            // the zeros a null slot reads. Not inside a submission's drain,
            // whose lists that fill would be sent behind: there the slot
            // waits and the next submission makes copy and slot
            // (`super::stated_late`).
            let waiting = if for_draw { None } else { view.waiting_texture() };
            let waiting = waiting.filter(|&texture| {
                let object = texture as crate::object::This;
                if !crate::resource::title_fills(object) || !crate::texevents::object_told(object) {
                    return true;
                }
                if by == By::Drain {
                    super::stated_late(texture);
                }
                #[cfg(feature = "diagnostics")]
                super::MAKINGS[if by == By::Drain { super::COPY_LEFT_BY_DRAIN } else { super::COPY_AT_WRITE }]
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                by == By::Drain
            });
            if let Some(texture) = waiting {
                super::wait_for(texture, handle);
                // A statement recorded between the question above and the
                // slot's waiting found no slot to make the copy for
                // (`crate::texevents` `feed`): asked again now that the
                // slot waits, and the next submission makes the copy.
                let object = texture as crate::object::This;
                if by != By::Drain && crate::resource::title_fills(object) && crate::texevents::object_told(object) {
                    super::stated_late(texture);
                }
            }
            let eager = !for_draw && waiting.is_none() && self.eager_buffer(index, key, &view);
            let later = !for_draw && (waiting.is_some() || (view.is_buffer() && !eager));
            if later
                && view.is_buffer()
                && crate::bufahead::on()
                && let Some((address, len)) = ahead_range(&view)
            {
                crate::bufahead::written(address, len);
            }
            #[cfg(feature = "diagnostics")]
            let _making = for_draw.then(|| {
                drawstat::add(drawstat::MADE_BUFFERS, u64::from(view.is_buffer()));
                drawstat::span(drawstat::MADE, drawstat::MADE_T)
            });
            #[cfg(feature = "diagnostics")]
            {
                use crate::nullviews as n;
                n::clear();
                n::path(if for_draw { n::PATH_DRAW } else { n::PATH_WRITTEN });
            }
            if placed_stale {
                PLACED_EPOCH_REMAKES.fetch_add(1, Ordering::Relaxed);
            }
            let mut kept_in_slot = false;
            let mut displaced: Option<ID3D12Resource> = None;
            let mut event_unshown = false;
            let mut paging = PagingAttempt {
                nonblocking: retry.is_some(),
                ..Default::default()
            };
            // With the bytes a raw buffer view begins early by.
            let structure = super::structure_address(&view);
            let (kept, view_lease) = if later {
                (None, None)
            } else if let Some(title) = structure {
                // A structure view: the host top level at its address
                // (`crate::rt`, programs that pick it from the heap), its
                // shift the mark those programs trace only a slot with.
                (
                    crate::rt::show(self.paging_id, handle, title, self.title_cpu(index))
                        .map(|k| (Some(k), larp_shader::emit::SHIFT_STRUCTURE, None)),
                    None,
                )
            } else if let Some(found) = judged {
                // A placed texture of the registry (every such record was
                // judged above): the texture `crate::texevents::hold` found
                // for it, under which it noted the slot in the same step,
                // so a mip handle's exchange or a release after the
                // judgement finds the slot and acts on it once this making
                // lets the lock go.
                let event = make_event_found(
                    self.title_cpu(index),
                    found.take(),
                    &mut paging,
                    batch.as_deref_mut().and_then(|b| b.cache.as_mut()),
                );
                match (&event, making) {
                    // No entry for it yet: the slot reads null and is not
                    // counted made, so the record's event, which writes
                    // the same words, makes it. (Or the texture could not
                    // be shown.) It shows nothing of the registry.
                    (None, _) if paging.fence.is_some() => {}
                    (None, _) => {
                        event_unshown = true;
                        crate::texevents::unshown(handle);
                    }
                    (Some(_), Some(m)) => crate::texevents::slot_made(m),
                    (Some(_), None) => {}
                }
                (event.map(|(kept, _)| (kept, 0, None)), None)
            } else if !self.sampler && sampler_in_views(&view, "a title slot mirrored") {
                (None, None)
            } else {
                kept_in_slot = true;
                let (made, lease) = crate::directslab::capture_view_lease(|| {
                    make_into(resolved.as_ref().unwrap_or(&view), self.title_cpu(index), KeepSink::Heap(self, index, &mut displaced), &mut paging)
                });
                (made.map(|(shift, bytes)| (None, shift, bytes)), lease)
            };
            let preserve = kept.is_none()
                && kept_in_slot
                && !self.sampler
                && !pass
                && paging.blocked
                && paging.fence.is_some()
                && (prev_key == key || preserved_key == key)
                && self.keeps_resident(index);
            let mut skip_keep_none = preserve;
            if preserve {
                PAGING_BLOCKED_KEPT_PRESERVED.fetch_add(1, Ordering::Relaxed);
            } else if kept.is_none() && !self.sampler {
                if paging.blocked {
                    note_paging_cold_null();
                }
                let wanted = null_kind_for(&view);
                if crate::perf_flags::opt_view_mirror()
                    && prev_made == 0
                    && wanted != NULL_KIND_OTHER
                    && self.null_kind[index as usize].load(std::sync::atomic::Ordering::Relaxed) == wanted
                {
                    skip_keep_none = true;
                } else {
                    null_for(&view, self.title_cpu(index));
                    self.null_kind[index as usize].store(wanted, std::sync::atomic::Ordering::Relaxed);
                }
            } else if kept.is_some() {
                self.null_kind[index as usize].store(NULL_KIND_OTHER, std::sync::atomic::Ordering::Relaxed);
            }
            if !skip_keep_none {
                self.publish_title(index);
            }
            if !preserve && let Some(sk) = self.slot_null_kind.get(index as usize) {
                sk.store(
                    if structure.is_some() { SLOT_KIND_STRUCTURE }
                    else if kept.is_some() { null_kind_for(&view) }
                    else { NULL_KIND_OTHER },
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
            // A shader view the title placed at an object's memory, made
            // at its write.
            #[cfg(feature = "diagnostics")]
            if by == By::Write && !event && matches!(&view, View::Placed(false, resource, _) if resource[0] != 1) {
                use std::sync::atomic::Ordering::Relaxed;
                super::MAKINGS[super::PLACED_AT_WRITE].fetch_add(1, Relaxed);
                if kept.is_none() {
                    super::MAKINGS[super::PLACED_AT_WRITE_NULL].fetch_add(1, Relaxed);
                }
            }
            if !preserve {
                let shift_val = kept.as_ref().map_or(0, |k| k.1);
                let host_bytes = kept.as_ref().and_then(|k| k.2);
                self.set_shift(index, shift_val);
                let live_view = kept.is_some().then(|| resolved.as_ref().unwrap_or(&view));
                self.note_pt_slot_meta(index, live_view, shift_val, host_bytes, structure.is_some());
            }
            let retired_shown = if prev_was_structure && structure.is_none() {
                crate::rt::displaced_shown(self.paging_id, handle)
            } else {
                None
            };
            // When transitioning to a buffer or CBV slot, publish its non-zero
            // SLOT_STRIDES word ONLY AFTER the buffer/CBV/null descriptor has
            // overwritten any prior live Texture T# in the heap slot.
            if stride_val != 0 {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                self.write_stride(index, stride_val);
            }
            let kept_res = kept.map(|k| k.0);
            // A title slot keeps why it reads nothing for the draws that
            // read it later; a texture not copied yet is copied by then.
            #[cfg(feature = "diagnostics")]
            self.set_null_why(index, Some(crate::nullviews::last()).filter(|&w| w != crate::nullviews::NOT_FILLED).unwrap_or(0));
            let displaced_lease = if !preserve {
                let next_lease = if kept_res.is_some() { view_lease } else { None };
                self.replace_direct_lease(index, next_lease)
            } else {
                drop(view_lease);
                None
            };
            if !skip_keep_none && !(kept_in_slot && kept_res.is_some()) {
                if let Some(old) = self.replace_kept(index, kept_res.flatten()) {
                    if let Some(prev) = displaced.replace(old) {
                        // Should never happen (kept_in_slot didn't populate on None),
                        // but preserve safety by retiring immediately if it ever did.
                        crate::host::retire_release(0, prev);
                    }
                }
            }
            if preserve {
                self.preserve(index, key, &view);
            }
            if let Some(fence) = paging.fence {
                let still_same = retry.is_none_or(|pending| {
                    std::sync::atomic::fence(Ordering::SeqCst);
                    super::read_record::<3>(handle) == pending.record
                });
                if still_same {
                    queue_paging_slot(
                        (self.paging_id, index), handle, record, fence, paging.source,
                    );
                }
            }
            let final_made = if later || event_unshown || paging.blocked { 0 } else { key };
            Self::update_reverse_index(&self.by_table_entry, index, prev_key, final_made);
            if final_made != 0 {
                self.made_placed[index as usize].store(placed_stamp.unwrap_or_default());
                self.made[index as usize].store(final_made, std::sync::atomic::Ordering::Release);
                if structure.is_none() {
                    self.publish_view(index, final_made, &view, eager, !for_draw);
                }
            }
            // The descriptor and its hold are now published. Drop the stripe
            // lock before retiring the displaced resource so neither the
            // retirement mutex nor a final COM release blocks this stripe.
            drop(source_guard);
            if final_made != 0
                && let Some(before) = end_before_lookup
                && before != super::ended_count()
                && view_at(i, generation).is_none()
            {
                self.deferred_ended.lock().unwrap_or_else(|e| e.into_inner()).push((index, final_made));
                LATE_ENDED_PUBLICATIONS.fetch_add(1, std::sync::atomic::Ordering::Release);
            }
            drop(_made_guard);
            drop(displaced_lease);
            if let Some(old) = retired_shown {
                crate::host::retire(old);
            }
            if let Some(old) = displaced {
                crate::host::retire_release(0, old);
            }
        }
        Some(view)
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics: a buffer view's slot must show the host copy
    /// that is brought up to date for it).
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let kept = self.kept.get(index as usize)?.lock().unwrap_or_else(|e| e.into_inner());
        let shown = kept.as_ref()?;
        Some(windows::core::Interface::as_raw(shown) == windows::core::Interface::as_raw(buffer))
    }

    fn changing(&self, index: u32) -> Option<crate::pc_bindless::watch::Change> {
        self.identity.as_ref().filter(|pc| pc.holds(index))?.published().withdraw(index);
        crate::pc_bindless::watch::changing_record(index)
    }

    pub(crate) fn withdraw_published(&self, index: u32) {
        if let Some(pc) = &self.identity {
            pc.published().withdraw(index);
        }
    }

    fn rewritten(&self, index: u32) {
        if let Some(pc) = &self.identity {
            pc.published().rewritten(index);
        }
    }

    fn eager_buffer(&self, index: u32, key: u64, view: &View) -> bool {
        if !crate::pc_bindless::native_emit() || !self.identity.as_ref().is_some_and(|pc| pc.holds(index)) {
            return false;
        }
        if let &View::Constant(address, size) = view {
            let bytes = u64::from(size);
            return size != 0 && super::is_table_generation((key >> 32) as u32) && eager_range(Some((address, bytes)), || None);
        }
        matches!(view, View::Placed(..) | View::Shader(..) | View::Unordered(_, 0, _))
            && view.is_buffer()
            && !matches!(view, View::Placed(_, resource, _) if resource[0] != 1)
            && super::structure_address(view).is_none()
            && eager_range(buffer_range(view), || buffer_extent(view))
    }

    pub(crate) fn eager_placed_buffer(&self, index: u32, unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> bool {
        crate::pc_bindless::native_emit()
            && self.identity.as_ref().is_some_and(|pc| pc.holds(index))
            && eager_range(buffer_range_placed(unordered, desc), || buffer_extent_placed(unordered, resource, desc))
    }

    fn publish_again(&self, index: u32, key: u64, view: &View) -> bool {
        let withdrawn = crate::pc_bindless::native_emit()
            && self.identity.as_ref().is_some_and(|pc| pc.holds(index) && pc.published().get(index, key).is_none())
            && super::structure_address(view).is_none();
        if withdrawn {
            self.publish_view(index, key, view, false, false);
        }
        withdrawn && self.identity.as_ref().is_some_and(|pc| pc.published().get(index, key).is_some())
    }

    pub(crate) fn settle_for_draw(&self, index: u32, record: u64) -> Option<(crate::pc_bindless::emit::Fact, bool)> {
        use crate::pc_bindless::emit::{Fact, Settled, note_settled};
        let pc = self.identity().filter(|pc| pc.holds(index))?;
        let handle = pc.title_handle(index);
        let (mirrored, view) = self.mirror_with_key(index, handle, &mut RecordRead::default());
        if mirrored != record {
            return None;
        }
        let published = || pc.published().get(index, record);
        if let Some(fact) = published() {
            note_settled(Settled::Made);
            return Some((fact, true));
        }
        let _made = self.made_locks[self.stripes.at(index)].0.lock().unwrap_or_else(|e| e.into_inner());
        let unchanged = || super::view_key(super::read_record::<3>(handle)) == record;
        if !unchanged() {
            return None;
        }
        let made = self.made[index as usize].load(Ordering::Acquire);
        let Some(view) = view else {
            if made == 0 {
                pc.published().publish(index, record, Fact::bare(Fact::ENDED));
                if unchanged() {
                    note_settled(Settled::Ended);
                    return Some((Fact::bare(Fact::ENDED), true));
                }
                pc.published().withdraw(index);
                return None;
            }
            note_settled(Settled::Unsettled);
            return Some((Fact::bare(Fact::ENDED), false));
        };
        if made == record {
            let republished = self.publish_again(index, record, &view);
            let fact = published();
            if republished {
                note_settled(Settled::Republished);
            } else if fact.is_none() {
                note_settled(Settled::Unpublished);
            }
            return fact.map(|fact| (fact, true));
        }
        is_texture_view(&view).then(|| {
            note_settled(Settled::Unsettled);
            (Fact::bare(0), false)
        })
    }

    pub(crate) fn raw_beside(
        &self, index: u32, record: u64, generation: u64, copy: &crate::shadow::Shadow, (address, bytes): (u64, u64),
    ) -> crate::pc_bindless::emit::RawSiblings {
        use crate::pc_bindless::emit::{RawSiblings, Settled, note_settled};
        let Some(pc) = self.identity() else { return RawSiblings::default() };
        let raw = pc.raw_siblings(copy, address, bytes);
        if raw.known() {
            let _made = self.made_locks[self.stripes.at(index)].0.lock().unwrap_or_else(|e| e.into_inner());
            pc.published().learn_raw(index, record, generation, raw);
            note_settled(Settled::AliasLearned);
        }
        raw
    }

    pub(crate) fn publishes_z1() -> bool {
        use larp_shader_abi::pc::{PcPipelineFamily, PcRawCheck, pc_exact_raw_dword_bounds, pc_raw_check};
        pc_exact_raw_dword_bounds() && [
            PcPipelineFamily::Graphics, PcPipelineFamily::Compute,
        ].into_iter().any(|family| pc_raw_check().for_family(family) == PcRawCheck::Z1)
    }

    fn publish_view(&self, index: u32, key: u64, view: &View, eager: bool, written: bool) {
        use crate::pc_bindless::emit::{Fact, RawSiblings};
        if !crate::pc_bindless::native_emit() {
            return;
        }
        if matches!(view, View::Sampler(_) | View::ConsoleSampler(_)) {
            return;
        }
        let Some(pc) = self.identity.as_deref().filter(|pc| pc.holds(index)) else { return };
        if let &View::Constant(address, byte_length) = view {
            if super::is_table_generation((key >> 32) as u32) {
                if eager {
                    crate::pc_bindless::emit::note_eager();
                }
                let (owner, raw) = if written && Self::publishes_z1() {
                    let len = u64::from(byte_length);
                    crate::heapfeed::copy_holding(address, len).cloned().or_else(|| crate::shadow::peek_existing(address, len))
                        .map_or_else(Default::default, |copy| (copy.id(), pc.exact_raw_srv(&copy, address, len)))
                } else {
                    Default::default()
                };
                pc.published().publish(index, key, Fact { address, byte_length, owner, raw, ..Fact::bare(Fact::BUFFER | Fact::CONSTANT) });
            }
            return;
        }
        let unordered = matches!(view, View::Unordered(..) | View::Placed(true, ..));
        let mut flags = if unordered { Fact::UNORDERED } else { 0 };
        flags |= if matches!(view, View::Unordered(_, counter, _) if *counter != 0) { Fact::COUNTED } else { 0 };
        let fact = if view.is_buffer() {
            let (address, len) = buffer_range(view).unwrap_or_default();
            let fed = crate::heapfeed::copy_holding(address, len.max(1))
                .filter(|fed| len != 0 && self.shows(index, &fed.buffer) == Some(true));
            let typed = typed_buffer_stride(view).is_some();
            flags |= Fact::BUFFER;
            flags |= if fed.is_some() { Fact::FED } else { 0 };
            flags |= if typed { Fact::TYPED } else { 0 };
            flags |= if crate::halves::twin(view).is_some() { Fact::HALVED } else { 0 };
            if len == 0 {
                flags |= if self.keeps(index) { Fact::UNSIZED } else { Fact::NULL };
            }
            if fed.is_some() {
                pc.open_windows();
            }
            if eager {
                crate::pc_bindless::emit::note_eager();
            }
            let wants_exact = written && !unordered && Self::publishes_z1();
            let (owner, raw) = if let Some(fed) = fed {
                let raw = if typed && unordered {
                    pc.raw_siblings(fed, address, len)
                } else if wants_exact && typed {
                    pc.exact_raw_srv(fed, address, len)
                } else {
                    RawSiblings::default()
                };
                (fed.id(), raw)
            } else {
                buffer_copy_made(view)
                    .filter(|(copy, ..)| copy.has_grids() || self.shows(index, &copy.buffer) == Some(true))
                    .map_or_else(Default::default, |(copy, address, len)| {
                        let raw = if wants_exact && typed {
                            pc.exact_raw_srv(&copy, address, len)
                        } else if typed {
                            pc.raw_siblings(&copy, address, len)
                        } else {
                            RawSiblings::default()
                        };
                        (copy.id(), raw)
                    })
            };
            Fact { byte_length: identity::view_bytes_of(view), stride: view_stride(view).unwrap_or(0), flags, address, owner, raw }
        } else if typed_buffer_stride(view).is_some() {
            flags |= Fact::BUFFER | Fact::NULL | Fact::TYPED;
            flags |= if crate::halves::twin(view).is_some() { Fact::HALVED } else { 0 };
            Fact::bare(flags)
        } else {
            let placed = placed_texture_of(view);
            flags |= if placed.is_some() { Fact::PLACED } else { 0 };
            Fact { address: placed.unwrap_or(0), ..Fact::bare(flags) }
        };
        pc.published().publish(index, key, fact);
    }

    /// The stored CPU handle is mutable. Copy a changed title descriptor under its
    /// existing producer stripe, checking the same generation used to build the packet.
    pub(crate) fn copy_static_view(
        &self, list: &crate::host::HostList, dst: u32, source: Option<(u32, u64, u64)>, kind: crate::pc_bindless::ViewKind,
    ) -> Option<()> {
        use crate::pc_bindless::emit::Fact;
        let pc = self.identity.as_deref()?;
        let Some((index, record, generation)) = source else {
            return pc.copy_to_static(dst, None, kind).then_some(());
        };
        let _made = self.static_view_lock(index)?;
        let (fact, current) = pc.published().versioned(index, record)?;
        if current != generation || !self.shows_record(index, record) || fact.has(Fact::ENDED | Fact::CONSTANT | Fact::COUNTED)
            || fact.has(Fact::PLACED) && !self.placed_fresh(index, fact.address)
        {
            return None;
        }
        self.keep_static_resource(list, index);
        pc.copy_to_static(dst, Some(index), kind).then_some(())
    }

    pub(crate) fn copy_legacy_static_raw(
        &self, list: &crate::host::HostList, dst: u32, (index, record): (u32, u64), view: &View, [bias, length]: [u32; 2],
    ) -> Option<()> {
        let pc = self.identity.as_deref()?;
        let _made = self.made_locks[self.stripes.at(index)].0.lock().unwrap_or_else(|e| e.into_inner());
        let kind = crate::pc_bindless::ViewKind::RawBuffer;
        if !IdentityHeap::is_raw_srv(view) || !self.shows_view(index, record, view)
            || pc.shift(index) != bias || identity::view_bytes_of(view) != length
        {
            return None;
        }
        self.keep_static_resource(list, index);
        pc.copy_to_static(dst, Some(index), kind).then_some(())
    }

    fn static_view_lock(&self, index: u32) -> Option<std::sync::MutexGuard<'_, ()>> {
        let stripe = &self.made_locks[self.stripes.at(index)].0;
        (0..8).find_map(|_| match stripe.try_lock() {
            Ok(guard) => Some(guard),
            Err(std::sync::TryLockError::Poisoned(err)) => Some(err.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => {
                std::hint::spin_loop();
                None
            }
        })
    }

    fn keep_static_resource(&self, list: &crate::host::HostList, index: u32) {
        if let Some(resource) = self.kept[index as usize].lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            list.keep(resource);
        }
    }

    #[inline]
    pub(crate) fn placed_fresh(&self, index: u32, address: u64) -> bool {
        self.made_placed.get(index as usize).is_some_and(|made| made.stands(address))
    }

    pub(crate) fn admitted_view(&self, index: u32, record: u64, view: &View) -> Option<AdmittedView> {
        let made = self.made_placed.get(index as usize).filter(|_| self.shows_record(index, record))?;
        let placed = placed_texture_of(view).map(|address| (address, made.fresh_stamp(address).unwrap_or_default()));
        Some(AdmittedView { index, record, placed })
    }

    pub(crate) fn changed_since(&self, admitted: &AdmittedView) -> Option<ViewChange> {
        let index = admitted.index as usize;
        let shows = self.made.get(index)?.load(std::sync::atomic::Ordering::Acquire);
        if shows != admitted.record {
            return Some(ViewChange::Missing { shows });
        }
        let (address, stamp) = admitted.placed?;
        self.made_placed.get(index)?.change_since(address, stamp)
    }

    fn placed_stamp(&self, index: u32, handle: u64, address: u64) -> PlacedStamp {
        self.made_placed[index as usize]
            .cell(address)
            .or_else(|| super::staged_record(handle).and_then(|record| super::stage::carried_cell(&record, address)))
            .unwrap_or_else(|| PlacedCell::at(address))
            .stamp()
    }

    /// Whether host slot `index` was made from `record`, which names `view`, and still shows what that names.
    pub(crate) fn shows_view(&self, index: u32, record: u64, view: &View) -> bool {
        self.shows_record(index, record)
            && placed_texture_of(view).is_none_or(|address| self.placed_fresh(index, address))
    }

    #[inline]
    pub(crate) fn shows_record(&self, index: u32, record: u64) -> bool {
        self.made.get(index as usize).is_some_and(|made| made.load(std::sync::atomic::Ordering::Acquire) == record)
    }

    pub(crate) fn packed53_slot_details(&self, index: u32) -> Option<(crate::pt::PtSlotMeta, String)> {
        let made = self.made.get(index as usize)?;
        let (meta, key) = self.apart(index, || {
            let meta = self.identity()?.read_pt_slot_meta(index)?;
            Some((meta, made.load(std::sync::atomic::Ordering::Acquire)))
        })?;
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let (address, length) = buffer_range(&view)?;
        let header = crate::bvh::packed_indices_header(address);
        let shadow = crate::shadow::peek_existing(address, 1)?;
        let host_offset = shadow.buffer_offset(address);
        Some((meta, format!(
            "record={key:#x} title_address={address:#x} title_bytes={length} title_header={header:x?} \
             host_offset={host_offset} host_bytes={} backing_room={} view={view:?}",
            shadow.host_shape().0,
            shadow.host_shape().0.saturating_sub(host_offset),
        )))
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let _stripe = self.made_locks[self.stripes.at(index)]
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let key = self.made.get(index as usize)?.load(std::sync::atomic::Ordering::Relaxed);
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }

    /// What a shader that picks title slot `index` of this view heap reads
    /// there, in a line (diagnostics, `LARP_DUMP_DRAW_BYTES` `slot@`):
    /// whether the host slot is null (it holds no resource: a null view,
    /// which reads zeros), else the resource it views (dimension, size,
    /// levels, format); the view it was made from, and whether that is the
    /// one the title's slot (`handle`) holds now; why a placed texture view
    /// reads nothing; and for a texture of `crate::texevents` whether its
    /// first copy has drained. As now, on the
    /// thread that records the draw; slots that wait for a texture's host
    /// copy are made at submission (`crate::descriptor::make_waiting`).
    /// What [`HostHeap::describe_pick`] says of title slot `index`, as
    /// numbers to tell a change by (`crate::pickwatch`): the view the host
    /// slot was made from (0 none), the resource it holds (0 none), the
    /// view the title's slot (`handle`) holds now (0 none of ours), and its
    /// texture's state if the registry's (1 its first copy drained, 2 not,
    /// 3 no entry; 0 not the registry's). All 0 with 4 for a slot past the
    /// title's or a sampler heap.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn pick_key(&self, index: u32, handle: Option<u64>) -> (u64, usize, u64, u8) {
        let end = larp_shader::emit::view_title_limit();
        if self.sampler || index >= self.count || (end != 0 && index >= end) {
            return (0, 0, 0, 4);
        }
        let made = {
            let _stripe = self.made_locks[self.stripes.at(index)]
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.made
                .get(index as usize)
                .map_or(0, |a| a.load(std::sync::atomic::Ordering::Relaxed))
        };
        let kept = self
            .kept
            .get(index as usize)
            .and_then(|k| k.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|r| windows::core::Interface::as_raw(r) as usize))
            .unwrap_or(0);
        let title = handle.filter(|&h| h != 0).map_or(0, |h| {
            let [tag, i, generation] = super::read_record::<3>(h);
            if tag == VIEW_TAG { u64::from(generation) << 32 | u64::from(i) } else { 0 }
        });
        let ready = match view_at(title as u32, (title >> 32) as u32).filter(crate::texevents::takes) {
            Some(view) => match crate::texevents::peek_ready(&view) {
                Some(true) => 1,
                Some(false) => 2,
                None => 3,
            },
            None => 0,
        };
        (made, kept, title, ready)
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_pick(&self, index: u32, handle: Option<u64>) -> String {
        use std::fmt::Write as _;
        if self.sampler {
            return "a sampler heap".to_owned();
        }
        // A computed index is clamped to the end of the host's title slots
        // (`larp_shader::emit::view_title_limit`), a null slot.
        let end = larp_shader::emit::view_title_limit();
        if end != 0 && index >= end {
            return format!(
                "CLAMPED: past the host's title slots (they end at {end}; the title's heap has {}): the program reads \
                 the null slot, zeros",
                self.count
            );
        }
        if index >= self.count {
            return format!(
                "past the title's {} slots: one of the host's own (the null slot ends the title's)",
                self.count
            );
        }
        let made = {
            let _stripe = self.made_locks[self.stripes.at(index)]
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.made
                .get(index as usize)
                .map_or(0, |a| a.load(std::sync::atomic::Ordering::Relaxed))
        };
        let kept = self.kept.get(index as usize).and_then(|k| k.lock().unwrap_or_else(|e| e.into_inner()).clone());
        let mut text = String::new();
        match &kept {
            None => text.push_str("NULL (holds no resource: reads zeros)"),
            Some(resource) => {
                // SAFETY: a live resource the slot holds.
                let d = unsafe { resource.GetDesc() };
                let _ = write!(
                    text,
                    "holds {:?} {}x{}x{} levels {} format {}",
                    d.Dimension, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0
                );
            }
        }
        // The view in the title's slot now, and the one the host slot was
        // made from.
        let title = handle.filter(|&h| h != 0).map(|h| {
            let [tag, i, generation] = super::read_record::<3>(h);
            (tag == VIEW_TAG).then_some(u64::from(generation) << 32 | u64::from(i))
        });
        match made {
            0 => text.push_str("; made from nothing (never made, left null, or waiting)"),
            key => {
                let view = view_at(key as u32, (key >> 32) as u32);
                let words: String = view.map_or("a view gone since".to_owned(), |v| format!("{v:?}")).chars().take(200).collect();
                let _ = write!(text, "; made from {words}");
            }
        }
        match title {
            None => text.push_str("; no title slot"),
            Some(None) => text.push_str("; the title's slot holds no view of ours"),
            Some(Some(key)) if key == made => text.push_str("; the title's slot holds that view"),
            Some(Some(key)) => {
                let view = view_at(key as u32, (key >> 32) as u32);
                let words: String = view.map_or("a view gone since".to_owned(), |v| format!("{v:?}")).chars().take(200).collect();
                let _ = write!(text, "; the title's slot holds ANOTHER view: {words}");
            }
        }
        let why = self.null_why(index);
        if why == crate::nullviews::MISMATCH {
            let _ = write!(text, "; {}", crate::nullviews::name(why));
        } else if why != 0 {
            let _ = write!(text, "; reads nothing: {}", crate::nullviews::name(why));
        }
        // How far its texture is filled.
        let current = title.flatten().and_then(|key| view_at(key as u32, (key >> 32) as u32));
        if let Some(view) = current.as_ref().filter(|v| crate::texevents::takes(v)) {
            let _ = write!(
                text,
                "; registry texture: {}",
                match crate::texevents::peek_ready(view) {
                    Some(true) => "first copy drained",
                    Some(false) => "first copy NOT drained",
                    None => "NO entry of that description at its address",
                }
            );
        }
        text
    }
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    Some(srv_range(base, words))
}

fn srv_range(base: u64, words: &[u32; 10]) -> (u64, u64) {
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    (
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    )
}

pub(crate) fn view_of_record(record: [u64; 4]) -> Option<View> {
    let tag = record[0] as u32;
    (tag == super::VIEW_TAG).then(|| super::view_at((record[0] >> 32) as u32, record[1] as u32)).flatten()
}

/// Resolves a readable constant buffer (`View::Constant`) or readable buffer SRV
/// (`View::Shader`, `View::Placed(false, ...)`) to `(title_view_address, checked_len)` strictly when
/// `[byte_off, byte_off + 4)` lies inside the view's readable byte range.
///
/// Rejects UAVs (`View::Unordered`, `View::Placed(true, ...)`), textures, samplers, null base
/// addresses, unknown/block-compressed formats, invalid raw+stride combinations, and any
/// arithmetic overflow or out-of-bounds offset.
pub(crate) fn readable_view_range(view: &View, byte_off: u32) -> Option<(u64, u32)> {
    readable_view_range_with(view, byte_off, |resource| {
        crate::resource::buffer_bytes(resource as crate::object::This)
            .map(|(ptr, len)| (ptr as u64, len))
    })
}

/// Pure testable core of [`readable_view_range`] with injectable resource-buffer resolution.
fn readable_view_range_with(
    view: &View,
    byte_off: u32,
    mut buffer_bytes: impl FnMut(usize) -> Option<(u64, u64)>,
) -> Option<(u64, u32)> {
    const BUFFER_DIM: u32 = 1; // D3D12_RESOURCE_DIMENSION_BUFFER / D3D12_SRV_DIMENSION_BUFFER
    let need = u64::from(byte_off).checked_add(4)?;
    match view {
        &View::Constant(address, size) => {
            if address == 0 || need > u64::from(size) {
                return None;
            }
            address.checked_add(u64::from(size))?;
            Some((address, size))
        }
        View::Shader(resource, Some(words)) if words[1] == BUFFER_DIM => {
            let (base, backing_len) = buffer_bytes(*resource)?;
            srv_buffer_view_range(base, backing_len, words, need)
        }
        View::Placed(false, resource, desc) if resource[0] == BUFFER_DIM && desc[1] == BUFFER_DIM => {
            let base = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
            let backing_len = u64::from(resource[4]) | (u64::from(resource[5]) << 32);
            let words: &[u32; 10] = desc[..10].try_into().ok()?;
            srv_buffer_view_range(base, backing_len, words, need)
        }
        _ => None,
    }
}

fn srv_buffer_view_range(base: u64, backing_len: u64, words: &[u32; 10], need: u64) -> Option<(u64, u32)> {
    if base == 0 || backing_len == 0 || need > u64::from(u32::MAX) {
        return None;
    }
    let desc = srv_desc(words);
    // SAFETY: caller verified `words[1] == D3D12_SRV_DIMENSION_BUFFER`.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if !matches!(buffer.Flags, D3D12_BUFFER_SRV_FLAG_NONE | D3D12_BUFFER_SRV_FLAG_RAW) {
        return None;
    }
    let raw = buffer.Flags == D3D12_BUFFER_SRV_FLAG_RAW;
    let element: u64 = if raw {
        if buffer.StructureByteStride != 0 {
            return None;
        }
        4
    } else if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else {
        crate::resource::element(desc.Format.0 as u32)
            .filter(|&(bytes, block)| bytes > 0 && block == 1)
            .map(|(bytes, _)| bytes)?
    };
    let first_off = buffer.FirstElement.checked_mul(element)?;
    if first_off >= backing_len {
        return None;
    }
    let view_len = u64::from(buffer.NumElements).checked_mul(element)?;
    let clamped_len = view_len.min(backing_len - first_off);
    if need > clamped_len {
        return None;
    }
    let view_addr = base.checked_add(first_off)?;
    let size = clamped_len.min(u64::from(u32::MAX)) as u32;
    view_addr.checked_add(u64::from(size))?;
    Some((view_addr, size))
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
fn buffer_range_placed(unordered: bool, desc: &[u32; 16]) -> Option<(u64, u64)> {
    let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let words: &[u32; 10] = desc[..10].try_into().ok()?;
    if unordered {
        return unordered_range(base, words);
    }
    Some(srv_range(base, words))
}

#[derive(Clone, Copy)]
pub(crate) struct PlacedSrv {
    shape: &'static super::Shape,
    words: &'static [u32; 10],
    address: u64,
}

impl PlacedSrv {
    pub(crate) fn at_record(entry: u32, generation: u32) -> Option<Self> {
        const BUFFER: u32 = 1;
        let (shape, address) = super::placed_shape_at_record(entry, generation)?;
        let (unordered, resource, rest) = shape;
        let words = rest.first_chunk::<10>()?;
        (!unordered && resource[0] == BUFFER && words[1] == BUFFER).then_some(Self { shape, words, address })
    }

    fn view(self) -> View {
        super::placed_view(self.shape, self.address)
    }

    fn range(self) -> (u64, u64) {
        srv_range(self.address, self.words)
    }

    fn extent(self) -> (u64, u64) {
        let resource = &self.shape.1;
        let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
        let (at, len) = self.range();
        (self.address, crate::shadow::view_extent(self.address, width, at.saturating_add(len)))
    }

    fn elements(self) -> (u32, bool, u32) {
        view_elements_words(self.words, false)
    }

    pub(crate) fn stride(self) -> u32 {
        view_stride_elements(self.elements())
    }

    pub(crate) fn typed_stride(self) -> Option<u32> {
        typed_stride_elements(self.elements())
    }

    pub(crate) fn copy(self) -> Option<(crate::shadow::Found, u64, u64)> {
        let range = self.range();
        if range.1 == 0 {
            return None;
        }
        let (found, _) = buffer_copy_in(range, Some(self.extent()), crate::shadow::found);
        found.map(|(copy, _)| copy)
    }
}

fn eager_range(range: Option<(u64, u64)>, extent: impl FnOnce() -> Option<(u64, u64)>) -> bool {
    let Some((address, len)) = range.filter(|(_, len)| *len != 0) else { return true };
    if crate::heapfeed::holds(address, len) {
        return true;
    }
    let (base, width) = extent()
        .filter(|&(base, width)| address >= base && address - base < width.max(1))
        .unwrap_or((address, len));
    crate::shadow::peek_existing(base, width).is_some()
}

fn buffer_extent_placed(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> Option<(u64, u64)> {
    let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
    let read_end = buffer_range_placed(unordered, desc)
        .map_or(base.saturating_add(width), |(at, len)| at.saturating_add(len));
    Some((base, crate::shadow::view_extent(base, width, read_end)))
}

pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        // The resource description's width, cut to the buffer it pads
        // (`crate::shadow::view_extent`).
        View::Placed(unordered, resource, desc) if resource[0] == 1 => {
            buffer_extent_placed(*unordered, resource, desc)
        }
        _ => None,
    }
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(view: &View) -> Option<(crate::shadow::Found, u64, u64)> {
    buffer_copy_by(view).map(|(copy, _)| copy)
}

/// [`buffer_copy`], with the title range (address, bytes) the copy was
/// found by: the whole buffer, or the range the view reads.
pub(crate) fn buffer_copy_by(view: &View) -> Option<((crate::shadow::Found, u64, u64), (u64, u64))> {
    buffer_copy_watched(view)?.0
}

/// The host copy as [`buffer_copy_by`] gives it, if the view's memory has
/// one, with the title memory `[start, end)` whose host copies decide the
/// answer: the range the view reads together with the whole buffer it is
/// of. While no change of the copies there is told
/// (`super::stage::changed`), the answer stands. `None` for other views and
/// empty ranges.
#[allow(clippy::type_complexity)]
pub(crate) fn buffer_copy_watched(
    view: &View,
) -> Option<(Option<((crate::shadow::Found, u64, u64), (u64, u64))>, (u64, u64))> {
    buffer_copy_watched_by(view, |address, len| crate::shadow::found(address, len))
}

#[allow(clippy::type_complexity)]
pub(crate) fn buffer_copy_watched_for_pick(
    view: &View,
) -> Option<(Option<((crate::shadow::Found, u64, u64), (u64, u64))>, (u64, u64))> {
    buffer_copy_watched_by(view, |address, len| crate::shadow::found_for_heap_pick(address, len))
}

/// The host copy [`buffer_copy`] finds for `view`, if it is there already: makes and changes none.
pub(crate) fn buffer_copy_made(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    let made = |address, len| crate::shadow::peek_existing(address, len).map(crate::shadow::Found::Shared);
    let ((copy, address, bytes), _) = buffer_copy_watched_by(view, made)?.0?;
    Some((copy.shared(), address, bytes))
}

pub(crate) struct HeapPickPeek {
    pub(crate) view: View,
    extent: (u64, u64),
    found: Option<crate::shadow::Found>,
}

impl HeapPickPeek {
    pub(crate) fn at(handle: u64) -> Option<Self> {
        if !crate::regions::any_taken() {
            return None;
        }
        Self::of(super::view(handle)?)
    }

    pub(crate) fn of(view: View) -> Option<Self> {
        let extent = buffer_extent(&view)?;
        let found = crate::shadow::found_for_heap_pick(extent.0, extent.1);
        Some(Self { view, extent, found })
    }

    pub(crate) fn skips_making(&self) -> bool {
        self.found.is_none() && crate::shadow::heap_pick_reaches_taken(self.extent.0, self.extent.1)
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn pick(
        self,
        view: &View,
    ) -> Option<(Option<((crate::shadow::Found, u64, u64), (u64, u64))>, (u64, u64))> {
        if *view != self.view {
            return buffer_copy_watched_for_pick(view);
        }
        let extent = self.extent;
        let peeked = std::cell::Cell::new(Some(self.found));
        buffer_copy_watched_by(view, |address, len| match peeked.take() {
            Some(found) if (address, len) == extent => found,
            _ => crate::shadow::found_for_heap_pick(address, len),
        })
    }
}

#[allow(clippy::type_complexity)]
fn buffer_copy_watched_by(
    view: &View,
    find: impl Fn(u64, u64) -> Option<crate::shadow::Found>,
) -> Option<(Option<((crate::shadow::Found, u64, u64), (u64, u64))>, (u64, u64))> {
    let range = buffer_range(view)?;
    if range.1 == 0 {
        return None;
    }
    Some(buffer_copy_in(range, buffer_extent(view), find))
}

#[allow(clippy::type_complexity)]
fn buffer_copy_in(
    (address, len): (u64, u64),
    extent: Option<(u64, u64)>,
    find: impl Fn(u64, u64) -> Option<crate::shadow::Found>,
) -> (Option<((crate::shadow::Found, u64, u64), (u64, u64))>, (u64, u64)) {
    let end = address.saturating_add(len);
    let watch = extent.map_or((address, end), |(base, width)| {
        (base.min(address), base.saturating_add(width.max(1)).max(end))
    });
    if let Some((base, width)) = extent
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = find(base, width)
    {
        return (Some(((shadow, address, len), (base, width))), watch);
    }
    let found = find(address, len).map(|shadow| ((shadow, address, len), (address, len)));
    (found, watch)
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
pub(super) type Kept = Option<ID3D12Resource>;

/// An untyped buffer view (`first`, `count` elements of `element` bytes,
/// `offset` bytes into its host copy: a structured view and its stride, or
/// the title's raw view and 4) as a raw view: its first dword, its dwords,
/// and the bytes (0, 4, 8 or 12) by which it begins before the view's own.
/// Translated shaders read every untyped buffer through raw handles, at
/// `element * stride + offset` for a structured access (the stride from
/// the used-resource entry, or from the table by heap slot for a buffer
/// picked by index), and D3D12 leaves a raw read through a structured view
/// undefined. A raw view must begin on 16 bytes of its buffer
/// (`D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT`); the console's untyped views begin
/// on any dword (the instance culling's index lists begin on 4). So the raw
/// view begins
/// on the 16 bytes at or below the view's start, with as many more dwords,
/// and the shader adds that shift to every byte offset through the slot and
/// takes it from the sizes it reports (`larp_shader::emit::SLOT_SHIFTS`,
/// [`HostHeap::set_shift`]): it reads the view's own bytes, and the ones
/// before them are outside it. `None` where the bytes do not start on 4 or
/// are not whole dwords. A view of no elements has no dwords (and is
/// refused: left null, as the console's descriptor of no records reads
/// nothing).
fn raw_window(offset: u64, first: u64, count: u32, element: u32) -> Option<(u64, u32, u32)> {
    if element == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(element))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(element);
    if !start.is_multiple_of(4) || !bytes.is_multiple_of(4) {
        return None;
    }
    let shift = start % 16;
    let dwords = if bytes == 0 { 0 } else { u32::try_from((shift + bytes) / 4).ok()? };
    Some(((start - shift) / 4, dwords, shift as u32))
}

/// A view heap's table of raw view shifts ([`HostHeap::set_shift`]): the
/// dwords shaders read, mapped, and what each of them holds, in memory of
/// ours.
///
/// The mapping is write-combined (the card's memory over the bus, or an
/// upload buffer). A store to it stays in the processor's write-combining
/// buffer, and the next locked instruction waits until that buffer has gone
/// out: the unlock of the lock its maker holds, at every view made. So a
/// dword is stored only when its slot's shift changes, and the table is
/// never read back.
pub(crate) struct Shifts {
    card: *mut u32,
    /// The shift each dword holds (0, 4, 8 or 12: `raw_window`).
    held: Box<[std::sync::atomic::AtomicU8]>,
}
// SAFETY: the mapping stands for the run; a slot's dword has one writer at a
// time ([`write_shift`]).
unsafe impl Send for Shifts {}
// SAFETY: as above.
unsafe impl Sync for Shifts {}

/// Shifts stored to a table, and those its slot held already (diagnostics
/// builds).
#[cfg(feature = "diagnostics")]
static SHIFTS_SET: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Shifts {
    /// Over the table mapped at `card`: `SLOT_STRIDES_COUNT` dwords of zero.
    fn new(card: *mut u32) -> Self {
        let held = (0..larp_shader::emit::SLOT_STRIDES_COUNT).map(|_| std::sync::atomic::AtomicU8::new(0)).collect();
        Self { card, held }
    }
}

/// Host slot `index` of the heap whose table is `shifts` (none: no table)
/// holds a view that begins `shift` bytes early ([`HostHeap::set_shift`]).
/// By the slot's one maker at a time: the thread a staging slot is with, a
/// list's own slot, the title's writer of a slot of its heap.
pub(super) fn write_shift(shifts: Option<&Shifts>, index: u32, shift: u32) {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    let Some((shifts, held)) = shifts.and_then(|s| Some((s, s.held.get(index as usize)?))) else {
        return;
    };
    // (A shift past a byte never equals what is held, and is stored.)
    let same = u32::from(held.load(Relaxed)) == shift;
    #[cfg(feature = "diagnostics")]
    SHIFTS_SET[usize::from(same)].fetch_add(1, Relaxed);
    if same {
        return;
    }
    held.store(u8::try_from(shift).unwrap_or(u8::MAX), Release);
    // SAFETY: inside the mapping; shaders read it while we write (a
    // dword, written with the slot's descriptor, which they read at the
    // same time likewise).
    unsafe { shifts.card.add(index as usize).write_volatile(shift) };
}

/// The report's line (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(super) fn shifts_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [stored, same] = [0, 1].map(|i| SHIFTS_SET[i].swap(0, Relaxed) as f64 / frames);
    tracing::debug!(
        "  raw view shifts per frame: {stored:.0} stored to the heap's table, {same:.0} left as the slot's shift was already"
    );
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run.
fn buffer_view_ok(
    format: DXGI_FORMAT,
    first: u64,
    count: u32,
    stride: u32,
    raw: bool,
    width: u64,
    uav: bool,
) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
        && (raw || stride > 0 || {
            // Validate typed buffer formats against host D3D12 support (#4179).
            let required = if uav && !crate::host::on_wine() {
                D3D12_FORMAT_SUPPORT1_BUFFER | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW
            } else {
                D3D12_FORMAT_SUPPORT1_BUFFER
            };
            buffer_format_support(format).0 & required.0 == required.0
        })
}

fn buffer_srv_view_ok(format: DXGI_FORMAT, buffer: &D3D12_BUFFER_SRV, width: u64) -> bool {
    buffer_view_ok(
        format,
        buffer.FirstElement,
        buffer.NumElements,
        buffer.StructureByteStride,
        buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0,
        width,
        false,
    )
}

fn buffer_uav_view_ok(format: DXGI_FORMAT, buffer: &D3D12_BUFFER_UAV, width: u64) -> bool {
    buffer_view_ok(
        format,
        buffer.FirstElement,
        buffer.NumElements,
        buffer.StructureByteStride,
        buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0,
        width,
        true,
    )
}

fn buffer_format_support(format: DXGI_FORMAT) -> D3D12_FORMAT_SUPPORT1 {
    static FORMATS: [std::sync::OnceLock<D3D12_FORMAT_SUPPORT1>; 256] =
        [const { std::sync::OnceLock::new() }; 256];
    let Some(slot) = FORMATS.get(format.0 as usize) else {
        return D3D12_FORMAT_SUPPORT1_NONE;
    };
    if let Some(&cached) = slot.get() {
        return cached;
    }
    let Some(host) = host() else {
        return D3D12_FORMAT_SUPPORT1_NONE;
    };
    *slot.get_or_init(|| {
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: format,
            ..Default::default()
        };
        // SAFETY: plain query into our own struct.
        let asked = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                size_of_val(&support) as u32,
            )
        };
        if asked.is_ok() {
            support.Support1
        } else {
            D3D12_FORMAT_SUPPORT1_NONE
        }
    })
}

/// Bytes a typed buffer view reaches past the last element the title gave
/// it, within its host copy ([`elements_inside`] still bounds it there; owned
/// copies are whole 64 KiB; larp #5522 — fixes stale fog/cloud tiles in open sky).
const VIEW_SLACK: u64 = 4096;

/// `count` elements of `element` bytes, and [`VIEW_SLACK`] bytes more.
fn with_slack(count: u32, element: u64) -> u32 {
    if element == 0 || count == 0 {
        return count;
    }
    count.saturating_add(u32::try_from(VIEW_SLACK / element).unwrap_or(0))
}

fn elements_inside(first: u64, count: u32, element: u64, width: u64) -> u32 {
    let room = (width / element.max(1)).saturating_sub(first);
    match u32::try_from(room) {
        Err(_) => count,
        Ok(room) => count.min(room),
    }
}

/// Diagnostics: a buffer view left null, and why (one of [`buffer_null`],
/// named as `crate::nullviews` names it). Told at each doubling of the
/// distinct views of a kind.
fn left_null(_why: u8, _unordered: bool, _address: u64, _len: u64, _element: u64, _first: u64) {
    #[cfg(feature = "diagnostics")]
    {
        type Seen = std::collections::BTreeMap<(u8, bool, u64), std::collections::HashSet<(u64, u64)>>;
        static SEEN: Mutex<Seen> = Mutex::new(Seen::new());
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let views = seen.entry((_why, _unordered, _element)).or_default();
        if views.insert((_address, _len)) && views.len().is_power_of_two() {
            tracing::warn!(
                views = views.len(),
                unordered = _unordered,
                element = _element,
                first = _first,
                len = _len,
                address = format_args!("{_address:#x}"),
                "buffer views left null: {}",
                crate::nullviews::name(_why)
            );
        }
    }
}

/// Why a buffer view's host slot reads nothing, as `crate::nullviews`
/// counts it (its names there): no host copy of its memory; a typed view
/// not on an element of its copy, the copy a buffer of its own; the same
/// in the fed heap, with no buffer of those bytes on the
/// element's grid (`crate::shadow::Shadow::on_element`); a typeless typed view of channels under
/// 32 bits; no element; no element inside the copy; a raw view the host
/// refuses; another view the host refuses (format, stride); unordered
/// access to a copy shaders cannot write. Then two that are not made by
/// [`make`]: a structured view made structured as its bytes do not start
/// on 16 of its copy, which is not null but read through raw handles
/// (`crate::nullviews::MISMATCH`); a root view not on 16 bytes whose
/// program adds no bias to its offsets (`crate::draw`, root SRVs).
pub(crate) mod buffer_null {
    pub(crate) const NO_COPY: u8 = 10;
    pub(crate) const OFF_ELEMENT: u8 = 11;
    pub(crate) const OFF_ELEMENT_NO_ALIAS: u8 = 12;
    pub(crate) const TYPELESS: u8 = 13;
    pub(crate) const NO_ELEMENTS: u8 = 14;
    pub(crate) const PAST_END: u8 = 15;
    pub(crate) const RAW_REFUSED: u8 = 16;
    pub(crate) const REFUSED: u8 = 17;
    pub(crate) const NOT_WRITABLE: u8 = 18;
    #[cfg(feature = "diagnostics")]
    pub(crate) const STRUCTURED_OFF_16: u8 = 19;
    #[cfg(feature = "diagnostics")]
    pub(crate) const ROOT_OFF_16: u8 = 20;
}

/// Diagnostics: why the buffer view being made reads nothing
/// (`crate::nullviews`, one of [`buffer_null`]), counted for the path
/// making it.
fn null_buffer(_why: u8) {
    #[cfg(feature = "diagnostics")]
    crate::nullviews::made_null(_why);
}

/// Whether a structured view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) is left structured by
/// [`raw_window`] for its start alone: whole dwords, but not starting on
/// 16 bytes.
#[cfg(feature = "diagnostics")]
fn structured_off_16(offset: u64, first: u64, count: u32, stride: u32) -> bool {
    let bytes = u64::from(count) * u64::from(stride);
    stride != 0
        && bytes.is_multiple_of(4)
        && u32::try_from(bytes / 4).is_ok()
        && first
            .checked_mul(u64::from(stride))
            .and_then(|b| b.checked_add(offset))
            .is_some_and(|start| !start.is_multiple_of(16))
}

/// Diagnostics: a buffer view made (`crate::nullviews::BUFFER_HOW`), from
/// the title's description `title` with `format`: as a raw view from the
/// 16 bytes at or below an untyped view's bytes, by the bytes it begins
/// early (`shift`, see `raw_window`), a structured view's and the title's
/// raw view's apart; else by the description. A structured view left
/// structured for its start alone (none is: `raw_window` takes any start on
/// 4) is noted as read through raw handles (`crate::nullviews::MISMATCH`)
/// for the stage that reads it.
#[cfg(feature = "diagnostics")]
fn made_how(unordered: bool, format: DXGI_FORMAT, title: (u64, u32, u32, bool), shift: Option<u32>, offset: u64) {
    use crate::nullviews as n;
    let (first, count, stride, title_raw) = title;
    let how = if let Some(shift) = shift {
        let by = (shift / 4) as usize;
        if title_raw { n::HOW_RAW + by } else { n::HOW_STRUCTURED_RAW + by }
    } else if format == DXGI_FORMAT_UNKNOWN && stride > 0 {
        if structured_off_16(offset, first, count, stride) {
            n::made(n::MISMATCH);
            n::HOW_STRUCTURED_OFF_16
        } else {
            n::HOW_STRUCTURED_OTHER
        }
    } else {
        n::HOW_TYPED
    };
    n::BUFFER_HOW[usize::from(unordered)][how].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Diagnostics: which refusal of [`buffer_view_ok`] a view met.
fn refusal(format: DXGI_FORMAT, first: u64, count: u32, raw: bool, unit: u64, width: u64) -> u8 {
    use buffer_null as w;
    let f = format.0 as u32;
    if count == 0 {
        w::NO_ELEMENTS
    } else if first.saturating_mul(unit.max(1)) >= width {
        w::PAST_END
    } else if raw {
        w::RAW_REFUSED
    } else if f != 0 && crate::resource::family(f) == f && crate::resource::family(f + 1) == f {
        w::TYPELESS
    } else {
        w::REFUSED
    }
}

/// The typed format a typed shader view of a typeless format is made in,
/// for the typeless formats of 32-bit channels (R32G32B32A32, R32G32B32,
/// R32G32, R32): its float one. The host takes no typeless typed view;
/// translated shaders declare every typed buffer they read with float
/// channels (`larp-shader` `emit/lower.rs`, `buffer_load_format_*`),
/// and a load of 32-bit channels converts nothing whatever the number
/// format, so the float format gives the shader the title's bits as any
/// of the family would. Narrower typeless formats (whose number format
/// changes the values) are left refused.
fn typeless_as_float(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format {
        DXGI_FORMAT_R32G32B32A32_TYPELESS => DXGI_FORMAT_R32G32B32A32_FLOAT,
        DXGI_FORMAT_R32G32B32_TYPELESS => DXGI_FORMAT_R32G32B32_FLOAT,
        DXGI_FORMAT_R32G32_TYPELESS => DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R32_TYPELESS => DXGI_FORMAT_R32_FLOAT,
        _ => return None,
    })
}

fn parse_copy_memo(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_some_and(|v| {
        v.eq_ignore_ascii_case("1")
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("yes")
    })
}

/// Whether opt-in per-list thread-local buffer copy memoization (`find_in_list`)
/// is enabled (`LARP_COPY_MEMO`, default off / `0`; `1`/`on`/`true`/`yes` enables).
pub(crate) fn copy_memo() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_copy_memo(std::env::var("LARP_COPY_MEMO").ok().as_deref());
        if on {
            tracing::info!("descriptor: LARP_COPY_MEMO=1, per-list weak shadow copy memo enabled");
        }
        on
    })
}

/// Slots in a thread's per-list shadow lookup memo ([`CopyMemo`]).
const LIST_MEMO_SLOTS: usize = 64;

/// Direct-mapped per-list shadow lookup cache invalidated whenever the active
/// list, shadow stage sequence (`crate::descriptor::stage::seq`), or frame
/// counter (`crate::frame::current`) advances.
///
/// Stores `Weak<T>` rather than `Arc<T>` so thread-local slots never elevate
/// `Arc::strong_count` above 1 or pin idle streaming windows across threads
/// when a command list is closed or reset on another thread.
struct CopyMemo<T> {
    list: usize,
    seq: u64,
    frame: u64,
    slots: Vec<Option<(u64, u64, std::sync::Weak<T>)>>,
    filled: usize,
}

impl<T> Default for CopyMemo<T> {
    fn default() -> Self {
        Self { list: 0, seq: 0, frame: 0, slots: Vec::new(), filled: 0 }
    }
}

impl<T> CopyMemo<T> {
    fn clear(&mut self) {
        if self.filled > 0 {
            self.slots.iter_mut().for_each(|s| *s = None);
            self.filled = 0;
        }
        self.list = 0;
    }

    fn clear_for(&mut self, list: usize) {
        if list == 0 || self.list == list {
            self.clear();
        }
    }

    fn slot_index(address: u64, len: u64) -> usize {
        let h = (address ^ (address >> 17) ^ len.rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h >> 58) as usize) % LIST_MEMO_SLOTS
    }

    fn get_or_insert_with(
        &mut self,
        list: usize,
        seq_before: u64,
        frame_before: u64,
        address: u64,
        len: u64,
        mut read_seq: impl FnMut() -> u64,
        mut read_frame: impl FnMut() -> u64,
        on_hit: impl FnOnce(&T),
        lookup: impl FnOnce(u64, u64) -> Option<std::sync::Arc<T>>,
    ) -> Option<std::sync::Arc<T>> {
        if self.list != list || self.seq != seq_before || self.frame != frame_before {
            self.clear();
            self.list = list;
            self.seq = seq_before;
            self.frame = frame_before;
        }
        if self.slots.is_empty() {
            self.slots.resize_with(LIST_MEMO_SLOTS, || None);
        }
        let i = Self::slot_index(address, len);
        if let Some((a, l, weak)) = &self.slots[i]
            && *a == address
            && *l == len
        {
            if let Some(arc) = weak.upgrade() {
                // Re-validate stage sequence and frame after upgrading the weak
                // handle: a concurrent stage::changed() between the initial
                // sequence read and the hit can leave the old Arc alive via
                // another list, so Weak::upgrade() alone cannot prove freshness.
                if read_seq() == seq_before && read_frame() == frame_before {
                    on_hit(&arc);
                    return Some(arc);
                }
                self.clear_for(list);
                drop(arc);
                return lookup(address, len);
            }
            // The cached target was evicted: clear the dead weak entry and fall
            // through to a fresh lookup.
            self.slots[i] = None;
            self.filled -= 1;
        }
        let found = lookup(address, len)?;
        // Only populate the cache if neither the stage sequence nor the frame
        // advanced while `lookup` ran; otherwise discard stale entries for this
        // list without caching a potentially superseded mapping.
        if read_seq() == seq_before && read_frame() == frame_before {
            if self.slots[i].is_none() {
                self.filled += 1;
            }
            self.slots[i] = Some((address, len, std::sync::Arc::downgrade(&found)));
        } else {
            self.clear_for(list);
        }
        Some(found)
    }
}

thread_local! {
    /// Address of the `HostList` whose draw/dispatch this thread is binding
    /// (`draw::State::bind`), or 0 outside a bind scope.
    static MEMO_LIST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Per-thread weak memo of `crate::shadow::find` lookups scoped to a single
    /// list, stage sequence, and frame.
    static COPY_MEMO: std::cell::RefCell<CopyMemo<crate::shadow::Shadow>> =
        std::cell::RefCell::new(CopyMemo::default());
}

/// RAII guard restoring [`MEMO_LIST`] when a bind scope exits.
/// Holds `None` when `LARP_COPY_MEMO` is disabled so neither entry nor drop
/// touches `MEMO_LIST` TLS.
pub(crate) struct MemoScope(Option<usize>);

impl Drop for MemoScope {
    fn drop(&mut self) {
        if let Some(prev) = self.0 {
            MEMO_LIST.set(prev);
        }
    }
}

#[inline]
fn memo_scope_with(list: usize, enabled: bool) -> MemoScope {
    if !enabled {
        return MemoScope(None);
    }
    let prev = MEMO_LIST.get();
    MEMO_LIST.set(list);
    MemoScope(Some(prev))
}

/// Scopes [`find_in_list`] lookups on this thread to `list` until dropped.
/// Returns a no-op guard without touching TLS when `LARP_COPY_MEMO` is off.
#[inline]
pub(crate) fn memo_scope(list: usize) -> MemoScope {
    memo_scope_with(list, copy_memo())
}

/// Clears this thread's [`CopyMemo`] if it currently holds entries for `list`
/// (or unconditionally when `list == 0`).
#[inline]
pub(crate) fn clear_list_memo(list: usize) {
    if !copy_memo() {
        return;
    }
    COPY_MEMO.with(|m| m.borrow_mut().clear_for(list));
}

/// Looks up a title-memory shadow copy via this
/// thread's per-list weak [`CopyMemo`] while inside [`memo_scope`] and
/// `LARP_COPY_MEMO=1`; falls back directly to [`crate::shadow::find`] without
/// touching TLS when `LARP_COPY_MEMO` is off (default) or outside a bind scope.
#[track_caller]
pub(crate) fn find_in_list(address: u64, len: u64) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
    if !copy_memo() {
        return crate::shadow::find(address, len);
    }
    let list = MEMO_LIST.get();
    if list == 0 {
        return crate::shadow::find(address, len);
    }
    let seq_before = crate::descriptor::stage::seq();
    let frame_before = crate::frame::current();
    COPY_MEMO.with(|m| {
        m.borrow_mut().get_or_insert_with(
            list,
            seq_before,
            frame_before,
            address,
            len,
            crate::descriptor::stage::seq,
            crate::frame::current,
            |shadow| shadow.used_again(),
            crate::shadow::find,
        )
    })
}

/// Where [`make_into`] delivers the resource a newly created view references:
/// either directly into a [`HostHeap`] slot (skipping COM `AddRef`/`Release`
/// and `retire` when the slot already holds the same pointer), or cloned out
/// for a list-held single slot.
enum KeepSink<'a> {
    Heap(&'a HostHeap, u32, &'a mut Option<ID3D12Resource>),
    Out(&'a mut Kept),
    List(&'a crate::host::HostList, &'a mut ListSlots),
}

impl KeepSink<'_> {
    fn keep_ref(self, resource: &ID3D12Resource) {
        match self {
            KeepSink::Heap(heap, index, displaced) => {
                if let Some(old) = heap.replace_kept_shown(index, resource) {
                    if let Some(prev) = displaced.replace(old) {
                        crate::host::retire_release(0, prev);
                    }
                }
            }
            KeepSink::Out(out) => *out = Some(resource.clone()),
            KeepSink::List(list, slots) => slots.keep(list, resource),
        }
    }

    fn keep_owned(self, resource: Kept) {
        match self {
            KeepSink::Heap(heap, index, displaced) => {
                if let Some(old) = heap.replace_kept(index, resource) {
                    if let Some(prev) = displaced.replace(old) {
                        crate::host::retire_release(0, prev);
                    }
                }
            }
            KeepSink::Out(out) => *out = resource,
            KeepSink::List(list, slots) => {
                if let Some(resource) = resource {
                    slots.keep(list, &resource);
                }
            }
        }
    }
}

fn buffer_srv_into(
    address: u64,
    len: u64,
    desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    sink: KeepSink<'_>,
) -> Option<(u32, Option<u32>)> {
    let ahead = crate::bufahead::fetch_begin();
    let shadow = if copy_memo() {
        find_in_list(address, len).map(crate::shadow::Found::Shared)
    } else {
        crate::shadow::found(address, len)
    };
    crate::bufahead::fetch_end(ahead, address, len, shadow.as_ref().map_or(0, |s| std::sync::Arc::as_ptr(&**s) as usize));
    let Some(shadow) = shadow else {
        null_buffer(buffer_null::NO_COPY);
        return None;
    };
    buffer_srv_over(&shadow, address, len, desc, at, sink)
}

fn buffer_srv_over(
    shadow: &crate::shadow::Shadow,
    address: u64,
    len: u64,
    desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    sink: KeepSink<'_>,
) -> Option<(u32, Option<u32>)> {
    let (on_grid, shift, bytes) = buffer_srv_on(shadow, address, len, desc, at)?;
    match on_grid {
        Some(owned) => sink.keep_owned(Some(owned)),
        None => sink.keep_ref(&shadow.buffer),
    }
    Some((shift, bytes))
}

/// Why a placed shader view of a buffer has no [`fed_bytes`].
pub(super) enum NotFed {
    /// Typed: the title gave it a format.
    Typed,
    /// The buffer it is of, or the bytes it reads, not wholly in the fed
    /// heap (or no heap fed, or before its card buffer is made);
    /// or it reads no bytes.
    Outside,
}

/// The bytes the view `resource`, `desc` reads (a placed shader view of a
/// buffer), their address and length, if the title describes it as raw or
/// structured and its buffer and they lie in the graphics heap fed in the
/// card's memory (`crate::heapfeed`).
///
/// Every title buffer that lies in the fed heap answers with the fed heap's
/// one copy (`crate::shadow`'s lookup: a buffer of the heap shares it,
/// `crate::heapfeed::holding`), made once and kept for the run. The other
/// classes a lookup answers first lie in other reservations of the title's
/// (buffer objects and taken buffers in the write-combined and coherent
/// heaps, the alias pool, the pager's window), and the heap's own title
/// buffer, registered over all of it, holds the view's buffer. So the bytes
/// such a view reads are that copy's, at their place in it, whatever the
/// title registers or releases meanwhile: a list names them by their place
/// in the heap view (`larp_shader::emit::BYTES_IN_HEAP`, `crate::draw`)
/// with no view made and no lookup, and no change can meet them.
///
/// Typed views are left to [`make`]: a shader reads them through a typed
/// handle. The views the title makes at every draw are the raw ones of a
/// table's fill; its
/// address binders' are raw, structured or typed as their caller says.
pub(super) fn fed_bytes(resource: &[u32; 14], desc: &[u32; 16]) -> Result<(u64, u32), NotFed> {
    let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
    let desc_host = srv_desc(words);
    // SAFETY: a buffer view's union member.
    let b = unsafe { desc_host.Anonymous.Buffer };
    // As `buffer_srv_on` tells the untyped views it makes raw (`raw_window`).
    let raw = desc_host.Format == DXGI_FORMAT_R32_TYPELESS && b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let structured = desc_host.Format == DXGI_FORMAT_UNKNOWN && b.StructureByteStride > 0;
    if !raw && !structured {
        return Err(NotFed::Typed);
    }
    let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
    let element = element_size(&desc_host);
    let read = base.checked_add(b.FirstElement.saturating_mul(element)).unwrap_or(u64::MAX);
    let bytes = u64::from(b.NumElements) * element;
    match u32::try_from(bytes) {
        Ok(len)
            if len > 0
                && crate::heapfeed::copy_holding(base, width.max(1)).is_some()
                && crate::heapfeed::holds(read, bytes) =>
        {
            Ok((read, len))
        }
        _ => Err(NotFed::Outside),
    }
}

fn srv_window(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC, offset: u64) -> Option<(u64, u32, u32)> {
    // SAFETY: caller supplies a buffer SRV.
    let b = unsafe { desc.Anonymous.Buffer };
    let element = if desc.Format == DXGI_FORMAT_R32_TYPELESS && b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else if desc.Format == DXGI_FORMAT_UNKNOWN {
        b.StructureByteStride
    } else {
        return None;
    };
    raw_window(offset, b.FirstElement, b.NumElements, element)
}

/// [`buffer_srv`] on `shadow`, the copy of the title buffer `[address,
/// address + len)`: the buffer of the host's on the element grid it was
/// made on instead of the copy's own (a typed view off the copy's elements,
/// `crate::shadow::Shadow::on_element`), and the bytes its raw view begins
/// early by.
fn buffer_srv_on(
    shadow: &crate::shadow::Shadow,
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<(Option<ID3D12Resource>, u32, Option<u32>)> {
    use buffer_null as w;
    let offset = shadow.descriptor_offset(address);
    #[cfg(feature = "diagnostics")]
    let title_format = desc.Format;
    // A structured view, or the title's raw view, as a raw view from the
    // 16 bytes at or below its bytes (see `raw_window`).
    // SAFETY: a buffer view's union member.
    #[cfg(feature = "diagnostics")]
    let structured = unsafe { desc.Anonymous.Buffer };
    #[cfg(feature = "diagnostics")]
    let title_raw = desc.Format == DXGI_FORMAT_R32_TYPELESS && structured.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let window = srv_window(&desc, offset);
    if let Some((first, count, _)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    let shift = window.map_or(0, |w| w.2);
    // A typed view of a typeless format: in its float format, if it has one
    // for shaders (`typeless_as_float`).
    // SAFETY: a buffer view's union member.
    let typed = window.is_none() && {
        let b = unsafe { desc.Anonymous.Buffer };
        b.StructureByteStride == 0 && b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 == 0
    };
    if typed && let Some(float) = typeless_as_float(desc.Format) {
        desc.Format = float;
        #[cfg(feature = "diagnostics")]
        crate::nullviews::BUFFER_MADE[crate::nullviews::MADE_AS_FLOAT].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let element = element_size(&desc);
    // The console has no component mapping; use the host default.
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a buffer view's union member.
    let mut buffer = unsafe { desc.Anonymous.Buffer };
    // The host buffer the view is made on: the copy, or for a typed view
    // not on an element of it, a buffer of the same bytes on the element's
    // grid where the copy has one (`Shadow::on_element`: title memory in
    // place, the fed heap), with its bytes.
    let mut on_grid: Option<(ID3D12Resource, u64)> = None;
    if window.is_none() {
        let mut start = offset;
        if element == 0 || offset % element != 0 {
            let grid = (element > 0).then(|| shadow.on_element(address, element)).flatten();
            let Some((grid, at, bytes)) = grid else {
                if let Some(host) = host()
                    && crate::byteviews::try_srv_at(&host.device, &shadow.buffer, &desc, element, offset, shadow.host_shape().0, at)
                {
                    static RECOVERED: std::sync::Once = std::sync::Once::new();
                    RECOVERED.call_once(|| tracing::info!(offset, element, "buffer view: restored using its exact byte offset"));
                    return Some((None, 0, None));
                }
                once!(
                    offset,
                    element,
                    "buffer view: not on an element of its host copy, left null"
                );
                let why = match () {
                    () if element == 0 => w::REFUSED,
                    () if shadow.has_grids() => w::OFF_ELEMENT_NO_ALIAS,
                    () => w::OFF_ELEMENT,
                };
                left_null(why, false, address, len, element, buffer.FirstElement);
                null_buffer(why);
                return None;
            };
            #[cfg(feature = "diagnostics")]
            {
                use crate::nullviews::{BUFFER_MADE, MADE_ON_GRID, MADE_ON_GRID_12};
                BUFFER_MADE[MADE_ON_GRID].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                BUFFER_MADE[MADE_ON_GRID_12].fetch_add(u64::from(element == 12), std::sync::atomic::Ordering::Relaxed);
            }
            start = at;
            on_grid = Some((grid, bytes));
        }
        buffer.FirstElement += start / element;
    }
    let width = on_grid.as_ref().map_or_else(|| shadow.host_shape().0, |g| g.1);
    let unit = if window.is_some() { 4 } else { element };
    if window.is_none() {
        buffer.NumElements = with_slack(buffer.NumElements, unit);
    }
    buffer.NumElements = elements_inside(buffer.FirstElement, buffer.NumElements, unit, width);
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    if !buffer_srv_view_ok(desc.Format, &buffer, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let why = refusal(desc.Format, first, count, raw, unit, width);
        left_null(why, false, address, len, element, first);
        null_buffer(why);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view: the host would refuse it, left null"
        );
        return None;
    }
    desc.Anonymous.Buffer = buffer;
    let host = host()?;
    let on_grid = on_grid.map(|g| g.0);
    // The bytes of an element, as `buffer_view_ok` took them.
    let bytes = match () {
        () if raw => 4,
        () if stride > 0 => u64::from(stride),
        () => crate::resource::element(desc.Format.0 as u32).map_or(0, |e| e.0),
    };
    crate::byteviews::srv(&host.device, on_grid.as_ref().unwrap_or(&shadow.buffer), &desc, bytes, at);
    #[cfg(feature = "diagnostics")]
    made_how(
        false,
        title_format,
        (structured.FirstElement, structured.NumElements, structured.StructureByteStride, title_raw),
        window.map(|w| w.2),
        offset,
    );
    let actual = if window.is_some() {
        (u64::from(count) * 4).saturating_sub(u64::from(shift))
    } else {
        u64::from(count) * unit
    };
    Some((on_grid, shift, Some(u32::try_from(actual).unwrap_or(u32::MAX))))
}

pub(super) fn host_buffer_bytes(view: &View, shift: u32) -> Option<u32> {
    let (address, len) = buffer_extent(view)?;
    let shadow = crate::shadow::peek_existing(address, len)?;
    let offset = shadow.descriptor_offset(address);
    let width = shadow.host_shape().0;
    match view {
        View::Shader(_, Some(words)) => Some(srv_host_bytes(words, offset, width, shift)),
        View::Placed(false, resource, desc) if resource[0] == 1 => {
            let words: &[u32; 10] = desc[..10].try_into().ok()?;
            Some(srv_host_bytes(words, offset, width, shift))
        }
        View::Unordered(_, _, Some(words)) => Some(uav_host_bytes(words, offset, width, shift)),
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let words: &[u32; 10] = desc[..10].try_into().ok()?;
            Some(uav_host_bytes(words, offset, width, shift))
        }
        _ => None,
    }
}

pub(crate) fn srv_host_bytes(words: &[u32; 10], offset: u64, width: u64, shift: u32) -> u32 {
    let mut desc = srv_desc(words);
    let window = srv_window(&desc, offset);
    let buffer = unsafe { desc.Anonymous.Buffer };
    let typed = window.is_none()
        && buffer.StructureByteStride == 0
        && buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 == 0;
    if typed && let Some(float) = typeless_as_float(desc.Format) {
        desc.Format = float;
    }
    let element = element_size(&desc);
    if let Some((first, dwords, raw_shift)) = window {
        let clamped = elements_inside(first, dwords, 4, width);
        let actual = (u64::from(clamped) * 4).saturating_sub(u64::from(raw_shift.max(shift)));
        return u32::try_from(actual).unwrap_or(u32::MAX);
    }
    if element == 0 {
        return 0;
    }
    let first = buffer.FirstElement.saturating_add(offset / element);
    let with_s = with_slack(buffer.NumElements, element);
    let clamped = elements_inside(first, with_s, element, width);
    u32::try_from(u64::from(clamped) * element).unwrap_or(u32::MAX)
}

fn uav_host_bytes(words: &[u32; 10], offset: u64, width: u64, shift: u32) -> u32 {
    let desc = uav_desc(words);
    let buffer = unsafe { desc.Anonymous.Buffer };
    let title_raw = desc.Format == DXGI_FORMAT_R32_TYPELESS
        && buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if title_raw {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let window = if title_raw || desc.Format == DXGI_FORMAT_UNKNOWN {
        raw_window(offset, buffer.FirstElement, buffer.NumElements, element as u32)
    } else {
        None
    };
    if let Some((first, dwords, raw_shift)) = window {
        let clamped = elements_inside(first, dwords, 4, width);
        let actual = (u64::from(clamped) * 4).saturating_sub(u64::from(raw_shift.max(shift)));
        return u32::try_from(actual).unwrap_or(u32::MAX);
    }
    if element == 0 {
        return 0;
    }
    let first = buffer.FirstElement.saturating_add(offset / element);
    let with_s = with_slack(buffer.NumElements, element);
    let clamped = elements_inside(first, with_s, element, width);
    u32::try_from(u64::from(clamped) * element).unwrap_or(u32::MAX)
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav_into(
    address: u64,
    len: u64,
    desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    sink: KeepSink<'_>,
) -> Option<(u32, Option<u32>)> {
    let ahead = crate::bufahead::fetch_begin();
    let shadow = if copy_memo() {
        find_in_list(address, len).map(crate::shadow::Found::Shared)
    } else {
        crate::shadow::found(address, len)
    };
    crate::bufahead::fetch_end(ahead, address, len, shadow.as_ref().map_or(0, |s| std::sync::Arc::as_ptr(&**s) as usize));
    let Some(shadow) = shadow else {
        null_buffer(buffer_null::NO_COPY);
        return None;
    };
    buffer_uav_over(&shadow, address, len, desc, at, sink)
}

fn buffer_uav_over(
    shadow: &crate::shadow::Shadow,
    address: u64,
    len: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    sink: KeepSink<'_>,
) -> Option<(u32, Option<u32>)> {
    use buffer_null as w;
    let flags = shadow.host_shape().1;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered buffer view: shaders cannot write its host copy, left null");
        null_buffer(w::NOT_WRITABLE);
        return None;
    }
    #[cfg(feature = "diagnostics")]
    let title_format = desc.Format;
    // SAFETY: a buffer view's union member.
    #[cfg(feature = "diagnostics")]
    let title = unsafe { desc.Anonymous.Buffer };
    let format = desc.Format;
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let title_raw = format == DXGI_FORMAT_R32_TYPELESS && buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let offset = shadow.descriptor_offset(address);
    // A structured view, or the title's raw view, as a raw view from the
    // 16 bytes at or below its bytes (see `raw_window`).
    let untyped = match () {
        () if title_raw => 4,
        () if format == DXGI_FORMAT_UNKNOWN => buffer.StructureByteStride,
        () => 0,
    };
    let window = raw_window(offset, buffer.FirstElement, buffer.NumElements, untyped);
    let shift = window.map_or(0, |w| w.2);
    if let Some((first, count, _)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        if element == 0 || offset % element != 0 {
            once!(offset, element, "unordered buffer view: not on an element of its host copy, left null");
            left_null(w::OFF_ELEMENT, true, address, len, element, buffer.FirstElement);
            null_buffer(w::OFF_ELEMENT);
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    buffer.CounterOffsetInBytes = 0;
    let width = shadow.host_shape().0;
    let unit = if window.is_some() { 4 } else { element };
    if window.is_none() {
        buffer.NumElements = with_slack(buffer.NumElements, unit);
    }
    buffer.NumElements = elements_inside(buffer.FirstElement, buffer.NumElements, unit, width);
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    if !buffer_uav_view_ok(desc.Format, buffer, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let why = refusal(desc.Format, first, count, raw, unit, width);
        left_null(why, true, address, len, element, first);
        null_buffer(why);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view: the host would refuse it, left null"
        );
        return None;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), at)
    };
    crate::shows::wrote(at, Some(&shadow.buffer), "as an unordered buffer view");
    #[cfg(feature = "diagnostics")]
    made_how(
        true,
        title_format,
        (title.FirstElement, title.NumElements, title.StructureByteStride, title_raw),
        window.map(|w| w.2),
        offset,
    );
    sink.keep_ref(&shadow.buffer);
    let actual = if window.is_some() {
        (u64::from(count) * 4).saturating_sub(u64::from(shift))
    } else {
        u64::from(count) * unit
    };
    Some((shift, Some(u32::try_from(actual).unwrap_or(u32::MAX))))
}

/// Whether the mips and slices a view names are ones `texture` has.
/// `words` is the view's description in the host's layout, `at` the dword
/// its union starts on (4 for a shader view, 2 for an unordered access
/// view), `unordered` which of the two it is. The console takes a view of
/// a mip its texture does not have; the host makes a view of memory that
/// is not the texture's, and a shader that reads or writes through it
/// stops the card (under vkd3d-proton an MMU fault and a submission that
/// never ends; breadcrumbs named a dispatch of CS_MinMaxDilate5x5 with
/// seven unordered access views of two 128x512 textures).
fn in_texture_desc(d: &D3D12_RESOURCE_DESC, words: &[u32; 10], at: usize, unordered: bool) -> bool {
    let mips = u32::from(d.MipLevels).max(1);
    let depth = u32::from(d.DepthOrArraySize).max(1);
    let within = |first: u32, count: u32, of: u32| first < of && (count == u32::MAX || (count > 0 && count <= of - first));
    let dimension = words[1];
    let ok = if unordered {
        let mip = words[at];
        match dimension {
            // Texture1D, Texture2D.
            2 | 4 => mip < mips,
            // Their arrays.
            3 | 5 => mip < mips && within(words[at + 1], words[at + 2], depth),
            // Texture3D: slices of the mip.
            8 => mip < mips && within(words[at + 1], words[at + 2], (depth >> mip.min(31)).max(1)),
            _ => true,
        }
    } else {
        match dimension {
            2 | 4 | 8 => within(words[at], words[at + 1], mips),
            9 => depth >= 6 && within(words[at], words[at + 1], mips),
            10 => {
                let (first, cubes) = (words[at + 2], words[at + 3]);
                within(words[at], words[at + 1], mips)
                    && first < depth
                    && within(0, cubes, (depth - first) / 6)
                    && (cubes != u32::MAX || (depth - first) % 6 == 0)
            }
            // Texture1D and Texture2D arrays.
            3 | 5 => within(words[at], words[at + 1], mips) && within(words[at + 2], words[at + 3], depth),
            _ => true,
        }
    };
    if !ok {
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
            tracing::warn!(
                unordered,
                view = ?words,
                width = d.Width,
                height = d.Height,
                depth_or_array = d.DepthOrArraySize,
                mips = d.MipLevels,
                format = d.Format.0,
                "texture view: of a mip or slice its host texture does not have, left null"
            );
        }
    }
    ok
}

/// A view's description as dwords.
pub(crate) fn view_words<T>(desc: &T) -> [u32; 10] {
    let mut words = [0u32; 10];
    let n = std::mem::size_of::<T>().min(40);
    // SAFETY: plain data of at most 40 bytes copied into ten dwords.
    unsafe { std::ptr::copy_nonoverlapping(std::ptr::from_ref(desc).cast::<u8>(), words.as_mut_ptr().cast::<u8>(), n) };
    words
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view in a format the texture was made castable to
/// (`casts`, `crate::formatviews`) keeps it. A view of a typed texture in
/// another format of its family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong
/// (counted by pair in the format views' line).
fn fits(d: &D3D12_RESOURCE_DESC, mut format: Option<&mut DXGI_FORMAT>, unordered: bool, casts: &[u32]) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    let depth = DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own);
    let depth_cast = format.as_ref().is_some_and(|f| {
        let view = f.0 as u32;
        view != own && casts.contains(&view) && (!unordered || matches!((own, view), (40, 41 | 42) | (55, 56 | 57)))
    });
    if !allowed || depth && !depth_cast {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "texture view: the host does not allow it for its texture, not made"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless && stores(own, unordered);
    }
    if view != own && casts.contains(&view) {
        return stores(view, unordered);
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return stores(own, unordered);
    }
    if family(view) != family(own) {
        crate::formatviews::add(crate::formatviews::N::OtherFamily, 1);
        once!(view, own, "texture view: its format is of another family than its texture's, not made");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        #[cfg(feature = "diagnostics")]
        if view != own {
            crate::formatviews::same_family(own, view);
        }
        *format = d.Format;
        return stores(own, unordered);
    }
    stores(view, unordered)
}

/// Whether the host supports typed unordered access views in `format`.
pub(crate) fn typed_store(format: u32) -> bool {
    static KNOWN: Mutex<Vec<(u32, bool)>> = Mutex::new(Vec::new());
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, ok)) = known.iter().find(|(f, _)| *f == format) {
        return ok;
    }
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: DXGI_FORMAT(format as i32),
        ..Default::default()
    };
    let ok = host().is_some_and(|h| {
        // SAFETY: a plain query into a struct of its size.
        unsafe {
            h.device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                size_of_val(&support) as u32,
            )
        }
        .is_ok()
            && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
    });
    known.push((format, ok));
    ok
}

/// Whether an unordered view in `format` can be made (any other view can):
/// a host without typed stores to that format removes the device for one
/// (NVIDIA and B5G5R5A1_UNORM: DXGI_ERROR_INVALID_CALL). Such a view is null
/// instead: its writes are dropped.
fn stores(format: u32, unordered: bool) -> bool {
    if !unordered || typed_store(format) {
        return true;
    }
    once!(format, "unordered texture view: in a format the host cannot store, its writes are dropped");
    false
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    depth_uav(&unsafe { twin.GetDesc() }, desc)
}

fn depth_uav(
    d: &D3D12_RESOURCE_DESC,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
            if d.DepthOrArraySize > 1 {
                all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
                all.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                    ArraySize: u32::from(d.DepthOrArraySize),
                    ..Default::default()
                };
            }
        } else if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55, 55) => 56,
        (0 | 39 | 40, 40) => 41,
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// The bytes of the host's constant buffer view for a title's of `size`:
/// whole 256s, and at most the 64 KiB a shader can index. The host removes
/// the device for a larger view, and the title's heap holds such sizes in
/// slots it does not use.
fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

/// A sampler's record in a heap of views: the title's view heap lies in
/// its frame allocator memory, so a slot can hold a sampler record left
/// from earlier use. D3D12 allows `CreateSampler` only in a sampler heap;
/// on AMD (RX 9070 XT) it writes over a CPU descriptor entry in a
/// GPU-invisible heap, and the later copy faults. A sampler is never read
/// through a view-heap slot, so give a null view there instead.
/// Upstream descriptor host optimization (GPL-3.0-or-later).
fn sampler_in_views(view: &View, place: &'static str) -> bool {
    if !matches!(view, View::Sampler(_) | View::ConsoleSampler(_)) {
        return false;
    }
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seen = SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if seen <= 16 || seen.is_power_of_two() {
        tracing::warn!(seen, place, "a sampler's record in a heap of views: a null view there instead");
    }
    true
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, and for a raw buffer view the bytes by which it begins before
/// the title's view (`raw_window`; 0 for any other view), which the slot's
/// entry in its heap's table of shifts must say ([`HostHeap::set_shift`]);
/// or `None` if it cannot.
/// Buffer range `[address, address + len)` that `LARP_BUFFER_AHEAD` pre-creates
/// when the title writes a buffer view record (`By::Write`).
fn ahead_range(view: &View) -> Option<(u64, u64)> {
    let (address, len) = match view {
        &View::Constant(address, size) => (address, u64::from(size)),
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let r = *r as crate::object::This;
            if crate::resource::host_resource(r).is_some() {
                return None;
            }
            crate::resource::buffer_bytes(r).map(|(data, len)| (data as u64, len))?
        }
        View::Placed(_, resource, _) if resource[0] == 1 => buffer_extent(view)?,
        _ => return None,
    };
    (!crate::heapfeed::holds(address, len)).then_some((address, len))
}

pub(crate) fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<(Kept, u32)> {
    let mut kept = None;
    let (shift, _) = make_into(view, at, KeepSink::Out(&mut kept), &mut PagingAttempt::default())?;
    Some((kept, shift))
}

fn make_over(
    view: &View, shadow: &crate::shadow::Shadow, at: D3D12_CPU_DESCRIPTOR_HANDLE,
    list: &crate::host::HostList, slots: &mut ListSlots,
) -> Option<(Kept, u32)> {
    let extent = buffer_extent(view)?;
    let (unordered, words): (bool, &[u32; 10]) = match view {
        View::Shader(_, Some(desc)) => (false, desc),
        View::Unordered(_, _, Some(desc)) => (true, desc),
        View::Placed(unordered, _, desc) => (*unordered, desc[..10].try_into().ok()?),
        _ => return None,
    };
    make_words_over(extent, unordered, words, shadow, at, list, slots)
}

fn make_words_over(
    (address, len): (u64, u64), unordered: bool, words: &[u32; 10], shadow: &crate::shadow::Shadow,
    at: D3D12_CPU_DESCRIPTOR_HANDLE, list: &crate::host::HostList, slots: &mut ListSlots,
) -> Option<(Kept, u32)> {
    shadow.offset_in(address)?;
    let (shift, _) = if unordered {
        buffer_uav_over(shadow, address, len, uav_desc(words), at, KeepSink::List(list, slots))?
    } else {
        let desc = srv_desc(words);
        let offset = shadow.descriptor_offset(address);
        if let Some((first, count, shift)) = srv_window(&desc, offset) {
            let width = shadow.host_shape().0;
            let count = elements_inside(first, count, 4, width);
            if buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, width, false) {
                slots.srv(list, at, &shadow.buffer, Some(shadow.id()), first * 4, u64::from(count) * 4);
                return Some((None, shift));
            }
        }
        buffer_srv_over(shadow, address, len, desc, at, KeepSink::List(list, slots))?
    };
    Some((None, shift))
}

/// The host's sampler description in a [`View::Sampler`]'s words.
fn sampler_desc(words: &[u32; 13]) -> D3D12_SAMPLER_DESC {
    const { assert!(size_of::<D3D12_SAMPLER_DESC>() == size_of::<[u32; 13]>()) };
    // SAFETY: 13 words in the host's layout, as many as it has bytes (checked above).
    unsafe { std::ptr::from_ref(words).cast::<D3D12_SAMPLER_DESC>().read_unaligned() }
}

fn make_into(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    sink: KeepSink<'_>,
    paging: &mut PagingAttempt,
) -> Option<(u32, Option<u32>)> {
    let host = host()?;
    let device = &host.device;
    match view {
        &View::Constant(address, size) => {
            let ahead = crate::bufahead::fetch_begin();
            let shadow = find_in_list(address, u64::from(size));
            crate::bufahead::fetch_end(
                ahead,
                address,
                u64::from(size),
                shadow.as_ref().map_or(0, |s| std::sync::Arc::as_ptr(s) as usize),
            );
            let shadow = shadow?;
            let gpu = shadow.descriptor_gpu(address);
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant view: not on 256 bytes on the host, not made"
                );
                return None;
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: constant_bytes(size),
            };
            // SAFETY: a slot of our heap; the range lies in the host copy.
            unsafe { device.CreateConstantBufferView(Some(&desc), at) };
            crate::shows::wrote(at, Some(&shadow.buffer), "as a constant view");
            sink.keep_ref(&shadow.buffer);
            Some((0, None))
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            if let Some(copy) = crate::resource::host_copy(resource) {
                let texture = &copy.texture;
                // SAFETY: a live resource. Its immutable description serves
                // both the format and the subresource checks.
                let shape = unsafe { texture.GetDesc() };
                #[cfg(feature = "diagnostics")]
                {
                    let own = shape.Format.0;
                    if matches!(own, 19..=22 | 44..=47) {
                        static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        let raw_desc = desc.as_ref().copied();
                        if seen.len() < 64 && !seen.contains(&(own, raw_desc)) {
                            seen.push((own, raw_desc));
                            tracing::debug!(
                                ?resource,
                                texture_format = own,
                                view = ?desc,
                                "shader view: of a depth-stencil texture"
                            );
                        }
                    }
                }
                let mut desc = desc.as_ref().map(srv_desc);
                if !fits(&shape, desc.as_mut().map(|d| &mut d.Format), false, copy.casts()) {
                    return None;
                }
                if let Some(d) = &desc
                    && !in_texture_desc(&shape, &view_words(d), 4, false)
                {
                    return None;
                }
                // A list already sent may read the slot: the texture must be
                // resident before its view is published (`crate::residency`).
                if !paging.settle(texture, Some(resource as usize)) {
                    return None;
                }
                // SAFETY: a live texture and a slot of our heap.
                unsafe {
                    device.CreateShaderResourceView(
                        texture,
                        desc.as_ref().map(std::ptr::from_ref),
                        at,
                    )
                };
                crate::shows::wrote(at, Some(texture), "as a shader view of an object");
                sink.keep_ref(texture);
                Some((0, None))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv_into(data as u64, len, srv_desc(desc), at, sink)
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(copy) = crate::resource::host_copy(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav_into(data as u64, len, uav_desc(desc), at, sink)
                    }
                    _ => None,
                };
            };
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
                    tracing::debug!(
                        ?resource,
                        view = ?desc,
                        "unordered texture view: of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            let twin = if copy.flags() & 6 == 6 {
                desc = Some(depth_uav(copy.desc(), desc.as_ref())?);
                None
            } else {
                crate::resource::twin_resource_if(resource, |twin| twin_uav(twin, desc.as_ref()))
                    .or_else(|| crate::resource::twin_plane_resource_if(resource, |twin| twin_uav(twin, desc.as_ref())))
            };
            let (texture, casts) = match twin {
                Some((twin, view)) => {
                    desc = Some(view);
                    (twin, &[][..])
                }
                None => (&copy.texture, copy.casts()),
            };
            // SAFETY: the selected texture or its twin is live.
            let shape = unsafe { texture.GetDesc() };
            if !fits(&shape, desc.as_mut().map(|d| &mut d.Format), true, casts) {
                return None;
            }
            if let Some(d) = &desc
                && !in_texture_desc(&shape, &view_words(d), 2, true)
            {
                return None;
            }
            if !paging.settle(texture, Some(resource as usize)) {
                return None;
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            crate::shows::wrote(at, Some(texture), "as an unordered view of an object");
            sink.keep_ref(texture);
            Some((0, None))
        }
        View::Sampler(words) => {
            let desc = sampler_desc(words);
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            sink.keep_owned(None);
            Some((0, None))
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words);
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            sink.keep_owned(None);
            Some((0, None))
        }
        View::Placed(unordered, resource, desc) => {
            if crate::texevents::takes(view) {
                let (kept, _) = make_event_found(at, crate::texevents::lookup(view), paging, None)?;
                sink.keep_owned(kept);
                return Some((0, None));
            }
            if let Some(view) = placed_texture_with(view, true) {
                let made = make_into(&view, at, sink, paging);
                #[cfg(feature = "diagnostics")]
                if made.is_none()
                    && let View::Shader(r, _) = view
                {
                    crate::nullviews::made(if crate::resource::host_resource(r as crate::object::This).is_none() {
                        crate::nullviews::OLD_NO_HOST
                    } else {
                        crate::nullviews::OLD_REFUSED
                    });
                }
                return made;
            }
            const BUFFER: u32 = 1;
            #[cfg(feature = "diagnostics")]
            if !*unordered && resource[0] != BUFFER {
                crate::nullviews::made(crate::nullviews::OLD_NO_RESOURCE);
            }
            if resource[0] != BUFFER {
                once!(dimension = resource[0], "unordered texture view: of a texture the title placed, not mirrored, not made");
                return None;
            }
            let (address, len) = buffer_extent(view)?;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            if *unordered {
                buffer_uav_into(address, len, uav_desc(words), at, sink)
            } else {
                buffer_srv_into(address, len, srv_desc(words), at, sink)
            }
        }
    }
}

fn make_event_found(
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    found: Result<(std::sync::Arc<crate::texevents::Hosted>, [u32; 10]), crate::texevents::Miss>,
    paging: &mut PagingAttempt,
    cache: Option<&mut SrvCache>,
) -> Option<(Kept, std::sync::Arc<crate::texevents::Hosted>)> {
    let host = host()?;
    let (hosted, words) = match found {
        Ok(found) => found,
        Err(_miss) => {
            #[cfg(feature = "diagnostics")]
            crate::nullviews::made(match _miss {
                crate::texevents::Miss::NoEntry => crate::nullviews::NO_ENTRY,
                crate::texevents::Miss::Other => crate::nullviews::OTHER_DESC,
                crate::texevents::Miss::NoMemory => crate::nullviews::NO_MEMORY,
                crate::texevents::Miss::Creation => crate::nullviews::CREATION,
            });
            return None;
        }
    };
    // (Made here if neither the texture thread nor a drain needed it yet;
    // none: the host had no memory for it.)
    let Some(texture) = hosted.texture(crate::texevents::Maker::Slot) else {
        #[cfg(feature = "diagnostics")]
        crate::nullviews::made(crate::nullviews::REFUSED);
        return None;
    };
    let validate = || {
        let mut desc = srv_desc(&words);
        // SAFETY: the hosted texture stays live through descriptor construction.
        let shape = unsafe { texture.GetDesc() };
        if !fits(&shape, Some(&mut desc.Format), false, &[]) || !in_texture_desc(&shape, &view_words(&desc), 4, false) {
            #[cfg(feature = "diagnostics")]
            crate::nullviews::made(crate::nullviews::REFUSED);
            return None;
        }
        Some(desc)
    };
    let settle = |paging: &mut PagingAttempt| {
        if !paging.settle(texture, None) {
            return false;
        }
        #[cfg(feature = "diagnostics")]
        crate::nullviews::made(if hosted.ready() { 0 } else { crate::nullviews::NOT_FILLED });
        true
    };
    // SAFETY: a live texture and a slot of our heap.
    let create = |desc: &D3D12_SHADER_RESOURCE_VIEW_DESC, cpu| unsafe {
        host.device.CreateShaderResourceView(texture, Some(desc), cpu)
    };
    let written = if let Some(SrvCache { scratch, entries }) = cache {
        use windows::core::Interface;
        write_batch_srv(
            entries,
            (texture.as_raw() as usize, words),
            &hosted,
            at,
            |i| scratch.get_or_init(|| SrvScratch::new(&host.device)).as_ref().map(|s| s.at(i)),
            validate,
            || settle(paging),
            create,
            |dst, src| unsafe { host.device.CopyDescriptorsSimple(1, dst, src, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) },
        )
    } else if let Some(desc) = validate() {
        settle(paging) && {
            create(&desc, at);
            true
        }
    } else {
        false
    };
    if !written {
        return None;
    }
    crate::shows::wrote(at, Some(texture), "as a view of a placed texture");
    Some((Some(texture.clone()), hosted))
}

const BATCH_SRVS: u32 = 256;

type SrvKey = (usize, [u32; 10]);

struct CachedSrv {
    cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    _owner: std::sync::Arc<crate::texevents::Hosted>,
}

struct SrvScratch {
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
}

impl SrvScratch {
    fn new(device: &ID3D12Device) -> Option<Self> {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        unsafe {
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: BATCH_SRVS,
                    ..Default::default()
                })
                .ok()?;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let step = device.GetDescriptorHandleIncrementSize(kind) as usize;
            Some(Self { _heap: heap, start, step })
        }
    }

    fn at(&self, i: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start + i as usize * self.step }
    }
}

#[derive(Default)]
pub(super) struct SrvCache {
    scratch: std::cell::OnceCell<Option<SrvScratch>>,
    entries: crate::host::FastMap<SrvKey, CachedSrv>,
}

thread_local! {
    static SPARE_SRVS: std::cell::Cell<SrvCache> = std::cell::Cell::default();
}

#[cfg(test)]
thread_local! {
    static BATCH_SRV_HITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub(crate) struct RemakeBatch {
    force_level_refresh: bool,
    cache: Option<SrvCache>,
}

impl RemakeBatch {
    pub(crate) fn new(force_level_refresh: bool, count: usize) -> Self {
        Self {
            force_level_refresh,
            cache: (count > 1).then(|| SPARE_SRVS.try_with(std::cell::Cell::take).unwrap_or_default()),
        }
    }
}

impl Drop for RemakeBatch {
    fn drop(&mut self) {
        if let Some(mut cache) = self.cache.take() {
            cache.entries.clear();
            let _ = SPARE_SRVS.try_with(|spare| spare.set(cache));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_batch_srv<D>(
    entries: &mut crate::host::FastMap<SrvKey, CachedSrv>,
    key: SrvKey,
    owner: &std::sync::Arc<crate::texevents::Hosted>,
    dst: D3D12_CPU_DESCRIPTOR_HANDLE,
    scratch: impl FnOnce(u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    validate: impl FnOnce() -> Option<D>,
    settle: impl FnOnce() -> bool,
    create: impl FnOnce(&D, D3D12_CPU_DESCRIPTOR_HANDLE),
    copy: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE),
) -> bool {
    if let Some(cached) = entries.get(&key) {
        if !settle() {
            return false;
        }
        #[cfg(test)]
        BATCH_SRV_HITS.with(|hits| hits.set(hits.get() + 1));
        copy(dst, cached.cpu);
        return true;
    }
    let Some(desc) = validate() else { return false };
    if !settle() {
        return false;
    }
    let next = entries.len() as u32;
    match (next < BATCH_SRVS).then(|| scratch(next)).flatten() {
        Some(cpu) => {
            create(&desc, cpu);
            entries.insert(key, CachedSrv { cpu, _owner: owner.clone() });
            copy(dst, cpu);
        }
        None => create(&desc, dst),
    }
    true
}

pub(crate) fn placed_texture_of(view: &View) -> Option<u64> {
    match view {
        View::Placed(_, resource, desc) if resource[0] != 1 => Some(u64::from(desc[10]) | u64::from(desc[11]) << 32),
        _ => None,
    }
}

#[inline(never)]
fn resolve_placed_retry(view: &View) -> Option<(View, Option<crate::resource::TextureTable>)> {
    let View::Placed(false, resource, desc) = view else { return None };
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let words = desc[..10].try_into().ok();
    let format = if desc[0] != 0 { desc[0] } else { resource[8] };
    let live = crate::resource::lock_texture_table();
    if let Some(Ok((written, copy))) = crate::resource::cast_at(address, resource, format, Some(&live)) {
        crate::formatviews::add(crate::formatviews::N::Views, 1);
        copy.note_cast_view();
        return Some((View::shader(written as usize, words), Some(live)));
    }
    drop(live);
    let texture = crate::resource::texture_at(address, resource)?;
    Some((View::shader(texture as usize, words), None))
}

/// A shader view of a texture the title placed in memory itself, as a view
/// of the resource made for that memory (on first use); one in another
/// format, of the memory of a texture the host writes, that the pair table
/// casts (`crate::formatviews`), as a view of that texture.
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    placed_texture_with(view, false)
}

/// [`placed_texture`]; `making`: for the making of a slot, counted.
fn placed_texture_with(view: &View, making: bool) -> Option<View> {
    // The registry's views lie where no texture the host writes does
    // (`crate::texevents::takes`): none of them is a cast view.
    if crate::texevents::takes(view) {
        return None;
    }
    placed_texture_at_object(view, making)
}

/// [`placed_texture`] of a view the registry does not take.
pub(crate) fn placed_texture_at_object(view: &View, making: bool) -> Option<View> {
    const BUFFER: u32 = 1;
    use crate::formatviews::{N, add};
    let View::Placed(false, resource, desc) = view else {
        return None;
    };
    if resource[0] == BUFFER {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let words: Option<[u32; 10]> = desc[..10].try_into().ok();
    // The view's format, or the description's if it names none.
    let format = if desc[0] != 0 { desc[0] } else { resource[8] };
    match crate::resource::cast_at(address, resource, format, None) {
        Some(Ok((written, copy))) => {
            if making {
                add(N::Views, 1);
                copy.note_cast_view();
            }
            return Some(View::shader(written as usize, words));
        }
        Some(Err(why)) if making => add(
            match why {
                crate::resource::Left::Shape => N::LeftShape,
                crate::resource::Left::NotCastable => N::LeftNotCastable,
            },
            1,
        ),
        _ => {}
    }
    let texture = crate::resource::texture_at(address, resource)?;
    Some(View::shader(texture as usize, words))
}

/// What a use of a texture view finds the view to be (`crate::draw`'s
/// `readable`): the view a placed one stands for, and that view's texture on
/// the host. A staged view of a texture keeps it from its making
/// (`super::stage`'s `Kept`), and a use of it does only what belongs to the
/// list. It is a property of the view while the staged view answers:
/// - a placed view's answer, a cast, an alias and whether the title's
///   events take the view are found by what lies at the view's address (a
///   texture the host writes, a texture object), and each change there is
///   told (`crate::resource`'s `object_changed`), which makes the staged
///   views of that address again (`super::stage::changed`);
/// - a host copy is made once, with its twin, before the staged view's own
///   host view is made of it, and is kept until the title releases the
///   texture, which ends the views of it (`super::stage::forgot`; the
///   textures made for placed views are kept for the run).
pub(crate) struct TextureUse {
    /// A view the title placed, as a view of the texture made for its
    /// memory or cast over it ([`placed_texture`]); none for any other view.
    pub(crate) placed: Option<Box<View>>,
    /// The host side of the view (as placed).
    pub(crate) side: TextureSide,
}

const _: () = assert!(std::mem::size_of::<TextureUse>() == 48);

/// A texture view's host side, as a use asks for it ([`TextureUse`]).
#[derive(Default)]
pub(crate) struct TextureSide {
    /// A view the title placed in another format that is a view of the
    /// texture the host writes there (`crate::formatviews`).
    pub(crate) cast: bool,
    /// The texture's host copy.
    pub(crate) copy: Option<std::sync::Arc<crate::resource::HostTexture>>,
    /// Of an unordered view of a depth texture: its colour twin, which the
    /// writes go to (`crate::resource::Twin`).
    pub(crate) twin: Option<std::sync::Arc<crate::resource::Twin>>,
    /// Of a shader view of a texture made for a placed view: the texture the
    /// host writes in the same memory, whose texels it shows
    /// (`crate::resource::alias_of`).
    pub(crate) alias: Option<usize>,
}

impl TextureSide {
    /// Of `view`, a view as [`placed_texture`] leaves it (`placed`: one it
    /// gave), found as a use finds it: the host copy is made if it is not
    /// yet. Empty for a view of neither kind.
    pub(crate) fn of(view: &View, placed: bool) -> Self {
        match view {
            View::Shader(resource, _) => {
                let this = *resource as crate::object::This;
                TextureSide {
                    cast: placed && !crate::resource::made_for_views(this),
                    copy: crate::resource::host_side(this).map(|(copy, _)| copy),
                    twin: None,
                    alias: crate::resource::alias_of(this).map(|source| source as usize),
                }
            }
            View::Unordered(resource, ..) => match crate::resource::host_side(*resource as crate::object::This) {
                Some((copy, twin)) => TextureSide { copy: Some(copy), twin, ..TextureSide::default() },
                None => TextureSide::default(),
            },
            _ => TextureSide::default(),
        }
    }

    /// Whether `other` is the same host side.
    #[cfg(feature = "diagnostics")]
    fn same(&self, other: &TextureSide) -> bool {
        fn same<T>(a: &Option<std::sync::Arc<T>>, b: &Option<std::sync::Arc<T>>) -> bool {
            match (a, b) {
                (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
        }
        self.cast == other.cast
            && same(&self.copy, &other.copy)
            && same(&self.twin, &other.twin)
            && self.alias == other.alias
    }
}

/// What a use of `view` finds it to be ([`TextureUse`]), asked as a use asks,
/// if it is a view of a texture: a shader or unordered view of one, or a
/// view the title placed in a texture's memory. None for a view of a buffer
/// and of nothing.
pub(crate) fn texture_use(view: &View) -> Option<TextureUse> {
    const BUFFER: u32 = 1;
    let placed = placed_texture(view);
    let shown = placed.as_ref().unwrap_or(view);
    let texture = match shown {
        View::Shader(r, _) | View::Unordered(r, ..) => {
            *r != 0 && crate::resource::buffer_bytes(*r as crate::object::This).is_none()
        }
        View::Placed(false, resource, _) => resource[0] != BUFFER,
        _ => false,
    };
    if !texture {
        return None;
    }
    let side = TextureSide::of(shown, placed.is_some());
    Some(TextureUse {
        placed: placed.map(Box::new),
        side,
    })
}

/// Diagnostics builds: at every use of a
/// staged view's kept [`TextureUse`], it is compared with the one a use
/// finds now ([`texture_use`]); differences counted (`drawstat`), the first
/// few said. What a use finds now is asked as a use asks: the host copy of
/// a texture the kept one does not name is made if it is not yet, as the
/// use would have made it without the kept one.
#[cfg(feature = "diagnostics")]
pub(crate) mod texture_check {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::{TextureUse, View, drawstat};

    /// `kept`, a staged view's of `view`, against what a use finds now.
    pub(crate) fn compare(view: &View, kept: &TextureUse) {
        drawstat::add(drawstat::TEXTURE_CHECK_COMPARED, 1);
        let fresh = super::texture_use(view);
        if fresh.as_ref().is_some_and(|f| f.placed == kept.placed && f.side.same(&kept.side)) {
            return;
        }
        drawstat::add(drawstat::TEXTURE_CHECK_DIFFERENT, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            let describe = |t: Option<&TextureUse>| match t {
                Some(t) => format!(
                    "placed {:?}, cast {}, copy {:?}, twin {}, alias {:x?}",
                    t.placed,
                    t.side.cast,
                    t.side.copy.as_ref().map(std::sync::Arc::as_ptr),
                    t.side.twin.is_some(),
                    t.side.alias,
                ),
                None => "no texture".into(),
            };
            tracing::warn!(
                ?view,
                "bind path check: a staged view kept another texture than a use finds now: kept {}, found {} \
                 (the first 16 are said)",
                describe(Some(kept)),
                describe(fresh.as_ref()),
            );
        }
    }
}

/// Whether `kind` is a constant or buffer view null kind whose null descriptor
/// matches its view type exactly (safe to write when `view_at` is `None` after
/// `forget()` without risking an AMD type-mismatch TDR).
fn sweepable_null_kind(kind: u8) -> bool {
    matches!(
        kind,
        NULL_KIND_CBV | NULL_KIND_BUF_SRV | NULL_KIND_BUF_UAV | NULL_KIND_BUF_UAV_RAW | NULL_KIND_BUF_UAV_FLOAT
    )
}

fn null_buffer_uav_desc_of(kind: u8) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    let format = match kind {
        NULL_KIND_BUF_UAV_RAW => {
            return Some(D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        NumElements: 1,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            });
        }
        NULL_KIND_BUF_UAV_FLOAT => DXGI_FORMAT_R32_FLOAT,
        NULL_KIND_BUF_UAV => DXGI_FORMAT_R32_UINT,
        _ => return None,
    };
    Some(D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        ..Default::default()
    })
}

fn null_of_kind(kind: u8, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    if kind == NULL_KIND_CBV {
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
        // SAFETY: a slot of our heap; a zero location makes a null view.
        unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
        return crate::shows::wrote(at, None, "null");
    }
    if kind == NULL_KIND_BUF_SRV {
        return null_buffer_view(at);
    }
    if let Some(desc) = null_buffer_uav_desc_of(kind) {
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                at,
            )
        };
        crate::shows::wrote(at, None, "null");
    }
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
fn null_buffer_at(unordered: bool, resource: &[u32; 14], desc: &[u32; 16], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    if !unordered {
        null_buffer_view(at);
        return;
    }
    let Some(host) = host() else { return };
    let elems = view_elements_placed(true, desc);
    let raw = !matches!(elems, Some((0, false, format)) if format != 0);
    let uav_desc = if raw {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        }
    } else {
        let fmt = if desc[0] == 0 { resource[8] } else { desc[0] };
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: null_uav_format((fmt != 0).then_some(fmt)),
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    };
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&uav_desc),
            at,
        )
    };
    crate::shows::wrote(at, None, "null");
}

pub(super) fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    write_null(&null_desc_for(view), at);
}

#[derive(Clone, Copy)]
enum NullDesc {
    Shader(D3D12_SHADER_RESOURCE_VIEW_DESC),
    Unordered(D3D12_UNORDERED_ACCESS_VIEW_DESC),
    Constant,
}

fn null_desc_for(view: &View) -> NullDesc {
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.as_ref().is_some_and(|d| d[1] == 1),
            desc.as_ref().map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.as_ref().is_some_and(|d| d[1] == 1) => {
            return NullDesc::Shader(null_buffer_view_desc());
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return NullDesc::Shader(null_buffer_view_desc()),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return NullDesc::Shader(null_like_desc(desc).unwrap_or_else(null_view_desc)),
        View::Placed(false, _, desc) => {
            let words = desc[..10].try_into().unwrap_or(&[0; 10]);
            return NullDesc::Shader(null_like_desc(words).unwrap_or_else(null_view_desc));
        }
        View::Constant(..) => return NullDesc::Constant,
        _ => return NullDesc::Shader(null_view_desc()),
    };
    NullDesc::Unordered(if buffer {
        null_uav_buffer_desc(view)
    } else {
        null_uav_desc(dimension, unordered_format(view))
    })
}

fn write_null(desc: &NullDesc, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        match desc {
            NullDesc::Shader(desc) => {
                host.device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(desc), at)
            }
            NullDesc::Unordered(desc) => {
                host.device.CreateUnorderedAccessView(None::<&ID3D12Resource>, None::<&ID3D12Resource>, Some(desc), at)
            }
            NullDesc::Constant => {
                host.device.CreateConstantBufferView(Some(&D3D12_CONSTANT_BUFFER_VIEW_DESC::default()), at)
            }
        }
    }
    #[cfg(test)]
    {
        if let NullDesc::Shader(desc) = desc {
            NULL_SRV_DIMENSIONS.with_borrow_mut(|written| written.push((at.ptr, desc.ViewDimension)));
        }
    }
    crate::shows::wrote(at, None, "null");
}

#[cfg(test)]
thread_local! {
    static NULL_SRV_DIMENSIONS: std::cell::RefCell<Vec<(usize, D3D12_SRV_DIMENSION)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// How a shader takes the channels of a view's format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Channels {
    /// Float and normalized formats (`FLOAT`, `UNORM`, `SNORM`, sRGB).
    Float,
    /// `UINT`.
    Unsigned,
    /// `SINT`.
    Signed,
}

/// The channel class of a view in the title's `format`. Depth formats are
/// read as their colour formats and a typeless format as floats (as
/// `twin_uav` and `typeless_as_float` show them); a stencil plane is
/// unsigned. `None` for no format, and for block-compressed, video and
/// other formats no unordered or buffer view has.
fn channels(format: u32) -> Option<Channels> {
    Some(match crate::resource::pc_format(format) {
        // UINT, then SINT (as `view_kind`), with the stencil planes.
        3 | 7 | 12 | 17 | 22 | 25 | 30 | 36 | 42 | 47 | 50 | 57 | 62 => Channels::Unsigned,
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => Channels::Signed,
        // The rest of R32G32B32A32 to A8, R9G9B9E5, B5G6R5 to B8G8R8X8,
        // B4G4R4A4 and the console's 10-bit float colours.
        1..=65 | 67 | 85..=93 | 115..=117 => Channels::Float,
        _ => return None,
    })
}

/// The format the title names for unordered view `view`: its description's,
/// or the resource description's for a placed view that names none. `None`
/// where it names none.
fn unordered_format(view: &View) -> Option<u32> {
    let format = match view {
        View::Unordered(_, _, Some(desc)) => desc[0],
        View::Placed(true, resource, desc) if desc[0] == 0 => resource[8],
        View::Placed(true, _, desc) => desc[0],
        _ => 0,
    };
    (format != 0).then_some(format)
}

/// The format of the null typed unordered view (of a buffer or a texture)
/// standing for a view in the title's `format`: of float channels where
/// that format's are float or normalized, R32_UINT for every other and for
/// none. A shader's handle names its channels' class and the view under it
/// must be of that class, a null one too: GPU-based validation reports an
/// R32_UINT null under a float handle ("UAV resource format channel class
/// differs ... Component Type Expected: FLOAT/UNORM/SNORM, Component Type
/// In Descriptor: UINT"). Translated shaders read and write float and
/// normalized views through float handles; their integer handles (atomics,
/// halves) are unsigned, so a signed view's null stays unsigned. Never the
/// title's own format: the host refuses a null view in most of them
/// (typeless, depth, sRGB, formats it cannot store) and removes the device.
fn null_uav_format(format: Option<u32>) -> DXGI_FORMAT {
    match format.and_then(channels) {
        Some(Channels::Float) => DXGI_FORMAT_R32_FLOAT,
        _ => DXGI_FORMAT_R32_UINT,
    }
}

/// Whether the null unordered buffer view standing for `view` is raw: it is
/// unless `view` is typed (a format, no stride, not raw). Raw and
/// structured views are made raw on the host (`buffer_uav`) and translated
/// shaders read untyped buffers through raw handles. A view with no
/// description is taken as raw, as most buffer reads are.
fn null_uav_buffer_raw(view: &View) -> bool {
    !matches!(view_elements(view), Some((0, false, format)) if format != 0)
}

/// The null unordered buffer view standing for `view`, of the kind its own
/// view would be ([`null_uav_buffer_raw`]): GPU-based validation reports a
/// typed null under a raw handle ("UAV Dimension Expected: RawBuffer,
/// UAV Dimension In Descriptor: TypedBuffer"). A typed one has the channel
/// class of the view's format ([`null_uav_format`]).
fn null_uav_buffer_desc(view: &View) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    if null_uav_buffer_raw(view) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        }
    } else {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: null_uav_format(unordered_format(view)),
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    }
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth). Its channels are of the
/// class of the title's view `format` ([`null_uav_format`]), unsigned if it
/// names none.
fn null_uav_desc(dimension: Option<u32>, format: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: null_uav_format(format),
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// Pre-built CPU-only descriptor heap holding all `2 * 13 * 3 = 78` null
/// descriptors for promoted `space4` static views so misses copy instead of
/// calling `CreateShaderResourceView` / `CreateUnorderedAccessView`.
struct NullStaticCpuHeap {
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
}
// SAFETY: D3D12 descriptor heaps are free-threaded; contents are immutable after init.
unsafe impl Send for NullStaticCpuHeap {}
unsafe impl Sync for NullStaticCpuHeap {}

const NULL_STATIC_SHAPES: usize = 13; // 0..=11 plus default (12)
const NULL_STATIC_COMPS: usize = 3;   // float/default (0), sint=4 (1), uint=5 (2)
const NULL_STATIC_SLOTS: u32 = (2 * NULL_STATIC_SHAPES * NULL_STATIC_COMPS) as u32;

#[inline]
fn null_static_slot(uav: bool, shape: u8, comp_ty: u8) -> usize {
    let s = if shape <= 11 { usize::from(shape) } else { 12 };
    let c = match comp_ty {
        4 => 1,
        5 => 2,
        _ => 0,
    };
    (usize::from(uav) * NULL_STATIC_SHAPES + s) * NULL_STATIC_COMPS + c
}

/// Returns a pre-built CPU-only null descriptor matching `(uav, shape, comp_ty)`.
#[inline]
pub(crate) fn null_static_cpu(
    uav: bool,
    shape: u8,
    comp_ty: u8,
) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    static HEAP: std::sync::OnceLock<Option<NullStaticCpuHeap>> = std::sync::OnceLock::new();
    let table = HEAP
        .get_or_init(|| {
            let host = host()?;
            let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            // SAFETY: small immutable CPU-only descriptor heap.
            let heap: ID3D12DescriptorHeap = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: NULL_STATIC_SLOTS,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                        NodeMask: 0,
                    })
            }
            .ok()?;
            // SAFETY: live CPU-only descriptor heap.
            let (start, step) = unsafe {
                (
                    heap.GetCPUDescriptorHandleForHeapStart().ptr,
                    host.device.GetDescriptorHandleIncrementSize(kind) as usize,
                )
            };
            const COMP_SAMPLES: [u8; NULL_STATIC_COMPS] = [0, 4, 5];
            for uav_i in 0..2u8 {
                for shape_i in 0..NULL_STATIC_SHAPES as u8 {
                    for (ci, &comp) in COMP_SAMPLES.iter().enumerate() {
                        let idx = (usize::from(uav_i) * NULL_STATIC_SHAPES + usize::from(shape_i))
                            * NULL_STATIC_COMPS
                            + ci;
                        let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + idx * step };
                        null_static_view(uav_i != 0, shape_i, comp, at);
                    }
                }
            }
            Some(NullStaticCpuHeap { _heap: heap, start, step })
        })
        .as_ref()?;
    let idx = null_static_slot(uav, shape, comp_ty);
    Some(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: table.start + idx * table.step })
}

/// Writes a raw `ByteAddressBuffer` SRV of `len` bytes starting at byte `offset`
/// in `buffer` into any CPU descriptor handle `at` (shader-visible or CPU-only).
pub(crate) fn write_raw_srv_at(
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    buffer: &ID3D12Resource,
    offset: u64,
    len: u64,
) {
    let Some(host) = host() else { return };
    let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: offset / 4,
                NumElements: elements,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            },
        },
    };
    crate::byteviews::srv(&host.device, buffer, &desc, 4, at);
}

pub(crate) fn write_raw_uav_at(at: D3D12_CPU_DESCRIPTOR_HANDLE, buffer: &ID3D12Resource, offset: u64, len: u64) {
    let Some(host) = host() else { return };
    let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: offset / 4,
                NumElements: (len / 4).clamp(1, u64::from(u32::MAX)) as u32,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            },
        },
    };
    unsafe { host.device.CreateUnorderedAccessView(buffer, None::<&ID3D12Resource>, Some(&desc), at) };
}

/// Writes a null SRV or UAV matching a promoted `space4` `StaticView` declaration.
fn null_static_view(uav: bool, shape: u8, comp_ty: u8, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    if shape == 11 {
        if uav {
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        NumElements: 1,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            write_null(&NullDesc::Unordered(desc), at);
        } else {
            write_null(&NullDesc::Shader(null_buffer_view_desc()), at);
        }
        return;
    }
    let fmt = match comp_ty {
        4 => DXGI_FORMAT_R32G32B32A32_SINT,
        5 => DXGI_FORMAT_R32G32B32A32_UINT,
        _ => DXGI_FORMAT_R32G32B32A32_FLOAT,
    };
    if uav {
        let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        match shape {
            1 => desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D,
            4 => {
                desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
                desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV { ArraySize: 1, ..Default::default() };
            }
            5 => {
                desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
                desc.Anonymous.Texture3D = D3D12_TEX3D_UAV { WSize: u32::MAX, ..Default::default() };
            }
            9 => {
                desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
                desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV { ArraySize: 1, ..Default::default() };
            }
            10 => {
                desc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
                desc.Anonymous.Buffer = D3D12_BUFFER_UAV { NumElements: 1, ..Default::default() };
            }
            _ => {}
        }
        write_null(&NullDesc::Unordered(desc), at);
    } else {
        let mut desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            ..Default::default()
        };
        match shape {
            1 => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
                desc.Anonymous.Texture1D = D3D12_TEX1D_SRV { MipLevels: 1, ..Default::default() };
            }
            2 => {
                desc.Anonymous.Texture2D = D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() };
            }
            4 => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() };
            }
            5 => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
                desc.Anonymous.Texture3D = D3D12_TEX3D_SRV { MipLevels: 1, ..Default::default() };
            }
            6 => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
                desc.Anonymous.TextureCube = D3D12_TEXCUBE_SRV { MipLevels: 1, ..Default::default() };
            }
            7 => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
                desc.Anonymous.TextureCubeArray = D3D12_TEXCUBE_ARRAY_SRV { MipLevels: 1, NumCubes: 1, ..Default::default() };
            }
            9 => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1DARRAY;
                desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() };
            }
            10 => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
                desc.Anonymous.Buffer = D3D12_BUFFER_SRV { NumElements: 1, ..Default::default() };
            }
            _ => {
                desc.Anonymous.Texture2D = D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() };
            }
        }
        write_null(&NullDesc::Shader(desc), at);
    }
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    write_null(&NullDesc::Shader(null_buffer_view_desc()), at);
}

/// [`null_buffer_view`]'s description.
fn null_buffer_view_desc() -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    }
}

/// [`null_like`]'s description; `None` if `words` names no texture
/// dimension. Its channels are normalized whatever the title's format:
/// translated shaders read every texture through a float handle.
fn null_like_desc(words: &[u32; 10]) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return None;
    }
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    Some(desc)
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults, so they are not the cause.
pub(super) fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    write_null(&NullDesc::Shader(null_view_desc()), at);
}

/// [`null_view`]'s description.
fn null_view_desc() -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    }
}

/// Marks the dynamic slots `at..at + n` (from `base` on in `kept`) free
/// and returns what they kept, for the caller to retire; `given` is told,
/// under `next`'s lock, how many of them were taken.
///
/// A list's slots keep nothing (the list holds what they show): what
/// another user of the slots kept goes here, not when the slot is next
/// written. It is taken while the slots still read taken and `next` is
/// held: once they read free, another taker may get them and keep its own
/// resources there, which a later take here would retire from under it.
/// Only slots that were taken are emptied.
fn give_back<T>(
    next: &Mutex<(u32, Vec<bool>)>,
    kept: &[Mutex<Option<T>>],
    base: u32,
    dynamic: u32,
    at: u32,
    n: u32,
    given: impl FnOnce(u32),
) -> Vec<T> {
    let mut old = Vec::new();
    let mut guard = next.lock().unwrap_or_else(|e| e.into_inner());
    let end = at.saturating_add(n).min(dynamic) as usize;
    if let Some(slots) = guard.1.get_mut(at as usize..end) {
        let mut count = 0;
        for (i, taken) in slots.iter_mut().enumerate() {
            if !*taken {
                continue;
            }
            count += 1;
            let index = (base as usize).saturating_add(at as usize + i);
            if let Some(slot) = kept.get(index)
                && let Some(resource) = slot.lock().unwrap_or_else(|e| e.into_inner()).take()
            {
                old.push(resource);
            }
            *taken = false;
        }
        given(count);
    }
    drop(guard);
    old
}

fn parse_descriptor_stripes_mode(raw: Option<&str>) -> u8 {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|v| v.parse::<u8>().ok())
        .unwrap_or(2)
}

fn descriptor_stripes_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("LARP_DESCRIPTOR_STRIPES").ok();
        let mode = parse_descriptor_stripes_mode(raw.as_deref());
        tracing::info!(
            mode,
            raw = raw.as_deref().map(str::trim),
            "descriptor heaps: lock stripe mode initialized (LARP_DESCRIPTOR_STRIPES)"
        );
        mode
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpu(ptr: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr }
    }

    #[test]
    fn a_view_that_starts_at_or_past_the_buffer_end_has_no_elements() {
        for first in [8, 9, u64::from(u32::MAX), u64::MAX] {
            assert_eq!(elements_inside(first, 12, 4, 32), 0);
        }
        assert_eq!(elements_inside(8, 12, 4, 35), 0);
        assert_eq!(elements_inside(0, 12, 4, 3), 0);
        assert_eq!(elements_inside(7, 12, 4, 32), 1);
        assert_eq!(elements_inside(0, 12, 4, 1 << 40), 12);

        let bytes = |format, flags, stride, offset| {
            let mut words = [0u32; 10];
            (words[0], words[1], words[2]) = (format, 1, 0x1688);
            (words[6], words[7], words[8]) = (16, stride, flags);
            srv_host_bytes(&words, offset, 64, 0)
        };
        assert_eq!([0, 48, 64, 80].map(|offset| bytes(39, 1, 0, offset)), [64, 16, 0, 0]);
        assert_eq!([0, 48, 64, 80].map(|offset| bytes(42, 0, 0, offset)), [64, 16, 0, 0]);
        assert_eq!([0, 48, 64, 80].map(|offset| bytes(0, 0, 4, offset)), [64, 16, 0, 0]);
    }

    #[test]
    fn concrete_depth_is_read_only_through_its_casts() {
        let shape = |format, flags| D3D12_RESOURCE_DESC { Format: DXGI_FORMAT(format), Flags: flags, ..Default::default() };
        let read = |shape: &D3D12_RESOURCE_DESC, view, casts: &[u32]| {
            let mut format = DXGI_FORMAT(view);
            fits(shape, Some(&mut format), false, casts).then_some(format.0)
        };
        for (own, views) in [(40, [41, 42]), (55, [56, 57])] {
            let casts = [own as u32, views[0] as u32, views[1] as u32];
            let depth = shape(own, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
            for view in views {
                assert_eq!(read(&depth, view, &casts), Some(view));
                assert_eq!(read(&depth, view, &[]), None);
                let native = shape(own, depth.Flags | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
                let mut stored = DXGI_FORMAT(view);
                assert!(!fits(&native, Some(&mut stored), true, &[]));
                assert_eq!(fits(&native, Some(&mut stored), true, &casts), typed_store(view as u32));
                assert_eq!(stored.0, view);
            }
            assert_eq!(read(&depth, own, &casts), None);
            assert!(!fits(&depth, None, false, &casts));
            let mut stored = DXGI_FORMAT(views[0]);
            assert!(!fits(&depth, Some(&mut stored), true, &casts));
            let unread = shape(own, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE);
            assert_eq!(read(&unread, views[0], &casts), None);
        }
        let planar = shape(19, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        assert_eq!(read(&planar, 21, &[]), Some(21));
    }

    #[test]
    fn concrete_srgb_storage_reads_in_its_own_and_linear_formats() {
        let shape = D3D12_RESOURCE_DESC {
            Format: DXGI_FORMAT(29),
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        for view in [28, 29, 30] {
            let mut format = DXGI_FORMAT(view);
            assert!(fits(&shape, Some(&mut format), false, &[29, 28, 30]));
            assert_eq!(format.0, view);
        }
        let mut uncast = DXGI_FORMAT(28);
        assert!(fits(&shape, Some(&mut uncast), false, &[]));
        assert_eq!(uncast.0, 29);
    }

    #[test]
    fn cube_views_require_valid_mips_and_complete_faces() {
        const M: u32 = u32::MAX;
        let words = |dimension, mip, levels, first, count| {
            let mut words = [0; 10];
            words[1] = dimension;
            words[4..8].copy_from_slice(&[mip, levels, first, count]);
            words
        };
        let valid = |dimension, depth, mip, levels, first, count| {
            let shape = D3D12_RESOURCE_DESC {
                MipLevels: 4,
                DepthOrArraySize: depth,
                ..Default::default()
            };
            in_texture_desc(&shape, &words(dimension, mip, levels, first, count), 4, false)
        };
        assert!(!valid(9, 5, 0, M, 0, 0));
        assert!(valid(9, 6, 3, 1, 0, 0));
        for (depth, first, count, ok) in [
            (5, 0, M, false),
            (6, 0, M, true),
            (11, 0, 2, false),
            (12, 0, 2, true),
            (11, 6, 1, false),
            (12, 6, 1, true),
            (11, 6, M, false),
            (12, 6, M, true),
            (12, 1, M, false),
            (13, 1, M, true),
            (7, 1, M, true),
            (12, 12, 1, false),
            (12, M, M, false),
            (12, 0, 0, false),
            (12, 0, M - 1, false),
            (7, 1, 1, true),
            (6, 1, 1, false),
        ] {
            assert_eq!(valid(10, depth, 1, M, first, count), ok, "{depth} {first} {count}");
        }
        for dimension in [9, 10] {
            for (mip, levels) in [(4, 1), (M, 1), (3, 2), (1, 0), (1, M - 1)] {
                assert!(!valid(dimension, 12, mip, levels, 0, 1), "{dimension} {mip} {levels}");
            }
            let null = null_like_desc(&words(dimension, M, M, M, M)).unwrap();
            assert_eq!(null.ViewDimension.0 as u32, dimension);
        }
    }

    #[test]
    fn remake_batch_dedups_identical_tex_desc_srvs() {
        use std::cell::Cell;
        use std::sync::Arc;

        let owner = crate::texevents::Hosted::for_test(0);
        let mut batch = RemakeBatch::new(true, 10);
        let entries = &mut batch.cache.as_mut().unwrap().entries;
        let words = [28, 5, 5768, 0, 1, 4, 0, 2, 0, 0];
        let key = (17, words);
        let slots = [const { Cell::new(None) }; 64];
        let creates = Cell::new(0);
        let hits_before = BATCH_SRV_HITS.with(Cell::get);
        let mut write = |dst, key| {
            write_batch_srv(
                entries, key, &owner, cpu(dst), |i| Some(cpu(32 + i as usize)),
                || Some(key),
                || true,
                |made: &SrvKey, at| {
                    creates.set(creates.get() + 1);
                    slots[at.ptr].set(Some(*made));
                },
                |dst, src| {
                    assert!(src.ptr >= 32);
                    slots[dst.ptr].set(slots[src.ptr].get());
                },
            )
        };
        for i in 0..10 {
            assert!(write(i, key));
            assert_eq!(slots[i].get(), Some(key));
        }
        assert_eq!(creates.get(), 1);
        assert_eq!(BATCH_SRV_HITS.with(Cell::get) - hits_before, 9);
        slots[0].set(None);
        assert!(write(1, key));
        assert_eq!(slots[1].get(), Some(key));
        assert!(write(0, (18, words)));
        for i in 0..10 {
            let mut changed = words;
            changed[i] ^= 1;
            assert!(write(0, (17, changed)));
            assert_eq!(slots[0].get(), Some((17, changed)));
        }
        assert!(write(0, key));
        assert_eq!(slots[0].get(), Some(key));
        assert_eq!(creates.get(), 12);
        assert_eq!(Arc::strong_count(&owner), 13);
        drop(batch);
        assert_eq!(Arc::strong_count(&owner), 1);
        assert!(RemakeBatch::new(false, 10).cache.as_ref().unwrap().entries.is_empty());
        assert!(RemakeBatch::new(false, 1).cache.is_none());
    }

    #[test]
    fn batch_srv_refusal_and_scratch_failure_do_not_seed_the_cache() {
        let mut entries = crate::host::FastMap::default();
        let owner = crate::texevents::Hosted::for_test(0);
        let dst = cpu(1);
        let scratch = cpu(2);
        for (target, refused) in [(Some(scratch), true), (None, true), (None, false)] {
            let created = std::cell::Cell::new(None);
            let written = write_batch_srv(
                &mut entries, (17, [0; 10]), &owner, dst,
                |_| target,
                || (!refused).then_some(()),
                || true,
                |_: &(), at| created.set(Some(at)),
                |_, _| panic!("invalid scratch copy"),
            );
            assert_eq!(written, !refused);
            assert_eq!(created.get(), (!refused).then_some(dst));
            assert!(entries.is_empty());
        }
    }

    #[test]
    fn a_batch_srv_whose_texture_pages_in_writes_nothing_and_seeds_nothing() {
        use std::cell::Cell;
        let mut entries = crate::host::FastMap::default();
        let owner = crate::texevents::Hosted::for_test(0);
        let key = (17, [0; 10]);
        let (created, copied) = (Cell::new(0), Cell::new(0));
        let write = |entries: &mut crate::host::FastMap<SrvKey, CachedSrv>, resident: bool| {
            write_batch_srv(
                entries, key, &owner, cpu(1), |i| Some(cpu(32 + i as usize)),
                || Some(()),
                || resident,
                |_: &(), _| created.set(created.get() + 1),
                |_, _| copied.set(copied.get() + 1),
            )
        };
        assert!(!write(&mut entries, false));
        assert_eq!((created.get(), copied.get()), (0, 0));
        assert!(entries.is_empty());
        assert!(write(&mut entries, true));
        assert_eq!((created.get(), copied.get()), (1, 1));
        assert_eq!(entries.len(), 1);
        assert!(!write(&mut entries, false));
        assert_eq!((created.get(), copied.get()), (1, 1));
        assert!(write(&mut entries, true));
        assert_eq!((created.get(), copied.get()), (1, 2));
    }

    #[test]
    fn ended_slot_requires_matching_generation_and_both_readers() {
        assert_eq!(ended_slot_readers_finished(23, 22, [1, 2], 100), None);
        assert_eq!(ended_slot_readers_finished(22, 22, [4, 2], 3), Some(false));
        assert_eq!(ended_slot_readers_finished(22, 22, [2, 4], 3), Some(false));
        assert_eq!(ended_slot_readers_finished(22, 22, [2, 4], 4), Some(true));
    }

    #[test]
    fn remade_away_clears_the_view_reverse_index() {
        let index = Mutex::new(crate::host::FastMap::default());
        let key = (1 << 32) | 12;
        HostHeap::update_reverse_index(&index, 4, 0, key);
        assert_eq!(index.lock().unwrap()[&12].iter().copied().collect::<Vec<_>>(), [(4, key)]);
        HostHeap::update_reverse_index(&index, 4, key, REMADE_AWAY);
        assert!(index.lock().unwrap().is_empty());
    }

    #[test]
    fn slots_that_share_one_view_are_each_found_when_it_ends() {
        const SLOTS: u32 = 4096;
        let shared = (1 << 32) | 12;
        let other = (1 << 32) | 13;
        let index = Mutex::new(SlotsByEntry::default());
        for slot in 0..SLOTS {
            HostHeap::update_reverse_index(&index, slot, 0, shared);
            HostHeap::update_reverse_index(&index, slot, 0, shared);
        }
        for slot in (0..SLOTS).step_by(3) {
            HostHeap::update_reverse_index(&index, slot, shared, other);
        }
        let ended = |entry: u32| {
            let all = |found: &[(u32, u32, u32)]| {
                found.iter().map(|&(slot, i, generation)| (slot, u64::from(generation) << 32 | u64::from(i))).collect()
            };
            let mut found = HostHeap::take_ended_candidates(&index, Some(&[entry, entry]), all);
            found.sort_unstable();
            found
        };
        let (moved, stayed): (Vec<u32>, Vec<u32>) = (0..SLOTS).partition(|slot| slot % 3 == 0);
        assert_eq!(ended(12), stayed.iter().map(|&slot| (slot, shared)).collect::<Vec<_>>());
        assert_eq!(ended(13), moved.iter().map(|&slot| (slot, other)).collect::<Vec<_>>());
        for slot in 0..SLOTS {
            HostHeap::update_reverse_index(&index, slot, if slot % 3 == 0 { other } else { shared }, 0);
        }
        assert!(index.lock().unwrap().is_empty());
    }

    #[test]
    #[ignore = "requires a D3D12 adapter"]
    fn ended_slots_clear_with_newer_unrelated_submissions_in_flight() {
        use crate::queues::{COMPUTE, GRAPHICS};
        use std::sync::atomic::Ordering::Relaxed;

        let device = host().expect("D3D12 host");
        let old = HostHeap::new(false, 64).expect("old view heap");
        let new = HostHeap::new(false, 64).expect("new view heap");
        let first = device.new_list().expect("first list");
        let second = device.new_list().expect("second list");
        first.keep(&old.heap);
        second.keep(&new.heap);

        let entries = [u32::MAX - 1, u32::MAX];
        let (resource, _) = device.upload_buffer(crate::hostmem::Pool::Bind, 4096).expect("buffer");
        for (index, &entry) in entries.iter().enumerate() {
            let key = (1 << 32) | u64::from(entry);
            old.made[index].store(key, Relaxed);
            HostHeap::update_reverse_index(&old.by_table_entry, index as u32, 0, key);
            old.keep(index as u32, Some(resource.clone()));
        }
        let title_records = [0u64; 8];
        let base = title_records.as_ptr() as u64;
        old.stamp_readers(&[&first], GRAPHICS, 2);
        old.stamp_readers(&[&first], COMPUTE, 3);
        old.stamp_readers(&[&second], GRAPHICS, 4);
        new.stamp_readers(&[&second], GRAPHICS, 4);
        old.ended_through.store(5, Relaxed);
        assert_eq!(old.sweep_ended_heap(base, 32, 2, 6, |_, _| panic!("busy heap scanned its history")), (0, true));
        assert_eq!(old.ended_through.load(Relaxed), 5);
        assert!(old.keeps(0) && old.keeps(1));

        // A candidate previously kept by linger must be rejected if that
        // slot has been made again while the reader finished.
        let old_key = (1 << 32) | u64::from(entries[1]);
        old.deferred_ended.lock().unwrap().push((1, old_key));
        let new_generation = (2 << 32) | 10;
        old.made[1].store(new_generation, Relaxed);
        HostHeap::update_reverse_index(&old.by_table_entry, 1, old_key, new_generation);
        assert_eq!(old.sweep_ended_heap(base, 32, 3, 6, |after, upto| {
            assert_eq!((after, upto), (5, 6));
            Some(entries.to_vec())
        }), (1, false));
        assert_eq!(old.ended_through.load(Relaxed), 6);
        assert!(!old.keeps(0));
        assert!(old.keeps(1));
        assert_eq!(old.made[1].load(Relaxed), new_generation);
        assert_eq!(new.last_readers(), [4, 0]);
    }

    #[test]
    fn a_sampler_is_made_from_the_titles_words() {
        let words = [
            0x55,
            1,
            2,
            3,
            0.5f32.to_bits(),
            16,
            4,
            0.1f32.to_bits(),
            0.2f32.to_bits(),
            0.3f32.to_bits(),
            0.4f32.to_bits(),
            1.0f32.to_bits(),
            8.0f32.to_bits(),
        ];
        let d = sampler_desc(&words);
        assert_eq!((d.Filter.0, d.AddressU.0, d.AddressV.0, d.AddressW.0), (0x55, 1, 2, 3));
        assert_eq!((d.MipLODBias, d.MaxAnisotropy, d.ComparisonFunc.0), (0.5, 16, 4));
        assert_eq!((d.BorderColor, d.MinLOD, d.MaxLOD), ([0.1, 0.2, 0.3, 0.4], 1.0, 8.0));
    }

    #[test]
    #[ignore = "requires D3D12"]
    fn v2_desc_fast_host_heap_8thread_dynamic_and_mirror() {
        use std::sync::{Barrier, atomic::{AtomicBool, Ordering::AcqRel}};

        let gpu = host().expect("D3D12 adapter");
        let (buffer, _) = gpu.upload_buffer(crate::hostmem::Pool::Bind, 4096).expect("a host buffer");
        for fast in [false, true] {
            let _mode = v2_fast::DescFastOverride::new(fast);
            let heap = HostHeap::new(false, 64).expect("a shader-visible host heap");
            assert_eq!(heap.fast_pool.is_some(), fast);
            let live: Vec<_> = (0..heap.dynamic).map(|_| AtomicBool::new(false)).collect();
            let ready = Barrier::new(8);
            std::thread::scope(|scope| {
                for worker in 0..8 {
                    let (heap, live, buffer, ready) = (&heap, &live, &buffer, &ready);
                    scope.spawn(move || {
                        #[repr(align(32))]
                        struct Record([u32; 8]);
                        let mut record = Record([0; 8]);
                        let handle = (&raw mut record.0) as u64;
                        let view = super::super::test_write_mirror_record(handle);
                        ready.wait();
                        for iteration in 0..512 {
                            let n = if iteration % 2 == 0 { 1 } else { 64 };
                            let first = heap.dynamic(n).expect("room for all eight recording threads");
                            let rel = first.checked_sub(heap.dynamic_base).unwrap();
                            assert!(rel > 0 && rel + n <= heap.dynamic);
                            for slot in &live[rel as usize..(rel + n) as usize] {
                                assert!(!slot.swap(true, AcqRel), "a live range overlapped another");
                            }
                            assert_eq!(heap.mirror_by(worker, handle, By::Draw).as_ref(), Some(&view));
                            if iteration % 32 == 0 {
                                heap.raw_at(first, buffer, 0, 256);
                                assert!(heap.keeps(first));
                            }
                            for slot in &live[rel as usize..(rel + n) as usize] {
                                assert!(slot.swap(false, AcqRel));
                            }
                            heap.release(first, n);
                        }
                    });
                }
            });
            let fixed = if cfg!(feature = "diagnostics") && larp_shader::emit::loop_report() { 2 } else { 1 };
            let free = heap.fast_pool.as_ref().map_or_else(
                || heap.free.load(std::sync::atomic::Ordering::Relaxed),
                v2_fast::AtomicSlotPool::free,
            );
            assert_eq!(free, heap.dynamic - fixed);
            let first = heap.dynamic(1).unwrap();
            assert!(!heap.keeps(first));
            heap.raw_at(first, &buffer, 0, 256);
            assert!(heap.keeps(first));
            heap.release(first, 1);
            assert!(!heap.keeps(first));
        }
    }

    /// A view of an object shows it until it ends; one of an address only
    /// while the slot's resource is still the copy of what lies there.
    #[test]
    fn a_slot_shows_what_its_view_names_by_the_kind_of_the_view() {
        let shows = |view: &View, copied: Option<u64>, written: Option<u64>| {
            still_shows(view, |at| copied == Some(at), |at| written == Some(at))
        };
        // Views of objects: no address is asked about.
        let object = [View::Shader(0x10, None), View::Unordered(0x10, 0, None)];
        assert!(object.iter().all(|view| shows(view, None, None)));

        let constant = View::Constant(0x9000, 256);
        assert!(shows(&constant, Some(0x9000), None));
        assert!(!shows(&constant, None, Some(0x9000)));

        // A texture placed at an address above 4 GiB: the host texture written there.
        let mut desc = [0; 16];
        (desc[10], desc[11]) = (0x9000, 0x2);
        let mut resource = [0; 14];
        resource[0] = 3;
        let texture = View::placed(false, resource, desc);
        assert!(shows(&texture, None, Some(0x2_0000_9000)));
        assert!(!shows(&texture, Some(0x2_0000_9000), None));
    }

    /// The pass that lets go of a replaced alias pool's resources makes no
    /// slot of a record that names a title texture: only buffer views, which
    /// a pass that is no draw leaves null, go on to the making.
    #[test]
    fn a_view_of_a_title_texture_is_told_from_one_of_buffer_memory() {
        let (mut texture, mut buffer) = ([0; 14], [0; 14]);
        (texture[0], buffer[0]) = (3, 1);
        let of_textures = [
            View::Shader(0x10, None),
            View::Unordered(0x10, 0, None),
            View::placed(false, texture, [0; 16]),
            View::placed(true, texture, [0; 16]),
        ];
        assert!(of_textures.iter().all(names_title_texture));
        let others = [
            View::Constant(0x9000, 256),
            View::placed(false, buffer, [0; 16]),
            View::placed(true, buffer, [0; 16]),
            View::Sampler([0; 13]),
            View::ConsoleSampler([0; 27]),
        ];
        assert!(!others.iter().any(names_title_texture));
        // What is left to the making is left for a draw.
        assert!(others[..3].iter().all(View::is_buffer));
    }

    #[test]
    fn plane_views_are_carved_from_the_end_of_the_single_slots() {
        assert_eq!(split_singles(false), (SINGLES, None));
        let (handed_out, ring) = split_singles(true);
        let ring = ring.expect("a ring of plane views");
        assert_eq!(handed_out + crate::host::PLANE_VIEWS, SINGLES);
        assert!(ring >= handed_out, "the ring starts past every slot the allocator hands out");
        assert!(ring + crate::host::PLANE_VIEWS <= SINGLES, "the ring ends before the staged views");
    }

    #[test]
    fn a_view_heap_with_plane_views_never_hands_one_out() {
        if host().is_none() {
            eprintln!("skip: no D3D12 adapter available");
            return;
        }
        let heap = crate::perf_flags::with_forced(crate::perf_flags::PLANE_MAIN_HEAP, true, || {
            HostHeap::new(false, 64)
        })
        .expect("a host view heap");
        let (ring_cpu, ring_gpu) = heap.plane_ring().expect("plane views in the heap").handles();
        let planes = ((ring_cpu - heap.cpu(0).ptr) / heap.step as usize) as u32;
        assert_eq!(planes, heap.dynamic_base + SINGLES - crate::host::PLANE_VIEWS);
        assert_eq!(heap.dynamic + crate::host::PLANE_VIEWS, SINGLES);
        let size = unsafe { heap.heap.GetDesc() }.NumDescriptors;
        assert!(planes > title_end(size), "past the title's slots and their null");
        assert_eq!(planes + crate::host::PLANE_VIEWS, heap.dynamic_base + SINGLES, "ends right before staged_base = dynamic_base + SINGLES");
        assert_eq!((ring_cpu, ring_gpu), (heap.cpu(planes).ptr, heap.gpu_handle(planes).ptr));
        let (mut n, mut taken) = (4096u32, 0u32);
        while n > 0 {
            match heap.dynamic(n) {
                Some(first) => {
                    assert!(
                        first >= heap.dynamic_base && first + n <= planes,
                        "slots {first}..{} reach the planes at {planes}",
                        first + n
                    );
                    taken += n;
                }
                None => n /= 2,
            }
        }
        assert!(
            (1..=2).contains(&(heap.dynamic - taken)),
            "every slot but the fixed ones was handed out: {taken}"
        );
    }

    /// Typed buffer views of integer formats are marked in the table of
    /// strides; float, normalized, raw and structured ones are not, and the
    /// mark leaves the stride as it was.
    #[test]
    fn integer_typed_buffer_views_are_marked_in_the_table_of_strides() {
        use larp_shader::emit::{VIEW_CONSTANT, VIEW_INTEGER, VIEW_SIGNED, VIEW_STRIDE_BITS};
        // Format, dimension (buffer), first element, count, stride, counter, flags.
        let uav = |format, stride, flags| View::unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
        let srv = |format| View::shader(0, Some([format, 1, 0x1688, 0, 0, 0, 64, 0, 0, 0]));
        let tex_srv = View::shader(0, Some([28, 4, 0x1688, 0, 0, 0, 0, 0, 0, 0]));
        assert_eq!(view_kind(&uav(12, 0, 0)), VIEW_INTEGER, "R16G16B16A16_UINT");
        assert_eq!(view_kind(&uav(57, 0, 0)), VIEW_INTEGER, "R16_UINT");
        assert_eq!(view_kind(&uav(59, 0, 0)), VIEW_INTEGER | VIEW_SIGNED, "R16_SINT");
        assert_eq!(view_kind(&uav(10, 0, 0)), 0, "R16G16B16A16_FLOAT");
        assert_eq!(view_kind(&uav(58, 0, 0)), 0, "R16_SNORM");
        assert_eq!(view_kind(&uav(39, 0, 1)), 0, "raw");
        assert_eq!(view_kind(&uav(0, 16, 0)), 0, "structured");
        assert_eq!(view_kind(&View::Constant(0, 256)), 0, "constant stays 0 for 30-bit t255 ABI");
        assert_eq!(view_stride(&View::Constant(0, 256)), None, "constant has no element stride");
        assert_eq!(view_kind(&tex_srv), 0, "texture SRV stays 0");
        assert_eq!(view_stride(&tex_srv), None, "texture SRV has no stride");
        assert_eq!(view_stride(&uav(12, 0, 0)), Some(8));
        assert_eq!(view_kind(&srv(12)), VIEW_INTEGER, "an SRV of R16G16B16A16_UINT");
        assert_eq!(view_stride(&srv(12)), Some(8));
        // What a shader reads of the stride.
        let word = view_stride(&uav(59, 0, 0)).unwrap_or(0) | view_kind(&uav(59, 0, 0));
        assert_eq!(word & VIEW_STRIDE_BITS, 2, "R16_SINT's stride under the marks");
        assert_eq!(VIEW_STRIDE_BITS & (VIEW_INTEGER | VIEW_SIGNED | VIEW_CONSTANT), 0);
    }

    /// A null unordered buffer view is of the kind the view it stands for
    /// would have been made: raw for a raw or structured view (made raw on
    /// the host, and read through raw handles), typed for a typed one. A
    /// typed null under a raw handle is what GPU-based validation reports
    /// as "UAV Dimension Expected: RawBuffer, In Descriptor: TypedBuffer".
    #[test]
    fn a_null_unordered_buffer_view_is_raw_where_its_view_is() {
        // Format, dimension (buffer), first element, count, stride, counter, flags.
        let uav = |format, stride, flags| View::unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
        let placed = |format, stride, flags| {
            let mut d = [0u32; 16];
            d[..10].copy_from_slice(&[format, 1, 0, 0, 64, stride, 0, 0, flags, 0]);
            let mut resource = [0u32; 14];
            resource[0] = 1;
            View::placed(true, resource, d)
        };
        let is_raw = |d: D3D12_UNORDERED_ACCESS_VIEW_DESC| {
            assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_BUFFER);
            // SAFETY: a buffer view's union member.
            let b = unsafe { d.Anonymous.Buffer };
            let raw = b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
            if raw {
                assert_eq!(d.Format, DXGI_FORMAT_R32_TYPELESS, "a raw view is R32_TYPELESS");
                assert!(b.NumElements > 0);
            } else {
                assert_ne!(d.Format, DXGI_FORMAT_UNKNOWN, "a typed view has a format");
            }
            raw
        };
        assert!(is_raw(null_uav_buffer_desc(&uav(39, 0, 1))), "raw (R32_TYPELESS, RAW)");
        assert!(is_raw(null_uav_buffer_desc(&uav(0, 16, 0))), "structured");
        assert!(is_raw(null_uav_buffer_desc(&placed(39, 0, 1))), "placed raw");
        assert!(is_raw(null_uav_buffer_desc(&placed(0, 8, 0))), "placed structured");
        assert!(!is_raw(null_uav_buffer_desc(&uav(42, 0, 0))), "typed R32_UINT");
        assert!(!is_raw(null_uav_buffer_desc(&uav(2, 0, 0))), "typed R32G32B32A32_FLOAT");
        // The slot's null kind tells raw and typed apart, so a slot holding
        // one is made again when the title writes the other there.
        assert_ne!(null_kind_for(&uav(39, 0, 1)), null_kind_for(&uav(42, 0, 0)));
        assert_eq!(null_kind_for(&uav(0, 16, 0)), null_kind_for(&uav(39, 0, 1)));
        assert_eq!(null_kind_for(&uav(12, 0, 0)), null_kind_for(&uav(42, 0, 0)));
        // A view with no description (`View::Unordered(.., None)` over a
        // buffer) is taken as raw, its null and its slot's null kind both.
        let bare = View::Unordered(0, 0, None);
        assert!(is_raw(null_uav_buffer_desc(&bare)), "no description");
        assert_eq!(null_kind_buf_uav(&bare), NULL_KIND_BUF_UAV_RAW);
        assert_eq!(null_kind_buf_uav(&uav(39, 0, 1)), NULL_KIND_BUF_UAV_RAW);
        assert_eq!(null_kind_buf_uav(&uav(42, 0, 0)), NULL_KIND_BUF_UAV);
    }

    /// An unordered view of the title's: format, dimension, then zeros (a
    /// typed buffer view, or a texture view of mip 0).
    fn unordered(format: u32, dimension: u32) -> View {
        View::unordered(0, 0, Some([format, dimension, 0, 0, 0, 0, 0, 0, 0, 0]))
    }

    /// The null unordered view standing for `view`, as `null_for` makes it.
    fn null_unordered(view: &View) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
        let (buffer, dimension) = match view {
            View::Unordered(_, _, desc) => (desc.as_ref().is_some_and(|d| d[1] == 1), desc.as_ref().map(|d| d[1])),
            View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
            _ => panic!("not an unordered view"),
        };
        if buffer { null_uav_buffer_desc(view) } else { null_uav_desc(dimension, unordered_format(view)) }
    }

    /// An unordered view's description as dwords, without the last, which
    /// no member of its union reaches.
    fn words(desc: &D3D12_UNORDERED_ACCESS_VIEW_DESC) -> [u32; 9] {
        let mut words = [0; 9];
        words.copy_from_slice(&view_words(desc)[..9]);
        words
    }

    /// The raw null unordered buffer view: R32_TYPELESS, a buffer, one
    /// element, raw.
    const RAW_NULL: [u32; 9] = [39, 1, 0, 0, 1, 0, 0, 0, 1];

    /// The channel class of each view format: float for the float,
    /// normalized, depth and typeless ones, unsigned and signed for the
    /// integer ones, none for no format and for the formats no unordered
    /// view has (block-compressed, video, numbers that are no format).
    #[test]
    fn a_view_format_has_the_channel_class_shaders_take_it_in() {
        use Channels::{Float, Signed, Unsigned};
        use larp_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        let all = |formats: &[u32], class| {
            for &f in formats {
                assert_eq!(channels(f), class, "format {f}");
            }
        };
        // FLOAT: R32G32B32A32, R32G32B32, R16G16B16A16, R32G32, R11G11B10,
        // R16G16, R32, R16, R9G9B9E5, the console's 10-bit float colours.
        all(&[2, 6, 10, 16, 26, 34, 41, 54, 67, 116, 117], Some(Float));
        // UNORM: R16G16B16A16, R10G10B10A2, R8G8B8A8, R16G16, R8G8, R16, R8,
        // A8, B5G6R5, B5G5R5A1, B8G8R8A8, B8G8R8X8, B4G4R4A4.
        all(&[11, 24, 28, 35, 49, 56, 61, 65, 85, 86, 87, 88, 115], Some(Float));
        // SNORM, then sRGB.
        all(&[13, 31, 37, 51, 58, 63], Some(Float));
        all(&[29, 91, 93], Some(Float));
        // UINT, then SINT.
        all(&[3, 7, 12, 17, 25, 30, 36, 42, 50, 57, 62], Some(Unsigned));
        all(&[4, 8, 14, 18, 32, 38, 43, 52, 59, 64], Some(Signed));
        // Depth, as the colour a shader reads it as (D32_FLOAT_S8X24_UINT,
        // R32_FLOAT_X8X24, D32_FLOAT, D24_UNORM_S8_UINT, R24_UNORM_X8,
        // D16_UNORM, the console's D16_UNORM_S8_UINT and R16_UNORM_X8);
        // the stencil planes (X32_G8X24_UINT, X24_G8_UINT, the console's
        // X16_G8_UINT).
        all(&[20, 21, 40, 45, 46, 55, 118, 119], Some(Float));
        all(&[22, 47, 120], Some(Unsigned));
        // Typeless: read as floats.
        all(&[1, 5, 9, 15, 19, 23, 27, 33, 39, 44, 48, 53, 60, 90, 92], Some(Float));
        // None, R1, the packed 4:2:2 pair, block-compressed (BC1 to BC5,
        // BC6H, BC7), video, and numbers past the formats.
        all(&[0, 66, 68, 69], None);
        all(&(70..=84).chain(94..=114).chain(121..=300).collect::<Vec<_>>(), None);
        // The integer formats are those the table of strides marks, but for
        // the stencil planes, which no buffer view has.
        for f in (0..=255).filter(|f| ![22, 47, 120].contains(f)) {
            let marks = match channels(f) {
                Some(Unsigned) => VIEW_INTEGER,
                Some(Signed) => VIEW_INTEGER | VIEW_SIGNED,
                _ => 0,
            };
            assert_eq!(view_kind(&unordered(f, 1)), marks, "format {f}");
        }
    }

    /// The null standing for an unordered view has the dimension of the
    /// view and channels of its format's class, for a typed buffer view and
    /// for a texture view of every dimension (1D, 1D array, 2D, 2D array,
    /// 3D): float where the view's are float or normalized, unsigned where
    /// they are integers. Nothing else of the description moves with the
    /// format.
    #[test]
    fn a_null_unordered_view_has_the_dimension_and_channel_class_of_its_view() {
        // The description's words past the format, by dimension: a typed
        // buffer of no elements; one slice of an array; every slice of a 3D
        // texture.
        let rest = |dimension: u32| -> [u32; 8] {
            match dimension {
                3 | 5 => [dimension, 0, 0, 1, 0, 0, 0, 0],
                8 => [dimension, 0, 0, u32::MAX, 0, 0, 0, 0],
                _ => [dimension, 0, 0, 0, 0, 0, 0, 0],
            }
        };
        for dimension in [1, 2, 3, 4, 5, 8] {
            // R16G16B16A16_FLOAT, R11G11B10_FLOAT, R8G8B8A8_UNORM, sRGB,
            // R16_SNORM, B5G5R5A1_UNORM, D32_FLOAT, R32_TYPELESS (not raw),
            // R8G8B8A8_TYPELESS: R32_FLOAT. R32_UINT, R16G16B16A16_UINT,
            // R8_UINT, a stencil plane, and the signed R32_SINT and
            // R16G16B16A16_SINT (no handle is signed): R32_UINT.
            let float = [10, 26, 28, 29, 58, 86, 40, 39, 27].map(|f| (f, DXGI_FORMAT_R32_FLOAT));
            let unsigned = [42, 12, 62, 47, 43, 14].map(|f| (f, DXGI_FORMAT_R32_UINT));
            for (format, null) in float.into_iter().chain(unsigned) {
                let desc = null_unordered(&unordered(format, dimension));
                assert_eq!(desc.Format, null, "format {format}, dimension {dimension}");
                assert_eq!(words(&desc)[1..], rest(dimension), "format {format}, dimension {dimension}");
            }
        }
        // A view the title placed: its description's format, or the
        // resource description's where it names none.
        let placed = |resource_dimension: u32, resource_format: u32, format: u32, dimension: u32| {
            let mut resource = [0u32; 14];
            (resource[0], resource[8]) = (resource_dimension, resource_format);
            let mut desc = [0u32; 16];
            (desc[0], desc[1]) = (format, dimension);
            View::placed(true, resource, desc)
        };
        // (Resource dimensions: 1 a buffer, 3 a 2D texture, 4 a 3D one.)
        let (float, unsigned) = (DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT);
        assert_eq!(null_unordered(&placed(3, 10, 0, 4)).Format, float, "the resource's R16G16B16A16_FLOAT");
        assert_eq!(null_unordered(&placed(3, 10, 42, 4)).Format, unsigned, "the view's R32_UINT");
        assert_eq!(null_unordered(&placed(4, 42, 10, 8)).Format, float, "the view's R16G16B16A16_FLOAT");
        assert_eq!(null_unordered(&placed(4, 42, 10, 8)).ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
        assert_eq!(null_unordered(&placed(1, 0, 2, 1)).Format, float, "a typed buffer view, R32G32B32A32_FLOAT");
        assert_eq!(null_unordered(&placed(1, 0, 2, 1)).ViewDimension, D3D12_UAV_DIMENSION_BUFFER);
    }

    /// Where the title's view names no format, or one of no known class,
    /// the null is the one made before the class was looked at: R32_UINT in
    /// the view's dimension, 2D if it names none, and a raw buffer view for
    /// a buffer view with no description.
    #[test]
    fn a_null_unordered_view_of_no_known_channel_class_is_unsigned_as_before() {
        const R32_UINT: u32 = 42;
        // No description: of a texture, of a buffer.
        assert_eq!(unordered_format(&View::Unordered(0, 0, None)), None);
        assert_eq!(words(&null_uav_desc(None, None)), [R32_UINT, 4, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(words(&null_uav_buffer_desc(&View::Unordered(0, 0, None))), RAW_NULL);
        // A description that names no format, in every dimension.
        assert_eq!(words(&null_unordered(&unordered(0, 2))), [R32_UINT, 2, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(words(&null_unordered(&unordered(0, 3))), [R32_UINT, 3, 0, 0, 1, 0, 0, 0, 0]);
        assert_eq!(words(&null_unordered(&unordered(0, 4))), [R32_UINT, 4, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(words(&null_unordered(&unordered(0, 5))), [R32_UINT, 5, 0, 0, 1, 0, 0, 0, 0]);
        assert_eq!(words(&null_unordered(&unordered(0, 8))), [R32_UINT, 8, 0, 0, u32::MAX, 0, 0, 0, 0]);
        // A dimension that is none of a texture's: 2D.
        assert_eq!(words(&null_unordered(&unordered(0, 0))), [R32_UINT, 4, 0, 0, 0, 0, 0, 0, 0]);
        // Block-compressed (BC1, BC3, BC6H, BC7), video (NV12) and numbers
        // that are no format: no class, the unsigned null.
        for format in [71, 77, 95, 98, 103, 200, u32::MAX] {
            for dimension in [1, 2, 3, 4, 5, 8] {
                let desc = null_unordered(&unordered(format, dimension));
                assert_eq!(desc.Format, DXGI_FORMAT_R32_UINT, "format {format}, dimension {dimension}");
            }
            assert_eq!(null_kind_buf_uav(&unordered(format, 1)), NULL_KIND_BUF_UAV, "format {format}");
        }
        // Raw and structured buffer views: raw, whatever is looked at.
        let raw = View::unordered(0, 0, Some([39, 1, 0, 0, 64, 0, 0, 0, 1, 0]));
        let structured = View::unordered(0, 0, Some([0, 1, 0, 0, 64, 16, 0, 0, 0, 0]));
        assert_eq!(words(&null_unordered(&raw)), RAW_NULL);
        assert_eq!(words(&null_unordered(&structured)), RAW_NULL);
    }

    /// No null description is in the title's own format: the host refuses a
    /// null view in a typeless, depth, sRGB or block-compressed format, or
    /// one it cannot store, and removes the device. Whatever number the
    /// title's description holds, in whatever dimension, the null is in
    /// R32_FLOAT or R32_UINT, or raw in R32_TYPELESS.
    #[test]
    fn a_null_unordered_view_is_in_no_format_the_host_refuses() {
        for format in (0..=300).chain([u32::MAX]) {
            for dimension in 0..=12 {
                let desc = null_unordered(&unordered(format, dimension));
                // (A buffer view that names no format is no typed one.)
                let raw = dimension == 1 && words(&desc) == RAW_NULL;
                assert!(
                    raw || matches!(desc.Format, DXGI_FORMAT_R32_FLOAT | DXGI_FORMAT_R32_UINT),
                    "format {format}, dimension {dimension}: {:?}",
                    desc.Format
                );
            }
            for (stride, flags) in [(0, 1), (16, 0), (16, 1)] {
                let view = View::unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
                assert_eq!(words(&null_unordered(&view)), RAW_NULL, "format {format}");
            }
        }
    }

    /// The slot's null kind tells the nulls apart: every kind has a code of
    /// its own, and a typed buffer view of float channels has another than
    /// one of integers, so a slot that holds the null of one is made again
    /// when the title writes the other there. The kind is the null's.
    #[test]
    fn null_kinds_are_distinct_and_tell_float_channels_from_unsigned() {
        let kinds = [
            NULL_KIND_OTHER,
            NULL_KIND_CBV,
            NULL_KIND_BUF_SRV,
            NULL_KIND_BUF_UAV,
            NULL_KIND_DEFAULT_SRV,
            NULL_KIND_BUF_UAV_RAW,
            NULL_KIND_BUF_UAV_FLOAT,
        ];
        for (i, a) in kinds.iter().enumerate() {
            assert!(kinds[i + 1..].iter().all(|b| a != b), "kind {a} twice");
        }
        // R16G16B16A16_FLOAT, R8G8B8A8_UNORM; R16G16B16A16_UINT, R32_SINT;
        // raw.
        let raw = View::unordered(0, 0, Some([39, 1, 0, 0, 64, 0, 0, 0, 1, 0]));
        assert_eq!(null_kind_for(&unordered(10, 1)), NULL_KIND_BUF_UAV_FLOAT);
        assert_eq!(null_kind_for(&unordered(28, 1)), NULL_KIND_BUF_UAV_FLOAT);
        assert_eq!(null_kind_for(&unordered(12, 1)), NULL_KIND_BUF_UAV);
        assert_eq!(null_kind_for(&unordered(43, 1)), NULL_KIND_BUF_UAV);
        assert_eq!(null_kind_for(&raw), NULL_KIND_BUF_UAV_RAW);
        // A placed view's likewise.
        let mut resource = [0u32; 14];
        resource[0] = 1;
        let placed = |format: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1]) = (format, 1);
            View::placed(true, resource, desc)
        };
        assert_eq!(null_kind_for(&placed(10)), NULL_KIND_BUF_UAV_FLOAT);
        assert_eq!(null_kind_for(&placed(12)), NULL_KIND_BUF_UAV);
        // Every buffer view's kind names the null made for it.
        for format in 0..=300 {
            for (stride, flags) in [(0, 0), (0, 1), (16, 0)] {
                let view = View::unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
                let desc = null_uav_buffer_desc(&view);
                let kind = match desc.Format {
                    DXGI_FORMAT_R32_TYPELESS => NULL_KIND_BUF_UAV_RAW,
                    DXGI_FORMAT_R32_FLOAT => NULL_KIND_BUF_UAV_FLOAT,
                    _ => NULL_KIND_BUF_UAV,
                };
                assert_eq!(null_kind_for(&view), kind, "format {format}, stride {stride}, flags {flags}");
            }
        }
        // A texture view's null is made at every making: no kind is kept.
        assert_eq!(null_kind_for(&unordered(10, 4)), NULL_KIND_OTHER);
    }

    /// GPU-based validation, #819: "UAV resource format channel class
    /// differs from that expected by shader: Component Type Expected:
    /// FLOAT/UNORM/SNORM, Component Type In Descriptor: UINT". Translated
    /// shaders store to float and normalized views through float handles;
    /// the null under one was R32_UINT, for a typed buffer view and for a
    /// texture view of any dimension.
    #[test]
    fn gbv_uav_channel_class_float_expected_uint_in_descriptor() {
        let class = |view: &View| channels(null_unordered(view).Format.0 as u32);
        // A typed buffer view (R32G32B32A32_FLOAT, R16G16B16A16_FLOAT,
        // R32_FLOAT), as the title's own null buffer view where a pass
        // binds nothing.
        for format in [2, 10, 41] {
            assert_eq!(class(&unordered(format, 1)), Some(Channels::Float), "format {format}");
        }
        // 2D targets a dispatch writes (R16G16B16A16_FLOAT, R11G11B10_FLOAT,
        // R8G8B8A8_UNORM, and B5G5R5A1_UNORM, which a host that cannot
        // store it leaves null), their arrays, and a 3D one (the wind
        // field).
        for format in [10, 26, 28, 86] {
            for dimension in [4, 5, 8] {
                assert_eq!(class(&unordered(format, dimension)), Some(Channels::Float), "format {format}");
            }
        }
        // A depth texture's unordered view is its colour twin's, of floats
        // (`twin_uav`): the null too.
        assert_eq!(class(&unordered(40, 4)), Some(Channels::Float));
    }

    /// GPU-based validation's other pair, "Component Type Expected: UINT,
    /// Component Type In Descriptor: SINT" (or FLOAT), is not made in its
    /// place: the integer handles of translated shaders (atomics, halves)
    /// are unsigned, and the null of an integer view, signed or not, stays
    /// unsigned.
    #[test]
    fn gbv_uav_channel_class_uint_expected_meets_an_unsigned_null() {
        // R32_UINT and R32G32_UINT (atomics), R16G16B16A16_UINT and R16_UINT
        // (halves), then the signed R32_SINT and R16G16B16A16_SINT.
        for format in [42, 17, 12, 57, 43, 14] {
            for dimension in [1, 2, 3, 4, 5, 8] {
                let desc = null_unordered(&unordered(format, dimension));
                assert_eq!(channels(desc.Format.0 as u32), Some(Channels::Unsigned), "format {format}");
            }
        }
    }

    /// GPU-based validation, #819: "SRV resource format channel class
    /// differs ... Component Type Expected: FLOAT/UNORM/SNORM, Component
    /// Type In Descriptor: UINT" names no null view. A null shader view is
    /// a texture view of normalized channels in the title's dimension, or a
    /// raw buffer view, whatever the title's format: none has integer
    /// channels.
    #[test]
    fn gbv_srv_channel_class_uint_in_descriptor_is_no_null_view() {
        let float = |desc: D3D12_SHADER_RESOURCE_VIEW_DESC| channels(desc.Format.0 as u32) == Some(Channels::Float);
        assert!(float(null_view_desc()));
        // R8G8B8A8_UNORM, R32_UINT, R16G16B16A16_SINT, R8_UINT, none, BC7.
        for format in [28, 42, 14, 62, 0, 98] {
            // Texture1D to a cube's array.
            for dimension in 2..=10 {
                let desc = null_like_desc(&[format, dimension, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap();
                assert!(float(desc), "format {format}, dimension {dimension}");
                assert_eq!(desc.ViewDimension.0 as u32, dimension);
            }
            // No dimension, a buffer, a structure: the 2D null of `null_view`.
            for dimension in [0, 1, 11] {
                assert!(null_like_desc(&[format, dimension, 0, 0, 0, 0, 0, 0, 0, 0]).is_none());
            }
        }
        // (The buffer view is raw: validation takes it as of another
        // dimension than a typed handle's, not as of another class.)
        let buffer = null_buffer_view_desc();
        assert_eq!(buffer.Format, DXGI_FORMAT_R32_TYPELESS);
        // SAFETY: a buffer view's union member.
        assert_ne!(unsafe { buffer.Anonymous.Buffer }.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0, 0);
    }

    /// The host takes every null view the layer makes: with the debug layer
    /// on it says nothing of any, for every format number and dimension a
    /// title's description may hold, and the device stays.
    #[test]
    #[ignore = "requires D3D12 with the debug layer (Graphics Tools)"]
    fn the_host_takes_every_null_view_description() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::core::Interface;
        // SAFETY: plain D3D12 calls on objects made here; slot 0 of the heap.
        unsafe {
            let mut debug: Option<ID3D12Debug> = None;
            D3D12GetDebugInterface(&mut debug).expect("the debug layer");
            debug.expect("the debug layer").EnableDebugLayer();
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).expect("a device");
            let device = device.expect("a device");
            let queue: ID3D12InfoQueue = device.cast().expect("the debug layer's messages");
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .expect("a view heap");
            let at = heap.GetCPUDescriptorHandleForHeapStart();
            let said = |what: std::fmt::Arguments| {
                let n = queue.GetNumStoredMessages();
                assert!(n == 0 && device.GetDeviceRemovedReason().is_ok(), "{what}: {n} messages");
            };
            queue.ClearStoredMessages();
            let shader = |desc: &D3D12_SHADER_RESOURCE_VIEW_DESC| {
                device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(desc), at)
            };
            shader(&null_view_desc());
            shader(&null_buffer_view_desc());
            said(format_args!("the null views of no description"));
            for format in (0..=300).chain([u32::MAX]) {
                for dimension in 0..=12 {
                    let desc = null_unordered(&unordered(format, dimension));
                    device.CreateUnorderedAccessView(None::<&ID3D12Resource>, None::<&ID3D12Resource>, Some(&desc), at);
                    said(format_args!("the null of an unordered view, format {format}, dimension {dimension}"));
                    if let Some(desc) = null_like_desc(&[format, dimension, 0, 0, 0, 0, 0, 0, 0, 0]) {
                        shader(&desc);
                        said(format_args!("the null of a shader view, format {format}, dimension {dimension}"));
                    }
                }
                for (stride, flags) in [(0, 1), (16, 0)] {
                    let view = View::unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
                    let desc = null_unordered(&view);
                    device.CreateUnorderedAccessView(None::<&ID3D12Resource>, None::<&ID3D12Resource>, Some(&desc), at);
                    said(format_args!("the null of an untyped unordered buffer view, format {format}"));
                }
            }
        }
    }

    #[test]
    fn copy_memo_defaults_off_and_honors_enable_values() {
        assert!(!parse_copy_memo(None));
        assert!(!parse_copy_memo(Some("")));
        assert!(!parse_copy_memo(Some("0")));
        assert!(!parse_copy_memo(Some("off")));
        assert!(!parse_copy_memo(Some("FALSE")));
        assert!(!parse_copy_memo(Some(" no ")));
        assert!(!parse_copy_memo(Some("invalid")));

        assert!(parse_copy_memo(Some("1")));
        assert!(parse_copy_memo(Some("on")));
        assert!(parse_copy_memo(Some("TRUE")));
        assert!(parse_copy_memo(Some(" yes ")));
    }

    #[test]
    fn copy_memo_weak_does_not_pin_strong_count_and_falls_back_after_eviction() {
        use std::sync::Arc;

        let mut memo: CopyMemo<u64> = CopyMemo::default();
        let owner = Arc::new(42u64);
        assert_eq!(Arc::strong_count(&owner), 1);

        let mut misses = 0u32;
        let mut hits = 0u32;

        // First lookup caches Weak<u64>; once the caller drops its Arc, strong_count stays 1.
        {
            let v1 = memo
                .get_or_insert_with(0x1000, 1, 10, 0xA000, 64, || 1, || 10, |_| hits += 1, |_, _| {
                    misses += 1;
                    Some(owner.clone())
                })
                .expect("cached entry");
            assert_eq!(*v1, 42);
            assert_eq!(Arc::strong_count(&owner), 2);
        }
        assert_eq!(Arc::strong_count(&owner), 1, "CopyMemo must not pin Arc strong_count above 1");
        assert_eq!((misses, hits), (1, 0));

        // Hit upgrades Weak<u64>, runs on_hit, and again leaves strong_count == 1 after drop.
        {
            let v2 = memo
                .get_or_insert_with(0x1000, 1, 10, 0xA000, 64, || 1, || 10, |_| hits += 1, |_, _| {
                    misses += 1;
                    Some(Arc::new(999))
                })
                .expect("cache hit");
            assert_eq!(*v2, 42);
            assert!(Arc::ptr_eq(&v2, &owner));
        }
        assert_eq!(Arc::strong_count(&owner), 1, "CopyMemo hit must leave Arc strong_count at 1");
        assert_eq!((misses, hits), (1, 1));

        // Evict the backing Arc (simulating shadow.rs reclaiming an idle window on another thread).
        drop(owner);

        // Lookup sees dead Weak, clears the stale slot, and falls back to fresh lookup.
        let replacement = Arc::new(99u64);
        {
            let v3 = memo
                .get_or_insert_with(0x1000, 1, 10, 0xA000, 64, || 1, || 10, |_| hits += 1, |_, _| {
                    misses += 1;
                    Some(replacement.clone())
                })
                .expect("fallback after eviction");
            assert_eq!(*v3, 99);
            assert!(Arc::ptr_eq(&v3, &replacement));
        }
        assert_eq!(Arc::strong_count(&replacement), 1);
        assert_eq!((misses, hits), (2, 1));
        assert_eq!(memo.filled, 1);

        // If replacement is evicted and lookup returns None, the dead slot stays cleared.
        drop(replacement);
        let gone = memo.get_or_insert_with(0x1000, 1, 10, 0xA000, 64, || 1, || 10, |_| hits += 1, |_, _| {
            misses += 1;
            None
        });
        assert!(gone.is_none());
        assert_eq!(memo.filled, 0);
        assert_eq!((misses, hits), (3, 1));
    }

    #[test]
    fn copy_memo_invalidates_on_list_seq_frame_clear_and_nested_scope() {
        use std::sync::Arc;

        let mut memo: CopyMemo<u64> = CopyMemo::default();
        let a = Arc::new(10u64);
        let b = Arc::new(20u64);
        let c = Arc::new(30u64);
        let d = Arc::new(40u64);
        let mut misses = 0u32;
        let mut hits = 0u32;

        let v1 = memo.get_or_insert_with(0x1000, 1, 10, 0xA000, 64, || 1, || 10, |_| hits += 1, |_, _| {
            misses += 1;
            Some(a.clone())
        });
        assert_eq!(v1.as_deref(), Some(&10));

        // None is never cached.
        let none = memo.get_or_insert_with(0x1000, 1, 10, 0xB000, 64, || 1, || 10, |_| hits += 1, |_, _| {
            misses += 1;
            None
        });
        assert!(none.is_none());

        // Stage seq change invalidates cache.
        let v2 = memo.get_or_insert_with(0x1000, 2, 10, 0xA000, 64, || 2, || 10, |_| hits += 1, |_, _| {
            misses += 1;
            Some(b.clone())
        });
        assert_eq!(v2.as_deref(), Some(&20));

        // Frame change invalidates cache.
        let v3 = memo.get_or_insert_with(0x1000, 2, 11, 0xA000, 64, || 2, || 11, |_| hits += 1, |_, _| {
            misses += 1;
            Some(c.clone())
        });
        assert_eq!(v3.as_deref(), Some(&30));

        // Switching list invalidates cache.
        let v4 = memo.get_or_insert_with(0x2000, 2, 11, 0xA000, 64, || 2, || 11, |_| hits += 1, |_, _| {
            misses += 1;
            Some(d.clone())
        });
        assert_eq!(v4.as_deref(), Some(&40));
        assert_eq!((misses, hits), (5, 0));

        // Targeted clear_for ignores other lists and clears the matching list.
        memo.clear_for(0x1000);
        assert_eq!(memo.filled, 1);
        memo.clear_for(0x2000);
        assert_eq!(memo.filled, 0);

        // Disabled memo_scope_with must not touch MEMO_LIST TLS.
        assert_eq!(MEMO_LIST.get(), 0);
        {
            let _off = memo_scope_with(0x9999, false);
            assert_eq!(MEMO_LIST.get(), 0);
        }
        assert_eq!(MEMO_LIST.get(), 0);

        // Nested enabled MemoScope restores previous list id on drop.
        {
            let _outer = memo_scope_with(0x1111, true);
            assert_eq!(MEMO_LIST.get(), 0x1111);
            {
                let _inner = memo_scope_with(0x2222, true);
                assert_eq!(MEMO_LIST.get(), 0x2222);
            }
            assert_eq!(MEMO_LIST.get(), 0x1111);
        }
        assert_eq!(MEMO_LIST.get(), 0);
    }

    #[test]
    fn copy_memo_rejects_stale_hit_after_concurrent_stage_change() {
        use std::sync::{
            Arc, Barrier, Mutex,
            atomic::{AtomicU64, Ordering},
        };

        // Sanity-check that live stage::changed() advances stage::seq() (SeqCst).
        let live_before = crate::descriptor::stage::seq();
        crate::descriptor::stage::changed(0xA000, 0xA040);
        assert!(crate::descriptor::stage::seq() > live_before);

        let seq = Arc::new(AtomicU64::new(1));
        let old_arc = Arc::new(100u64);
        let new_arc = Arc::new(200u64);
        // External holder simulates another command list keeping the old Shadow
        // alive so Weak::upgrade() succeeds despite the concurrent remap.
        let pinned_old = old_arc.clone();
        let mapping = Arc::new(Mutex::new(old_arc));

        let mut memo: CopyMemo<u64> = CopyMemo::default();
        let mut hits = 0u32;
        let mut misses = 0u32;

        // Prime the memo at seq == 1.
        {
            let s0 = seq.load(Ordering::SeqCst);
            let primed = memo
                .get_or_insert_with(
                    0x1000,
                    s0,
                    10,
                    0xA000,
                    64,
                    || seq.load(Ordering::SeqCst),
                    || 10,
                    |_| hits += 1,
                    |_, _| {
                        misses += 1;
                        Some(mapping.lock().unwrap().clone())
                    },
                )
                .expect("primed entry");
            assert!(Arc::ptr_eq(&primed, &pinned_old));
        }
        assert_eq!((misses, hits, memo.filled), (1, 0, 1));

        let sampled_seq = Arc::new(Barrier::new(2));
        let remapped = Arc::new(Barrier::new(2));

        std::thread::scope(|scope| {
            let seq_w = seq.clone();
            let map_w = mapping.clone();
            let new_w = new_arc.clone();
            let b_sampled = sampled_seq.clone();
            let b_remapped = remapped.clone();
            let writer = scope.spawn(move || {
                b_sampled.wait();
                {
                    let mut guard = map_w.lock().unwrap();
                    *guard = new_w;
                    seq_w.fetch_add(1, Ordering::SeqCst);
                }
                b_remapped.wait();
            });

            // Reader samples seq_before == 1 and pauses before hitting the memo.
            let seq_before = seq.load(Ordering::SeqCst);
            assert_eq!(seq_before, 1);
            sampled_seq.wait();
            remapped.wait();

            // Old Arc is still live (Weak::upgrade() succeeds), yet the post-hit
            // sequence check must detect seq == 2, discard the stale Arc, clear
            // the memo, and fall back to a fresh lookup returning new_arc.
            assert_eq!(Arc::strong_count(&pinned_old), 1);
            let got = memo
                .get_or_insert_with(
                    0x1000,
                    seq_before,
                    10,
                    0xA000,
                    64,
                    || seq.load(Ordering::SeqCst),
                    || 10,
                    |_| hits += 1,
                    |_, _| {
                        misses += 1;
                        Some(mapping.lock().unwrap().clone())
                    },
                )
                .expect("fallback lookup");
            assert!(Arc::ptr_eq(&got, &new_arc), "must return remapped shadow, not stale cached Arc");
            assert_eq!(*got, 200);
            assert_eq!(hits, 0, "stale hit must not run on_hit");
            assert_eq!(misses, 2, "stale hit must fall back to lookup");
            assert_eq!(memo.filled, 0, "stale cache must be cleared on sequence mismatch");
            assert_eq!(Arc::strong_count(&pinned_old), 1, "stale Arc must not remain referenced");

            writer.join().unwrap();
        });

        // Subsequent lookups at the new sequence populate cleanly and hit.
        let s_now = seq.load(Ordering::SeqCst);
        assert_eq!(s_now, 2);
        let fresh = memo
            .get_or_insert_with(
                0x1000,
                s_now,
                10,
                0xA000,
                64,
                || seq.load(Ordering::SeqCst),
                || 10,
                |_| hits += 1,
                |_, _| {
                    misses += 1;
                    Some(mapping.lock().unwrap().clone())
                },
            )
            .expect("populate at new seq");
        assert!(Arc::ptr_eq(&fresh, &new_arc));
        let cached = memo
            .get_or_insert_with(
                0x1000,
                s_now,
                10,
                0xA000,
                64,
                || seq.load(Ordering::SeqCst),
                || 10,
                |_| hits += 1,
                |_, _| {
                    misses += 1;
                    None
                },
            )
            .expect("hit at new seq");
        assert!(Arc::ptr_eq(&cached, &new_arc));
        assert_eq!((misses, hits, memo.filled), (3, 1, 1));
    }

    #[test]
    fn copy_memo_does_not_cache_stale_miss_after_concurrent_stage_change() {
        use std::sync::{
            Arc, Barrier, Mutex,
            atomic::{AtomicU64, Ordering},
        };

        let seq = Arc::new(AtomicU64::new(1));
        let old_arc = Arc::new(10u64);
        let new_arc = Arc::new(20u64);
        let pinned_old = old_arc.clone();
        let mapping = Arc::new(Mutex::new(old_arc));

        let mut memo: CopyMemo<u64> = CopyMemo::default();
        let mut hits = 0u32;
        let mut misses = 0u32;

        let entered_lookup = Arc::new(Barrier::new(2));
        let remapped = Arc::new(Barrier::new(2));

        std::thread::scope(|scope| {
            let seq_w = seq.clone();
            let map_w = mapping.clone();
            let new_w = new_arc.clone();
            let b_entered = entered_lookup.clone();
            let b_remapped = remapped.clone();
            let writer = scope.spawn(move || {
                b_entered.wait();
                {
                    let mut guard = map_w.lock().unwrap();
                    *guard = new_w;
                    seq_w.fetch_add(1, Ordering::SeqCst);
                }
                b_remapped.wait();
            });

            // Reader misses at seq == 1; writer advances seq to 2 while lookup runs.
            let seq_before = seq.load(Ordering::SeqCst);
            let got = memo
                .get_or_insert_with(
                    0x1000,
                    seq_before,
                    10,
                    0xA000,
                    64,
                    || seq.load(Ordering::SeqCst),
                    || 10,
                    |_| hits += 1,
                    |_, _| {
                        misses += 1;
                        let snapshot = mapping.lock().unwrap().clone();
                        entered_lookup.wait();
                        remapped.wait();
                        Some(snapshot)
                    },
                )
                .expect("in-flight lookup result");
            assert!(Arc::ptr_eq(&got, &pinned_old));
            assert_eq!(
                memo.filled, 0,
                "must not insert lookup result when stage sequence advanced mid-lookup"
            );

            writer.join().unwrap();
        });

        // Next lookup at seq == 2 must miss and return new_arc rather than stale old_arc.
        let s_now = seq.load(Ordering::SeqCst);
        assert_eq!(s_now, 2);
        let next = memo
            .get_or_insert_with(
                0x1000,
                s_now,
                10,
                0xA000,
                64,
                || seq.load(Ordering::SeqCst),
                || 10,
                |_| hits += 1,
                |_, _| {
                    misses += 1;
                    Some(mapping.lock().unwrap().clone())
                },
            )
            .expect("fresh lookup at seq 2");
        assert!(Arc::ptr_eq(&next, &new_arc));
        assert_eq!((misses, hits, memo.filled), (2, 0, 1));
    }

    /// A slot given back and taken again at once keeps what its new taker
    /// put there: the release takes the old resource before the slot reads
    /// free, never the new one after (one slot, two threads, many rounds).
    #[test]
    fn a_released_slot_taken_again_keeps_the_new_takers_resource() {
        use std::sync::{Arc, Barrier};
        const ROUNDS: usize = 20_000;
        let next = Arc::new(Mutex::new((0u32, vec![true])));
        let kept: Arc<Vec<Mutex<Option<usize>>>> = Arc::new(vec![Mutex::new(None)]);
        let barrier = Arc::new(Barrier::new(2));
        let releaser = {
            let (next, kept, barrier) = (Arc::clone(&next), Arc::clone(&kept), Arc::clone(&barrier));
            std::thread::spawn(move || {
                let mut retired = Vec::new();
                for round in 0..ROUNDS {
                    // The slot is taken and keeps this round's old resource.
                    *kept[0].lock().unwrap() = Some(2 * round);
                    next.lock().unwrap().1[0] = true;
                    barrier.wait();
                    let mut count = 0;
                    retired.extend(give_back(&next, &kept, 0, 1, 0, 1, |given| count = given));
                    assert_eq!(count, 1);
                    barrier.wait();
                    // The taker looks at the slot before the next round.
                    barrier.wait();
                }
                retired
            })
        };
        let mut lost = 0;
        for round in 0..ROUNDS {
            barrier.wait();
            // Take the slot as soon as it reads free, and keep a new resource.
            loop {
                let mut guard = next.lock().unwrap();
                if !guard.1[0] {
                    guard.1[0] = true;
                    break;
                }
                drop(guard);
                std::hint::spin_loop();
            }
            let old = kept[0].lock().unwrap().replace(2 * round + 1);
            assert_ne!(old, Some(2 * round + 1));
            barrier.wait();
            if *kept[0].lock().unwrap() != Some(2 * round + 1) {
                lost += 1;
            }
            barrier.wait();
        }
        let retired = releaser.join().unwrap();
        assert_eq!(lost, 0, "the new taker's resource was taken from it");
        assert!(retired.iter().all(|r| r % 2 == 0), "a new taker's resource was retired");
        // Every old resource went exactly once: by the release, or (when the
        // new taker came first, which the slot's lock orders) never kept.
        assert!(retired.len() <= ROUNDS);
    }

    /// Only slots that were taken are emptied and counted, and a range past
    /// the dynamic slots or one that overflows is cut where they end.
    #[test]
    fn give_back_counts_and_empties_only_taken_slots() {
        let next = Mutex::new((0u32, vec![true, false, true, true]));
        let kept: Vec<Mutex<Option<u32>>> = (0..6).map(|i| Mutex::new(Some(i))).collect();
        let mut count = 0;
        let old = give_back(&next, &kept, 2, 4, 0, 3, |given| count = given);
        assert_eq!((count, old), (2, vec![2, 4]));
        assert_eq!(*kept[3].lock().unwrap(), Some(3), "a free slot keeps what it had");
        assert_eq!(next.lock().unwrap().1, [false, false, false, true]);
        let old = give_back(&next, &kept, 2, 4, 3, u32::MAX, |given| count = given);
        assert_eq!((count, old), (1, vec![5]));
        let old = give_back(&next, &kept, 2, 4, 9, 1, |_| panic!("nothing to give back"));
        assert!(old.is_empty());
    }

    /// Only a sampler's records are taken for one in a heap of views.
    #[test]
    fn only_sampler_records_are_samplers_in_a_heap_of_views() {
        assert!(sampler_in_views(&View::Sampler([0; 13]), "test"));
        assert!(sampler_in_views(&View::ConsoleSampler([0; 27]), "test"));
        assert!(!sampler_in_views(&View::Constant(0, 256), "test"));
        assert!(!sampler_in_views(&View::Shader(0, None), "test"));
        assert!(!sampler_in_views(&View::Unordered(0, 0, None), "test"));
    }

    /// A sampler's record at a slot of a heap of views, through both ways a
    /// slot is made (`make_held`, a list's single slot; `make_from`, a title
    /// slot mirrored, by each of its callers): no sampler is made there and
    /// the slot gets a null view, which the debug layer says nothing of.
    /// (A `CreateSampler` at a view slot ends this process on an RX 9070 XT,
    /// debug layer on: the fault this guards against.) Run alone: the host is
    /// made with the debug layer on.
    #[test]
    #[ignore = "requires D3D12 with the debug layer (Graphics Tools); run alone"]
    fn a_sampler_record_in_a_heap_of_views_makes_no_sampler() {
        // SAFETY: set before the host is made, on the one test thread that uses it.
        unsafe { std::env::set_var("LARP_D3D12_DEBUG", "1") };
        let host = host().expect("a D3D12 host");
        let heap = HostHeap::new(false, 64).expect("a host view heap");
        let _ = host.log_messages();
        for (index, view) in [(1, View::Sampler([0; 13])), (2, View::ConsoleSampler([0; 27]))] {
            assert!(heap.make_held(index, &view).is_none());
            assert_eq!(host.log_messages(), None, "make_held of {view:?}");
            let mut record = [0u32; 8];
            let handle = record.as_mut_ptr() as u64;
            assert!(super::super::write_record(handle, view.clone()));
            for by in [By::Write, By::Draw, By::Drain] {
                // (It gives the record's view, whatever the slot got.)
                let read = heap.make_from(index + 8, handle, by, Again::No);
                assert!(matches!(read, Some(View::Sampler(_) | View::ConsoleSampler(_))), "{read:?}");
                assert_eq!(host.log_messages(), None, "make_from by {by:?} of {view:?}");
            }
        }
        // SAFETY: the device made above.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        // The control, last (the layer then removes the device): the layer
        // was on and reports a shader view of neither a resource nor a
        // description.
        // SAFETY: a valid slot of a live heap.
        unsafe { host.device.CreateShaderResourceView(None::<&ID3D12Resource>, None, heap.cpu(0)) };
        assert!(host.log_messages().is_some(), "the debug layer is not on: the test told nothing");
    }

    #[test]
    fn null_fill_keeps_sampler_fallbacks_and_caps_the_block() {
        assert_eq!(null_fill_count(true, 128, 2048), 128);
        assert_eq!(null_fill_count(true, 0, 2048), 0);
        assert_eq!(null_fill_count(false, 1024, 131_072), 131_072);

        assert_eq!(null_fill_block_size(0), 0);
        assert_eq!(null_fill_block_size(128), 128);
        assert_eq!(null_fill_block_size(2048), 2048);
        assert_eq!(null_fill_block_size(1_000_000), 1 << 16);
    }
}

/// The first of `n` free slots in a row in `taken`, searched from `next`
/// round the ring (a run does not wrap past the end).
fn free_run(taken: &[bool], next: usize, n: usize) -> Option<usize> {
    let len = taken.len();
    if n == 0 || n > len {
        return None;
    }
    let (mut run, mut last) = (0, usize::MAX);
    for at in search_order(len, next, n) {
        if at != last.wrapping_add(1) {
            run = 0;
        }
        last = at;
        run = if taken[at] { 0 } else { run + 1 };
        if run == n {
            return Some(at + 1 - n);
        }
    }
    None
}

/// The slots [`free_run`] looks at, in order: from `next` to the end, then
/// from the start up to `n - 1` slots past `next`, so a free run that lies
/// across `next` is found too.
fn search_order(len: usize, next: usize, n: usize) -> impl Iterator<Item = usize> {
    let next = next.min(len);
    let back = if next == 0 { 0 } else { (next + n - 1).min(len) };
    (next..len).chain(0..back)
}

#[cfg(test)]
mod free_run_tests {
    use super::{free_run, search_order};

    fn ring(taken: &str) -> Vec<bool> {
        taken.bytes().map(|b| b == b'x').collect()
    }

    #[test]
    fn finds_the_first_run_from_next() {
        let t = ring("x..x...x");
        assert_eq!(free_run(&t, 0, 2), Some(1));
        assert_eq!(free_run(&t, 3, 2), Some(4));
        assert_eq!(free_run(&t, 3, 3), Some(4));
    }

    #[test]
    fn wraps_to_the_start() {
        let t = ring("..xxxx.x");
        assert_eq!(free_run(&t, 4, 2), Some(0));
    }

    #[test]
    fn finds_a_run_across_next() {
        let t = ring("xx....xx");
        assert_eq!(free_run(&t, 4, 4), Some(2));
        assert_eq!(free_run(&t, 3, 3), Some(3));
        assert_eq!(free_run(&t, 3, 4), Some(2));
    }

    #[test]
    fn a_run_does_not_wrap_past_the_end() {
        let t = ring("..xxxx..");
        assert_eq!(free_run(&t, 6, 3), None);
        assert_eq!(free_run(&t, 6, 2), Some(6));
    }

    #[test]
    fn from_zero_each_slot_is_looked_at_once() {
        assert!(search_order(8, 0, 3).eq(0..8));
        assert_eq!(free_run(&ring(".x.x.x.x"), 0, 3), None);
        assert!(search_order(8, 5, 3).eq((5..8).chain(0..7)));
        assert!(search_order(8, 9, 3).eq(0..8));
    }

    #[test]
    fn nothing_free_or_too_long() {
        assert_eq!(free_run(&ring("xxxx"), 1, 1), None);
        assert_eq!(free_run(&ring("...."), 0, 5), None);
        assert_eq!(free_run(&ring("...."), 0, 0), None);
        assert_eq!(free_run(&ring("...."), 9, 4), Some(0));
    }
}

#[cfg(test)]
mod readable_view_tests {
    use super::*;

    #[test]
    fn readable_view_range_resolves_cbv_and_buffer_srvs_and_rejects_uav_texture_oob_and_overflow() {
        let srv_words = |format: u32, first: u64, count: u32, stride: u32, flags: u32| -> [u32; 10] {
            [
                format,
                1, // D3D12_SRV_DIMENSION_BUFFER
                0x1688,
                0,
                first as u32,
                (first >> 32) as u32,
                count,
                stride,
                flags,
                0,
            ]
        };
        let placed_srv = |base: u64, width: u64, words: [u32; 10]| -> View {
            let mut res = [0u32; 14];
            res[0] = 1; // D3D12_RESOURCE_DIMENSION_BUFFER
            res[4] = width as u32;
            res[5] = (width >> 32) as u32;
            let mut desc = [0u32; 16];
            desc[..10].copy_from_slice(&words);
            desc[10] = base as u32;
            desc[11] = (base >> 32) as u32;
            View::placed(false, res, desc)
        };

        // 1. View::Constant: valid, exact end, OOB, null, overflow.
        assert_eq!(
            readable_view_range_with(&View::Constant(0x10_0000, 64), 60, |_| unreachable!()),
            Some((0x10_0000, 64))
        );
        assert_eq!(readable_view_range_with(&View::Constant(0x10_0000, 64), 61, |_| unreachable!()), None);
        assert_eq!(readable_view_range_with(&View::Constant(0, 64), 0, |_| unreachable!()), None);
        assert_eq!(readable_view_range_with(&View::Constant(u64::MAX - 16, 64), 0, |_| unreachable!()), None);

        // 2. View::Shader structured buffer SRV with non-zero FirstElement.
        let structured = View::shader(7, Some(srv_words(0, 3, 10, 16, 0)));
        assert_eq!(
            readable_view_range_with(&structured, 12, |r| (r == 7).then_some((0x20_0000, 4096))),
            Some((0x20_0000 + 48, 160))
        );
        assert_eq!(
            readable_view_range_with(&structured, 156, |r| (r == 7).then_some((0x20_0000, 4096))),
            Some((0x20_0000 + 48, 160))
        );
        assert_eq!(
            readable_view_range_with(&structured, 157, |r| (r == 7).then_some((0x20_0000, 4096))),
            None
        );
        // Backing buffer smaller than NumElements * stride clamps readable_len.
        assert_eq!(
            readable_view_range_with(&structured, 16, |r| (r == 7).then_some((0x20_0000, 64))),
            None // only 64 - 48 = 16 bytes remain; byte_off=16 needs 20 bytes
        );
        assert_eq!(
            readable_view_range_with(&structured, 12, |r| (r == 7).then_some((0x20_0000, 64))),
            Some((0x20_0000 + 48, 16))
        );

        // 3. View::Shader raw buffer SRV (R32_TYPELESS=39, RAW=1, element=4).
        let raw_srv = View::shader(9, Some(srv_words(39, 4, 32, 0, 1)));
        assert_eq!(
            readable_view_range_with(&raw_srv, 0, |r| (r == 9).then_some((0x30_0000, 512))),
            Some((0x30_0000 + 16, 128))
        );
        // Invalid raw+stride combination rejected.
        let bad_raw = View::shader(9, Some(srv_words(39, 0, 32, 16, 1)));
        assert_eq!(
            readable_view_range_with(&bad_raw, 0, |r| (r == 9).then_some((0x30_0000, 512))),
            None
        );

        // 4. View::Placed(false, ...) raw, structured, and typed (R32_UINT=42, 4B) buffer SRVs.
        let placed_raw = placed_srv(0x40_0000, 1024, srv_words(39, 8, 64, 0, 1));
        assert_eq!(
            readable_view_range_with(&placed_raw, 12, |_| unreachable!()),
            Some((0x40_0000 + 32, 256))
        );
        let placed_typed = placed_srv(0x50_0000, 256, srv_words(42, 2, 16, 0, 0));
        assert_eq!(
            readable_view_range_with(&placed_typed, 0, |_| unreachable!()),
            Some((0x50_0000 + 8, 64))
        );
        // Block-compressed format (BC1=71) rejected for typed buffer SRV.
        let placed_bc = placed_srv(0x50_0000, 256, srv_words(71, 0, 16, 0, 0));
        assert_eq!(readable_view_range_with(&placed_bc, 0, |_| unreachable!()), None);
        // Overflow in FirstElement * element rejected cleanly.
        let placed_ovf = placed_srv(0x50_0000, u64::MAX, srv_words(0, u64::MAX / 4, 16, 16, 0));
        assert_eq!(readable_view_range_with(&placed_ovf, 0, |_| unreachable!()), None);
        // Null base address rejected.
        let placed_null = placed_srv(0, 256, srv_words(39, 0, 16, 0, 1));
        assert_eq!(readable_view_range_with(&placed_null, 0, |_| unreachable!()), None);

        // 5. Reject UAVs, textures, null/None SRVs, and samplers!
        let buf_uav = View::unordered(7, 0, Some(srv_words(39, 0, 32, 0, 1)));
        assert_eq!(
            readable_view_range_with(&buf_uav, 0, |_| Some((0x20_0000, 4096))),
            None
        );
        let mut placed_uav_res = [0u32; 14];
        placed_uav_res[0] = 1;
        placed_uav_res[4] = 256;
        let mut placed_uav_desc = [0u32; 16];
        placed_uav_desc[..10].copy_from_slice(&srv_words(39, 0, 16, 0, 1));
        placed_uav_desc[10] = 0x60_0000;
        assert_eq!(
            readable_view_range_with(&View::placed(true, placed_uav_res, placed_uav_desc), 0, |_| unreachable!()),
            None
        );
        let tex_srv = View::shader(7, Some([28, 4, 0x1688, 0, 0, 0, 1, 0, 0, 0]));
        assert_eq!(
            readable_view_range_with(&tex_srv, 0, |_| Some((0x20_0000, 4096))),
            None
        );
        let mut tex_res = [0u32; 14];
        tex_res[0] = 3; // Texture2D
        tex_res[4] = 256;
        assert_eq!(
            readable_view_range_with(&View::placed(false, tex_res, placed_uav_desc), 0, |_| unreachable!()),
            None
        );
        assert_eq!(readable_view_range_with(&View::Shader(7, None), 0, |_| Some((0x20_0000, 4096))), None);
        assert_eq!(readable_view_range_with(&View::shader(0, Some(srv_words(39, 0, 16, 0, 1))), 0, |_| None), None);
        assert_eq!(readable_view_range_with(&View::Sampler([0; 13]), 0, |_| unreachable!()), None);
        assert_eq!(readable_view_range_with(&View::ConsoleSampler([0; 27]), 0, |_| unreachable!()), None);
    }

    #[test]
    fn one_texture_description_checks_format_mips_and_slices() {
        let mut shape = D3D12_RESOURCE_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            MipLevels: 4,
            DepthOrArraySize: 3,
            ..Default::default()
        };
        let mut format = shape.Format;
        assert!(fits(&shape, Some(&mut format), false, &[]));
        let mut srv = [0; 10];
        srv[1] = D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 as u32;
        srv[4..8].copy_from_slice(&[2, 2, 1, 2]);
        assert!(in_texture_desc(&shape, &srv, 4, false));
        srv[5] = 3;
        assert!(!in_texture_desc(&shape, &srv, 4, false));
        srv[5] = u32::MAX;
        assert!(in_texture_desc(&shape, &srv, 4, false));
        srv[7] = 3;
        assert!(!in_texture_desc(&shape, &srv, 4, false));

        let mut uav = [0; 10];
        uav[1] = D3D12_UAV_DIMENSION_TEXTURE2DARRAY.0 as u32;
        uav[2..5].copy_from_slice(&[3, 2, 1]);
        assert!(in_texture_desc(&shape, &uav, 2, true));
        uav[2] = 4;
        assert!(!in_texture_desc(&shape, &uav, 2, true));
        shape.Flags = D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
        assert!(!fits(&shape, Some(&mut format), false, &[]));
    }

    #[test]
    fn descriptor_stripes_env_trims_whitespace() {
        assert_eq!(parse_descriptor_stripes_mode(None), 2);
        assert_eq!(parse_descriptor_stripes_mode(Some("")), 2);
        assert_eq!(parse_descriptor_stripes_mode(Some("   ")), 2);
        assert_eq!(parse_descriptor_stripes_mode(Some("0")), 0);
        assert_eq!(parse_descriptor_stripes_mode(Some("1")), 1);
        assert_eq!(parse_descriptor_stripes_mode(Some("2")), 2);
        assert_eq!(parse_descriptor_stripes_mode(Some(" 2 \r\n")), 2);
        assert_eq!(parse_descriptor_stripes_mode(Some("invalid")), 2);
    }
}

#[cfg(test)]
mod paging_retry_tests {
    use super::*;

    #[inline(never)]
    fn in_child(test: &str) -> bool {
        const CHILD: &str = "LARP_TEST_BINDLESS_PAGING_CHILD";
        if std::env::var_os(CHILD).is_some() {
            return true;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test])
            .env(CHILD, "1")
            .env("LARP_ASYNC_RESIDENT", "0")
            .env("LARP_V2_DESC_FAST", "0")
            .output()
            .unwrap();
        assert!(output.status.success(), "{} {}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        false
    }

    #[inline(never)]
    fn title_heap() -> super::super::Registered {
        use super::super::{Heap, HeapDesc, Memory, FUNCTIONS, Registered};

        let memory = Memory::zeroed(32 * 8, 64).unwrap();
        let heap = Registered::new(Heap {
            object: crate::object::Object::new(&FUNCTIONS),
            desc: HeapDesc::views(8),
            start: memory.address(),
            memory: Some(memory),
            host: Default::default(),
            pending: Default::default(),
        });
        assert!(heap.host().is_some());
        heap
    }

    #[test]
    #[inline(never)]
    fn bindless_slot_publishes_after_paging_even_if_fence_was_pruned() {
        if !in_child("descriptor::host::paging_retry_tests::bindless_slot_publishes_after_paging_even_if_fence_was_pruned") {
            return;
        }
        let heap = title_heap();
        let host_heap = heap.host().unwrap();
        let resource = crate::resource::committed_for_paging_test();
        let copy = crate::resource::host_copy(resource).unwrap();
        let earlier = crate::residency::delay_for_test(&host().unwrap().device, &copy.texture);
        let fence = crate::residency::delay_for_test(&host().unwrap().device, &copy.texture);
        unsafe { earlier.Signal(1) }.unwrap();
        let handle = heap.handle(0).unwrap();
        super::super::record(handle, View::Shader(resource as usize, None));
        let record = super::super::read_record::<3>(handle);
        assert_eq!(host_heap.made[0].load(Ordering::Acquire), 0);
        assert!(!host_heap.keeps(0));
        assert_eq!(PAGING_COUNT.load(Ordering::Acquire), 1);
        retry_paging_slots();
        assert!(!host_heap.keeps(0));
        assert_eq!(PAGING_COUNT.load(Ordering::Acquire), 1);

        unsafe { fence.Signal(1) }.unwrap();
        assert!(crate::residency::settle(&copy.texture, true).is_ok());
        retry_paging_slots();
        assert_eq!(PAGING_COUNT.load(Ordering::Acquire), 0);
        assert_eq!(super::super::read_record::<3>(handle), record);
        assert_eq!(host_heap.made[0].load(Ordering::Acquire), u64::from(record[2]) << 32 | u64::from(record[1]));
        assert_eq!(*host_heap.kept[0].lock().unwrap(), Some(copy.texture.clone()));
        crate::resource::release_paging_test_texture(resource);
    }

    #[test]
    #[inline(never)]
    fn a_fast_draw_of_a_slot_made_before_an_eviction_shows_the_texture_made_again_at_its_address() {
        if in_child(
            "descriptor::host::paging_retry_tests::a_fast_draw_of_a_slot_made_before_an_eviction_shows_the_texture_made_again_at_its_address",
        ) {
            a_slot_made_before_an_eviction_shows_the_texture_made_again(true);
        }
    }

    #[test]
    #[inline(never)]
    fn a_slow_draw_of_a_slot_made_before_an_eviction_shows_the_texture_made_again_at_its_address() {
        if in_child(
            "descriptor::host::paging_retry_tests::a_slow_draw_of_a_slot_made_before_an_eviction_shows_the_texture_made_again_at_its_address",
        ) {
            a_slot_made_before_an_eviction_shows_the_texture_made_again(false);
        }
    }

    fn a_slot_made_before_an_eviction_shows_the_texture_made_again(fast: bool) {
        let heap = title_heap();
        let host_heap = heap.host().unwrap();
        let memory = super::super::Memory::zeroed(1 << 16, 1 << 16).unwrap();
        let address = memory.address();
        let key = [3, 0, 0, 0, 16, 0, 16, 0x10001, 28, 1, 0, 2, 0, 0];
        let title = crate::resource::addressed_for_paging_test(address, &key);
        let host_texture_at = || {
            crate::resource::host_copy(crate::resource::texture_at(address, &key).unwrap()).unwrap().texture.clone()
        };
        let first = host_texture_at();
        let handle = heap.handle(0).unwrap();
        let mut words = [0u32; 16];
        words[..12].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0, address as u32, (address >> 32) as u32]);
        super::super::record(handle, View::placed(false, key, words));
        let _fast = super::super::v2_fast::DescFastOverride::new(fast);
        assert!(host_heap.mirror(0, handle, true).is_some());
        assert_eq!(host_heap.kept_by(0), Some(first.clone()));
        assert!(host_heap.mirror(0, handle, true).is_some());
        assert_eq!(host_heap.kept_by(0), Some(first.clone()));

        assert!(host_heap.placed_fresh(0, address));
        assert_eq!(crate::resource::evict_idle_placed_for_test(), 1);
        assert!(!host_heap.placed_fresh(0, address));
        let again = host_texture_at();
        assert_ne!(again, first);
        assert!(host_heap.mirror(0, handle, true).is_some());
        assert_eq!(host_heap.kept_by(0), Some(again.clone()));
        assert!(host_heap.mirror(0, handle, true).is_some());
        assert_eq!(host_heap.kept_by(0), Some(again));
        crate::resource::release_paging_test_texture(title);
    }

    const R32_UINT: u32 = 42;
    const R9G9B9E5: u32 = 67;
    const UNORDERED_ACCESS: u32 = 4;
    const PLACED_SRV_SLOT: u32 = 0;
    const OBJECT_UAV_SLOT: u32 = 1;
    const PLACED_UAV_SLOT: u32 = 2;

    struct SlotShaders {
        root: ID3D12RootSignature,
        store: ID3D12PipelineState,
        load: ID3D12PipelineState,
    }

    impl SlotShaders {
        fn new(device: &ID3D12Device) -> Self {
            let table = |kind| D3D12_DESCRIPTOR_RANGE { RangeType: kind, NumDescriptors: 1, ..Default::default() };
            let ranges = [D3D12_DESCRIPTOR_RANGE_TYPE_SRV, D3D12_DESCRIPTOR_RANGE_TYPE_UAV].map(table);
            let tables = ranges.each_ref().map(|range| D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: range },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            });
            let params = [
                tables[0],
                tables[1],
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
                crate::host::root_param_constants(0, 1),
            ];
            let root = crate::host::root_signature_from_params(device, &params).unwrap();
            let pipeline = |source: &str| -> ID3D12PipelineState {
                let code = crate::host::compile(source, windows::core::s!("main"), windows::core::s!("cs_5_0")).unwrap();
                let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                };
                unsafe { device.CreateComputePipelineState(&desc) }.unwrap()
            };
            let store = pipeline(
                "RWTexture2D<uint> written : register(u0);
                 cbuffer Texel : register(b0) { uint texel; };
                 [numthreads(16, 16, 1)] void main(uint2 at : SV_DispatchThreadID) { written[at] = texel; }",
            );
            let load = pipeline(
                "Texture2D<float4> shown : register(t0);
                 RWByteAddressBuffer seen : register(u1);
                 [numthreads(16, 16, 1)] void main(uint2 at : SV_DispatchThreadID) {
                     seen.Store3(12 * (at.y * 16 + at.x), asuint(shown[at].rgb));
                 }",
            );
            Self { root, store, load }
        }
    }

    fn shared_exponent_texel([r, g, b]: [u32; 3]) -> u32 {
        r | g << 9 | b << 18 | 24 << 27
    }

    fn write_through_one_slot_and_read_through_another(
        shaders: &SlotShaders, heap: &HostHeap, written: &ID3D12Resource, texel: u32,
    ) -> Vec<[f32; 3]> {
        const BYTES: u64 = 16 * 16 * 12;
        let host = host().unwrap();
        let seen = host.uav_buffer(crate::hostmem::Pool::ReadBack, BYTES).unwrap();
        let (back, data) = host.shared_buffer(crate::hostmem::Pool::ReadBack, BYTES).unwrap();
        let list = host.new_list().unwrap();
        list.mark_work();
        let commands = list.list();
        let slot = |index: u32| D3D12_GPU_DESCRIPTOR_HANDLE { ptr: heap.gpu + u64::from(index * heap.step) };
        let to = |resource: &ID3D12Resource, before, after| unsafe {
            commands.ResourceBarrier(&[crate::host::transition(resource, before, after)]);
        };
        let (common, unordered) = (D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        unsafe {
            commands.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
            commands.SetComputeRootSignature(&shaders.root);
            commands.SetComputeRootDescriptorTable(0, slot(PLACED_SRV_SLOT));
            commands.SetComputeRootDescriptorTable(1, slot(OBJECT_UAV_SLOT));
            commands.SetComputeRootUnorderedAccessView(2, seen.GetGPUVirtualAddress());
            commands.SetComputeRoot32BitConstant(3, texel, 0);
        }
        to(written, common, unordered);
        unsafe {
            commands.SetPipelineState(&shaders.store);
            commands.Dispatch(1, 1, 1);
        }
        to(written, unordered, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        unsafe {
            commands.SetPipelineState(&shaders.load);
            commands.Dispatch(1, 1, 1);
        }
        to(written, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, common);
        to(&seen, unordered, D3D12_RESOURCE_STATE_COPY_SOURCE);
        unsafe { commands.CopyBufferRegion(&back, 0, &seen, 0, BYTES) };
        list.close();
        host.wait_for_t4_test(&[&list]);
        unsafe { host.device.GetDeviceRemovedReason() }.unwrap();
        unsafe { std::slice::from_raw_parts(data.cast::<[f32; 3]>(), 16 * 16) }.to_vec()
    }

    #[test]
    #[inline(never)]
    fn placed_views_in_the_same_slots_follow_a_texture_replaced_at_the_same_address() {
        if !in_child(
            "descriptor::host::paging_retry_tests::placed_views_in_the_same_slots_follow_a_texture_replaced_at_the_same_address",
        ) {
            return;
        }
        let shaders = SlotShaders::new(&host().unwrap().device);
        for (fast, rewritten) in [(false, false), (true, false), (false, true), (true, true)] {
            placed_views_follow_a_replaced_texture(&shaders, fast, rewritten);
        }
    }

    fn placed_views_follow_a_replaced_texture(shaders: &SlotShaders, fast: bool, rewritten: bool) {
        const REMADE_MARK: u8 = 0xEE;
        const SAME_PAGE: u64 = 0x1000;
        const NEXT_PAGE: u64 = 1 << 16;
        const FOUR_MIB: u64 = 4 << 20;
        let case = format!("fast {fast}, record rewritten {rewritten}");
        let heap = title_heap();
        let host_heap = heap.host().unwrap();
        let memory = super::super::Memory::zeroed(8 << 20, 1 << 16).unwrap();
        let address = memory.address();
        let make_at = |address| crate::resource::texture_at_address_for_test(address, R32_UINT, UNORDERED_ACCESS, [16, 16]);
        let make = || make_at(address);
        let copy_of = |texture| crate::resource::host_copy(texture).unwrap().texture.clone();
        let placed = |format, flags, words: [u32; 10], unordered| {
            let mut view = [0u32; 16];
            view[..10].copy_from_slice(&words);
            view[10..12].copy_from_slice(&[address as u32, (address >> 32) as u32]);
            View::placed(unordered, [3, 0, 0, 0, 16, 0, 16, 0x10001, format, 1, 0, 0, flags, 0], view)
        };
        let uav_words = [R32_UINT, 4, 0, 0, 0, 0, 0, 0, 0, 0];
        let handle = |slot| heap.handle(slot).unwrap();
        let write_placed = || {
            let srv_words = [R9G9B9E5, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0];
            super::super::record(handle(PLACED_SRV_SLOT), placed(R9G9B9E5, 0, srv_words, false));
            super::super::record(handle(PLACED_UAV_SLOT), placed(R32_UINT, UNORDERED_ACCESS, uav_words, true));
        };
        let bind = |texture: crate::object::This| {
            super::super::record(handle(OBJECT_UAV_SLOT), View::unordered(texture as usize, 0, Some(uav_words)));
            for slot in [PLACED_SRV_SLOT, OBJECT_UAV_SLOT, PLACED_UAV_SLOT] {
                assert!(host_heap.mirror(slot, handle(slot), true).is_some(), "{case}");
            }
        };
        let _fast = super::super::v2_fast::DescFastOverride::new(fast);

        let first = make();
        write_placed();
        bind(first);
        let old = copy_of(first);
        assert_eq!(host_heap.kept_by(PLACED_SRV_SLOT), Some(old.clone()), "{case}: the view is a view of the texture");
        let seen = write_through_one_slot_and_read_through_another(
            shaders, host_heap, &old, shared_exponent_texel([4, 5, 6]),
        );
        assert_eq!(seen, vec![[4.0, 5.0, 6.0]; 256], "{case}");

        let remakes = || PLACED_EPOCH_REMAKES.load(Ordering::Relaxed);
        let before = remakes();
        bind(first);
        assert_eq!(remakes(), before, "{case}: nothing is remade while the texture stays");

        host_heap.null_kind[PLACED_UAV_SLOT as usize].store(REMADE_MARK, Ordering::Relaxed);
        crate::resource::release_paging_test_texture(first);
        let second = make();
        if rewritten {
            write_placed();
        }
        bind(second);
        let new = copy_of(second);
        assert_ne!(new, old, "{case}");
        let seen = write_through_one_slot_and_read_through_another(
            shaders, host_heap, &new, shared_exponent_texel([1, 2, 3]),
        );
        assert_eq!(seen, vec![[1.0, 2.0, 3.0]; 256], "{case}: the placed view shows the new texture");
        assert_eq!(host_heap.kept_by(PLACED_SRV_SLOT), Some(new), "{case}");
        assert_ne!(
            host_heap.null_kind[PLACED_UAV_SLOT as usize].load(Ordering::Relaxed),
            REMADE_MARK,
            "{case}: the placed unordered view's slot is made again",
        );
        assert_eq!(remakes(), before + 2, "{case}: one remake for each placed view");
        bind(second);
        assert_eq!(remakes(), before + 2, "{case}: a fresh slot is not remade");

        host_heap.null_kind[PLACED_UAV_SLOT as usize].store(REMADE_MARK, Ordering::Relaxed);
        for other in [SAME_PAGE, NEXT_PAGE, FOUR_MIB] {
            let elsewhere = make_at(address + other);
            bind(second);
            crate::resource::release_paging_test_texture(elsewhere);
            bind(second);
            assert_eq!(remakes(), before + 2, "{case}: a texture {other:#x} past the address remakes nothing");
        }
        assert_eq!(host_heap.null_kind[PLACED_UAV_SLOT as usize].load(Ordering::Relaxed), REMADE_MARK, "{case}");
        crate::resource::release_paging_test_texture(second);
    }

    #[test]
    #[inline(never)]
    fn every_layer_s_views_end_when_a_texture_is_made_again_at_the_same_address_and_size() {
        if in_child(
            "descriptor::host::paging_retry_tests::every_layer_s_views_end_when_a_texture_is_made_again_at_the_same_address_and_size",
        ) {
            for fast in [false, true] {
                views_of_every_layer_end_with_their_texture(fast);
            }
        }
    }

    fn views_of_every_layer_end_with_their_texture(fast: bool) {
        const LAYERS: u32 = 4;
        const TEXTURE2D_ARRAY: u32 = 5;
        const NEXT_PAGE: u64 = 1 << 16;
        let heap = title_heap();
        let host_heap = heap.host().unwrap();
        let memory = super::super::Memory::zeroed(1 << 20, 1 << 16).unwrap();
        let address = memory.address();
        let key = [3, 0, 0, 0, 16, 0, 16, 1 << 16 | LAYERS, R32_UINT, 1, 0, 0, UNORDERED_ACCESS, 0];
        let make_at = |at| crate::resource::addressed_for_paging_test(at, &key);
        let slots: Vec<(u32, View)> = (0..LAYERS)
            .flat_map(|layer| {
                let view = |unordered, words: [u32; 10]| {
                    let mut desc = [0u32; 16];
                    desc[..10].copy_from_slice(&words);
                    desc[10..12].copy_from_slice(&[address as u32, (address >> 32) as u32]);
                    View::placed(unordered, key, desc)
                };
                [
                    (2 * layer, view(false, [R32_UINT, TEXTURE2D_ARRAY, 0x1688, 0, 0, 1, layer, 1, 0, 0])),
                    (2 * layer + 1, view(true, [R32_UINT, TEXTURE2D_ARRAY, 0, layer, 1, 0, 0, 0, 0, 0])),
                ]
            })
            .collect();
        let show_all = || {
            for &(slot, _) in &slots {
                assert!(host_heap.mirror(slot, heap.handle(slot).unwrap(), true).is_some(), "fast {fast}, slot {slot}");
            }
        };
        let fresh = || slots.iter().map(|&(slot, _)| host_heap.placed_fresh(slot, address)).collect::<Vec<_>>();
        let all = |state| vec![state; 2 * LAYERS as usize];
        let _fast = super::super::v2_fast::DescFastOverride::new(fast);

        let first = make_at(address);
        for (slot, view) in &slots {
            super::super::record(heap.handle(*slot).unwrap(), view.clone());
        }
        show_all();
        assert_eq!(fresh(), all(true), "fast {fast}");

        let elsewhere = make_at(address + NEXT_PAGE);
        crate::resource::release_paging_test_texture(elsewhere);
        assert_eq!(fresh(), all(true), "fast {fast}: a neighbour ends nothing");

        crate::resource::release_paging_test_texture(first);
        assert_eq!(fresh(), all(false), "fast {fast}: destroyed");
        let second = make_at(address);
        assert_eq!(fresh(), all(false), "fast {fast}: made again at the same address and size");
        show_all();
        assert_eq!(fresh(), all(true), "fast {fast}: every slot follows the new texture");
        crate::resource::release_paging_test_texture(second);
        assert_eq!(fresh(), all(false), "fast {fast}: destroyed again");
    }

    #[test]
    #[inline(never)]
    fn placed_views_answer_their_mip_extent_only_while_the_slot_shows_them() {
        if in_child("descriptor::host::paging_retry_tests::placed_views_answer_their_mip_extent_only_while_the_slot_shows_them") {
            for record in [super::super::record as fn(u64, View), super::super::placed_record] {
                placed_views_answer_their_mip_extent(record);
            }
        }
    }

    fn title_range(len: usize) -> u64 {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

        const TITLE_MEMORY_END: usize = 1 << 40;
        (TITLE_MEMORY_END / 4..TITLE_MEMORY_END)
            .step_by(1 << 30)
            .find_map(|at| {
                let made = unsafe { VirtualAlloc(at as *const _, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
                (!made.is_null()).then_some(made as u64)
            })
            .unwrap()
    }

    fn placed_views_answer_their_mip_extent(record: fn(u64, View)) {
        const WRITTEN: u32 = 0;
        const READ: u32 = 1;
        const LAYERS_WRITTEN: u32 = 2;
        const COPIED: u32 = 3;
        crate::safecopy::ensure_installed();
        let heap = title_heap();
        let host_heap = heap.host().unwrap();
        let address = title_range(1 << 22);
        let key = [3, 0, 0, 0, 432, 0, 240, 3 << 16 | 1, R32_UINT, 1, 0, 0, UNORDERED_ACCESS, 0];
        let make = || crate::resource::addressed_for_paging_test(address, &key);
        let view = |unordered, words: [u32; 10]| {
            let mut desc = [0u32; 16];
            desc[..10].copy_from_slice(&words);
            desc[10..12].copy_from_slice(&[address as u32, (address >> 32) as u32]);
            View::placed(unordered, key, desc)
        };
        let written = |mip| view(true, [R32_UINT, 4, mip, 0, 0, 0, 0, 0, 0, 0]);
        let read = |mip| view(false, [R32_UINT, 4, 0x1688, 0, mip, 1, 0, 0, 0, 0]);
        let layers = view(true, [R32_UINT, 5, 0, 0, 1, 0, 0, 0, 0, 0]);
        let table = heap.handle(0).unwrap();
        let at = |slot| heap.handle(slot).unwrap();
        let extent = |slot, unordered| heap.table_texture_extent(table, at(slot), unordered);
        let show = |slot| assert!(host_heap.mirror(slot, at(slot), true).is_some(), "slot {slot}");

        let first = make();
        for (mip, expected) in [(0, (432, 240)), (1, (216, 120)), (2, (108, 60))] {
            record(at(WRITTEN), written(mip));
            record(at(READ), read(mip));
            show(WRITTEN);
            show(READ);
            assert_eq!(extent(WRITTEN, true), Some(expected), "mip {mip}");
            assert_eq!(extent(READ, false), Some(expected), "mip {mip}");
            assert_eq!(extent(WRITTEN, false), None, "an unordered view is no shader view");
            assert_eq!(extent(READ, true), None, "a shader view is no unordered view");
        }
        record(at(LAYERS_WRITTEN), layers);
        show(LAYERS_WRITTEN);
        assert_eq!(extent(LAYERS_WRITTEN, true), None, "only a 2D view has one extent");

        record(at(WRITTEN), written(0));
        show(WRITTEN);
        super::super::copy_record::<8>(at(COPIED), at(WRITTEN));
        show(COPIED);
        assert_eq!(extent(COPIED, true), Some((432, 240)), "a copied view");

        crate::resource::release_paging_test_texture(first);
        for slot in [WRITTEN, COPIED] {
            assert_eq!(extent(slot, true), None, "slot {slot}: the texture is destroyed");
        }
        let second = make();
        for slot in [WRITTEN, COPIED] {
            assert_eq!(extent(slot, true), None, "slot {slot}: made again at the same address, not shown yet");
            show(slot);
            assert_eq!(extent(slot, true), Some((432, 240)), "slot {slot}: shows the new texture");
        }
        crate::resource::release_paging_test_texture(second);
    }

    struct PagingAgain {
        heap: super::super::Registered,
        _memory: crate::resource::Memory,
        title: crate::object::This,
        handle: u64,
        made: u64,
        first: ID3D12Resource,
        again: ID3D12Resource,
        earlier: ID3D12Fence,
        later: ID3D12Fence,
        _fast: super::super::v2_fast::DescFastOverride,
    }

    const TEXTURE2D_SRV: [u32; 10] = [28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0];

    fn a_slot_made_again_while_its_texture_pages_in(fast: bool) -> PagingAgain {
        a_slot_of_view_made_again_while_its_texture_pages_in(fast, TEXTURE2D_SRV, super::super::record)
    }

    #[inline(never)]
    fn a_slot_of_view_made_again_while_its_texture_pages_in(fast: bool, srv: [u32; 10], record: fn(u64, View)) -> PagingAgain {
        let heap = title_heap();
        let host_heap = heap.host().unwrap();
        let memory = super::super::Memory::zeroed(1 << 16, 1 << 16).unwrap();
        let address = memory.address();
        let key = [3, 0, 0, 0, 16, 0, 16, 0x10001, 28, 1, 0, 2, 0, 0];
        let title = crate::resource::addressed_for_paging_test(address, &key);
        let host_texture_at = || {
            crate::resource::host_copy(crate::resource::texture_at(address, &key).unwrap()).unwrap().texture.clone()
        };
        let first = host_texture_at();
        let handle = heap.handle(0).unwrap();
        let mut words = [0u32; 16];
        words[..10].copy_from_slice(&srv);
        (words[10], words[11]) = (address as u32, (address >> 32) as u32);
        record(handle, View::placed(false, key, words));
        let _fast = super::super::v2_fast::DescFastOverride::new(fast);
        assert!(host_heap.mirror(0, handle, true).is_some());
        assert_eq!(host_heap.kept_by(0), Some(first.clone()));
        let made = host_heap.made[0].load(Ordering::Acquire);
        assert_ne!(made, 0);

        assert_eq!(crate::resource::evict_idle_placed_for_test(), 1);
        let again = host_texture_at();
        assert_ne!(again, first);
        let earlier = crate::residency::delay_for_test(&host().unwrap().device, &again);
        let later = crate::residency::delay_for_test(&host().unwrap().device, &again);
        let preserved = PAGING_BLOCKED_KEPT_PRESERVED.load(Ordering::Relaxed);
        let _ = host_heap.mirror(0, handle, true);
        assert_eq!(PAGING_BLOCKED_KEPT_PRESERVED.load(Ordering::Relaxed), preserved + 1);
        assert_eq!(host_heap.kept_by(0), Some(first.clone()));
        assert_eq!(host_heap.made[0].load(Ordering::Acquire), 0);
        assert_eq!(PAGING_COUNT.load(Ordering::Acquire), 1);
        PagingAgain { heap, _memory: memory, title, handle, made, first, again, earlier, later, _fast }
    }

    #[test]
    #[inline(never)]
    fn a_fast_draw_of_a_slot_made_again_while_its_texture_pages_in_keeps_showing_the_resident_texture_until_it_lands() {
        if in_child(
            "descriptor::host::paging_retry_tests::a_fast_draw_of_a_slot_made_again_while_its_texture_pages_in_keeps_showing_the_resident_texture_until_it_lands",
        ) {
            a_slot_made_again_while_its_texture_pages_in_keeps_showing_the_resident_texture_until_it_lands(true);
        }
    }

    #[test]
    #[inline(never)]
    fn a_slow_draw_of_a_slot_made_again_while_its_texture_pages_in_keeps_showing_the_resident_texture_until_it_lands() {
        if in_child(
            "descriptor::host::paging_retry_tests::a_slow_draw_of_a_slot_made_again_while_its_texture_pages_in_keeps_showing_the_resident_texture_until_it_lands",
        ) {
            a_slot_made_again_while_its_texture_pages_in_keeps_showing_the_resident_texture_until_it_lands(false);
        }
    }

    fn a_slot_made_again_while_its_texture_pages_in_keeps_showing_the_resident_texture_until_it_lands(fast: bool) {
        let PagingAgain { heap, _memory, title, handle, made, first, again, earlier, later, _fast } = a_slot_made_again_while_its_texture_pages_in(fast);
        let host_heap = heap.host().unwrap();
        let _ = host_heap.mirror(0, handle, true);
        assert_eq!(host_heap.kept_by(0), Some(first.clone()));
        assert_eq!(host_heap.made[0].load(Ordering::Acquire), 0);
        assert_eq!(PAGING_COUNT.load(Ordering::Acquire), 1);

        unsafe { earlier.Signal(1) }.unwrap();
        retry_paging_slots();
        assert_eq!(host_heap.kept_by(0), Some(first));
        assert_eq!(host_heap.made[0].load(Ordering::Acquire), 0);
        assert_eq!(PAGING_COUNT.load(Ordering::Acquire), 1);

        unsafe { later.Signal(1) }.unwrap();
        retry_paging_slots();
        assert_eq!(PAGING_COUNT.load(Ordering::Acquire), 0);
        assert_eq!(host_heap.kept_by(0), Some(again));
        assert_eq!(host_heap.made[0].load(Ordering::Acquire), made);
        crate::resource::release_paging_test_texture(title);
    }

    #[test]
    #[inline(never)]
    fn a_freed_slot_keeping_a_resident_texture_for_paging_reads_null_once_it_returns_to_the_pool() {
        if !in_child(
            "descriptor::host::paging_retry_tests::a_freed_slot_keeping_a_resident_texture_for_paging_reads_null_once_it_returns_to_the_pool",
        ) {
            return;
        }
        let PagingAgain { heap, _memory, title, handle, first, earlier, later, _fast, .. } = a_slot_made_again_while_its_texture_pages_in(false);
        let host_heap = heap.host().unwrap();
        crate::slotfree::defer(handle);
        unsafe { earlier.Signal(1) }.unwrap();
        unsafe { later.Signal(1) }.unwrap();
        retry_paging_slots();
        assert_eq!(PAGING_COUNT.load(Ordering::Acquire), 0);
        assert_eq!(host_heap.kept_by(0), Some(first));

        super::super::view_slot_returning(handle);
        assert_eq!(host_heap.kept_by(0), None);
        assert_eq!(host_heap.made[0].load(Ordering::Acquire), 0);
        crate::resource::release_paging_test_texture(title);
    }

    fn record_as_ownerless_entry(handle: u64, view: View) {
        let [i, generation] = super::super::VIEWS.write().unwrap().entry(view);
        assert!(super::super::is_table_generation(generation));
        super::super::write_words(handle, i, generation, Some([0; 5]));
        super::super::mirror(handle, By::Write);
    }

    #[test]
    #[inline(never)]
    fn an_array_slot_kept_for_paging_whose_ownerless_view_expires_reads_a_null_array_view() {
        if !in_child(
            "descriptor::host::paging_retry_tests::an_array_slot_kept_for_paging_whose_ownerless_view_expires_reads_a_null_array_view",
        ) {
            return;
        }
        let texture2d_array_srv = [28, D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 as u32, 0x1688, 0, 0, 1, 0, 1, 0, 0];
        let PagingAgain { heap, _memory, title, handle, earlier, later, _fast, .. } =
            a_slot_of_view_made_again_while_its_texture_pages_in(false, texture2d_array_srv, record_as_ownerless_entry);
        let host_heap = heap.host().unwrap();
        let [_, i, generation] = super::super::read_record::<3>(handle);
        assert!(view_at(i, generation).is_some());
        super::super::VIEWS.write().unwrap().entry_kept(View::Constant(0x10_0000, 256), 1);
        assert!(view_at(i, generation).is_none());

        NULL_SRV_DIMENSIONS.with_borrow_mut(Vec::clear);
        unsafe { earlier.Signal(1) }.unwrap();
        unsafe { later.Signal(1) }.unwrap();
        retry_paging_slots();
        assert_eq!(PAGING_COUNT.load(Ordering::Acquire), 0);
        assert_eq!(host_heap.kept_by(0), None);
        assert_eq!(host_heap.made[0].load(Ordering::Acquire), 0);
        assert_eq!(host_heap.preserved[0].load(Ordering::Relaxed), 0);
        assert!(host_heap.preserved_nulls.lock().unwrap().is_empty());
        assert_eq!(
            NULL_SRV_DIMENSIONS.with_borrow(Clone::clone),
            [(host_heap.cpu(0).ptr, D3D12_SRV_DIMENSION_TEXTURE2DARRAY)]
        );
        crate::resource::release_paging_test_texture(title);
    }

    #[test]
    fn transient_paging_retry_miss_requeues_instead_of_dropping_preserved_view() {
        // Contended lock (Busy) ALWAYS re-queues to preserve the live resident view.
        assert_eq!(paging_miss_action(true, true, 0), PagingRetryMiss::Requeue);
        assert_eq!(paging_miss_action(true, true, MAX_TRANSIENT_PAGING_RETRIES), PagingRetryMiss::Requeue);
        assert_eq!(paging_miss_action(false, true, MAX_TRANSIENT_PAGING_RETRIES), PagingRetryMiss::Requeue);

        // Transient placed-retry miss with a preserved resident view re-queues up to MAX_TRANSIENT_PAGING_RETRIES.
        for retry in 0..MAX_TRANSIENT_PAGING_RETRIES {
            assert_eq!(paging_miss_action(true, false, retry), PagingRetryMiss::Requeue);
        }
        // Once bounded retries are exhausted (or with no preserved view), give up cleanly.
        assert_eq!(paging_miss_action(true, false, MAX_TRANSIENT_PAGING_RETRIES), PagingRetryMiss::GiveUp);
        assert_eq!(paging_miss_action(false, false, 0), PagingRetryMiss::GiveUp);
    }

    #[test]
    #[inline(never)]
    fn dynamic_slots_go_back_only_to_the_host_heap_that_gave_them() {
        if !in_child("descriptor::host::paging_retry_tests::dynamic_slots_go_back_only_to_the_host_heap_that_gave_them") {
            return;
        }
        let heap = title_heap();
        let host_heap = heap.host().unwrap();
        let at = std::ptr::from_ref::<super::super::Heap>(&heap) as usize;
        let first = host_heap.dynamic(4).unwrap();
        let free = host_heap.free.load(Ordering::Relaxed);
        super::super::release_dynamic((at, host_heap.paging_id() + 1), first, 4);
        assert_eq!(host_heap.free.load(Ordering::Relaxed), free);
        super::super::release_dynamic((at, host_heap.paging_id()), first, 4);
        assert_eq!(host_heap.free.load(Ordering::Relaxed), free + 4);
    }

    #[test]
    #[inline(never)]
    fn placed_bindless_retry_resolves_after_unrelated_history_rolls_over() {
        if !in_child("descriptor::host::paging_retry_tests::placed_bindless_retry_resolves_after_unrelated_history_rolls_over") {
            return;
        }
        let heap = title_heap();
        let host_heap = heap.host().unwrap();
        let memory = super::super::Memory::zeroed(1 << 16, 1 << 16).unwrap();
        let address = memory.address();
        let key = [3, 0, 0, 0, 16, 0, 16, 0x10001, 28, 1, 0, 2, 0, 0];
        let title = crate::resource::addressed_for_paging_test(address, &key);
        let backing = crate::resource::texture_at(address, &key).unwrap();
        let copy = crate::resource::host_copy(backing).unwrap();
        let fence = crate::residency::delay_for_test(&host().unwrap().device, &copy.texture);
        let handle = heap.handle(0).unwrap();
        let mut words = [0u32; 16];
        words[..12].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0, address as u32, (address >> 32) as u32]);
        let stamp = super::super::stage::seq();
        super::super::record(handle, View::placed(false, key, words));
        assert_eq!(PAGING_COUNT.load(Ordering::Acquire), 1);
        assert!(!host_heap.keeps(0));
        for _ in 0..5000 {
            super::super::stage::changed(0x10000, 0x20000);
        }
        assert!(super::super::stage::met_since(stamp, (address, address + 1)));

        unsafe { fence.Signal(1) }.unwrap();
        retry_paging_slots();
        assert_eq!(PAGING_COUNT.load(Ordering::Acquire), 0);
        assert_eq!(host_heap.kept_by(0), Some(copy.texture.clone()));
        crate::resource::release_paging_test_texture(title);
    }

    #[test]
    #[inline(never)]
    fn overwritten_and_freed_bindless_slots_discard_paging_retries() {
        if !in_child("descriptor::host::paging_retry_tests::overwritten_and_freed_bindless_slots_discard_paging_retries") {
            return;
        }
        let heap = title_heap();
        let host_heap = heap.host().unwrap();
        let delayed = crate::resource::committed_for_paging_test();
        let replacement = crate::resource::committed_for_paging_test();
        let delayed_copy = crate::resource::host_copy(delayed).unwrap();
        let expected = crate::resource::host_copy(replacement).unwrap();
        let fence = crate::residency::delay_for_test(&host().unwrap().device, &delayed_copy.texture);
        let overwritten = heap.handle(0).unwrap();
        let freed = heap.handle(1).unwrap();
        for handle in [overwritten, freed] {
            super::super::record(handle, View::Shader(delayed as usize, None));
        }
        assert_eq!(PAGING_COUNT.load(Ordering::Acquire), 2);
        super::super::record(overwritten, View::Shader(replacement as usize, None));
        let key = host_heap.made[0].load(Ordering::Acquire);
        assert_ne!(key, 0);
        crate::slotfree::defer(freed);

        unsafe { fence.Signal(1) }.unwrap();
        retry_paging_slots();
        assert_eq!(PAGING_COUNT.load(Ordering::Acquire), 0);
        assert_eq!(host_heap.made[0].load(Ordering::Acquire), key);
        assert_eq!(*host_heap.kept[0].lock().unwrap(), Some(expected.texture.clone()));
        assert_eq!(host_heap.made[1].load(Ordering::Acquire), 0);
        assert!(!host_heap.keeps(1));

        let dropped_fence = crate::residency::delay_for_test(&host().unwrap().device, &delayed_copy.texture);
        super::super::record(overwritten, View::Shader(delayed as usize, None));
        assert_eq!(PAGING_COUNT.load(Ordering::Acquire), 1);
        drop(heap);
        assert_eq!(PAGING_COUNT.load(Ordering::Acquire), 0);
        unsafe { dropped_fence.Signal(1) }.unwrap();

        crate::resource::release_paging_test_texture(delayed);
        crate::resource::release_paging_test_texture(replacement);
    }

    fn a_placed_buffer_written_over_a_slot_kept_for_paging_ends_the_keep(fast: bool) {
        let PagingAgain { heap, _memory, title, handle, earlier, later, _fast, .. } = a_slot_made_again_while_its_texture_pages_in(false);
        let host_heap = heap.host().unwrap();
        assert_ne!(host_heap.preserved[0].load(Ordering::Relaxed), 0);
        let address = 0x24_0000_0000u64;
        let resource = [1, 0, 0, 0, 256, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
        let desc = [39, 1, 0x1688, 0, 0, 0, 64, 0, 1, 0, address as u32, (address >> 32) as u32, 0, 0, 0, 0];
        crate::perf_flags::with_forced(crate::perf_flags::PLACED_BUFFER_FAST, fast, || {
            super::super::create_placed_srv(std::ptr::null_mut(), &resource, &desc, handle);
        });
        assert_eq!(host_heap.preserved[0].load(Ordering::Relaxed), 0);
        assert!(host_heap.preserved_nulls.lock().unwrap().is_empty());
        assert_eq!(host_heap.kept_by(0), None);
        assert_eq!(host_heap.made[0].load(Ordering::Acquire), 0);
        unsafe { earlier.Signal(1) }.unwrap();
        unsafe { later.Signal(1) }.unwrap();
        retry_paging_slots();
        assert_eq!(PAGING_COUNT.load(Ordering::Acquire), 0);
        assert_eq!(host_heap.kept_by(0), None);
        assert_eq!(host_heap.made[0].load(Ordering::Acquire), 0);
        crate::resource::release_paging_test_texture(title);
    }

    #[test]
    #[inline(never)]
    fn a_placed_buffer_written_by_the_fast_path_over_a_slot_kept_for_paging_ends_the_keep() {
        if in_child("descriptor::host::paging_retry_tests::a_placed_buffer_written_by_the_fast_path_over_a_slot_kept_for_paging_ends_the_keep") {
            a_placed_buffer_written_over_a_slot_kept_for_paging_ends_the_keep(true);
        }
    }

    #[test]
    #[inline(never)]
    fn a_placed_buffer_written_by_make_from_over_a_slot_kept_for_paging_ends_the_keep() {
        if in_child("descriptor::host::paging_retry_tests::a_placed_buffer_written_by_make_from_over_a_slot_kept_for_paging_ends_the_keep") {
            a_placed_buffer_written_over_a_slot_kept_for_paging_ends_the_keep(false);
        }
    }

    #[test]
    #[inline(never)]
    fn a_batched_remake_of_registry_slots_shares_one_view_ends_a_paging_keep_and_pages_in_as_a_single_remake() {
        if !in_child(
            "descriptor::host::paging_retry_tests::a_batched_remake_of_registry_slots_shares_one_view_ends_a_paging_keep_and_pages_in_as_a_single_remake",
        ) {
            return;
        }
        crate::perf_flags::with_forced(crate::perf_flags::BATCH_REMAKE, true, || {
            let heap = title_heap();
            let host_heap = heap.host().unwrap();
            let resource: [u32; 14] = [3, 0, 0, 0, 64, 0, 64, 1 | 1 << 16, 28, 1, 0, 0, 0, 0];
            let key = crate::resource::placed_desc_key(&resource);
            let shape = crate::texevents::handle_shape(&key, 0).unwrap();
            let address = crate::mips::HANDLE | 1 << 24 | 0xFF_FFE0;
            let shown = crate::texevents::Hosted::for_handle(&shape).unwrap();
            let texture = shown.texture(crate::texevents::Maker::Slot).unwrap().clone();
            shown.set_sent(1);
            crate::texevents::handle_shows(address, key, 0, shape, shown.clone());
            let words: [u32; 16] = [28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0, address as u32, (address >> 32) as u32, 0, 0, 0, 0];
            let view = View::placed(false, resource, words);
            let handles = [0, 1, 2].map(|i| heap.handle(i).unwrap());
            for handle in handles {
                super::super::write_mip_view(handle, view.clone());
            }
            let hits = || BATCH_SRV_HITS.with(std::cell::Cell::get);
            let state = |i: u32| {
                (
                    host_heap.made[i as usize].load(Ordering::Acquire),
                    host_heap.kept_by(i),
                    host_heap.preserved[i as usize].load(Ordering::Relaxed),
                    host_heap.preserved_nulls.lock().unwrap().contains_key(&i),
                    host_heap.null_kind[i as usize].load(Ordering::Relaxed),
                )
            };

            host_heap.preserve(0, 0x5150, &view);
            assert_eq!(state(0).2, 0x5150);
            assert!(state(0).3);
            let before = hits();
            super::super::remake_batch(&handles[..2], By::Drain, true);
            host_heap.remake(2, handles[2], By::Drain);
            assert_eq!(hits() - before, 1);
            let made = state(2).0;
            assert_ne!(made, 0);
            for i in 0..3 {
                assert_eq!(state(i), (made, Some(texture.clone()), 0, false, NULL_KIND_OTHER));
            }

            let fence = crate::residency::delay_for_test(&host().unwrap().device, &texture);
            let preserved = PAGING_BLOCKED_KEPT_PRESERVED.load(Ordering::Relaxed);
            let before = hits();
            super::super::remake_batch(&handles[..2], By::Drain, true);
            host_heap.remake(2, handles[2], By::Drain);
            assert_eq!(hits(), before);
            assert_eq!(PAGING_COUNT.load(Ordering::Acquire), 3);
            assert_eq!(PAGING_BLOCKED_KEPT_PRESERVED.load(Ordering::Relaxed), preserved);
            assert_eq!(state(0), state(2));
            assert_eq!(state(1), state(2));
            assert_eq!(state(2).0, 0);

            unsafe { fence.Signal(1) }.unwrap();
            retry_paging_slots();
            assert_eq!(PAGING_COUNT.load(Ordering::Acquire), 0);
            for i in 0..3 {
                assert_eq!(state(i), (made, Some(texture.clone()), 0, false, NULL_KIND_OTHER));
            }
            crate::texevents::handle_released(address);
        });
    }

    #[test]
    fn select_paging_entries_caps_ready_and_drains_all_lost() {
        use std::sync::atomic::AtomicUsize;
        struct CountClone<'a>(u32, &'a AtomicUsize);
        impl Clone for CountClone<'_> {
            fn clone(&self) -> Self {
                self.1.fetch_add(1, Ordering::Relaxed);
                Self(self.0, self.1)
            }
        }
        let clones = AtomicUsize::new(0);
        let mut entries = Vec::new();
        for i in 0..200u32 {
            entries.push(((1u64, i), CountClone(i, &clones), Publication::Ready));
        }
        for i in 200..215u32 {
            entries.push(((1u64, i), CountClone(i, &clones), Publication::Lost));
        }
        for i in 215..250u32 {
            entries.push(((1u64, i), CountClone(i, &clones), Publication::Waiting));
        }
        let selected = select_paging_entries(
            entries.iter().map(|(k, v, s)| (*k, v, *s)),
            RETRY_PAGING_CAP,
        );
        let ready = selected.iter().filter(|(_, _, s)| *s == Publication::Ready).count();
        let lost = selected.iter().filter(|(_, _, s)| *s == Publication::Lost).count();
        let waiting = selected.iter().filter(|(_, _, s)| *s == Publication::Waiting).count();
        assert_eq!(ready, RETRY_PAGING_CAP);
        assert_eq!(lost, 15);
        assert_eq!(waiting, 0);
        assert_eq!(clones.load(Ordering::Relaxed), RETRY_PAGING_CAP + 15);
    }
}

#[cfg(test)]
mod buffer_bitsets_tests {
    use super::BufferBitsets;

    #[test]
    fn bitsets_track_membership_and_drain_changes_across_l1_boundaries() {
        let bits = BufferBitsets::new(10_000, false);
        assert!(bits.slots().is_empty());
        assert!(bits.take_changes().is_empty());

        for &slot in &[0, 63, 64, 4095, 4096, 9999, 10_000] {
            bits.note_slot(slot, true, true);
        }
        assert_eq!(bits.slots(), vec![0, 63, 64, 4095, 4096, 9999]);
        assert_eq!(bits.take_changes(), vec![0, 63, 64, 4095, 4096, 9999]);
        assert!(bits.take_changes().is_empty());

        // Overwriting an existing buffer slot with another buffer view still marks it changed.
        bits.note_slot(4096, true, true);
        // Clearing a non-buffer slot does NOT mark it changed.
        bits.note_slot(123, false, true);
        // Clearing an active buffer slot removes membership AND marks it changed once.
        bits.note_slot(64, false, true);
        assert_eq!(bits.slots(), vec![0, 63, 4095, 4096, 9999]);
        assert_eq!(bits.take_changes(), vec![64, 4096]);
        assert!(bits.take_changes().is_empty());

        // `mark_changed_if_buffer` fires only for live buffer slots.
        assert!(!bits.mark_changed_if_buffer(64));
        assert!(bits.mark_changed_if_buffer(9999));
        assert_eq!(bits.take_changes(), vec![9999]);
    }
}

#[cfg(test)]
mod placed_buffer_fast_helper_tests {
    use super::*;

    fn placed_res(width: u64, format: u32) -> [u32; 14] {
        [1, 0, 0, 0, width as u32, (width >> 32) as u32, 1, 1 | (1 << 16), format, 1, 0, 1, 0, 0]
    }

    fn placed_srv_desc(address: u64, format: u32, first: u64, count: u32, stride: u32, flags: u32) -> [u32; 16] {
        [
            format,
            1,
            0x1688,
            0,
            first as u32,
            (first >> 32) as u32,
            count,
            stride,
            flags,
            0,
            address as u32,
            (address >> 32) as u32,
            0,
            0,
            0,
            0,
        ]
    }

    fn placed_uav_desc(address: u64, format: u32, first: u64, count: u32, stride: u32, flags: u32) -> [u32; 16] {
        [
            format,
            1,
            first as u32,
            (first >> 32) as u32,
            count,
            stride,
            0,
            0,
            flags,
            0,
            address as u32,
            (address >> 32) as u32,
            0,
            0,
            0,
            0,
        ]
    }

    #[test]
    fn placed_buffer_helpers_match_view_based_helpers_for_all_srv_and_uav_kinds() {
        let base = 0x22_0000_1000u64;
        let cases: Vec<(bool, [u32; 14], [u32; 16])> = vec![
            (false, placed_res(1024, 0), placed_srv_desc(base, 39, 4, 64, 0, 1)),
            (false, placed_res(2048, 0), placed_srv_desc(base + 0x100, 0, 2, 32, 32, 0)),
            (false, placed_res(512, 0), placed_srv_desc(base + 0x200, 42, 0, 16, 0, 0)),
            (false, placed_res(512, 0), placed_srv_desc(base + 0x300, 43, 1, 16, 0, 0)),
            (false, placed_res(512, 0), placed_srv_desc(base + 0x400, 41, 0, 16, 0, 0)),
            (true, placed_res(1024, 0), placed_uav_desc(base + 0x500, 39, 0, 64, 0, 1)),
            (true, placed_res(1024, 0), placed_uav_desc(base + 0x600, 0, 1, 16, 16, 0)),
            (true, placed_res(512, 0), placed_uav_desc(base + 0x700, 41, 0, 16, 0, 0)),
            (true, placed_res(512, 42), placed_uav_desc(base + 0x800, 0, 0, 16, 0, 0)),
        ];

        for (unordered, resource, desc) in cases {
            let view = View::placed(unordered, resource, desc);
            let elems = view_elements_placed(unordered, &desc);
            assert_eq!(elems, view_elements(&view));
            assert_eq!(elems.map(view_stride_elements), view_stride(&view));
            assert_eq!(elems.map_or(0, view_kind_elements), view_kind(&view));
            assert_eq!(null_kind_placed_buffer(unordered, &resource, &desc), null_kind_for(&view));
            assert_eq!(buffer_extent_placed(unordered, &resource, &desc), buffer_extent(&view));
        }
    }
}
