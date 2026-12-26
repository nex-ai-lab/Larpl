use super::handle::{sampler_pool, PcCutMode, PcSamplerId};
use super::heap::{LiveTracker, QueueFences, RetireTicket};
use std::collections::HashMap;
use std::fmt;
use std::panic::{self, AssertUnwindSafe};

/// A sampler's full state as D3D12 enum and bit values; equal descriptions share one heap slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PcSamplerDesc {
    pub filter: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub mip_lod_bias: u32,
    pub max_anisotropy: u32,
    pub comparison_func: u32,
    pub border_color: [u32; 4],
    pub min_lod: u32,
    pub max_lod: u32,
}

/// Why a sampler operation was refused; every refusal leaves the heap unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplerError {
    HeapFull,
    Fixed(PcSamplerId),
    NotLive(PcSamplerId),
}

impl fmt::Display for SamplerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HeapFull => f.write_str("every dynamic sampler slot is in use or waiting to retire"),
            Self::Fixed(id) => write!(f, "sampler {} is a fixed slot and is never released", id.get()),
            Self::NotLive(id) => write!(f, "sampler {} is not live", id.get()),
        }
    }
}

impl std::error::Error for SamplerError {}

#[derive(Debug)]
struct SamplerEntry {
    desc: PcSamplerDesc,
    refs: u32,
    released: Option<RetireTicket>,
}

/// The dynamic pool of the 2,048-slot sampler heap, deduplicated by description, refcounted and fence-retired
/// against a [`LiveTracker`]: `[256, 2045)` in Cuts 1–2, `[1, 2045)` in Cut 3. Slots 2045, 2046 and 2047 are the
/// fixed default, comparison and end-clamp samplers; Cuts 1–2 keep `[0, 256)` for the legacy title mirror.
#[derive(Debug)]
pub struct PcSamplerHeap {
    cut_mode: PcCutMode,
    tracker: LiveTracker,
    by_desc: HashMap<PcSamplerDesc, PcSamplerId>,
    entries: HashMap<u32, SamplerEntry>,
    free: Vec<u32>,
    retired: Vec<(u32, RetireTicket)>,
}

impl PcSamplerHeap {
    /// A Cuts 1–2 sampler pool.
    pub fn new(tracker: LiveTracker) -> Self {
        Self::new_in_mode(tracker, PcCutMode::Cuts1To2)
    }

    pub fn new_in_mode(tracker: LiveTracker, cut_mode: PcCutMode) -> Self {
        Self {
            cut_mode,
            tracker,
            by_desc: HashMap::new(),
            entries: HashMap::new(),
            free: sampler_pool(cut_mode).rev().collect(),
            retired: Vec::new(),
        }
    }

    pub fn cut_mode(&self) -> PcCutMode {
        self.cut_mode
    }

    /// The slot holding `desc`, taking a reference; `init` writes the sampler only when the slot is new.
    pub fn acquire(&mut self, desc: PcSamplerDesc, init: impl FnOnce(u32)) -> Result<PcSamplerId, SamplerError> {
        if let Some(&id) = self.by_desc.get(&desc) {
            if let Some(entry) = self.entries.get_mut(&id.get()) {
                entry.refs += 1;
            }
            return Ok(id);
        }
        let slot = self.free.pop().ok_or(SamplerError::HeapFull)?;
        let Ok(id) = PcSamplerId::new_dynamic_in_mode(slot, self.cut_mode) else {
            self.free.push(slot);
            return Err(SamplerError::HeapFull);
        };
        if let Err(payload) = panic::catch_unwind(AssertUnwindSafe(|| init(slot))) {
            self.free.push(slot);
            panic::resume_unwind(payload);
        }
        self.by_desc.insert(desc, id);
        self.entries.insert(slot, SamplerEntry { desc, refs: 1, released: None });
        Ok(id)
    }

    /// Drops one reference behind `fences`; the last one retires the slot behind every fence any reference was
    /// released behind, the per-queue maximum with the latest serial.
    pub fn release(&mut self, id: PcSamplerId, fences: QueueFences) -> Result<(), SamplerError> {
        if !id.is_dynamic_in(self.cut_mode) {
            return Err(SamplerError::Fixed(id));
        }
        let ticket = self.tracker.ticket(fences);
        let entry = self.entries.get_mut(&id.get()).ok_or(SamplerError::NotLive(id))?;
        let released = entry.released.map_or(ticket, |held| held.merge(ticket));
        entry.released = Some(released);
        entry.refs -= 1;
        if entry.refs == 0 {
            let desc = entry.desc;
            self.entries.remove(&id.get());
            self.by_desc.remove(&desc);
            self.retired.push((id.get(), released));
        }
        Ok(())
    }

    /// Frees every retired slot whose ticket has cleared; returns how many.
    pub fn reclaim(&mut self, completed: &QueueFences) -> usize {
        let horizon = self.tracker.horizon(completed);
        let before = self.retired.len();
        let mut freed = Vec::new();
        self.retired.retain(|&(slot, ticket)| {
            let clear = ticket.reclaimable(completed, horizon);
            if clear {
                freed.push(slot);
            }
            !clear
        });
        self.free.extend(freed);
        before - self.retired.len()
    }

    /// The live slot holding `desc`, if any.
    pub fn get(&self, desc: &PcSamplerDesc) -> Option<PcSamplerId> {
        self.by_desc.get(desc).copied()
    }

    pub fn live_count(&self) -> usize {
        self.entries.len()
    }

    pub fn retired_count(&self) -> usize {
        self.retired.len()
    }

    pub fn free_count(&self) -> usize {
        self.free.len()
    }
}
