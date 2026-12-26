use larp_ui::primitives::{
    FramePacket, GlassRegion, MAX_GLASS, OutputSpec, PacketError, SLOT_BITS, SlotRange, Stamp,
};

use crate::retain::{Disposition, disposition};
use crate::ring::{RingError, UploadRing};
use crate::upload::{UploadError, write_slot};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameError {
    Ring(RingError),
    Packet(PacketError),
    Upload(UploadError),
    PendingFrame,
    NothingPending,
}

impl From<RingError> for FrameError {
    fn from(e: RingError) -> Self {
        Self::Ring(e)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shown {
    pub slot: usize,
    pub stamp: Stamp,
    pub slot_mask: u32,
    pub ranges: [SlotRange; 3],
    pub quads: u32,
    pub clips: u32,
    pub glass: [GlassRegion; MAX_GLASS],
    pub glass_count: usize,
    pub atlas_generation: u64,
}

impl Shown {
    fn of(packet: &FramePacket, slot: usize) -> Self {
        let mut glass = [GlassRegion::default(); MAX_GLASS];
        let n = packet.glass().len().min(MAX_GLASS);
        glass[..n].copy_from_slice(&packet.glass()[..n]);
        Self {
            slot,
            stamp: packet.stamp(),
            slot_mask: packet.slot_mask(),
            ranges: *packet.ranges(),
            quads: packet.quads().len() as u32,
            clips: packet.clips().len() as u32,
            glass,
            glass_count: n,
            atlas_generation: packet.atlas_generation(),
        }
    }

    pub fn glass(&self) -> &[GlassRegion] {
        &self.glass[..self.glass_count]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub shown: Shown,
    pub mask: u32,
    pub replay: bool,
}

impl Frame {
    pub fn drawn_mask(&self) -> u32 {
        SLOT_BITS
            .iter()
            .zip(self.shown.ranges)
            .filter(|(bit, range)| self.mask & **bit != 0 && range.len > 0)
            .fold(0, |m, (bit, _)| m | bit)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Pending {
    slot: usize,
    fresh: Option<Shown>,
}

#[derive(Debug)]
pub struct FrameCore {
    ring: UploadRing,
    spec: OutputSpec,
    atlas_generation: u64,
    shown: Option<Shown>,
    pending: Option<Pending>,
    missed_revisions: u64,
    rejected_packets: u64,
    last_rejection: Option<FrameError>,
    last_fence: u64,
    unfenced: bool,
}

impl FrameCore {
    pub fn new(spec: OutputSpec) -> Self {
        Self {
            ring: UploadRing::new(),
            spec,
            atlas_generation: 0,
            shown: None,
            pending: None,
            missed_revisions: 0,
            rejected_packets: 0,
            last_rejection: None,
            last_fence: 0,
            unfenced: false,
        }
    }

    pub fn spec(&self) -> OutputSpec {
        self.spec
    }

    pub fn ring(&self) -> &UploadRing {
        &self.ring
    }

    pub fn shown(&self) -> Option<&Shown> {
        self.shown.as_ref()
    }

    pub fn shown_stamp(&self) -> Option<Stamp> {
        self.shown.map(|s| s.stamp)
    }

    pub fn missed_revisions(&self) -> u64 {
        self.missed_revisions
    }

    pub fn rejected_packets(&self) -> u64 {
        self.rejected_packets
    }

    pub fn last_rejection(&self) -> Option<FrameError> {
        self.last_rejection
    }

    pub fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    pub(crate) fn forget_shown(&mut self) {
        self.shown = None;
        self.ring.unpin();
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<OutputSpec, FrameError> {
        if self.pending.is_some() {
            return Err(FrameError::PendingFrame);
        }
        self.spec = self.spec.resized(width, height);
        self.forget_shown();
        Ok(self.spec)
    }

    pub fn atlas_generation(&self) -> u64 {
        self.atlas_generation
    }

    pub fn set_atlas_generation(&mut self, generation: u64) -> Result<(), FrameError> {
        if self.pending.is_some() {
            return Err(FrameError::PendingFrame);
        }
        self.switch_atlas(generation);
        Ok(())
    }

    pub(crate) fn switch_atlas(&mut self, generation: u64) {
        self.atlas_generation = generation;
        if self.shown.is_some_and(|s| s.atlas_generation != generation) {
            self.forget_shown();
        }
    }

    pub fn last_fence(&self) -> u64 {
        self.last_fence
    }

    pub fn has_unfenced(&self) -> bool {
        self.unfenced
    }

    pub fn drop_disposition(&self, completed: u64) -> Disposition {
        disposition(
            self.last_fence,
            completed,
            self.unfenced,
            self.pending.is_some(),
        )
    }

    fn accept(&self, packet: &FramePacket) -> Result<bool, PacketError> {
        packet.validate(self.spec)?;
        if packet.atlas_generation() != self.atlas_generation {
            return Err(PacketError::AtlasGeneration {
                expected: self.atlas_generation,
                got: packet.atlas_generation(),
            });
        }
        match self.shown {
            Some(s) if packet.stamp() == s.stamp => Ok(false),
            Some(s) if packet.stamp().revision < s.stamp.revision => Err(PacketError::Stale {
                displayed: s.stamp,
                got: packet.stamp(),
            }),
            _ => Ok(true),
        }
    }

    fn reject(&mut self, e: FrameError) {
        self.rejected_packets += 1;
        self.last_rejection = Some(e);
    }

    pub fn begin(
        &mut self,
        packet: &FramePacket,
        gate: u32,
        completed_fence: u64,
        ring_bytes: &mut [u8],
    ) -> Result<Option<Frame>, FrameError> {
        if self.pending.is_some() {
            return Err(FrameError::PendingFrame);
        }
        self.ring.observe(completed_fence)?;
        if gate == 0 {
            return Ok(None);
        }
        match self.accept(packet) {
            Ok(true) => match self.ring.acquire(completed_fence) {
                Ok(slot) => match write_slot(ring_bytes, slot, packet) {
                    Ok(_) => {
                        self.ring.publish(slot)?;
                        let fresh = Shown::of(packet, slot);
                        self.pending = Some(Pending {
                            slot,
                            fresh: Some(fresh),
                        });
                        return Ok(Some(Frame {
                            shown: fresh,
                            mask: fresh.slot_mask & gate,
                            replay: false,
                        }));
                    }
                    Err(e) => {
                        self.ring.cancel(slot)?;
                        self.reject(FrameError::Upload(e));
                    }
                },
                Err(RingError::Busy) => self.missed_revisions += 1,
                Err(e) => return Err(e.into()),
            },
            Ok(false) => {}
            Err(e) => self.reject(FrameError::Packet(e)),
        }
        let Some(shown) = self.shown else {
            return Ok(None);
        };
        self.pending = Some(Pending {
            slot: shown.slot,
            fresh: None,
        });
        Ok(Some(Frame {
            shown,
            mask: shown.slot_mask & gate,
            replay: true,
        }))
    }

    pub fn commit(&mut self, fence: u64) -> Result<(), FrameError> {
        let p = self.pending.take().ok_or(FrameError::NothingPending)?;
        self.last_fence = self.last_fence.max(fence);
        match p.fresh {
            Some(fresh) => {
                self.ring.submit(p.slot, fence)?;
                self.ring.pin(p.slot)?;
                self.shown = Some(fresh);
            }
            None => self.ring.extend(p.slot, fence)?,
        }
        Ok(())
    }

    pub fn cancel(&mut self) -> Result<(), FrameError> {
        let p = self.pending.take().ok_or(FrameError::NothingPending)?;
        if p.fresh.is_some() {
            self.ring.cancel(p.slot)?;
        }
        Ok(())
    }

    /// Ends a frame whose list may have reached the queue without a fence;
    /// its slot stays out of reuse until `release_retained`.
    pub fn retain_unfenced(&mut self) -> Result<(), FrameError> {
        let p = self.pending.take().ok_or(FrameError::NothingPending)?;
        self.unfenced = true;
        self.ring.retain(p.slot)?;
        Ok(())
    }

    /// Frees retained slots once the caller has idled the queue and observed
    /// `completed_fence` after that idle.
    pub fn release_retained(&mut self, completed_fence: u64) -> Result<(), FrameError> {
        if self.pending.is_some() {
            return Err(FrameError::PendingFrame);
        }
        self.ring.observe(completed_fence)?;
        self.ring.release_retained();
        self.ring.observe(completed_fence)?;
        self.unfenced = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::{DEVICE_REMOVED_FENCE, SLOTS, SlotState, TOTAL_BYTES};
    use larp_ui::primitives::{QuadInstance, SLOT_ALL, SLOT_CORNER, SLOT_MIDDLE, SLOT_TOP};

    const SPEC: OutputSpec = OutputSpec::new(1920, 1080, 1);

    fn packet(spec: OutputSpec, revision: u64, quads: usize) -> FramePacket {
        let mut p = FramePacket::with_capacity();
        p.reset(spec, revision);
        p.begin_slot(SLOT_MIDDLE).unwrap();
        let q: QuadInstance = bytemuck::Zeroable::zeroed();
        for _ in 0..quads {
            p.push_quad(q).unwrap();
        }
        p.begin_slot(SLOT_CORNER).unwrap();
        p.push_quad(q).unwrap();
        p.finish();
        p
    }

    struct Gpu {
        next: u64,
        done: u64,
    }

    impl Gpu {
        fn submit(&mut self, core: &mut FrameCore) -> u64 {
            self.next += 1;
            core.commit(self.next).unwrap();
            self.next
        }
    }

    #[test]
    fn a_fresh_packet_is_written_then_pinned_on_commit() {
        let mut ring = vec![0u8; TOTAL_BYTES];
        let mut core = FrameCore::new(SPEC);
        let f = core
            .begin(&packet(SPEC, 1, 3), SLOT_ALL, 0, &mut ring)
            .unwrap()
            .unwrap();
        assert!(!f.replay);
        assert_eq!(f.shown.quads, 4);
        assert_eq!(core.shown_stamp(), None);
        core.commit(1).unwrap();
        assert_eq!(core.shown_stamp().unwrap().revision, 1);
        assert_eq!(core.ring().pinned(), Some(f.shown.slot));
    }

    #[test]
    fn delayed_completion_never_reuses_a_slot_the_gpu_still_reads() {
        let mut ring = vec![0u8; TOTAL_BYTES];
        let mut core = FrameCore::new(SPEC);
        let mut gpu = Gpu { next: 0, done: 0 };
        let mut owner = [0u64; SLOTS];
        for rev in 1..=40u64 {
            if rev % 4 == 0 {
                gpu.done = gpu.next.saturating_sub(1);
            }
            let f = core
                .begin(&packet(SPEC, rev, 2), SLOT_ALL, gpu.done, &mut ring)
                .unwrap()
                .unwrap();
            if !f.replay {
                assert!(owner[f.shown.slot] <= gpu.done, "slot reused early");
            }
            let fence = gpu.submit(&mut core);
            owner[f.shown.slot] = fence;
        }
        assert!(core.missed_revisions() > 0);
    }

    #[test]
    fn a_saturated_ring_replays_the_displayed_packet_and_extends_its_fence() {
        let mut ring = vec![0u8; TOTAL_BYTES];
        let mut core = FrameCore::new(SPEC);
        let mut gpu = Gpu { next: 0, done: 0 };
        core.begin(&packet(SPEC, 1, 1), SLOT_ALL, 0, &mut ring)
            .unwrap();
        gpu.submit(&mut core);
        let shown_slot = core.ring().pinned().unwrap();
        for rev in 2..=3 {
            core.begin(&packet(SPEC, rev, 1), SLOT_ALL, 0, &mut ring)
                .unwrap();
            gpu.submit(&mut core);
        }
        let shown_slot_now = core.ring().pinned().unwrap();
        assert_ne!(shown_slot_now, shown_slot);
        let f = core
            .begin(&packet(SPEC, 4, 1), SLOT_ALL, 0, &mut ring)
            .unwrap()
            .unwrap();
        assert!(f.replay);
        assert_eq!(f.shown.stamp.revision, 3);
        assert_eq!(core.missed_revisions(), 1);
        let fence = gpu.submit(&mut core);
        assert_eq!(
            core.ring().state(shown_slot_now),
            SlotState::InFlight(fence)
        );
    }

    #[test]
    fn device_removed_is_an_error_and_changes_nothing() {
        let mut ring = vec![0u8; TOTAL_BYTES];
        let mut core = FrameCore::new(SPEC);
        core.begin(&packet(SPEC, 1, 1), SLOT_ALL, 0, &mut ring)
            .unwrap();
        core.commit(1).unwrap();
        assert_eq!(
            core.begin(
                &packet(SPEC, 2, 1),
                SLOT_ALL,
                DEVICE_REMOVED_FENCE,
                &mut ring
            ),
            Err(FrameError::Ring(RingError::DeviceRemoved))
        );
        assert!(!core.has_pending());
        assert_eq!(core.shown_stamp().unwrap().revision, 1);
    }

    #[test]
    fn an_uncertain_submission_keeps_its_slot_until_the_queue_is_idle() {
        let mut ring = vec![0u8; TOTAL_BYTES];
        let mut core = FrameCore::new(SPEC);
        core.begin(&packet(SPEC, 1, 1), SLOT_ALL, 0, &mut ring)
            .unwrap();
        core.commit(1).unwrap();
        let f = core
            .begin(&packet(SPEC, 2, 1), SLOT_ALL, 1, &mut ring)
            .unwrap()
            .unwrap();
        core.retain_unfenced().unwrap();
        assert_eq!(core.ring().state(f.shown.slot), SlotState::Retained);
        assert_eq!(core.shown_stamp().unwrap().revision, 1);
        let next = core
            .begin(&packet(SPEC, 3, 1), SLOT_ALL, 1_000, &mut ring)
            .unwrap()
            .unwrap();
        assert!(!next.replay);
        assert_ne!(next.shown.slot, f.shown.slot);
        core.commit(1_001).unwrap();
        let last = core
            .begin(&packet(SPEC, 4, 1), SLOT_ALL, 1_000, &mut ring)
            .unwrap()
            .unwrap();
        assert!(!last.replay);
        core.commit(1_002).unwrap();
        let busy = core
            .begin(&packet(SPEC, 5, 1), SLOT_ALL, 1_000, &mut ring)
            .unwrap()
            .unwrap();
        assert!(busy.replay);
        assert_eq!(busy.shown.slot, last.shown.slot);
        core.retain_unfenced().unwrap();
        assert_eq!(core.ring().state(last.shown.slot), SlotState::Retained);
        assert_eq!(core.ring().state(f.shown.slot), SlotState::Retained);
        core.release_retained(2_000).unwrap();
        assert_eq!(core.ring().state(f.shown.slot), SlotState::Free);
        assert_eq!(core.ring().state(next.shown.slot), SlotState::Free);
        assert_eq!(
            core.ring().state(last.shown.slot),
            SlotState::InFlight(2_000)
        );
    }

    #[test]
    fn cancel_returns_a_fresh_reservation_and_keeps_the_old_display() {
        let mut ring = vec![0u8; TOTAL_BYTES];
        let mut core = FrameCore::new(SPEC);
        core.begin(&packet(SPEC, 1, 1), SLOT_ALL, 0, &mut ring)
            .unwrap();
        core.commit(1).unwrap();
        let f = core
            .begin(&packet(SPEC, 2, 1), SLOT_ALL, 1, &mut ring)
            .unwrap()
            .unwrap();
        assert_eq!(
            core.begin(&packet(SPEC, 3, 1), SLOT_ALL, 1, &mut ring),
            Err(FrameError::PendingFrame)
        );
        core.cancel().unwrap();
        assert_eq!(core.ring().state(f.shown.slot), SlotState::Free);
        assert_eq!(core.shown_stamp().unwrap().revision, 1);
        assert_eq!(core.cancel(), Err(FrameError::NothingPending));
        let replay = core
            .begin(&packet(SPEC, 1, 1), SLOT_ALL, 1, &mut ring)
            .unwrap()
            .unwrap();
        assert!(replay.replay);
        core.cancel().unwrap();
        assert!(core.ring().pinned().is_some());
    }

    #[test]
    fn rejected_packets_keep_the_previous_packet_on_screen() {
        let mut ring = vec![0u8; TOTAL_BYTES];
        let mut core = FrameCore::new(SPEC);
        core.begin(&packet(SPEC, 1, 1), SLOT_ALL, 0, &mut ring)
            .unwrap();
        core.commit(1).unwrap();
        let mut bad = packet(SPEC, 2, 1);
        bad.force_clips(65);
        let f = core.begin(&bad, SLOT_ALL, 1, &mut ring).unwrap().unwrap();
        assert!(f.replay);
        assert_eq!(f.shown.stamp.revision, 1);
        assert_eq!(
            core.last_rejection(),
            Some(FrameError::Packet(PacketError::ClipsFull))
        );
        core.commit(2).unwrap();
        let old = packet(SPEC, 0, 1);
        assert!(
            core.begin(&old, SLOT_ALL, 2, &mut ring)
                .unwrap()
                .unwrap()
                .replay
        );
        assert!(matches!(
            core.last_rejection(),
            Some(FrameError::Packet(PacketError::Stale { .. }))
        ));
        core.commit(3).unwrap();
        assert_eq!(core.rejected_packets(), 2);
    }

    #[test]
    fn resize_while_busy_never_replays_the_old_epoch() {
        let mut ring = vec![0u8; TOTAL_BYTES];
        let mut core = FrameCore::new(SPEC);
        for rev in 1..=3 {
            core.begin(&packet(SPEC, rev, 1), SLOT_ALL, 0, &mut ring)
                .unwrap();
            core.commit(rev).unwrap();
        }
        let spec = core.resize(1280, 720).unwrap();
        assert_eq!(spec.epoch, 2);
        assert_eq!(core.ring().pinned(), None);
        assert_eq!(
            core.begin(&packet(spec, 4, 1), SLOT_ALL, 0, &mut ring),
            Ok(None)
        );
        assert_eq!(core.missed_revisions(), 1);
        let stale = packet(SPEC, 5, 1);
        assert_eq!(core.begin(&stale, SLOT_ALL, 1, &mut ring), Ok(None));
        assert!(matches!(
            core.last_rejection(),
            Some(FrameError::Packet(PacketError::OutputMismatch { .. }))
        ));
        let f = core
            .begin(&packet(spec, 6, 1), SLOT_ALL, 1, &mut ring)
            .unwrap()
            .unwrap();
        assert!(!f.replay);
        assert_eq!(f.shown.stamp.epoch, 2);
    }

    #[test]
    fn the_gate_masks_slots_and_a_closed_gate_records_nothing() {
        let mut ring = vec![0u8; TOTAL_BYTES];
        let mut core = FrameCore::new(SPEC);
        assert_eq!(core.begin(&packet(SPEC, 1, 1), 0, 0, &mut ring), Ok(None));
        assert!(!core.has_pending());
        let f = core
            .begin(&packet(SPEC, 1, 1), SLOT_CORNER, 0, &mut ring)
            .unwrap()
            .unwrap();
        assert_eq!(f.mask, SLOT_CORNER);
        core.commit(1).unwrap();
    }

    #[test]
    fn a_dropped_core_frees_only_after_its_last_fence_or_a_proven_idle() {
        let mut ring = vec![0u8; TOTAL_BYTES];
        let mut core = FrameCore::new(SPEC);
        assert_eq!(core.drop_disposition(0), Disposition::Free);
        core.begin(&packet(SPEC, 1, 1), SLOT_ALL, 0, &mut ring)
            .unwrap();
        assert_eq!(core.drop_disposition(0), Disposition::UntilIdle);
        core.commit(4).unwrap();
        assert_eq!(core.last_fence(), 4);
        assert_eq!(core.drop_disposition(3), Disposition::After(4));
        assert_eq!(core.drop_disposition(4), Disposition::Free);
        core.begin(&packet(SPEC, 2, 1), SLOT_ALL, 4, &mut ring)
            .unwrap();
        core.retain_unfenced().unwrap();
        assert!(core.has_unfenced());
        assert_eq!(core.drop_disposition(1_000), Disposition::UntilIdle);
        core.release_retained(5).unwrap();
        assert!(!core.has_unfenced());
        assert_eq!(core.drop_disposition(5), Disposition::Free);
    }

    #[test]
    fn the_drawn_mask_is_the_gated_slots_that_hold_quads() {
        let mut ring = vec![0u8; TOTAL_BYTES];
        let mut core = FrameCore::new(SPEC);
        let p = packet(SPEC, 1, 2);
        let f = core.begin(&p, SLOT_ALL, 0, &mut ring).unwrap().unwrap();
        assert_eq!(f.drawn_mask(), SLOT_MIDDLE | SLOT_CORNER);
        core.cancel().unwrap();
        let f = core.begin(&p, SLOT_CORNER, 0, &mut ring).unwrap().unwrap();
        assert_eq!(f.drawn_mask(), SLOT_CORNER);
        core.cancel().unwrap();
        let f = core.begin(&p, SLOT_TOP, 0, &mut ring).unwrap().unwrap();
        assert_eq!(f.drawn_mask(), 0);
        core.cancel().unwrap();
        let mut opened = FramePacket::with_capacity();
        opened.reset(SPEC, 2);
        opened.begin_slot(SLOT_CORNER).unwrap();
        opened.push_quad(bytemuck::Zeroable::zeroed()).unwrap();
        opened.begin_slot(SLOT_TOP).unwrap();
        opened.finish();
        assert_eq!(opened.slot_mask(), SLOT_CORNER | SLOT_TOP);
        let f = core
            .begin(&opened, SLOT_ALL, 0, &mut ring)
            .unwrap()
            .unwrap();
        assert_eq!(f.drawn_mask(), SLOT_CORNER);
    }

    #[test]
    fn a_new_atlas_generation_drops_packets_built_for_the_old_one() {
        let mut ring = vec![0u8; TOTAL_BYTES];
        let mut core = FrameCore::new(SPEC);
        core.begin(&packet(SPEC, 1, 1), SLOT_ALL, 0, &mut ring)
            .unwrap();
        core.commit(1).unwrap();
        core.set_atlas_generation(1).unwrap();
        assert_eq!(core.shown_stamp(), None);
        assert_eq!(
            core.begin(&packet(SPEC, 2, 1), SLOT_ALL, 1, &mut ring),
            Ok(None)
        );
        assert_eq!(
            core.last_rejection(),
            Some(FrameError::Packet(PacketError::AtlasGeneration {
                expected: 1,
                got: 0
            }))
        );
    }
}
