use larp_ui::hits::{HitMap, MAX_HITS};
use larp_ui::primitives::{
    FramePacket, GlassRegion, MAX_GLASS, OutputSpec, PacketError, SlotRange, Stamp,
};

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
    atlas_revision: u64,
    hits: HitMap,
    next_hits: HitMap,
    mask: u32,
    next_mask: u32,
    shown: Option<Shown>,
    pending: Option<Pending>,
    missed_revisions: u64,
    rejected_packets: u64,
    last_rejection: Option<FrameError>,
}

impl FrameCore {
    pub fn new(spec: OutputSpec) -> Self {
        Self {
            ring: UploadRing::new(),
            spec,
            atlas_generation: 0,
            hits: HitMap::with_capacity(MAX_HITS),
            next_hits: HitMap::with_capacity(MAX_HITS),
            mask: 0,
            next_mask: 0,
            atlas_revision: 0,
            shown: None,
            pending: None,
            missed_revisions: 0,
            rejected_packets: 0,
            last_rejection: None,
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

    pub fn displayed_hits(&self) -> Option<(&HitMap, u32)> {
        self.shown.map(|_| (&self.hits, self.mask))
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

    fn forget_shown(&mut self) {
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

    pub fn uploaded(&mut self, generation: u64, revision: u64) -> Result<(), FrameError> {
        if self.pending.is_some() {
            return Err(FrameError::PendingFrame);
        }
        self.atlas_generation = generation;
        self.atlas_revision = revision;
        if self.shown.is_some_and(|s| s.atlas_generation != generation) {
            self.forget_shown();
        }
        Ok(())
    }

    fn accept(&self, packet: &FramePacket) -> Result<bool, PacketError> {
        packet.validate(self.spec)?;
        if packet.atlas_generation() != self.atlas_generation
            || packet.atlas_revision() > self.atlas_revision
            || ((self.atlas_generation == 0 || packet.atlas_revision() == 0)
                && packet
                    .quads()
                    .iter()
                    .any(|q| q.kind() == larp_ui::primitives::Kind::Glyph))
        {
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
        if gate == 0 {
            return Ok(None);
        }
        if self.pending.is_some() {
            return Err(FrameError::PendingFrame);
        }
        self.ring.observe(completed_fence)?;
        match self.accept(packet) {
            Ok(true) => match self.ring.acquire(completed_fence) {
                Ok(slot) => match write_slot(ring_bytes, slot, packet) {
                    Ok(_) => {
                        self.ring.publish(slot)?;
                        let fresh = Shown::of(packet, slot);
                        self.next_hits.copy_display(packet.hits());
                        self.next_mask = fresh.slot_mask & gate;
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
        self.next_mask = shown.slot_mask & gate;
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
        match p.fresh {
            Some(fresh) => {
                self.ring.submit(p.slot, fence)?;
                self.ring.pin(p.slot)?;
                self.shown = Some(fresh);
                std::mem::swap(&mut self.hits, &mut self.next_hits);
            }
            None => self.ring.extend(p.slot, fence)?,
        }
        self.mask = self.next_mask;
        Ok(())
    }

    pub fn cancel(&mut self) -> Result<(), FrameError> {
        let p = self.pending.take().ok_or(FrameError::NothingPending)?;
        if p.fresh.is_some() {
            self.ring.cancel(p.slot)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::{DEVICE_REMOVED_FENCE, SLOTS, SlotState, TOTAL_BYTES};
    use larp_ui::primitives::{QuadInstance, SLOT_ALL, SLOT_CORNER, SLOT_MIDDLE};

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
    fn closed_gate_and_late_glyph_and_replayed_hits() {
        let mut core = FrameCore::new(SPEC);
        let mut ring = vec![0; TOTAL_BYTES];
        let mut p = packet(SPEC, 1, 1);
        assert_eq!(core.begin(&p, 0, u64::MAX, &mut []), Ok(None));
        let text = larp_ui::text::TextSystem::new();
        p.require_atlas(text.atlas());
        core.uploaded(1, 0).unwrap();
        assert_eq!(core.begin(&p, SLOT_ALL, 0, &mut ring), Ok(None));
        core.uploaded(1, text.atlas().revision()).unwrap();
        core.begin(&p, SLOT_ALL, 0, &mut ring).unwrap().unwrap();
        assert!(core.displayed_hits().is_none());
        core.commit(1).unwrap();
        assert!(
            core.begin(&p, SLOT_CORNER, 1, &mut ring)
                .unwrap()
                .unwrap()
                .replay
        );
        core.commit(2).unwrap();
        let (hits, mask) = core.displayed_hits().unwrap();
        assert_eq!(hits.stamp(), p.stamp());
        assert_eq!(mask, SLOT_CORNER);
    }
    #[test]
    fn a_new_atlas_generation_drops_packets_built_for_the_old_one() {
        let mut ring = vec![0u8; TOTAL_BYTES];
        let mut core = FrameCore::new(SPEC);
        core.begin(&packet(SPEC, 1, 1), SLOT_ALL, 0, &mut ring)
            .unwrap();
        core.commit(1).unwrap();
        core.uploaded(1, 1).unwrap();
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
