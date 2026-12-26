use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::draw::State;
use crate::rrhit::PaneNoise;
use larp_shader_abi::emit::rr::{RR_GLASS_GATE_SLOT, RR_REFLECTION_GATE_SLOT, RR_WATER_GATE_SLOT};

use larp_shader_abi::emit::sites::sun_shadows_abi::{self, RR_ON, USER_SUN_RR, USER_SUN_SEED};

struct Latch {
    rr_until: AtomicU64,
    upscales: AtomicU32,
    recording: AtomicU64,
}

const POSTED: u64 = 1 << 32;

impl Latch {
    const fn new() -> Self {
        Self { rr_until: AtomicU64::new(0), upscales: AtomicU32::new(0), recording: AtomicU64::new(0) }
    }

    fn upscaled(&self, frame: u64, by_rr: bool) {
        self.upscales.fetch_add(1, Ordering::Relaxed);
        self.rr_until.store(if by_rr { frame.saturating_add(2) } else { 0 }, Ordering::Relaxed);
    }

    fn frame_posted(&self, token: u64) {
        if token == 0 {
            self.recording.store(POSTED | u64::from(self.upscales.load(Ordering::Relaxed)), Ordering::Release);
        }
    }

    fn recording_seed(&self) -> u32 {
        match self.recording.load(Ordering::Acquire) {
            0 => self.upscales.load(Ordering::Relaxed),
            posted => posted as u32,
        }
    }

    fn gate(&self, frame: u64, enabled: bool) -> u32 {
        if enabled && frame < self.rr_until.load(Ordering::Relaxed) { RR_ON } else { 0 }
    }
}

static LATCH: Latch = Latch::new();

pub(crate) fn upscaled(by_rr: bool) {
    LATCH.upscaled(crate::frame::current(), by_rr);
}

pub(crate) fn frame_posted(token: u64) {
    LATCH.frame_posted(token);
}

pub(crate) fn recording_seed() -> u32 {
    LATCH.recording_seed()
}

pub(crate) struct PaneScope(Arc<PaneNoise>);

impl PaneScope {
    pub(crate) fn new(noise: Arc<PaneNoise>) -> Self {
        Self(noise)
    }

    pub(crate) fn begin(&self, state: &mut State) {
        state.enter_pane(self.0.clone());
    }

    pub(crate) fn end(&self, state: &mut State) {
        state.leave_pane(&self.0);
    }

    pub(crate) fn finish(&self) {
        self.0.close();
    }
}

impl Drop for PaneScope {
    fn drop(&mut self) {
        self.finish();
    }
}

pub(crate) fn word(kind: u32, slot: u8, pane: Option<&PaneNoise>, seed: u32) -> Option<u32> {
    let enabled = match kind {
        USER_SUN_RR if matches!(slot, RR_GLASS_GATE_SLOT | RR_WATER_GATE_SLOT) => {
            return Some(if pane.is_some_and(|noise| noise.take_word(slot)) { RR_ON } else { 0 });
        }
        USER_SUN_RR if slot == RR_REFLECTION_GATE_SLOT => {
            crate::rrdecode::frontdoor::opaque_cut_active()
        }
        USER_SUN_RR => sun_shadows_abi::rr_enabled(),
        USER_SUN_SEED => return Some(seed),
        _ => return None,
    };
    Some(LATCH.gate(crate::frame::current(), enabled))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PIPELINE: usize = 31;

    fn recording() -> State {
        let mut state = State::default();
        state.reset(PIPELINE as crate::object::This);
        state
    }

    fn gate(state: &State, slot: u8) -> u32 {
        word(USER_SUN_RR, slot, state.pane_noise(), 0).unwrap()
    }

    fn scope(slot: u8) -> (Arc<PaneNoise>, PaneScope) {
        let noise = Arc::new(PaneNoise::new(PIPELINE, slot));
        (noise.clone(), PaneScope::new(noise))
    }

    #[test]
    fn pane_word_requires_the_same_recording_pipeline_and_layer() {
        let (mut state, other) = (recording(), recording());
        let (noise, scope) = scope(RR_GLASS_GATE_SLOT);
        scope.begin(&mut state);
        noise.note_dispatch();
        assert_eq!(gate(&other, RR_GLASS_GATE_SLOT), 0);
        state.set_pipeline((PIPELINE + 1) as crate::object::This);
        assert_eq!(gate(&state, RR_GLASS_GATE_SLOT), 0);
        state.set_pipeline(PIPELINE as crate::object::This);
        assert_eq!(gate(&state, RR_WATER_GATE_SLOT), 0);
        assert_eq!(noise.recorded_hashed(), Err(crate::rrhit::PanePrepassError::StockNoise));
        assert_eq!(gate(&state, RR_GLASS_GATE_SLOT), RR_ON);
        assert_eq!(noise.recorded_hashed(), Ok(()));
        scope.end(&mut state);
        assert_eq!(gate(&state, RR_GLASS_GATE_SLOT), 0);
    }

    #[test]
    fn a_reset_an_abandoned_scope_and_a_later_pane_each_end_a_pane() {
        let mut state = recording();
        let (noise, first) = scope(RR_GLASS_GATE_SLOT);
        first.begin(&mut state);
        state.reset(PIPELINE as crate::object::This);
        assert!(state.pane_noise().is_none(), "the list was reset");
        assert_eq!(Arc::strong_count(&noise), 2);

        first.begin(&mut state);
        assert_eq!(gate(&state, RR_GLASS_GATE_SLOT), RR_ON);
        drop(first);
        assert_eq!(gate(&state, RR_GLASS_GATE_SLOT), 0, "the scope went without an end");

        let (_, first) = scope(RR_GLASS_GATE_SLOT);
        let (_, second) = scope(RR_WATER_GATE_SLOT);
        first.begin(&mut state);
        second.begin(&mut state);
        first.end(&mut state);
        assert_eq!(gate(&state, RR_WATER_GATE_SLOT), RR_ON, "the end of an earlier pane leaves the later one");
    }

    #[test]
    fn the_word_holds_for_the_frame_after_an_rr_upscale_only() {
        let l = Latch::new();
        assert_eq!(l.gate(0, true), 0);
        l.upscaled(10, true);
        assert_eq!(l.gate(10, true), RR_ON);
        assert_eq!(l.gate(11, true), RR_ON);
        assert_eq!(l.gate(12, true), 0);
        assert_eq!(l.gate(11, false), 0);
        l.upscaled(11, false);
        assert_eq!(l.gate(11, true), 0);
    }

    #[test]
    fn a_frame_keeps_the_seed_it_was_posted_with_whatever_is_upscaled_meanwhile() {
        let l = Latch::new();
        assert_eq!(l.recording_seed(), 0);
        l.upscaled(1, true);
        assert_eq!(l.recording_seed(), 1, "no frame was ever posted");
        l.frame_posted(0);
        l.upscaled(2, true);
        l.upscaled(2, false);
        assert_eq!(l.recording_seed(), 1);
        l.frame_posted(9);
        assert_eq!(l.recording_seed(), 1, "a frame shown again is no new one");
        l.frame_posted(0);
        assert_eq!(l.recording_seed(), 3);
    }

    #[test]
    fn words_of_other_kinds_are_not_ours() {
        assert_eq!(word(USER_SUN_SEED, 0, None, 5), Some(5));
        assert_eq!(word(larp_shader::emit::USER_ZERO, 0, None, 5), None);
        assert_eq!(word(USER_SUN_RR + 2, 0, None, 5), None);
    }
}
