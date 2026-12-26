use crate::{host::HostList, resource::HostTexture};
use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release}};

#[cfg(test)]
pub(crate) const VIEW: (usize, u64) = (1, 16);
#[cfg(test)]
pub(crate) const REFL_CBV: (usize, u64) = (0, 1032);
pub(crate) const VIEW_DESCRIPTOR_BYTES: u64 = 32;

static FULL_RES_REFL: AtomicBool = AtomicBool::new(false);

/// Updates whether the title's stochastic reflections run at full render resolution
/// (`true` for GI-Ultra / tier 3; `false` for GI-High and below, where reflections
/// populate the top-left quarter of the hit-distance texture).
pub fn set_full_res_reflections(full: bool) {
    FULL_RES_REFL.store(full, Relaxed);
}

/// Whether the title's stochastic reflections were last published as running at full render resolution.
pub fn full_res_reflections() -> bool {
    FULL_RES_REFL.load(Relaxed)
}

static HIT_DISTANCE_ENABLED: AtomicBool = AtomicBool::new(true);
static HIT_DISTANCE_INIT: std::sync::Once = std::sync::Once::new();

fn ensure_hit_distance_init() {
    HIT_DISTANCE_INIT.call_once(|| {
        let on = std::env::var("LARP_RR_HIT_DISTANCE").map_or(true, |v| !matches!(v.trim(), "0" | "off"));
        HIT_DISTANCE_ENABLED.store(on, Relaxed);
    });
}

/// Returns whether specular hit-distance capture and binding are enabled (`LARP_RR_HIT_DISTANCE`, default `true`).
pub fn hit_distance_enabled() -> bool {
    ensure_hit_distance_init();
    HIT_DISTANCE_ENABLED.load(Relaxed)
}

/// Turns the specular hit-distance guide on or off.
pub fn set_hit_distance_enabled(enabled: bool) {
    ensure_hit_distance_init();
    HIT_DISTANCE_ENABLED.store(enabled, Relaxed);
}

static REFLECTION_CUT: OnceLock<AtomicBool> = OnceLock::new();

fn reflection_cut_switch() -> &'static AtomicBool {
    REFLECTION_CUT.get_or_init(|| {
        let on = on_unless_disabled(std::env::var("LARP_RR_REFLECTION_CUT").ok().as_deref());
        AtomicBool::new(on)
    })
}

fn on_unless_disabled(value: Option<&str>) -> bool {
    value.is_none_or(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Returns whether Ray Reconstruction takes the raw reflections instead of the title's denoised ones (`LARP_RR_REFLECTION_CUT`, default `true`).
pub fn reflection_cut_enabled() -> bool {
    reflection_cut_switch().load(Relaxed)
}

/// Turns the raw reflections for Ray Reconstruction on or off.
pub fn set_reflection_cut_enabled(enabled: bool) {
    reflection_cut_switch().store(enabled, Relaxed);
}

#[doc(hidden)]
pub static RR_HASHED_FALLBACK: AtomicU64 = AtomicU64::new(0);

pub fn hashed_prepass_fell_back() -> bool {
    RR_HASHED_FALLBACK.load(Relaxed) != 0
}

pub fn reflection_cut_runs() -> bool {
    reflection_cut_enabled() && !hashed_prepass_fell_back()
}

static PANE_SWITCHES: OnceLock<[AtomicBool; 2]> = OnceLock::new();
static PANE_TOGGLES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn pane_switches() -> &'static [AtomicBool; 2] {
    PANE_SWITCHES.get_or_init(|| {
        ["LARP_RR_GLASS_CUT", "LARP_RR_WATER_CUT"].map(|key| {
            AtomicBool::new(on_unless_disabled(std::env::var(key).ok().as_deref()))
        })
    })
}

fn set_pane_cut(pane: usize, enabled: bool) {
    if pane_switches()[pane].swap(enabled, AcqRel) != enabled {
        PANE_TOGGLES[pane].fetch_add(1, Release);
    }
}

pub fn set_glass_cut_enabled(enabled: bool) {
    set_pane_cut(0, enabled);
}

pub fn set_water_cut_enabled(enabled: bool) {
    set_pane_cut(1, enabled);
}

pub fn glass_cut_enabled() -> bool {
    pane_switches()[0].load(Acquire)
}

pub fn water_cut_enabled() -> bool {
    pane_switches()[1].load(Acquire)
}

pub fn pane_toggle_epoch(layer: usize) -> u64 {
    PANE_TOGGLES[layer - 1].load(Acquire)
}

static RR_PANE_HASHED_FALLBACK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn pane_index(program: u64) -> Option<usize> {
    use larp_shader_abi::emit::rr::{RR_GLASS_GATE_SLOT, RR_WATER_GATE_SLOT, reflection_noise_slot};
    match reflection_noise_slot(program)? {
        RR_GLASS_GATE_SLOT => Some(0),
        RR_WATER_GATE_SLOT => Some(1),
        _ => None,
    }
}

pub(crate) fn hashed_fallbacks(program: u64) -> &'static AtomicU64 {
    pane_index(program).map_or(&RR_HASHED_FALLBACK, |pane| &RR_PANE_HASHED_FALLBACK[pane])
}

pub(crate) fn pane_hashed_fallback_count(pane: usize) -> u64 {
    RR_PANE_HASHED_FALLBACK[pane].load(Relaxed)
}

pub(crate) fn hashed_fallback_window(reset: bool) -> [u64; 3] {
    static BASELINE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    let totals = [&RR_HASHED_FALLBACK, &RR_PANE_HASHED_FALLBACK[0], &RR_PANE_HASHED_FALLBACK[1]];
    std::array::from_fn(|index| {
        let total = totals[index].load(Relaxed);
        let baseline = &BASELINE[index];
        let before = if reset { baseline.swap(total, Relaxed) } else { baseline.load(Relaxed) };
        total.saturating_sub(before)
    })
}

pub struct PaneNoise {
    worded: AtomicBool,
    dispatched: AtomicBool,
    closed: AtomicBool,
    submitted: AtomicBool,
    pub(crate) pipeline: usize,
    slot: u8,
}

impl PaneNoise {
    pub(crate) fn new(pipeline: usize, slot: u8) -> Self {
        Self {
            worded: AtomicBool::new(false),
            dispatched: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            submitted: AtomicBool::new(false),
            pipeline,
            slot,
        }
    }

    pub(crate) fn open(&self) -> bool {
        !self.closed.load(Acquire)
    }

    pub(crate) fn close(&self) {
        self.closed.store(true, Release);
    }

    pub(crate) fn take_word(&self, slot: u8) -> bool {
        let hashed = self.slot == slot && self.open();
        if hashed {
            self.worded.store(true, Release);
        }
        hashed
    }

    pub(crate) fn note_dispatch(&self) {
        self.dispatched.store(true, Release);
    }

    pub(crate) fn recorded_hashed(&self) -> Result<(), PanePrepassError> {
        if !self.dispatched.load(Acquire) {
            Err(PanePrepassError::Unavailable)
        } else if !self.worded.load(Acquire) {
            Err(PanePrepassError::StockNoise)
        } else {
            Ok(())
        }
    }

    pub(crate) fn ended_without_hashed_rays(&self) -> bool {
        !self.open() && self.recorded_hashed().is_err()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PanePrepassError {
    StockNoise,
    Unavailable,
    DifferentList,
}

pub(crate) fn reads_hashed_rays(meta: &crate::pipeline::pc_root::PcPassPipelineMeta, slot: u8) -> bool {
    use larp_shader_abi::{emit::sites::sun_shadows_abi::USER_SUN_RR, pc::PcPassCbvWordKind};
    meta.variant == crate::shader_cache::pc::PcVariant::RrHashed.tag()
        && meta.pass_cbv_words.iter()
            .any(|word| word.slot == slot && word.root_kind == PcPassCbvWordKind::Other(USER_SUN_RR))
}

pub unsafe fn begin_pane_prepass(command: usize, pipeline: usize, layer: usize) -> Result<PanePrepass, PanePrepassError> {
    use larp_shader_abi::emit::rr::reflection_noise_slot;
    use PanePrepassError::*;
    let program = unsafe { crate::pipeline::title_program(pipeline) }.ok_or(Unavailable)?;
    let (pane, slot) = pane_index(program).zip(reflection_noise_slot(program))
        .filter(|(pane, _)| pane + 1 == layer).ok_or(StockNoise)?;
    let host = crate::pipeline::host_pipeline(pipeline as crate::object::This).ok_or(Unavailable)?;
    if !host.pc_meta.as_ref().is_some_and(|meta| reads_hashed_rays(meta, slot)) {
        RR_PANE_HASHED_FALLBACK[pane].fetch_add(1, Relaxed);
        return Err(StockNoise);
    }
    unsafe { PanePrepass::record(command, pipeline, slot) }
}

pub fn pane_telemetry() -> bool {
    crate::rt_telemetry_dump::enabled()
}

pub unsafe fn pane_list_id(command: usize) -> Option<u64> {
    unsafe { PaneRecording::capture(command) }.map(|recording| recording.id())
}

enum PaneRecording {
    Deferred(std::sync::Weak<crate::list::ThinRecording>),
    Inline(u64),
}

impl PaneRecording {
    unsafe fn capture(command: usize) -> Option<Self> {
        let list = command as crate::object::This;
        if crate::list::is_deferred_front(list) {
            unsafe { HostList::foreign_recording(list) }.map(Self::Deferred)
        } else {
            crate::list::host_list(list).map(|host| Self::Inline(host.id()))
        }
    }

    fn matches(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Deferred(a), Self::Deferred(b)) => a.ptr_eq(b),
            (Self::Inline(a), Self::Inline(b)) => a == b,
            _ => false,
        }
    }

    fn id(&self) -> u64 {
        match self {
            Self::Deferred(recording) => recording.as_ptr() as u64,
            Self::Inline(id) => *id,
        }
    }
}

pub struct PanePrepass {
    command: usize,
    recording: PaneRecording,
    scope: Arc<crate::rr_sun::PaneScope>,
    noise: Arc<PaneNoise>,
}

impl PanePrepass {
    pub(crate) unsafe fn record(command: usize, pipeline: usize, slot: u8) -> Result<Self, PanePrepassError> {
        use PanePrepassError::*;
        let list = command as crate::object::This;
        if unsafe { HostList::title_pass_refused(list, crate::queues::FALLBACK_RR_PASS) } {
            return Err(Unavailable);
        }
        let recording = unsafe { PaneRecording::capture(command) }.ok_or(Unavailable)?;
        let noise = Arc::new(PaneNoise::new(pipeline, slot));
        let scope = Arc::new(crate::rr_sun::PaneScope::new(noise.clone()));
        let begin = scope.clone();
        let submission = pane_telemetry().then(|| noise.clone());
        if !unsafe {
            HostList::defer_foreign_pass(list, &[pipeline as crate::object::This], move |back| {
                crate::list::with_state(back, |host, state| {
                    if let Some(noise) = submission {
                        host.after_signal(move |fence| noise.submitted.store(fence.value != 0, Release));
                    }
                    begin.begin(state);
                });
            })
        } {
            return Err(Unavailable);
        }
        Ok(Self { command, recording, scope, noise })
    }

    pub unsafe fn same_recording(&self, command: usize) -> bool {
        command == self.command
            && unsafe { PaneRecording::capture(command) }.is_some_and(|other| self.recording.matches(&other))
    }

    pub unsafe fn end(&self, command: usize) -> Result<(), PanePrepassError> {
        if !unsafe { self.same_recording(command) } {
            self.scope.finish();
            return Err(PanePrepassError::DifferentList);
        }
        let end = self.scope.clone();
        if !unsafe {
            HostList::defer_foreign_pass(command as crate::object::This, &[], move |back| {
                crate::list::with_state(back, |_, state| end.end(state));
                end.finish();
            })
        } {
            self.scope.finish();
            return Err(PanePrepassError::Unavailable);
        }
        Ok(())
    }

    pub fn hashed_noise(&self) -> Result<&Arc<PaneNoise>, PanePrepassError> {
        let untranslated = matches!(self.recording, PaneRecording::Deferred(_)) && self.noise.open();
        if !untranslated {
            self.noise.recorded_hashed()?;
        }
        Ok(&self.noise)
    }

    pub fn list_id(&self) -> u64 {
        self.recording.id()
    }

    pub fn submitted(&self) -> bool {
        self.noise.submitted.load(Acquire)
    }

    pub fn dispatched(&self) -> bool {
        self.noise.dispatched.load(Acquire)
    }

    pub fn worded(&self) -> bool {
        self.noise.worded.load(Acquire)
    }
}

pub(crate) fn checked_descriptor_handle(
    base: u64,
    dwords: u64,
    heap_start: u64,
    heap_end: u64,
) -> Option<u64> {
    if heap_start == 0 || heap_end <= heap_start {
        return None;
    }
    if base < heap_start || base >= heap_end {
        return None;
    }
    if !(base - heap_start).is_multiple_of(VIEW_DESCRIPTOR_BYTES) {
        return None;
    }
    let offset = dwords.checked_mul(4)?;
    if !offset.is_multiple_of(VIEW_DESCRIPTOR_BYTES) {
        return None;
    }
    let handle = base.checked_add(offset)?;
    let record_end = handle.checked_add(VIEW_DESCRIPTOR_BYTES)?;
    (handle >= heap_start && record_end <= heap_end).then_some(handle)
}

#[cfg(test)]
pub(crate) fn read_cbv_refl_size(addr: u64, size: u32) -> Option<[f32; 2]> {
    if addr == 0 || size < 8 {
        return None;
    }
    // Never read title CPU memory inside a GPU-owned (`wcheap` / taken) buffer:
    // the GPU holds the live bytes, and `host::read_into` logs a stale-read error every frame.
    if crate::regions::touches_taken(addr as usize, 8) {
        return None;
    }
    let mut bytes = [0u8; 8];
    if !crate::host::read_into(addr as *const u8, &mut bytes) {
        return None;
    }
    Some([
        f32::from_le_bytes(bytes[0..4].try_into().ok()?),
        f32::from_le_bytes(bytes[4..8].try_into().ok()?),
    ])
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Pose {
    pub world_to_view: [[f32; 4]; 4],
    pub view_to_world: [[f32; 4]; 4],
    pub projection: [[f32; 4]; 4],
    pub jitter: [f32; 2],
    pub position: [f32; 3],
}

impl Pose {
    pub(crate) fn jitter_pixels(&self, [w, h]: [u32; 2]) -> [f32; 2] {
        [-0.5 * self.jitter[0] * w as f32, 0.5 * self.jitter[1] * h as f32]
    }
}

pub(crate) fn jitter_matches(a: [f32; 2], b: [f32; 2]) -> bool {
    (a[0] - b[0]).abs() < 0.015 && (a[1] - b[1]).abs() < 0.015
}

pub(crate) const RESOLVE: &str = "71883e40620a567a";
pub(crate) const ULTRA: &str = "4031c6c05fa7ec48";
pub(crate) const ULTRA_DEPTH: (usize, u64) = (0, 448);
/// Its GPU-synchronous camera constant buffer view: second root table, 152 dwords (+608 bytes) in.
/// Holds 51 `u32` words: row-major RH rotation (`0..16`), projection scale (`16, 21`),
/// transpose inverse (`32..48`).
pub(crate) const CAMERA_CBV: (usize, u64) = (1, 152);
/// GI Ultra moves the same camera CBV to entry 18 in the second root table.
pub(crate) const ULTRA_CAMERA_CBV: (usize, u64) = (1, 144);
/// Minimum dword count read from either camera CBV.
pub(crate) const CAMERA_CBV_WORDS: usize = 51;
const WORLD_ORIGIN_WORDS: std::ops::Range<usize> = 48..51;
/// Scene depth SRV read by the resolve at the selected full-resolution pixel.
pub(crate) const CAMERA_DEPTH: (usize, u64) = (0, 752);

#[derive(Clone, Copy)]
pub(crate) enum ResolveDispatch {
    Direct([u32; 3]),
    Indirect { max: u32, counted: bool },
}

impl ResolveDispatch {
    pub(crate) fn is_certain(self) -> bool {
        match self {
            Self::Direct(groups) => !groups.contains(&0),
            Self::Indirect { max, counted } => max == 1 && !counted,
        }
    }
}

pub(crate) struct ResolveCameraBindings {
    pub(crate) cbv: (usize, u64),
    pub(crate) depth: (usize, u64),
}

pub(crate) fn resolve_camera_bindings(program: &str) -> Option<ResolveCameraBindings> {
    let (cbv, depth) = match program {
        RESOLVE => (CAMERA_CBV, CAMERA_DEPTH),
        ULTRA => (ULTRA_CAMERA_CBV, ULTRA_DEPTH),
        _ => return None,
    };
    Some(ResolveCameraBindings { cbv, depth })
}

const FRESH_FRAMES: u64 = 2;
const CAMERA_RING: usize = 4;
/// GPU-synchronous camera view extracted from the reflection resolve CBV,
/// converted from the title's right-handed camera basis (`-Z` forward) into left-handed
/// row-vector view space (`+Z` forward, matching `dlssfg::View` and `rrdecode`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GpuCamera {
    pub(crate) eye: [f32; 3],
    pub(crate) world_to_view_lh: [[f32; 4]; 4],
    pub(crate) scale: [f32; 2],
    pub(crate) jitter: [f32; 2],
}

fn eye_of_constants(words: &[u32]) -> [f32; 3] {
    let world_origin = &words[WORLD_ORIGIN_WORDS];
    std::array::from_fn(|axis| -f32::from_bits(world_origin[axis]))
}

impl GpuCamera {
    pub(crate) fn of_constants(words: &[u32]) -> Option<Self> {
        if words.len() < CAMERA_CBV_WORDS {
            return None;
        }
        let w = |i: usize| f32::from_bits(words[i]);
        let block = |at: usize| -> [[f32; 4]; 4] {
            std::array::from_fn(|r| std::array::from_fn(|c| w(at + r * 4 + c)))
        };
        let (rotation, inverse) = (block(0), block(32));
        let dot = |a: &[f32; 4], b: &[f32; 4]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let rotation_rows = (0..3).all(|i| {
            (0..3).all(|j| (dot(&rotation[i], &rotation[j]) - f32::from(u8::from(i == j))).abs() < 1e-3)
                && rotation[i][3] == 0.0 && inverse[i][3] == 0.0
        });
        let no_translation = rotation[3] == [0.0, 0.0, 0.0, 1.0] && inverse[3] == [0.0, 0.0, 0.0, 1.0];
        let transposed = (0..3).all(|i| (0..3).all(|j| (rotation[i][j] - inverse[j][i]).abs() < 1e-4));
        if !(rotation_rows && no_translation && transposed) {
            return None;
        }
        let position = eye_of_constants(words);
        if !position.iter().all(|p| p.is_finite()) {
            return None;
        }
        let scale = [w(16), w(21)].map(|s| if s.is_finite() && s > 0.0 { s } else { 0.0 });
        let mut camera = Self::from_rh_pose(rotation, position, scale)?;
        camera.jitter = [w(24), w(25)];
        Some(camera)
    }

    pub(crate) fn jitter_matches_pixels(&self, render: [u32; 2], title_jitter: [f32; 2]) -> bool {
        let cam_jitter = [
            self.jitter[0] * render[0] as f32 * -0.5,
            self.jitter[1] * render[1] as f32 * 0.5,
        ];
        jitter_matches(cam_jitter, title_jitter)
    }

    /// Both RR routes pass a world-space eye here, after decoding their own CBV.
    pub(crate) fn from_rh_pose(rotation: [[f32; 4]; 4], position: [f32; 3], scale: [f32; 2]) -> Option<Self> {
        // Convert RH (`-Z` forward, column 2 = back) -> LH (`+Z` forward, column 2 = forward = -back),
        // then populate row 3 (`-pos * R_lh`) so `[pos, 1] * WTV_lh == [0, 0, 0, 1]`.
        let mut world_to_view_lh = rotation;
        for row in world_to_view_lh.iter_mut().take(3) {
            row[2] = -row[2];
        }
        for j in 0..3 {
            // Match the viewport inverse, which takes the dot product in f64.
            world_to_view_lh[3][j] = -(0..3)
                .map(|i| f64::from(position[i]) * f64::from(world_to_view_lh[i][j]))
                .sum::<f64>() as f32;
        }
        world_to_view_lh[3][3] = 1.0;
        if !world_to_view_lh.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        Some(Self { eye: position, world_to_view_lh, scale, jitter: [0.0; 2] })
    }
}

#[derive(Clone, Copy, Debug)]
struct CameraEntry {
    frame: u64,
    seq: u64,
    camera: GpuCamera,
    consumed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum CameraTake {
    Found(GpuCamera),
    Ambiguous,
    Empty,
}

fn wtv_distance(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> Option<(f32, f32)> {
    if !b.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    let mut rot_err = 0.0f32;
    for r in 0..3 {
        for c in 0..3 {
            rot_err = rot_err.max((a[r][c] - b[r][c]).abs());
        }
    }
    let mut trans_err = 0.0f32;
    for c in 0..3 {
        trans_err = trans_err.max((a[3][c] - b[3][c]).abs());
    }
    Some((rot_err, trans_err))
}

/// 4-slot sequence-ordered GPU camera ring so pipelined Frame `N+1` recording `71883e40`
/// before Frame `N` calls `dlss::dispatch()` never overwrites Frame `N`'s camera or silently
/// hands Frame `N+1`'s camera to Frame `N`.
///
/// Because `crate::frame::current()` is a single monotonic global counter (`c0 <= f1 <= c2`
/// during an inversion), keying solely by `frame::current()` cannot separate Frame `N` from
/// Frame `N+1`. Instead:
/// - Every `note` gets a monotonic `seq` without overwriting prior frames on the same tick.
/// - When exactly one fresh unconsumed camera exists (or all fresh unconsumed cameras are
///   identical), it is returned unambiguously.
/// - When `>= 2` distinct fresh unconsumed cameras exist, callers disambiguate with the
///   calling thread's viewport camera (`dlssfg::camera_matrices`) outside the lock, or return
///   `None` (falling back to `dlssfg::camera_matrices` / `LAST_VALID_RR_CAMERA`) rather than
///   binding the wrong frame.
struct GpuCameraRing {
    entries: [Option<CameraEntry>; CAMERA_RING],
    taken_frame: u64,
    next_seq: u64,
    /// Counts consecutive unresolved ambiguous takes so a skipped-dispatch backlog without a
    /// CPU camera hint self-heals by draining instead of wedging permanently.
    consecutive_ambiguous: u8,
}

impl GpuCameraRing {
    const fn new() -> Self {
        Self { entries: [None; CAMERA_RING], taken_frame: 0, next_seq: 0, consecutive_ambiguous: 0 }
    }

    fn note(&mut self, camera: GpuCamera, frame: u64) {
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        let entry = CameraEntry { frame, seq: self.next_seq, camera, consumed: false };
        if let Some(empty) = self.entries.iter().position(Option::is_none) {
            self.entries[empty] = Some(entry);
            return;
        }
        // Reuse a spent slot before evicting a still-pending frame.
        if let Some(spent) = self.entries.iter_mut().find(|slot| slot.is_some_and(|e| e.consumed)) {
            *spent = Some(entry);
            return;
        }
        // Ring full: evict the oldest sequence number (smallest `seq`).
        if let Some((victim, _)) = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(idx, e)| e.map(|e| (idx, e.seq)))
            .min_by_key(|&(_, seq)| seq)
        {
            self.entries[victim] = Some(entry);
        }
    }

    fn fresh_unconsumed_indices(
        &mut self,
        current_frame: u64,
        expected_jitter: Option<([u32; 2], [f32; 2])>,
    ) -> ([usize; CAMERA_RING], usize) {
        let mut indices = [0usize; CAMERA_RING];
        let mut count = 0usize;
        let expected_jitter = expected_jitter.filter(|(render, _)| !render.contains(&0));
        for (idx, entry) in self.entries.iter_mut().enumerate() {
            let Some(entry) = entry.as_mut().filter(|entry| !entry.consumed) else { continue };
            if let Some((render, title_jitter)) = expected_jitter {
                if entry.frame.saturating_add(FRESH_FRAMES) < current_frame {
                    entry.consumed = true;
                    continue;
                }
                if entry.frame > current_frame || !entry.camera.jitter_matches_pixels(render, title_jitter) {
                    continue;
                }
                if title_jitter == [0.0; 2] && entry.frame != current_frame {
                    continue;
                }
            }
            if entry.frame.abs_diff(current_frame) <= FRESH_FRAMES {
                indices[count] = idx;
                count += 1;
            }
        }
        indices[..count].sort_by_key(|&idx| self.entries[idx].map_or(u64::MAX, |e| e.seq));
        (indices, count)
    }

    fn oldest_on_tick(&self, indices: &[usize], current_frame: u64) -> Option<CameraEntry> {
        indices.iter().filter_map(|&idx| self.entries[idx]).find(|e| e.frame == current_frame)
    }

    fn all_same(&self, indices: &[usize]) -> Option<CameraEntry> {
        let mut entries = indices.iter().filter_map(|&idx| self.entries[idx]);
        let first = entries.next()?;
        entries.all(|e| e.camera == first.camera).then_some(first)
    }

    fn stationary(&self, indices: &[usize], current_frame: u64) -> Option<CameraEntry> {
        let first = self.all_same(indices)?;
        let newest_before =
            || indices.iter().rev().filter_map(|&idx| self.entries[idx]).find(|e| e.frame < current_frame);
        Some(self.oldest_on_tick(indices, current_frame).or_else(newest_before).unwrap_or(first))
    }

    fn consume(&mut self, taken: CameraEntry, current_frame: u64, matching: Option<&[usize]>) -> GpuCamera {
        for (index, entry) in self.entries.iter_mut().enumerate() {
            let Some(e) = entry else { continue };
            let superseded = e.seq < taken.seq && match matching {
                Some(indices) => e.frame <= taken.frame && indices.contains(&index),
                None => e.frame <= current_frame,
            };
            e.consumed |= superseded || e.seq == taken.seq;
        }
        self.consecutive_ambiguous = 0;
        self.taken_frame = taken.frame;
        taken.camera
    }

    fn try_take_unambiguous(
        &mut self,
        current_frame: u64,
        expected_jitter: Option<([u32; 2], [f32; 2])>,
    ) -> CameraTake {
        let (indices, count) = self.fresh_unconsumed_indices(current_frame, expected_jitter);
        let indices = &indices[..count];
        if indices.is_empty() {
            self.consecutive_ambiguous = 0;
            return CameraTake::Empty;
        }
        let matching = expected_jitter.filter(|(size, _)| !size.contains(&0)).map(|_| indices);
        self.stationary(indices, current_frame)
            .map_or(CameraTake::Ambiguous, |taken| CameraTake::Found(self.consume(taken, current_frame, matching)))
    }

    /// Resolves an ambiguous set of `>= 2` distinct fresh unconsumed cameras using an optional
    /// LH `world_to_view` hint from the calling thread's viewport record.
    /// A unique hint consumes the chosen camera and superseded candidates. With
    /// expected jitter, earlier sequence numbers can still name another frame.
    /// - When the candidate set shrank to identical entries while unlocked and `hint_wtv` is
    ///   present, still validates against `hint_wtv` so a concurrent consumer retiring `N` cannot
    ///   hand `N+1` to `N`.
    /// - When unresolved (`hint_wtv` absent or non-unique), drains the whole batch if a backlog
    ///   is evident (`count >= 3` or 2 consecutive unresolved takes), otherwise retires only the
    ///   oldest entry and returns `None`.
    fn resolve_ambiguous(
        &mut self,
        current_frame: u64,
        expected_jitter: Option<([u32; 2], [f32; 2])>,
        hint_wtv: Option<&[[f32; 4]; 4]>,
    ) -> Option<GpuCamera> {
        const MAX_ROT_ERR: f32 = 1e-2;
        const MAX_TRANS_ERR: f32 = 0.05;

        let (indices, count) = self.fresh_unconsumed_indices(current_frame, expected_jitter);
        if count == 0 {
            self.consecutive_ambiguous = 0;
            return None;
        }
        let matching = expected_jitter.filter(|(size, _)| !size.contains(&0)).map(|_| &indices[..count]);
        let hint_matches = |camera: &GpuCamera| {
            hint_wtv.is_none_or(|hint| {
                wtv_distance(&camera.world_to_view_lh, hint)
                    .is_some_and(|(rot, trans)| rot <= MAX_ROT_ERR && trans <= MAX_TRANS_ERR)
            })
        };
        if let Some(taken) = self.stationary(&indices[..count], current_frame) {
            // If a caller supplied a viewport hint and a concurrent consumer shrank the set
            // while unlocked, verify the sole remaining camera still matches the caller's hint
            // before accepting or consuming it.
            return hint_matches(&taken.camera).then(|| self.consume(taken, current_frame, matching));
        }

        if let Some(hint) = hint_wtv {
            // Require a close match (<= 0.01 rotation component, <= 0.05 m translation) that
            // is strictly better than every other distinct camera candidate.
            let mut best: Option<(usize, u64, f32, f32, f32, GpuCamera)> = None;
            for &idx in &indices[..count] {
                let e = self.entries[idx].unwrap();
                let Some((rot_err, trans_err)) = wtv_distance(&e.camera.world_to_view_lh, hint) else {
                    best = None;
                    break;
                };
                let score = rot_err * 100.0 + trans_err;
                if best.is_none_or(|(_, _, best_score, ..)| score < best_score) {
                    best = Some((idx, e.seq, score, rot_err, trans_err, e.camera));
                }
            }
            if let Some((best_idx, best_seq, best_score, rot_err, trans_err, best_cam)) = best
                && rot_err <= MAX_ROT_ERR
                && trans_err <= MAX_TRANS_ERR
            {
                let unique = indices[..count].iter().all(|&idx| {
                    let e = self.entries[idx].unwrap();
                    if e.camera == best_cam {
                        return true;
                    }
                    let Some((other_rot, other_trans)) = wtv_distance(&e.camera.world_to_view_lh, hint) else {
                        return false;
                    };
                    let other_score = other_rot * 100.0 + other_trans;
                    other_score > best_score * 2.0 + 1e-4
                });
                if unique {
                    if matching.is_some() {
                        let taken = self.entries[best_idx]?;
                        return Some(self.consume(taken, current_frame, matching));
                    }
                    // Consume the matched entry and any older unconsumed entries (draining
                    // skipped-dispatch backlog) while preserving newer pipelined entries.
                    for &idx in &indices[..count] {
                        if let Some(e) = self.entries[idx].as_mut()
                            && e.seq <= best_seq
                        {
                            e.consumed = true;
                        }
                    }
                    self.consecutive_ambiguous = 0;
                    self.taken_frame = self.entries[best_idx]?.frame;
                    return Some(best_cam);
                }
            }
        }

        // A jitter-qualified miss has no evidence that one pose superseded
        // another. Let the matching entries expire or be resolved by a hint.
        if matching.is_some() {
            return None;
        }

        // Unresolved ambiguity: if a backlog accumulated (>= 3 entries or 2 consecutive
        // unresolved takes), drain the batch so subsequent normal frames recover cleanly
        // instead of wedging permanently; otherwise retire only the oldest entry (preserving N+1).
        self.consecutive_ambiguous = self.consecutive_ambiguous.saturating_add(1);
        if count >= 3 || self.consecutive_ambiguous >= 2 {
            for &idx in &indices[..count] {
                if let Some(e) = self.entries[idx].as_mut() {
                    e.consumed = true;
                }
            }
            self.consecutive_ambiguous = 0;
        } else if let Some(e) = self.entries[indices[0]].as_mut() {
            e.consumed = true;
        }
        None
    }

    fn clear(&mut self) {
        self.entries = [None; CAMERA_RING];
        self.next_seq = 0;
        self.consecutive_ambiguous = 0;
    }
}

static GPU_CAMERA: Mutex<GpuCameraRing> = Mutex::new(GpuCameraRing::new());

pub(crate) struct ResolveCamera {
    pub rr: GpuCamera,
    pub pose: Pose,
}

pub(crate) fn read_cbv_camera(addr: u64, size: u32) -> Option<ResolveCamera> {
    let want = CAMERA_CBV_WORDS * 4;
    if addr == 0 || (size as usize) < want {
        return None;
    }
    if crate::regions::touches_taken(addr as usize, want) {
        return None;
    }
    let mut bytes = [0u8; CAMERA_CBV_WORDS * 4];
    if !crate::host::read_into(addr as *const u8, &mut bytes) {
        return None;
    }
    let words: [u32; CAMERA_CBV_WORDS] = std::array::from_fn(|i| {
        u32::from_le_bytes([bytes[i * 4], bytes[i * 4 + 1], bytes[i * 4 + 2], bytes[i * 4 + 3]])
    });
    let rr = GpuCamera::of_constants(&words)?;
    let word = |i: usize| f32::from_bits(words[i]);
    let matrix = |at| std::array::from_fn(|r| std::array::from_fn(|c| word(at + r * 4 + c)));
    let mut projection: [[f32; 4]; 4] = matrix(16);
    let jitter = [projection[2][0], projection[2][1]];
    projection[2][0] = 0.0;
    projection[2][1] = 0.0;
    let pose = Pose {
        world_to_view: matrix(0), view_to_world: matrix(32), projection, jitter,
        position: rr.eye,
    };
    Some(ResolveCamera { rr, pose })
}

const FG_CAMERA_RING: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FgResolveKey {
    tick: u64,
    depth: u64,
    render: u64,
}

impl FgResolveKey {
    fn of(depth: &Arc<HostTexture>, tick: u64) -> Self {
        Self {
            tick,
            depth: depth.id,
            render: depth.depth_render(),
        }
    }
}

#[derive(Clone, Copy)]
struct FgResolve {
    key: FgResolveKey,
    seq: u64,
    submitted: bool,
    pose: Pose,
}

impl FgResolve {
    fn may_serve(&self, upscale: FgResolveKey) -> bool {
        self.submitted && self.key.render == upscale.render
    }

    fn may_conflict(&self, upscale: FgResolveKey) -> bool {
        self.key.depth == upscale.depth
            && upscale.tick.checked_sub(self.key.tick).is_some_and(|age| age <= 1)
            && (self.may_serve(upscale) || !self.submitted)
    }
}

#[derive(Clone, Copy)]
struct FgEvicted {
    tick: u64,
    depth: Option<u64>,
}

impl FgEvicted {
    fn with(before: Option<Self>, key: FgResolveKey) -> Self {
        match before {
            Some(before) if before.tick + 1 >= key.tick => Self {
                tick: before.tick.max(key.tick),
                depth: before.depth.filter(|&depth| depth == key.depth),
            },
            _ => Self { tick: key.tick, depth: Some(key.depth) },
        }
    }

    fn may_have_served(self, upscale: FgResolveKey, same_tick: bool) -> bool {
        self.tick.saturating_add(u64::from(!same_tick)) >= upscale.tick
            && self.depth.is_none_or(|depth| depth == upscale.depth)
    }
}

#[derive(Clone, Copy, Debug)]
struct FgCapture {
    seq: Option<u64>,
    submitted: bool,
    pooled: bool,
    list: u64,
    tick: u64,
    depth: u64,
}

struct FgCameraRing {
    entries: [Option<FgResolve>; FG_CAMERA_RING],
    next_seq: u64,
    evicted: Option<FgEvicted>,
    last: Option<FgCapture>,
}

impl FgCameraRing {
    const fn new() -> Self {
        Self { entries: [None; FG_CAMERA_RING], next_seq: 0, evicted: None, last: None }
    }

    fn note(&mut self, key: FgResolveKey, pose: Pose) -> u64 {
        for slot in &mut self.entries {
            slot.take_if(|entry| entry.key.tick + 1 < key.tick);
        }
        self.next_seq += 1;
        let entry = FgResolve { key, seq: self.next_seq, submitted: false, pose };
        let oldest = self.entries.iter_mut().min_by_key(|slot| slot.map_or(0, |entry| entry.seq));
        if let Some(evicted) = oldest.and_then(|slot| slot.replace(entry)) {
            self.evicted = Some(FgEvicted::with(self.evicted, evicted.key));
        }
        self.next_seq
    }

    fn publish(&mut self, seq: u64, render: u64) {
        if let Some(entry) = self.entries.iter_mut().flatten().find(|entry| entry.seq == seq) {
            entry.submitted = true;
            entry.key.render = render;
        }
        if let Some(last) = self.last.as_mut().filter(|last| last.seq == Some(seq)) {
            last.submitted = true;
        }
    }

    fn cancel(&mut self, seq: u64) {
        for slot in &mut self.entries {
            slot.take_if(|entry| !entry.submitted && entry.seq == seq);
        }
        self.last.take_if(|last| !last.submitted && last.seq == Some(seq));
    }

    fn take<T>(
        &mut self,
        key: FgResolveKey,
        validate: impl Fn(&Pose) -> Option<T>,
    ) -> Option<T> {
        let mut oldest_match: Option<(u64, T)> = None;
        let mut max_eligible_seq = 0;
        let mut pose = None;
        let mut one_pose = true;
        let candidates = self.entries.each_ref().map(|slot| {
            let entry = slot.as_ref()?;
            if !entry.may_conflict(key) || (entry.key.tick != key.tick && entry.pose.jitter == [0.0; 2]) {
                return None;
            }
            validate(&entry.pose).map(|view| (entry, view))
        });
        let same_tick = candidates.iter().flatten()
            .any(|(entry, _)| entry.key.tick == key.tick && entry.may_serve(key));
        for (entry, view) in candidates.into_iter().flatten() {
            if same_tick && entry.key.tick != key.tick {
                continue;
            }
            max_eligible_seq = max_eligible_seq.max(entry.seq);
            one_pose &= *pose.get_or_insert(entry.pose) == entry.pose;
            if entry.may_serve(key) && oldest_match.as_ref().is_none_or(|(seq, _)| entry.seq < *seq) {
                oldest_match = Some((entry.seq, view));
            }
        }
        let spent = if one_pose { oldest_match.as_ref().map_or(0, |(seq, _)| *seq) } else { max_eligible_seq };
        for slot in &mut self.entries {
            slot.take_if(|entry| {
                entry.key.depth == key.depth
                    && if same_tick {
                        entry.key.tick < key.tick || (entry.key.tick == key.tick && entry.seq <= spent)
                    } else {
                        entry.key.tick <= key.tick && entry.seq <= spent
                    }
            });
        }
        let certain = one_pose && !self.evicted.is_some_and(|evicted| evicted.may_have_served(key, same_tick));
        oldest_match.filter(|_| certain).map(|(_, view)| view)
    }
}

static FG_GPU_CAMERA: Mutex<FgCameraRing> = Mutex::new(FgCameraRing::new());

fn fg_ring() -> std::sync::MutexGuard<'static, FgCameraRing> {
    FG_GPU_CAMERA.lock().unwrap_or_else(|p| p.into_inner())
}

struct PendingFgCamera {
    seq: u64,
    depth: Arc<HostTexture>,
    published: std::cell::Cell<bool>,
}

impl PendingFgCamera {
    fn publish(&self) {
        self.published.set(true);
        fg_ring().publish(self.seq, self.depth.depth_render());
    }
}

impl Drop for PendingFgCamera {
    fn drop(&mut self) {
        if !self.published.get() {
            fg_ring().cancel(self.seq);
        }
    }
}

pub(crate) fn note_fg_camera(list: &HostList, depth: Option<Arc<HostTexture>>, pose: Pose) {
    let key = depth.as_ref().map(|depth| FgResolveKey::of(depth, crate::frame::current()));
    let seq = {
        let mut ring = fg_ring();
        let seq = key.map(|key| ring.note(key, pose));
        ring.last = Some(FgCapture {
            seq,
            submitted: false,
            pooled: depth.as_ref().is_some_and(|depth| depth.pooled()),
            list: list.id(),
            tick: crate::frame::current(),
            depth: key.map_or(0, |key| key.depth),
        });
        seq
    };
    if let Some((depth, seq)) = depth.zip(seq) {
        let pending = PendingFgCamera { seq, depth, published: std::cell::Cell::new(false) };
        list.defer_host(move || pending.publish());
    }
}

pub(crate) fn take_fg_camera<T>(
    depth: &Arc<HostTexture>,
    recorded_on: u64,
    recorded_at: u64,
    validate: impl Fn(&Pose) -> Option<T>,
) -> Option<T> {
    let key = FgResolveKey::of(depth, recorded_at);
    let (view, last) = {
        let mut ring = fg_ring();
        (ring.take(key, validate), ring.last)
    };
    if view.is_none() {
        say_first_fg_miss(last, recorded_on, key);
    }
    view
}

fn say_first_fg_miss(last: Option<FgCapture>, take_list: u64, key: FgResolveKey) {
    static SAID: [std::sync::Once; 2] = [const { std::sync::Once::new() }; 2];
    let said = &SAID[usize::from(last.is_some())];
    if said.is_completed() {
        return;
    }
    let (take_tick, take_depth) = (key.tick, key.depth);
    said.call_once(|| match last {
        None => tracing::info!(
            take_list,
            take_tick,
            take_depth = format_args!("{take_depth:#x}"),
            "LARP_FG_CAMERA=synced: an upscale found no captured camera yet"
        ),
        Some(note) => tracing::info!(
            depth_found = note.seq.is_some(),
            submitted = note.submitted,
            pooled = note.pooled,
            note_list = note.list,
            take_list,
            note_tick = note.tick,
            take_tick,
            note_depth = format_args!("{:#x}", note.depth),
            take_depth = format_args!("{take_depth:#x}"),
            "LARP_FG_CAMERA=synced: the first upscale that takes no captured camera"
        ),
    });
}

pub(crate) fn note_camera(camera: GpuCamera, frame: u64) {
    GPU_CAMERA.lock().unwrap_or_else(|e| e.into_inner()).note(camera, frame);
}

/// Takes an RR camera with the dispatch's unnegated jitter in pixels, when available.
pub(crate) fn take_camera_with_jitter(
    current_frame: u64,
    expected_jitter: Option<([u32; 2], [f32; 2])>,
    hint_wtv: impl FnOnce() -> Option<[[f32; 4]; 4]>,
) -> Option<(GpuCamera, u64)> {
    let mut ring = GPU_CAMERA.lock().unwrap_or_else(|e| e.into_inner());
    match ring.try_take_unambiguous(current_frame, expected_jitter) {
        CameraTake::Found(cam) => return Some((cam, ring.taken_frame.abs_diff(current_frame))),
        CameraTake::Empty => return None,
        CameraTake::Ambiguous => {}
    }
    drop(ring);
    let hint = hint_wtv();
    let mut ring = GPU_CAMERA.lock().unwrap_or_else(|e| e.into_inner());
    let cam = ring.resolve_ambiguous(current_frame, expected_jitter, hint.as_ref())?;
    Some((cam, ring.taken_frame.abs_diff(current_frame)))
}

pub(crate) fn clear_camera() {
    GPU_CAMERA.lock().unwrap_or_else(|e| e.into_inner()).clear();
}
#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::*};
    #[test]
    fn resolve_camera_cbv_lookup_uses_each_programs_table_entry() {
        assert_eq!(resolve_camera_bindings(RESOLVE).unwrap().cbv, (1, 152));
        assert_eq!(resolve_camera_bindings(ULTRA).unwrap().cbv, (1, 144));
        assert!(resolve_camera_bindings("63381c3250b287fa").is_none());
    }

    #[test]
    fn fg_resolve_depth_selection_follows_the_camera_program() {
        assert_eq!(resolve_camera_bindings(RESOLVE).unwrap().depth, (0, 752));
        assert_eq!(resolve_camera_bindings(ULTRA).unwrap().depth, (0, 448));
    }

    fn posed(jitter: f32) -> Pose {
        let identity = std::array::from_fn(|r| std::array::from_fn(|c| f32::from(u8::from(r == c))));
        Pose {
            world_to_view: identity, view_to_world: identity,
            position: [5000.0, 0.0, 0.0], projection: identity, jitter: [jitter, 0.0],
        }
    }

    fn jitter_of(pose: &Pose) -> Option<f32> {
        Some(pose.jitter[0])
    }

    impl FgCameraRing {
        fn note_submitted(&mut self, key: FgResolveKey, pose: Pose) {
            let seq = self.note(key, pose);
            self.publish(seq, key.render);
        }
    }

    #[test]
    fn fg_camera_ring_pairs_an_upscale_by_depth_and_tick_across_lists_and_refuses_ambiguity() {
        let of_jitter = |jitter: f32| move |pose: &Pose| (pose.jitter[0] == jitter).then_some(jitter);
        let n = FgResolveKey { tick: 7, depth: 42, render: 5 };
        let next = FgResolveKey { tick: 8, ..n };
        let other_view = FgResolveKey { depth: 43, render: 6, ..n };

        let mut ring = FgCameraRing::new();
        let take = |ring: &mut FgCameraRing, key| ring.take(key, jitter_of);
        ring.note_submitted(n, posed(0.1));
        assert_eq!(take(&mut ring, other_view), None);
        assert_eq!(take(&mut ring, FgResolveKey { tick: 6, ..n }), None);
        assert_eq!(take(&mut ring, FgResolveKey { tick: 9, ..n }), None);
        assert_eq!(ring.take(n, of_jitter(0.2)), None);
        assert_eq!(ring.take(n, of_jitter(0.1)), Some(0.1));
        assert_eq!(take(&mut ring, n), None);

        ring.note_submitted(n, posed(0.1));
        assert_eq!(ring.take(next, of_jitter(0.1)), Some(0.1));

        ring.note_submitted(n, posed(0.1));
        ring.note_submitted(n, posed(0.2));
        assert_eq!(ring.take(n, of_jitter(0.1)), Some(0.1));
        assert_eq!(ring.take(n, of_jitter(0.2)), Some(0.2));

        ring.note_submitted(n, posed(0.1));
        ring.note_submitted(n, posed(0.2));
        assert_eq!(ring.take(n, of_jitter(0.2)), Some(0.2));
        assert_eq!(take(&mut ring, n), None);

        for jitter in [0.1, 0.1] {
            ring.note_submitted(n, posed(jitter));
        }
        assert_eq!([(); 3].map(|()| take(&mut ring, n)), [Some(0.1), Some(0.1), None]);

        for jitter in [0.1, 0.2, 0.1] {
            ring.note_submitted(n, posed(jitter));
        }
        assert_eq!([(); 2].map(|()| take(&mut ring, n)), [None; 2]);
    }

    #[test]
    fn fg_camera_ring_requires_current_tick_without_jitter() {
        let key = FgResolveKey { tick: 8, depth: 42, render: 5 };
        let older = FgResolveKey { tick: 7, ..key };
        let mut ring = FgCameraRing::new();
        ring.note_submitted(older, posed(0.0));
        assert_eq!(ring.take(key, jitter_of), None);
        ring.note_submitted(key, posed(0.0));
        assert_eq!(ring.take(key, jitter_of), Some(0.0));
        assert_eq!(ring.take(older, jitter_of), None);
    }

    #[test]
    fn fg_camera_ring_prefers_a_validated_current_tick_over_older_poses() {
        let key = FgResolveKey { tick: 8, depth: 42, render: 5 };
        let older = FgResolveKey { tick: 7, ..key };
        let mut ring = FgCameraRing::new();
        ring.note_submitted(key, posed(0.2));
        ring.note_submitted(older, posed(0.1));
        assert_eq!(ring.take(key, jitter_of), Some(0.2));
        assert_eq!(ring.take(older, jitter_of), None);

        ring.note_submitted(older, posed(0.1));
        ring.note_submitted(key, posed(0.2));
        assert_eq!(ring.take(key, |pose| (pose.jitter[0] == 0.1).then_some(0.1)), Some(0.1));

        ring.note_submitted(key, posed(0.3));
        assert_eq!(ring.take(key, jitter_of), None, "same-tick poses still conflict");
    }

    #[test]
    fn fg_camera_ring_retires_every_conflicting_camera_whatever_slot_it_lies_in() {
        let unrelated = FgResolveKey { tick: 7, depth: 9, render: 1 };
        let key = FgResolveKey { tick: 7, depth: 42, render: 2 };
        let (a, b) = (posed(0.1), posed(0.2));
        let mut ring = FgCameraRing::new();
        ring.note_submitted(unrelated, a);
        ring.note_submitted(key, a);
        ring.note_submitted(key, b);
        assert_eq!(ring.take(unrelated, jitter_of), Some(0.1));
        ring.note_submitted(key, a);
        let held = |ring: &FgCameraRing| ring.entries.map(|entry| entry.map_or(0, |entry| entry.seq));
        assert_eq!(held(&ring), [4, 2, 3, 0, 0, 0, 0, 0]);
        assert_eq!(ring.take(key, jitter_of), None);
        assert_eq!(held(&ring), [0; FG_CAMERA_RING]);
        assert_eq!(ring.take(key, jitter_of), None);
    }

    #[test]
    fn fg_camera_ring_serves_only_a_submitted_resolve_of_the_same_render() {
        let key = FgResolveKey { tick: 7, depth: 42, render: 5 };
        let mut ring = FgCameraRing::new();
        let seq = ring.note(key, posed(0.1));
        assert_eq!(ring.take(key, jitter_of), None);
        ring.publish(seq, key.render);
        assert_eq!(ring.take(key, jitter_of), Some(0.1));

        ring.note_submitted(key, posed(0.1));
        for rendered_again in [key, FgResolveKey { tick: 8, ..key }] {
            let later = FgResolveKey { render: 6, ..rendered_again };
            assert_eq!(ring.take(later, jitter_of), None);
        }
        assert_eq!(ring.take(key, jitter_of), Some(0.1));

        ring.note_submitted(key, posed(0.1));
        ring.note(FgResolveKey { tick: 8, ..key }, posed(0.2));
        assert_eq!(ring.take(FgResolveKey { tick: 8, ..key }, jitter_of), None);
    }

    #[test]
    fn only_a_resolve_that_is_certain_to_run_gives_a_camera() {
        use ResolveDispatch::{Direct, Indirect};
        for (dispatch, certain) in [
            (Indirect { max: 1, counted: false }, true),
            (Indirect { max: 1, counted: true }, false),
            (Indirect { max: 2, counted: false }, false),
            (Direct([320, 180, 1]), true),
            (Direct([320, 0, 1]), false),
        ] {
            assert_eq!(dispatch.is_certain(), certain);
        }
    }

    struct FrameLists {
        host: &'static crate::host::Host,
        planes: [f32; 2],
        fov: f32,
        render: [u32; 2],
    }

    impl FrameLists {
        fn new() -> Self {
            Self {
                host: crate::host::host().expect("a D3D12 device"),
                planes: [0.15, 5000.0],
                fov: 1.0,
                render: [2560, 1440],
            }
        }

        fn depth(&self) -> Arc<HostTexture> {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_D32_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                ..Default::default()
            };
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let (flags, state) = (D3D12_HEAP_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
            let mut texture = None;
            unsafe { self.host.device.CreateCommittedResource(&heap, flags, &desc, state, None, &mut texture) }
                .expect("a depth");
            Arc::new(HostTexture::new_for_test(texture.unwrap(), crate::barriers::LAYOUT_COMMON))
        }

        fn list(&self) -> crate::host::HostList {
            let list = self.host.new_list().expect("a list");
            list.mark_work();
            list
        }

        fn submit(&self, list: &HostList) {
            list.close();
            self.host.wait_for_t4_test(&[list]);
        }

        fn camera(&self, eye: f32) -> Pose {
            let lens = crate::dlssfg::View::projection_only(self.planes, self.fov, self.render, true).expect("a lens");
            let mut projection = crate::dlssfg::single(&lens.to_clip);
            projection[2] = projection[2].map(|value| -value);
            Pose { position: [eye, 0.0, 0.0], projection, ..posed(0.0) }
        }

        fn clear(&self, list: &HostList, depth: &Arc<HostTexture>) {
            list.start_depth_render(depth.clone());
        }

        fn resolve(&self, list: &HostList, depth: &Arc<HostTexture>, eye: f32) {
            note_fg_camera(list, Some(depth.clone()), self.camera(eye));
        }

        fn upscale(&self, list: &HostList, depth: &Arc<HostTexture>) -> crate::dlssfg::SyncedView {
            let (planes, fov, render) = (self.planes, self.fov, self.render);
            crate::dlssfg::SyncedView::at_submission(list, Some(depth.clone()), move |camera| {
                crate::dlssfg::View::synced(camera, planes, fov, render, true, [0.0; 2])
            })
        }
    }

    fn eye_of(view: &crate::dlssfg::SyncedView) -> Option<f32> {
        view.get().map(|view| view.axes()[3][0])
    }

    #[test]
    #[ignore = "requires a D3D12 device"]
    fn an_upscale_recorded_before_its_resolve_is_submitted_takes_that_resolves_camera() {
        let frame = FrameLists::new();
        let depth = frame.depth();
        let (resolve, upscale) = (frame.list(), frame.list());
        frame.resolve(&resolve, &depth, 5000.0);
        let view = frame.upscale(&upscale, &depth);
        assert_eq!(eye_of(&view), None);
        frame.submit(&resolve);
        assert_eq!(eye_of(&view), None);
        frame.submit(&upscale);
        assert_eq!(eye_of(&view), Some(5000.0));
    }

    #[test]
    #[ignore = "requires a D3D12 device"]
    fn an_upscale_recorded_before_a_clear_is_submitted_refuses_the_camera_from_before_the_clear() {
        let frame = FrameLists::new();
        let depth = frame.depth();
        let (stale, clear, upscale) = (frame.list(), frame.list(), frame.list());
        frame.resolve(&stale, &depth, 5000.0);
        frame.submit(&stale);
        frame.clear(&clear, &depth);
        let view = frame.upscale(&upscale, &depth);
        frame.submit(&clear);
        frame.submit(&upscale);
        assert_eq!(eye_of(&view), None);

        let (resolve, upscale) = (frame.list(), frame.list());
        frame.resolve(&resolve, &depth, 6000.0);
        let view = frame.upscale(&upscale, &depth);
        frame.submit(&resolve);
        frame.submit(&upscale);
        assert_eq!(eye_of(&view), Some(6000.0));
    }

    #[test]
    #[ignore = "requires a D3D12 device"]
    fn one_list_that_resolves_then_upscales_takes_its_own_camera_with_and_without_a_clear() {
        let frame = FrameLists::new();
        for clears in [false, true] {
            let depth = frame.depth();
            let earlier = frame.list();
            frame.resolve(&earlier, &frame.depth(), 4000.0);
            frame.submit(&earlier);
            let list = frame.list();
            if clears {
                frame.clear(&list, &depth);
            }
            frame.resolve(&list, &depth, 5000.0);
            let view = frame.upscale(&list, &depth);
            frame.submit(&list);
            assert_eq!(eye_of(&view), Some(5000.0), "{clears}");
        }
    }

    #[test]
    #[ignore = "requires a D3D12 device"]
    fn a_list_that_never_runs_neither_gives_nor_takes_a_camera() {
        let frame = FrameLists::new();
        let abandon = |list: HostList| {
            list.close();
            list.release();
        };
        let depth = frame.depth();
        let depth_id = depth.id;
        for release in [true, false] {
            let (discarded, resolve, upscale) = (frame.list(), frame.list(), frame.list());
            frame.resolve(&discarded, &depth, 4000.0);
            assert!(fg_ring().entries.iter().flatten().any(|entry| entry.key.depth == depth_id));
            if release {
                abandon(discarded);
            } else {
                discarded.close();
                drop(discarded);
            }
            {
                let ring = fg_ring();
                assert!(!ring.entries.iter().flatten().any(|entry| entry.key.depth == depth_id));
                assert!(!ring.last.is_some_and(|last| last.depth == depth_id));
            }
            let no_camera = frame.upscale(&upscale, &depth);
            frame.submit(&upscale);
            assert_eq!(eye_of(&no_camera), None);

            let upscale = frame.list();
            frame.resolve(&resolve, &depth, 5000.0);
            let view = frame.upscale(&upscale, &depth);
            frame.submit(&resolve);
            frame.submit(&upscale);
            assert_eq!(eye_of(&view), Some(5000.0));
        }
        drop(depth);

        let depth = frame.depth();
        assert_ne!(depth.id, depth_id);
        let (resolve, discarded, upscale) = (frame.list(), frame.list(), frame.list());
        frame.resolve(&resolve, &depth, 5000.0);
        let never = frame.upscale(&discarded, &depth);
        frame.submit(&resolve);
        abandon(discarded);
        let view = frame.upscale(&upscale, &depth);
        frame.submit(&upscale);
        assert_eq!([eye_of(&never), eye_of(&view)], [None, Some(5000.0)]);
    }

    #[test]
    fn fg_camera_ring_refuses_a_view_whose_other_cameras_may_have_been_evicted() {
        let pose = posed(0.0);
        let key = |tick, depth| FgResolveKey { tick, depth, render: depth };
        let take = |ring: &mut FgCameraRing, key| ring.take(key, jitter_of);
        let filled = |depths: &[u64]| {
            let mut ring = FgCameraRing::new();
            for &depth in depths {
                ring.note_submitted(key(7, depth), pose);
            }
            ring
        };
        let full = [1, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(take(&mut filled(&full), key(7, 1)), Some(0.0));
        let one_evicted = [1, 2, 3, 4, 5, 6, 7, 8, 1];
        assert_eq!(take(&mut filled(&one_evicted), key(7, 1)), None);
        assert_eq!(take(&mut filled(&one_evicted), key(7, 2)), Some(0.0));
        let two_evicted = [1, 2, 3, 4, 5, 6, 7, 8, 1, 2];
        assert_eq!(take(&mut filled(&two_evicted), key(7, 3)), None);
        let mut later = filled(&two_evicted);
        later.note_submitted(key(9, 1), pose);
        assert_eq!(take(&mut later, key(9, 1)), Some(0.0));
        let mut unread_views = FgCameraRing::new();
        for tick in 1..100 {
            unread_views.note_submitted(key(tick, 1), pose);
            unread_views.note_submitted(key(tick, 2), pose);
            assert_eq!(take(&mut unread_views, key(tick, 1)), Some(0.0), "{tick}");
        }
    }

    #[test]
    fn pixel_jitter_selects_a_matching_camera_and_drains_expired_entries() {
        let render = [2560, 1440];
        let rotation = std::array::from_fn(|r| std::array::from_fn(|c| f32::from(u8::from(r == c))));
        let mut camera = GpuCamera::from_rh_pose(rotation, [0.0; 3], [1.0; 2]).unwrap();
        let [width, height] = render.map(|extent| extent as f32);
        let mut ring = GpuCameraRing::new();
        let stale_jitter = [0.0, 2.0 * (-1.0 / 6.0) / height];
        camera.jitter = stale_jitter;
        ring.note(camera, 7);

        let title_jitter = [-0.25, 1.0 / 6.0];
        let expected = Some((render, title_jitter));
        assert_eq!(ring.try_take_unambiguous(8, expected), CameraTake::Empty);
        assert!(!ring.entries[0].unwrap().consumed);
        camera.jitter = [-2.0 * title_jitter[0] / width, 2.0 * title_jitter[1] / height];
        ring.note(camera, 8);
        assert_eq!(ring.try_take_unambiguous(8, expected), CameraTake::Found(camera));
        assert!(!ring.entries[0].unwrap().consumed, "a different fresh jitter can still be taken");
        assert_eq!(ring.taken_frame, 8);

        let mut pipelined = GpuCameraRing::new();
        let mut cn = GpuCamera::from_rh_pose(rotation, [1.0, 0.0, 0.0], [1.0; 2]).unwrap();
        let mut cn1 = GpuCamera::from_rh_pose(rotation, [2.0, 0.0, 0.0], [1.0; 2]).unwrap();
        let jn = [-0.25, 0.125];
        let jn1 = [0.25, -0.125];
        cn.jitter = [-2.0 * jn[0] / width, 2.0 * jn[1] / height];
        cn1.jitter = [-2.0 * jn1[0] / width, 2.0 * jn1[1] / height];
        pipelined.note(cn, 100);
        pipelined.note(cn1, 101);
        assert_eq!(pipelined.try_take_unambiguous(102, Some((render, jn))), CameraTake::Found(cn));
        assert_eq!(pipelined.try_take_unambiguous(102, Some((render, jn1))), CameraTake::Found(cn1));

        let mut expired = GpuCameraRing::new();
        let mut stale = camera;
        stale.jitter = stale_jitter;
        expired.note(stale, 7);
        assert_eq!(expired.try_take_unambiguous(10, expected), CameraTake::Empty);
        assert!(expired.entries[0].unwrap().consumed);
    }

    #[test]
    fn qualified_jitter_preserves_other_cameras_at_earlier_sequences() {
        let size = [2560, 1440];
        let rotation = std::array::from_fn(|r| std::array::from_fn(|c| f32::from(u8::from(r == c))));
        let camera = |x, jitter: [f32; 2]| {
            let mut camera = GpuCamera::from_rh_pose(rotation, [x, 0.0, 0.0], [1.0; 2]).unwrap();
            camera.jitter = [-2.0 * jitter[0] / size[0] as f32, 2.0 * jitter[1] / size[1] as f32];
            camera
        };
        let ja = [0.25, 0.125];
        let jb = [-0.25, -0.125];
        let (a, b) = (camera(1.0, ja), camera(2.0, jb));
        for later in [100, 101] {
            for order in [[(a, ja), (b, jb)], [(b, jb), (a, ja)]] {
                let mut ring = GpuCameraRing::new();
                ring.note(b, later);
                ring.note(a, 100);
                for (camera, jitter) in order {
                    assert_eq!(ring.try_take_unambiguous(102, Some((size, jitter))), CameraTake::Found(camera));
                }
            }
        }
        let mut ring = GpuCameraRing::new();
        ring.note(a, 103);
        assert_eq!(ring.try_take_unambiguous(102, Some((size, ja))), CameraTake::Empty);
        assert_eq!(ring.try_take_unambiguous(103, Some((size, ja))), CameraTake::Found(a));
        let mut ring = GpuCameraRing::new();
        let older_a = camera(3.0, ja);
        ring.note(b, 101);
        ring.note(older_a, 100);
        ring.note(a, 101);
        let expected = Some((size, ja));
        for _ in 0..3 {
            assert_eq!(ring.try_take_unambiguous(101, expected), CameraTake::Ambiguous);
            assert_eq!(ring.resolve_ambiguous(101, expected, None), None);
        }
        assert_eq!(ring.resolve_ambiguous(101, expected, Some(&a.world_to_view_lh)), Some(a));
        assert!(ring.entries[1].unwrap().consumed, "the older matching pose was superseded");
        assert_eq!(ring.try_take_unambiguous(101, Some((size, jb))), CameraTake::Found(b));
    }

    #[test]
    fn fg_pruning_preserves_a_same_depth_camera_inserted_early_for_a_future_tick() {
        let key = |tick| FgResolveKey { tick, depth: 1, render: 1 };
        let mut ring = FgCameraRing::new();
        ring.note_submitted(key(11), posed(0.25));
        ring.note_submitted(key(10), posed(-0.25));
        assert_eq!(ring.take(key(10), jitter_of), Some(-0.25));
        assert_eq!(ring.take(key(11), jitter_of), Some(0.25));

        let mut ring = FgCameraRing::new();
        ring.note_submitted(key(12), posed(0.25));
        ring.note_submitted(key(10), posed(-0.25));
        assert_eq!(ring.take(key(11), jitter_of), Some(-0.25), "one-tick fallback");
        assert_eq!(ring.take(key(12), jitter_of), Some(0.25));
    }

    #[test]
    fn zero_pixel_jitter_requires_the_current_tick_even_after_unlocking() {
        let rotation = std::array::from_fn(|r| std::array::from_fn(|c| f32::from(u8::from(r == c))));
        let camera = GpuCamera::from_rh_pose(rotation, [0.0; 3], [1.0; 2]).unwrap();
        let mut ring = GpuCameraRing::new();
        let expected = Some(([2560, 1440], [0.0; 2]));
        ring.note(camera, 7);
        ring.note(camera, 9);
        assert_eq!(ring.try_take_unambiguous(8, expected), CameraTake::Empty);
        assert_eq!(ring.resolve_ambiguous(8, expected, Some(&camera.world_to_view_lh)), None);
        ring.note(camera, 8);
        assert_eq!(ring.try_take_unambiguous(8, expected), CameraTake::Found(camera));
        assert_eq!(ring.taken_frame, 8);
    }

    #[test]
    fn the_camera_of_the_current_tick_is_taken_and_older_ones_are_drained() {
        let cam = |x: f32| {
            let mut world_to_view_lh: [[f32; 4]; 4] =
                std::array::from_fn(|r| std::array::from_fn(|c| f32::from(u8::from(r == c))));
            world_to_view_lh[3][0] = x;
            GpuCamera { eye: [0.0; 3], world_to_view_lh, scale: [1.0, 1.777], jitter: [0.0; 2] }
        };
        let ring_of = |cameras: &[(f32, u64)]| {
            let mut ring = GpuCameraRing::new();
            for &(x, frame) in cameras {
                ring.note(cam(x), frame);
            }
            ring
        };
        let take = |ring: &mut GpuCameraRing, frame: u64, hint: Option<f32>| {
            let camera = match ring.try_take_unambiguous(frame, None) {
                CameraTake::Found(camera) => Some(camera),
                CameraTake::Empty => None,
                CameraTake::Ambiguous => ring.resolve_ambiguous(frame, None, hint.map(|x| cam(x).world_to_view_lh).as_ref()),
            };
            camera.map(|camera| (camera.world_to_view_lh[3][0], ring.taken_frame.abs_diff(frame)))
        };

        for (before, hint) in [(2.0, None), (1.0, Some(2.0))] {
            let mut ring = ring_of(&[(before, 9), (2.0, 10)]);
            assert_eq!(take(&mut ring, 10, hint), Some((2.0, 0)));
            assert_eq!(take(&mut ring, 10, None), None);
        }
        for (after, hint) in [(2.0, None), (3.0, Some(2.0))] {
            let mut ring = ring_of(&[(2.0, 10), (after, 11)]);
            assert_eq!(take(&mut ring, 10, hint), Some((2.0, 0)));
            assert_eq!(take(&mut ring, 11, None), Some((after, 0)));
        }
        for (cameras, hint) in [
            ([(1.0, 9), (2.0, 10)], None),
            ([(2.0, 10), (3.0, 11)], None),
            ([(1.0, 9), (2.0, 10)], Some(7.0)),
            ([(2.0, 9), (2.002, 10)], Some(2.001)),
        ] {
            assert_eq!(take(&mut ring_of(&cameras), 10, hint), None, "{cameras:?} {hint:?}");
        }
        let mut skewed = ring_of(&[(1.0, 9)]);
        assert_eq!(take(&mut skewed, 10, None), Some((1.0, 1)));

        for still in [true, false] {
            let x = |frame: u64| if still { 5.0 } else { frame as f32 };
            let mut ring = ring_of(&[(x(20), 20)]);
            for frame in 21..60 {
                ring.note(cam(x(frame)), frame);
                let hint = (!still).then(|| x(frame));
                assert_eq!(take(&mut ring, frame, hint), Some((x(frame), 0)), "{frame}");
            }
        }
    }

    #[test]
    fn gpu_camera_ring_prevents_wrong_frame_on_all_inversions_disambiguates_with_hint_and_clears() {
        let cam = |x: f32| GpuCamera {
            eye: [0.0; 3],
            world_to_view_lh: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [x, 0.0, 0.0, 1.0],
            ],
            scale: [1.0, 1.777],
            jitter: [0.0; 2],
        };
        let take = |ring: &mut GpuCameraRing, frame: u64, hint: Option<&[[f32; 4]; 4]>| -> Option<GpuCamera> {
            match ring.try_take_unambiguous(frame, None) {
                CameraTake::Found(c) => Some(c),
                CameraTake::Empty => None,
                CameraTake::Ambiguous => ring.resolve_ambiguous(frame, None, hint),
            }
        };

        // Normal non-inverted sequence: unambiguous fast path without needing a hint.
        let mut ring = GpuCameraRing::new();
        assert_eq!(ring.try_take_unambiguous(100, None), CameraTake::Empty);
        let cam100 = cam(10.0);
        let cam101 = cam(12.0);
        ring.note(cam100, 100);
        assert_eq!(ring.try_take_unambiguous(100, None), CameraTake::Found(cam100));
        assert_eq!(ring.try_take_unambiguous(100, None), CameraTake::Empty);
        ring.note(cam101, 101);
        assert_eq!(ring.try_take_unambiguous(102, None), CameraTake::Found(cam101)); // +1 ORIGIN skew

        // P1-1 regression: ALL 3 monotonic `c0 <= f1 <= c2` inversion cases MUST NEVER bind
        // Frame N+1's camera to Frame N!
        for (c0, f1, c2, c3) in [(100u64, 100u64, 100u64, 100u64), (100, 101, 101, 101), (100, 101, 102, 102)] {
            let mut r_no_hint = GpuCameraRing::new();
            let cn = cam(1.0);
            let cn1 = cam(2.0);
            r_no_hint.note(cn, c0);
            r_no_hint.note(cn1, f1);
            assert_eq!(r_no_hint.try_take_unambiguous(c2, None), CameraTake::Ambiguous);
            assert_eq!(r_no_hint.resolve_ambiguous(c2, None, None), None, "must never bind N+1 to N ({c0},{f1},{c2})");
            assert_eq!(r_no_hint.try_take_unambiguous(c3, None), CameraTake::Found(cn1));

            // (b) With viewport hint (matching Frame N): Frame N gets exact cn, Frame N+1 gets exact cn1!
            let mut r_hint = GpuCameraRing::new();
            r_hint.note(cn, c0);
            r_hint.note(cn1, f1);
            assert_eq!(take(&mut r_hint, c2, Some(&cn.world_to_view_lh)), Some(cn));
            assert_eq!(r_hint.try_take_unambiguous(c3, None), CameraTake::Found(cn1));
        }

        // Sustained back-to-back inversions (`note(N+1)` always lands before `take(N)`):
        // With viewport hint -> 100% exact match across all 20 frames and immediate recovery.
        let mut r_sustained_hint = GpuCameraRing::new();
        r_sustained_hint.note(cam(0.0), 200);
        for i in 0..20u64 {
            let f_next = 200 + i;
            let c_curr = cam(i as f32);
            let c_next = cam((i + 1) as f32);
            r_sustained_hint.note(c_next, f_next);
            assert_eq!(take(&mut r_sustained_hint, f_next, Some(&c_curr.world_to_view_lh)), Some(c_curr));
        }
        // Inversion ends: last noted camera (20.0) is returned cleanly on fast path.
        assert_eq!(r_sustained_hint.try_take_unambiguous(220, None), CameraTake::Found(cam(20.0)));

        // Stationary camera inversion on identical tick (`c0 == f1 == 300`, `cn == cn1`):
        // Both frames succeed on the fast path without needing a hint!
        let mut r_static = GpuCameraRing::new();
        let c_static = cam(5.0);
        r_static.note(c_static, 300);
        r_static.note(c_static, 300);
        assert_eq!(r_static.try_take_unambiguous(300, None), CameraTake::Found(c_static));
        assert_eq!(r_static.try_take_unambiguous(300, None), CameraTake::Found(c_static));
        assert_eq!(r_static.try_take_unambiguous(300, None), CameraTake::Empty);

        // R2 P1-1 regression (a): startup / skipped-dispatch backlog `{9, 10, 11}` WITH hint
        // drains all older entries immediately on frame 11 so frame 12 takes fast path.
        let mut r_skip_hint = GpuCameraRing::new();
        r_skip_hint.note(cam(9.0), 9);
        r_skip_hint.note(cam(10.0), 10);
        r_skip_hint.note(cam(11.0), 11);
        assert_eq!(take(&mut r_skip_hint, 11, Some(&cam(11.0).world_to_view_lh)), Some(cam(11.0)));
        r_skip_hint.note(cam(12.0), 12);
        assert_eq!(r_skip_hint.try_take_unambiguous(12, None), CameraTake::Found(cam(12.0)));

        let mut r_skip_none3 = GpuCameraRing::new();
        r_skip_none3.note(cam(9.0), 9);
        r_skip_none3.note(cam(10.0), 10);
        r_skip_none3.note(cam(11.0), 11);
        assert_eq!(take(&mut r_skip_none3, 11, None), None);
        r_skip_none3.note(cam(12.0), 12);
        assert_eq!(r_skip_none3.try_take_unambiguous(12, None), CameraTake::Found(cam(12.0)));

        let mut r_skip_none1 = GpuCameraRing::new();
        r_skip_none1.note(cam(400.0), 400); // skipped dispatch
        r_skip_none1.note(cam(401.0), 401);
        assert_eq!(take(&mut r_skip_none1, 401, None), None);
        r_skip_none1.note(cam(402.0), 402);
        assert_eq!(take(&mut r_skip_none1, 402, None), None);
        r_skip_none1.note(cam(403.0), 403);
        assert_eq!(r_skip_none1.try_take_unambiguous(403, None), CameraTake::Found(cam(403.0)));

        // R2 P2 regression: if a concurrent consumer shrinks an ambiguous set down to {cn1}
        // while Thread A (Frame N) was unlocked fetching `hint = cn`, Thread A must NOT accept
        // or consume `cn1`!
        let mut r_conc = GpuCameraRing::new();
        let cn = cam(1.0);
        let cn1 = cam(2.0);
        r_conc.note(cn, 450);
        r_conc.note(cn1, 450);
        assert_eq!(r_conc.try_take_unambiguous(450, None), CameraTake::Ambiguous); // Thread A sees Ambiguous
        assert_eq!(r_conc.resolve_ambiguous(450, None, None), None); // Thread B retires cn, leaving only cn1
        assert_eq!(
            r_conc.resolve_ambiguous(450, None, Some(&cn.world_to_view_lh)),
            None,
            "Thread A with hint=cn must reject sole remaining cn1 without consuming it"
        );
        assert_eq!(r_conc.try_take_unambiguous(450, None), CameraTake::Found(cn1));

        // NaN hint and equidistant ambiguous candidates safely return None.
        let mut r_nan = GpuCameraRing::new();
        r_nan.note(cam(1.0), 500);
        r_nan.note(cam(2.0), 500);
        let mut nan_hint = cam(1.0).world_to_view_lh;
        nan_hint[3][0] = f32::NAN;
        assert_eq!(take(&mut r_nan, 500, Some(&nan_hint)), None);

        let mut r_tie = GpuCameraRing::new();
        r_tie.note(cam(1.000), 510);
        r_tie.note(cam(1.002), 510);
        // Hint at midpoint (1.001) is equidistant -> not uniquely matched -> returns None.
        assert_eq!(take(&mut r_tie, 510, Some(&cam(1.001).world_to_view_lh)), None);

        // Stale entry (> FRESH_FRAMES) returns Empty, and clear() empties all 4 slots.
        let mut r_exp = GpuCameraRing::new();
        r_exp.note(cam(7.0), 600);
        assert_eq!(r_exp.try_take_unambiguous(603, None), CameraTake::Empty);
        assert_eq!(r_exp.try_take_unambiguous(597, None), CameraTake::Empty);
        r_exp.clear();
        assert_eq!(r_exp.try_take_unambiguous(600, None), CameraTake::Empty);
    }
    #[test]
    fn camera_rejects_short_or_translated_inverse_before_using_the_eye() {
        let mut words = [0u32; CAMERA_CBV_WORDS];
        for start in [0, 16, 32] {
            for index in 0..4 {
                words[start + index * 5] = 1.0f32.to_bits();
            }
        }
        assert!(GpuCamera::of_constants(&words).is_some());
        assert!(GpuCamera::of_constants(&words[..50]).is_none());
        words[35] = f32::NAN.to_bits();
        assert!(GpuCamera::of_constants(&words).is_none());
    }

    #[test]
    fn gpu_camera_of_constants_converts_rh_cbv_to_lh_world_to_view() {
        // 90-deg yaw rotation around Z: view_to_world = inv, world_to_view_rh = r.
        let r = [
            [0.0f32, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let inv = [
            [0.0f32, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let pos = [12.5f32, -34.25, 7.75];
        let mut words = [0u32; CAMERA_CBV_WORDS];
        for row in 0..4 {
            for col in 0..4 {
                words[row * 4 + col] = r[row][col].to_bits();
                words[32 + row * 4 + col] = inv[row][col].to_bits();
            }
        }
        words[16] = 1.25f32.to_bits();
        words[21] = 2.222f32.to_bits();
        words[24] = 0.00025f32.to_bits();
        words[25] = (-0.0005f32).to_bits();
        words[48] = (-pos[0]).to_bits();
        words[49] = (-pos[1]).to_bits();
        words[50] = (-pos[2]).to_bits();

        let cam = GpuCamera::of_constants(&words).expect("valid GPU camera CBV");
        assert_eq!(cam.eye, pos);
        let native = crate::upscaler::control::resolve_view(cam, [1920, 1080], [0.1, 5000.0], 1.0, true).unwrap();
        assert_eq!(native.axes()[3], pos);
        assert_eq!(crate::dlssfg::single(&native.from_world), cam.world_to_view_lh);
        assert_eq!(native.to_clip[2][..2], [0.0; 2]);
        assert_eq!(cam.scale, [1.25, 2.222]);
        assert_eq!(cam.jitter, [0.00025, -0.0005]);
        // Camera position transforms to origin in view space.
        let p = [pos[0], pos[1], pos[2], 1.0f32];
        let origin: [f32; 4] = std::array::from_fn(|j| (0..4).map(|i| p[i] * cam.world_to_view_lh[i][j]).sum());
        for (a, e) in origin.iter().zip([0.0f32, 0.0, 0.0, 1.0]) {
            assert!((a - e).abs() < 1e-5, "origin mismatch: {origin:?}");
        }
        // Forward in the title's RH basis is -back = (0, 0, -1), which must map to +Z = (0, 0, +1) in LH view space!
        let ahead = [pos[0], pos[1], pos[2] - 1.0, 1.0f32];
        let ahead_view: [f32; 4] = std::array::from_fn(|j| (0..4).map(|i| ahead[i] * cam.world_to_view_lh[i][j]).sum());
        for (a, e) in ahead_view.iter().zip([0.0f32, 0.0, 1.0, 1.0]) {
            assert!((a - e).abs() < 1e-5, "forward +Z mismatch: {ahead_view:?}");
        }
        // Reject non-orthonormal garbage.
        words[0] = 5.0f32.to_bits();
        assert!(GpuCamera::of_constants(&words).is_none());
    }
}

#[cfg(test)]
#[test]
fn pane_noise_is_hashed_only_when_its_own_word_reached_a_dispatch() {
    let noise = PaneNoise::new(1, 2);
    assert_eq!(noise.recorded_hashed(), Err(PanePrepassError::Unavailable));
    assert!(!noise.take_word(3));
    noise.note_dispatch();
    assert_eq!(noise.recorded_hashed(), Err(PanePrepassError::StockNoise));
    assert!(!noise.ended_without_hashed_rays());
    noise.close();
    assert!(noise.ended_without_hashed_rays());
    assert!(!noise.take_word(2), "a closed pane hands out no hashed word");
    assert_eq!(noise.recorded_hashed(), Err(PanePrepassError::StockNoise));

    let noise = PaneNoise::new(1, 2);
    assert!(noise.take_word(2));
    noise.note_dispatch();
    noise.close();
    assert_eq!(noise.recorded_hashed(), Ok(()));
    assert!(!noise.ended_without_hashed_rays());
}

#[cfg(test)]
#[test]
fn a_pane_pipeline_fallback_cannot_disable_opaque_or_the_other_pane() {
    use larp_shader_abi::emit::rr::{RR_RAW_ALPHA, RR_RAW_OPAQUE, RR_RAW_WATER, RR_RAW_WATER_SSR};
    let counters = [RR_RAW_OPAQUE, RR_RAW_ALPHA, RR_RAW_WATER].map(hashed_fallbacks);
    assert!(std::ptr::eq(counters[0], &RR_HASHED_FALLBACK));
    assert!(std::ptr::eq(counters[1], &RR_PANE_HASHED_FALLBACK[0]));
    assert!(std::ptr::eq(counters[2], &RR_PANE_HASHED_FALLBACK[1]));
    assert!(std::ptr::eq(counters[2], hashed_fallbacks(RR_RAW_WATER_SSR)));
}
