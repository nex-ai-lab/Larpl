//! The reflections' hit distance for DLSS Ray Reconstruction (`DLSSD.SpecularHitDistance`), and for FSR's
//! Ray Regeneration later: how far each reflected ray went, which lets the denoiser move a reflection with
//! its own depth instead of the surface's (less smear) and keep mirror-like ones sharp.
//!
//! The game keeps it for a moment only: when its reflection temporal resolve
//! (`CS_TemporalResolve2_Opaque_FrameStatistics`, `71883e40620a567a`) runs on the Direct (`graphics`) queue,
//! the view 16 dwords into its second root table is an RGBA16F texture whose active reflection region holds
//! the signed world-space hit distance in red, written by `CS_SpatialFilter(_Std)` and aliased later in the
//! frame. At half resolution (console / GI-High) the active region is the top-left quarter (half the size
//! each way); at full resolution (GI-Ultra) it is the entire texture. [`snapshot`] reads the active
//! reflection dimensions from the resolve's constant buffer (suppressing the optional guide when ambiguous
//! rather than stretching a quarter-frame) and copies that exact active region into a single persistent
//! texture (`REST = NON_PIXEL_SHADER_RESOURCE`). Because both `71883e40` and `crate::rrdecode` execute in
//! submission order on the Direct queue (with `rrdecode` writing its own output ring for DLSS-RR), Direct
//! queue execution order and the `REST -> COPY_DEST -> REST` barriers serialize each frame's copy before its
//! decode even when parallel CPU subrender threads record Frame `N+1` before Frame `N`'s decode.
//!
//! Ported from rickestrickster/larp v1.3.0-rr-release (GPL-3.0-or-later, `crates/larp-gpu/src/dlssrr.rs`
//! `snapshot_hit_distance`), its camera and specular motion vector parts left out.

use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::host::HostList;

/// The program whose dispatch the post-spatial snapshot is taken at.
pub(crate) const RESOLVE: &str = "71883e40620a567a";
/// Its hit-distance texture view: the second root table, 16 dwords (+64 bytes) in.
pub(crate) const VIEW: (usize, u64) = (1, 16);
/// Its reflection-dimensions constant buffer view: the first root table, 1032 dwords (+4128 bytes) in.
/// Bytes `0..8` hold `[reflection_width, reflection_height]` as little-endian `f32`.
pub(crate) const REFL_CBV: (usize, u64) = (0, 1032);
/// Its GPU-synchronous camera constant buffer view: second root table, 152 dwords (+608 bytes) in.
/// Holds 51 `u32` words: row-major RH rotation (`0..16`), projection scale (`16, 21`),
/// transpose inverse (`32..48`), and world camera position (`48..51`) (verified against Vodka `rr.rs:318-346`).
pub(crate) const CAMERA_CBV: (usize, u64) = (1, 152);
/// Minimum dword count read from [`CAMERA_CBV`].
pub(crate) const CAMERA_CBV_WORDS: usize = 51;
/// Scene depth SRV read by the resolve at the selected full-resolution pixel.
pub(crate) const CAMERA_DEPTH: (usize, u64) = (0, 752);
/// The pre-spatial reflection filter (`CS_SpatialFilter_Std`) for optional `LARP_RR_HIT_SOURCE=prespatial`.
pub(crate) const SPATIAL: &str = "63381c3250b287fa";
/// Pre-spatial raw hit-distance view on `CS_SpatialFilter_Std`: second root table, 56 dwords (+224 bytes) in.
pub(crate) const PRESPATIAL_VIEW: (usize, u64) = (1, 56);
/// Size in bytes of one console view descriptor record (`crate::descriptor` view slot stride; >= 12 B read by `read_record::<3>`).
pub(crate) const VIEW_DESCRIPTOR_BYTES: u64 = 32;
/// Maximum `last_seen_frame.abs_diff(current_frame)` skew tolerated across async `frame::wait(ORIGIN)`
/// ticks and parallel CPU subrender recording (`+1`/`-1` frame skew) while expiring within 3 frames
/// on menus / loading screens where `71883e40` stops running.
const FRESH_FRAMES: u64 = 2;
const CARRY_FRAMES: u64 = 1;

fn within_skew(pub_frame: u64, current_frame: u64) -> bool {
    pub_frame.abs_diff(current_frame) <= FRESH_FRAMES + CARRY_FRAMES
}
/// Entries in the sequence-ordered GPU camera ring (`GPU_CAMERA`), keeping pipelined frames distinct.
const CAMERA_RING: usize = 4;
/// The snapshot texture's state between copies: compute shader read only (legal on both Direct and Compute lists).
pub(crate) const REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

/// Where the hit-distance snapshot is captured (`LARP_RR_HIT_SOURCE=postspatial|prespatial`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HitSource {
    /// Default: `CS_TemporalResolve2_Opaque_FrameStatistics` (`71883e40620a567a`) `(1, 16)` (`RGBA16F`).
    PostSpatial,
    /// Opt-in A/B: `CS_SpatialFilter_Std` (`63381c3250b287fa`) `(1, 56)` (`R16F`/`R32F`).
    PreSpatial,
}

pub(crate) fn parse_hit_source(raw: Option<&str>) -> HitSource {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("prespatial" | "pre" | "spatial") => HitSource::PreSpatial,
        _ => HitSource::PostSpatial,
    }
}

pub(crate) fn hit_source() -> HitSource {
    static SOURCE: OnceLock<HitSource> = OnceLock::new();
    *SOURCE.get_or_init(|| {
        let mode = parse_hit_source(std::env::var("LARP_RR_HIT_SOURCE").ok().as_deref());
        if mode != HitSource::PostSpatial {
            tracing::info!(?mode, "DLSS Ray Reconstruction: hit distance source override (LARP_RR_HIT_SOURCE)");
        }
        mode
    })
}

/// A captured hit-distance snapshot paired atomically with its active guide dimensions and format.
/// Callers (`crate::rrdecode`) keep `texture` on their recording `HostList` so GPU lifetime remains
/// safe across mid-frame resolution changes or teardown.
pub(crate) struct Snapshot {
    pub(crate) texture: ID3D12Resource,
    pub(crate) size: [u32; 2],
    pub(crate) format: DXGI_FORMAT,
}

struct Current<T> {
    texture: T,
    size: [u32; 2],
    format: DXGI_FORMAT,
}

struct Installed<T> {
    texture: T,
    retired: Option<T>,
}

enum AcquireStep<T> {
    Ready(T),
    NeedAlloc { generation: u64 },
    StaleOrInvalid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TakeMiss {
    NoSnapshot,
    Suppressed { frame: u64 },
    FrameSkew { pub_frame: u64, current_frame: u64 },
}

struct SnapshotState<T> {
    /// Bumped on `clear()`, `invalidate()`, or installing a new `(size, format)` so a stale
    /// out-of-lock allocation cannot resurrect a texture after teardown or clobber a newer resize.
    generation: u64,
    /// Single persistent snapshot texture (Direct-queue serialized: `REST -> COPY_DEST -> REST`,
    /// read by `rrdecode` in `REST`).
    current: Option<Current<T>>,
    /// Highest frame for which a snapshot copy was recorded into `current`.
    last_seen_frame: Option<u64>,
    /// Single-frame failure suppression (set by `invalidate_for_frame(frame)` on `lookup_none` /
    /// `layout_none` / invalid CBV without poisoning adjacent frames).
    suppressed_frame: Option<u64>,
}

impl<T: Clone> SnapshotState<T> {
    const fn new() -> Self {
        Self {
            generation: 0,
            current: None,
            last_seen_frame: None,
            suppressed_frame: None,
        }
    }

    fn note_frame(&mut self, frame: u64) {
        self.last_seen_frame = Some(self.last_seen_frame.map_or(frame, |prev| prev.max(frame)));
        if self
            .suppressed_frame
            .is_some_and(|s| frame == s || frame > s.saturating_add(FRESH_FRAMES))
        {
            self.suppressed_frame = None;
        }
    }

    /// Suppresses only `frame` (without clearing `last_seen_frame` or poisoning adjacent frames)
    /// when `snapshot` itself failed on that exact frame (`lookup_none` / `layout_none` / invalid CBV).
    fn invalidate_for_frame(&mut self, frame: u64) {
        if self.suppressed_frame.is_none_or(|prev| frame >= prev) {
            self.suppressed_frame = Some(frame);
        }
    }

    /// Marks the cached snapshot stale across a scene cut / frame reset without dropping `current`
    /// (avoiding unnecessary alloc churn while staying in DLSS-RR).
    fn invalidate(&mut self) {
        self.generation = self.generation.wrapping_add(1).max(1);
        self.last_seen_frame = None;
        self.suppressed_frame = None;
    }

    /// Releases the cached snapshot texture (returned to retire outside the lock) and clears
    /// freshness state on upscaler teardown.
    fn clear(&mut self) -> Option<T> {
        self.generation = self.generation.wrapping_add(1).max(1);
        self.last_seen_frame = None;
        self.suppressed_frame = None;
        self.current.take().map(|cur| cur.texture)
    }

    /// Fast path under `SNAPSHOT_TEX`: reuses the single persistent texture if `(active, format)`
    /// matches (including out-of-order CPU subrender recording at steady-state resolution), or
    /// invalidates any obsolete mismatched snapshot and requests an out-of-lock allocation.
    fn try_acquire_existing(
        &mut self,
        active: [u32; 2],
        format: DXGI_FORMAT,
        frame: u64,
    ) -> AcquireStep<T> {
        if active[0] == 0 || active[1] == 0 {
            self.invalidate_for_frame(frame);
            return AcquireStep::StaleOrInvalid;
        }
        if let Some(cur) = self.current.as_ref()
            && cur.size == active
            && cur.format == format
        {
            let texture = cur.texture.clone();
            self.note_frame(frame);
            return AcquireStep::Ready(texture);
        }
        // Do not let a stale older-frame resize clobber a newer resolution/format.
        if self.last_seen_frame.is_some_and(|latest| frame < latest) {
            return AcquireStep::StaleOrInvalid;
        }
        // Invalidate any obsolete mismatched snapshot before unlocking to allocate so a failed
        // resize allocation cannot leave the wrong-resolution texture exposed.
        if self.current.is_some() {
            self.last_seen_frame = None;
        }
        AcquireStep::NeedAlloc { generation: self.generation }
    }

    /// Handles an out-of-lock allocation failure (`snapshot_texture` returned `None`):
    /// suppresses `frame` and keeps any still-mismatched cached texture invalidated.
    fn on_alloc_failed(&mut self, active: [u32; 2], format: DXGI_FORMAT, frame: u64) {
        self.invalidate_for_frame(frame);
        if self
            .current
            .as_ref()
            .is_some_and(|cur| cur.size != active || cur.format != format)
            && self.last_seen_frame.is_none_or(|latest| frame >= latest)
        {
            self.last_seen_frame = None;
        }
    }

    /// Installs a freshly allocated candidate texture (built outside `SNAPSHOT_TEX.lock()`),
    /// returning `(Option<Installed<T>>, unused_to_drop_outside_lock)` so neither replaced nor
    /// discarded textures are ever dropped while holding the mutex.
    fn install(
        &mut self,
        active: [u32; 2],
        format: DXGI_FORMAT,
        frame: u64,
        expected_generation: u64,
        candidate: T,
    ) -> (Option<Installed<T>>, Option<T>) {
        if active[0] == 0 || active[1] == 0 {
            return (None, Some(candidate));
        }
        // If a peer thread just won the race to install the identical `(active, format)` with no
        // intervening `invalidate()`/`clear()`, reuse the winner so both frames record into the
        // same GPU-serialized texture and drop `candidate` outside the lock.
        if self.generation == expected_generation.wrapping_add(1).max(1)
            && self.last_seen_frame.is_some()
            && let Some(cur) = self.current.as_ref()
            && cur.size == active
            && cur.format == format
        {
            let texture = cur.texture.clone();
            self.note_frame(frame);
            return (Some(Installed { texture, retired: None }), Some(candidate));
        }
        // Reject stale out-of-lock allocation if `clear()`, `invalidate()`, or a different resize
        // bumped `self.generation`, or if a newer frame already ran.
        if self.generation != expected_generation
            || self.last_seen_frame.is_some_and(|latest| frame < latest)
        {
            return (None, Some(candidate));
        }
        self.generation = self.generation.wrapping_add(1).max(1);
        let texture = candidate.clone();
        let retired = self
            .current
            .replace(Current { texture: candidate, size: active, format })
            .map(|old| old.texture);
        self.note_frame(frame);
        (Some(Installed { texture, retired }), None)
    }

    #[cfg(test)]
    fn acquire_for_test(
        &mut self,
        active: [u32; 2],
        format: DXGI_FORMAT,
        frame: u64,
        alloc: impl FnOnce([u32; 2], DXGI_FORMAT) -> Option<T>,
    ) -> Option<Installed<T>> {
        match self.try_acquire_existing(active, format, frame) {
            AcquireStep::Ready(texture) => Some(Installed { texture, retired: None }),
            AcquireStep::StaleOrInvalid => None,
            AcquireStep::NeedAlloc { generation } => {
                let Some(candidate) = alloc(active, format) else {
                    self.on_alloc_failed(active, format, frame);
                    return None;
                };
                let (installed, unused) = self.install(active, format, frame, generation, candidate);
                drop(unused);
                installed
            }
        }
    }

    /// Non-consuming freshness probe for `current_frame`.
    fn has_fresh_for_frame(&self, current_frame: u64) -> bool {
        self.current.is_some()
            && self.suppressed_frame != Some(current_frame)
            && self
                .last_seen_frame
                .is_some_and(|pub_frame| within_skew(pub_frame, current_frame))
    }

    /// Returns the persistent snapshot texture when fresh (`abs_diff <= FRESH_FRAMES`) and not
    /// suppressed for `current_frame`. No `consumed_seq` gate: Direct-queue GPU execution order
    /// pairs each frame's `71883e40` copy with its `rrdecode` dispatch regardless of parallel
    /// CPU subrender recording order.
    fn take_for_decode_for_frame(
        &self,
        current_frame: u64,
    ) -> Result<(T, [u32; 2], DXGI_FORMAT), TakeMiss> {
        let Some(cur) = self.current.as_ref() else {
            return Err(TakeMiss::NoSnapshot);
        };
        if self.suppressed_frame == Some(current_frame) {
            return Err(TakeMiss::Suppressed { frame: current_frame });
        }
        let Some(pub_frame) = self.last_seen_frame else {
            return Err(TakeMiss::NoSnapshot);
        };
        if !within_skew(pub_frame, current_frame) {
            return Err(TakeMiss::FrameSkew { pub_frame, current_frame });
        }
        Ok((cur.texture.clone(), cur.size, cur.format))
    }
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for SnapshotState<ID3D12Resource> {}

static SNAPSHOT_TEX: Mutex<SnapshotState<ID3D12Resource>> = Mutex::new(SnapshotState::new());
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

/// Live-toggles specular hit-distance capture and binding. Disabling immediately retires any
/// cached snapshot texture so no stale guide can bleed across arms or leak VRAM.
pub fn set_hit_distance_enabled(enabled: bool) {
    ensure_hit_distance_init();
    let prev = HIT_DISTANCE_ENABLED.swap(enabled, Relaxed);
    if prev && !enabled {
        clear();
    }
}

/// `LARP_RR_HIT_DISTANCE=0` turns the guide off (on by default while ray reconstruction runs).
pub(crate) fn wanted() -> bool {
    hit_distance_enabled()
}

/// Computes `base + dwords * 4` and verifies that BOTH the root-table base and the full
/// [`VIEW_DESCRIPTOR_BYTES`] descriptor record (`>= 12` bytes read by `descriptor::view` /
/// `read_record::<3>`) lie within the bound view heap `[heap_start, heap_end)` (P1-RR3).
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

/// GPU-synchronous camera view extracted from `71883e40620a567a` CBV `(1, 152)`,
/// converted from GTA VI's right-handed camera basis (`-Z` forward) into left-handed
/// row-vector view space (`+Z` forward, matching `dlssfg::View` and `rrdecode`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GpuCamera {
    pub(crate) world_to_view_lh: [[f32; 4]; 4],
    pub(crate) scale: [f32; 2],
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
                && rotation[i][3] == 0.0
        });
        let no_translation = rotation[3] == [0.0, 0.0, 0.0, 1.0] && inverse[3] == [0.0, 0.0, 0.0, 1.0];
        let transposed = (0..3).all(|i| (0..3).all(|j| (rotation[i][j] - inverse[j][i]).abs() < 1e-4));
        if !(rotation_rows && no_translation && transposed) {
            return None;
        }
        let position = [w(48), w(49), w(50)];
        if !position.iter().all(|p| p.is_finite()) {
            return None;
        }
        let scale = [w(16), w(21)].map(|s| if s.is_finite() && s > 0.0 { s } else { 0.0 });
        Self::from_rh_pose(rotation, position, scale)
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
        Some(Self { world_to_view_lh, scale })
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
    next_seq: u64,
    /// Counts consecutive unresolved ambiguous takes so a skipped-dispatch backlog without a
    /// CPU camera hint self-heals by draining instead of wedging permanently.
    consecutive_ambiguous: u8,
}

impl GpuCameraRing {
    const fn new() -> Self {
        Self { entries: [None; CAMERA_RING], next_seq: 0, consecutive_ambiguous: 0 }
    }

    fn note(&mut self, camera: GpuCamera, frame: u64) {
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        let entry = CameraEntry { frame, seq: self.next_seq, camera, consumed: false };
        if let Some(empty) = self.entries.iter().position(Option::is_none) {
            self.entries[empty] = Some(entry);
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

    fn fresh_unconsumed_indices(&self, current_frame: u64) -> ([usize; CAMERA_RING], usize) {
        let mut indices = [0usize; CAMERA_RING];
        let mut count = 0usize;
        for (idx, entry) in self.entries.iter().enumerate() {
            if let Some(e) = entry
                && !e.consumed
                && e.frame.abs_diff(current_frame) <= FRESH_FRAMES
            {
                indices[count] = idx;
                count += 1;
            }
        }
        indices[..count].sort_by_key(|&idx| self.entries[idx].map_or(u64::MAX, |e| e.seq));
        (indices, count)
    }

    /// Fast path under `GPU_CAMERA.lock()`: returns `Found` when a single fresh unconsumed
    /// camera (or multiple identical stationary cameras) exists, `Empty` when none exists,
    /// or `Ambiguous` when `>= 2` distinct fresh unconsumed cameras require disambiguation
    /// outside the lock.
    fn try_take_unambiguous(&mut self, current_frame: u64) -> CameraTake {
        let (indices, count) = self.fresh_unconsumed_indices(current_frame);
        if count == 0 {
            self.consecutive_ambiguous = 0;
            return CameraTake::Empty;
        }
        let first = self.entries[indices[0]].unwrap();
        let all_same = indices[..count]
            .iter()
            .all(|&idx| self.entries[idx].is_some_and(|e| e.camera == first.camera));
        if all_same {
            // If >= 3 identical entries accumulated (e.g. skipped dispatches while stationary),
            // drain surplus older entries while keeping at most 1 for a pipelined next frame.
            let consume_up_to = if count >= 3 { count - 1 } else { 1 };
            for &idx in &indices[..consume_up_to] {
                if let Some(e) = self.entries[idx].as_mut() {
                    e.consumed = true;
                }
            }
            self.consecutive_ambiguous = 0;
            CameraTake::Found(first.camera)
        } else {
            CameraTake::Ambiguous
        }
    }

    /// Resolves an ambiguous set of `>= 2` distinct fresh unconsumed cameras using an optional
    /// LH `world_to_view` hint from the calling thread's viewport record.
    /// - When `hint_wtv` uniquely matches an entry, consumes that entry AND all older entries
    ///   (`seq <= best.seq`) so any skipped-dispatch backlog drains while preserving a newer
    ///   pipelined `N+1` camera.
    /// - When the candidate set shrank to identical entries while unlocked and `hint_wtv` is
    ///   present, still validates against `hint_wtv` so a concurrent consumer retiring `N` cannot
    ///   hand `N+1` to `N`.
    /// - When unresolved (`hint_wtv` absent or non-unique), drains the whole batch if a backlog
    ///   is evident (`count >= 3` or 2 consecutive unresolved takes), otherwise retires only the
    ///   oldest entry and returns `None`.
    fn resolve_ambiguous(
        &mut self,
        current_frame: u64,
        hint_wtv: Option<&[[f32; 4]; 4]>,
    ) -> Option<GpuCamera> {
        const MAX_ROT_ERR: f32 = 1e-2;
        const MAX_TRANS_ERR: f32 = 0.05;

        let (indices, count) = self.fresh_unconsumed_indices(current_frame);
        if count == 0 {
            self.consecutive_ambiguous = 0;
            return None;
        }
        let first = self.entries[indices[0]].unwrap();
        if indices[..count]
            .iter()
            .all(|&idx| self.entries[idx].is_some_and(|e| e.camera == first.camera))
        {
            // If a caller supplied a viewport hint and a concurrent consumer shrank the set
            // while unlocked, verify the sole remaining camera still matches the caller's hint
            // before accepting or consuming it.
            if let Some(hint) = hint_wtv
                && !wtv_distance(&first.camera.world_to_view_lh, hint)
                    .is_some_and(|(rot, trans)| rot <= MAX_ROT_ERR && trans <= MAX_TRANS_ERR)
            {
                return None;
            }
            let consume_up_to = if count >= 3 { count - 1 } else { 1 };
            for &idx in &indices[..consume_up_to] {
                if let Some(e) = self.entries[idx].as_mut() {
                    e.consumed = true;
                }
            }
            self.consecutive_ambiguous = 0;
            return Some(first.camera);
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
            if let Some((_, best_seq, best_score, rot_err, trans_err, best_cam)) = best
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
                    return Some(best_cam);
                }
            }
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
    pub pose: crate::rrraw::hit::Camera,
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
    let pose = crate::rrraw::hit::Camera {
        world_to_view: matrix(0), view_to_world: matrix(32), projection, jitter,
        position: [word(48), word(49), word(50)],
    };
    Some(ResolveCamera { rr, pose })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FgResolveKey {
    recording: u64,
    tick: u64,
    depth: usize,
}

#[derive(Clone, Copy)]
struct FgResolve {
    key: FgResolveKey,
    pose: crate::rrraw::hit::Camera,
}

struct FgCameraRing {
    entries: [Option<FgResolve>; CAMERA_RING],
    next: usize,
    // If an unconsumed candidate was evicted, that command recording may
    // have had two views. Refuse it until a new recording with a higher id.
    evicted_through: u64,
}

impl FgCameraRing {
    const fn new() -> Self {
        Self { entries: [None; CAMERA_RING], next: 0, evicted_through: 0 }
    }

    fn note(&mut self, entry: FgResolve) {
        if let Some(evicted) = self.entries[self.next].replace(entry) {
            self.evicted_through = self.evicted_through.max(evicted.key.recording);
        }
        self.next = (self.next + 1) % CAMERA_RING;
    }

    fn take<T>(&mut self, key: FgResolveKey, validate: impl Fn(&crate::rrraw::hit::Camera) -> Option<T>) -> Option<T> {
        let mut matching = 0;
        let mut pose = None;
        for slot in &mut self.entries {
            if slot.is_some_and(|entry| entry.key.recording == key.recording) {
                let entry = slot.take().unwrap();
                if entry.key == key && let Some(view) = validate(&entry.pose) {
                    matching += 1;
                    pose = Some(view);
                }
            }
        }
        (matching == 1 && key.recording > self.evicted_through).then_some(pose).flatten()
    }
}

static FG_GPU_CAMERA: Mutex<FgCameraRing> = Mutex::new(FgCameraRing::new());

/// Pair within the same reset-scoped list recording as the upscale. The
/// depth backing identifies its view; projection and pixel jitter are
/// checked at the consumer. A different list or tick gives no proof.
pub(crate) fn note_fg_camera(list: &HostList, depth: &ID3D12Resource, pose: crate::rrraw::hit::Camera) {
    let key = FgResolveKey { recording: list.id(), tick: crate::frame::current(), depth: depth.as_raw() as usize };
    FG_GPU_CAMERA.lock().unwrap_or_else(|p| p.into_inner()).note(FgResolve { key, pose });
}

pub(crate) fn take_fg_camera<T>(
    list: &HostList,
    depth: Option<&ID3D12Resource>,
    validate: impl Fn(&crate::rrraw::hit::Camera) -> Option<T>,
) -> Option<T> {
    let depth = depth.map_or(0, |resource| resource.as_raw() as usize);
    let key = FgResolveKey { recording: list.id(), tick: crate::frame::current(), depth };
    FG_GPU_CAMERA.lock().unwrap_or_else(|p| p.into_inner()).take(key, validate)
}

pub(crate) fn note_camera(camera: GpuCamera, frame: u64) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::info!(
            scale = ?camera.scale,
            "DLSS Ray Reconstruction: captured GPU-synchronous camera from 71883e40 CBV (1, 152)"
        );
    }
    GPU_CAMERA.lock().unwrap_or_else(|e| e.into_inner()).note(camera, frame);
}

/// Takes the GPU-synchronous camera for the current frame. If multiple distinct unconsumed
/// cameras exist (pipelined subrender inversion where Frame `N+1` noted before Frame `N`
/// dispatched), calls `hint_wtv` strictly outside `GPU_CAMERA.lock()` to disambiguate, or
/// returns `None` rather than binding the wrong frame's camera.
pub(crate) fn take_camera_for_frame(
    current_frame: u64,
    hint_wtv: impl FnOnce() -> Option<[[f32; 4]; 4]>,
) -> Option<GpuCamera> {
    match GPU_CAMERA
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .try_take_unambiguous(current_frame)
    {
        CameraTake::Found(cam) => return Some(cam),
        CameraTake::Empty => return None,
        CameraTake::Ambiguous => {}
    }
    let hint = hint_wtv();
    GPU_CAMERA
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .resolve_ambiguous(current_frame, hint.as_ref())
}

pub(crate) fn clear_camera() {
    GPU_CAMERA.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// Reads the `[reflection_width, reflection_height]` little-endian `f32` pair from the resolve
/// pass's reflection-dimensions CBV (`REFL_CBV`) via [`crate::host::read_into`]. Returns `None`
/// when the CBV address is null, smaller than 8 bytes, or unreadable (e.g. crosses a guard page).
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

/// Resolves the active guide dimensions inside `source_size` from the resolve's
/// reflection-size CBV (`cbv_refl_size`). If the CBV is unavailable:
/// - when `source_size` is already unambiguously half-res (or smaller) relative to `render_size`,
///   uses `source_size`;
/// - otherwise suppresses the optional guide (`None`) rather than silently cropping a full-res
///   GI-Ultra guide to its top-left quarter.
pub(crate) fn resolve_active_size(
    source_size: [u32; 2],
    cbv_refl_size: Option<[f32; 2]>,
    render_size: Option<[u32; 2]>,
) -> Option<[u32; 2]> {
    if source_size[0] == 0 || source_size[1] == 0 {
        return None;
    }
    if let Some([rw, rh]) = cbv_refl_size
        && rw.is_finite()
        && rh.is_finite()
        && rw >= 1.0
        && rh >= 1.0
        && rw <= source_size[0] as f32 + 0.5
        && rh <= source_size[1] as f32 + 0.5
    {
        let w = (rw.round() as u32).clamp(1, source_size[0]);
        let h = (rh.round() as u32).clamp(1, source_size[1]);
        return Some([w, h]);
    }
    if let Some([rw, rh]) = render_size
        && rw > 0
        && rh > 0
        && source_size[0] <= rw.div_ceil(2)
        && source_size[1] <= rh.div_ceil(2)
    {
        return Some(source_size);
    }
    None
}

/// Resolves active hit-distance guide dimensions, falling back to the GI tier's
/// reflection resolution (`full_res_refl`) when `cbv_refl_size` is unavailable (`None`)
/// on a full-res source texture (e.g. when `REFL_CBV` resides in a GPU-owned buffer).
/// Invalid/out-of-range CBV values remain suppressed (`None`).
pub(crate) fn resolve_active_size_for_tier(
    source_size: [u32; 2],
    cbv_refl_size: Option<[f32; 2]>,
    render_size: Option<[u32; 2]>,
    full_res_refl: bool,
) -> Option<[u32; 2]> {
    if source_size[0] == 0 || source_size[1] == 0 {
        return None;
    }
    if let Some(active) = resolve_active_size(source_size, cbv_refl_size, render_size) {
        return Some(active);
    }
    if cbv_refl_size.is_none() {
        if full_res_refl {
            Some(source_size)
        } else {
            Some([source_size[0].div_ceil(2), source_size[1].div_ceil(2)])
        }
    } else {
        None
    }
}

/// The D3D12 source copy box covering `[0..active[0], 0..active[1]]`.
pub(crate) fn copy_box(active: [u32; 2]) -> D3D12_BOX {
    D3D12_BOX {
        left: 0,
        top: 0,
        front: 0,
        right: active[0],
        bottom: active[1],
        back: 1,
    }
}

pub(crate) fn invalidate_for_frame(frame: u64) {
    let mut state = SNAPSHOT_TEX.lock().unwrap_or_else(|e| e.into_inner());
    state.invalidate_for_frame(frame);
}

pub(crate) fn invalidate() {
    let mut state = SNAPSHOT_TEX.lock().unwrap_or_else(|e| e.into_inner());
    state.invalidate();
}

/// Releases the cached snapshot texture on upscaler teardown, retiring it through the host
/// GPU fence outside `SNAPSHOT_TEX.lock()` so VRAM is reclaimed safely.
pub(crate) fn clear() {
    let old = {
        let mut state = SNAPSHOT_TEX.lock().unwrap_or_else(|e| e.into_inner());
        state.clear()
    };
    if let Some(old) = old {
        crate::host::retire(old);
    }
}

fn should_log_miss(counter: &AtomicU64) -> Option<u64> {
    let seen = counter.fetch_add(1, Relaxed) + 1;
    (seen <= 4 || seen.is_power_of_two()).then_some(seen)
}

pub(crate) fn note_lookup_none(frame: u64) {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    if let Some(seen) = should_log_miss(&COUNT) {
        tracing::info!(reason = "lookup_none", frame, seen, source = ?hit_source(),
            "DLSS Ray Reconstruction: hit-distance snapshot skipped");
    }
}

fn note_layout_none(frame: u64, source: usize) {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    if let Some(seen) = should_log_miss(&COUNT) {
        tracing::info!(reason = "layout_none", frame, source = format_args!("{source:#x}"), seen,
            "DLSS Ray Reconstruction: hit-distance snapshot skipped");
    }
}

fn note_take_miss(miss: TakeMiss) {
    match miss {
        TakeMiss::NoSnapshot => {}
        TakeMiss::Suppressed { frame } => {
            static COUNT: AtomicU64 = AtomicU64::new(0);
            if let Some(seen) = should_log_miss(&COUNT) {
                tracing::info!(reason = "suppressed", frame, seen,
                    "DLSS Ray Reconstruction: hit-distance guide unavailable for decode");
            }
        }
        TakeMiss::FrameSkew { pub_frame, current_frame } => {
            static COUNT: AtomicU64 = AtomicU64::new(0);
            if let Some(seen) = should_log_miss(&COUNT) {
                tracing::info!(reason = "frame_skew", pub_frame, current_frame, seen,
                    "DLSS Ray Reconstruction: hit-distance guide unavailable for decode");
            }
        }
    }
}

fn snapshot_format(desc_format: DXGI_FORMAT, source: HitSource) -> Option<DXGI_FORMAT> {
    match source {
        HitSource::PostSpatial => match desc_format {
            DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_TYPELESS => {
                Some(DXGI_FORMAT_R16G16B16A16_FLOAT)
            }
            _ => None,
        },
        HitSource::PreSpatial => match desc_format {
            DXGI_FORMAT_R16_FLOAT | DXGI_FORMAT_R16_TYPELESS => Some(DXGI_FORMAT_R16_FLOAT),
            DXGI_FORMAT_R32_FLOAT | DXGI_FORMAT_R32_TYPELESS => Some(DXGI_FORMAT_R32_FLOAT),
            DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_TYPELESS => {
                Some(DXGI_FORMAT_R16G16B16A16_FLOAT)
            }
            _ => None,
        },
    }
}

fn snapshot_texture(device: &ID3D12Device, size: [u32; 2], format: DXGI_FORMAT) -> Option<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation into our own out value.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, REST, None, &mut made) }.ok()?;
    let made = made?;
    crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &made);
    Some(made)
}

/// At the reflection dispatch on `list`: copies the active guide region of its hit-distance
/// texture (`source`, a title texture) into the single persistent Direct-queue-serialized
/// snapshot texture.
pub(crate) fn snapshot(list: &HostList, source: usize, cbv_refl_size: Option<[f32; 2]>, frame: u64) {
    if !wanted() || !crate::dlss::rr_active() || crate::rrraw::replaces_snapshot() {
        return;
    }
    if source == 0 {
        note_lookup_none(frame);
        invalidate_for_frame(frame);
        return;
    }
    let Some(texture) = crate::resource::host_resource(source as crate::object::This) else {
        note_lookup_none(frame);
        invalidate_for_frame(frame);
        return;
    };
    let Some(copy) = crate::resource::host_copy(source as crate::object::This) else {
        note_lookup_none(frame);
        invalidate_for_frame(frame);
        return;
    };
    let Some(layout) = list.layout_now(&copy) else {
        note_layout_none(frame, source);
        invalidate_for_frame(frame);
        return;
    };
    // SAFETY: a live texture's description.
    let desc = unsafe { texture.GetDesc() };
    let src_mode = hit_source();
    let Some(copy_format) = snapshot_format(desc.Format, src_mode) else {
        invalidate_for_frame(frame);
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!(format = desc.Format.0, width = desc.Width, height = desc.Height, source = ?src_mode,
                "DLSS Ray Reconstruction: the reflections' hit distance is not where it was looked for (no guide)");
        }
        return;
    };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize != 1
        || desc.SampleDesc.Count != 1
        || desc.Width < 1
        || desc.Width > u64::from(u32::MAX)
        || desc.Height < 1
    {
        invalidate_for_frame(frame);
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!(format = desc.Format.0, width = desc.Width, height = desc.Height, source = ?src_mode,
                "DLSS Ray Reconstruction: the reflections' hit distance is not where it was looked for (no guide)");
        }
        return;
    }
    let source_size = [desc.Width as u32, desc.Height];
    let render_size = crate::dlss::live_sizes().map(|(render, _)| render);
    let Some(active) = resolve_active_size_for_tier(source_size, cbv_refl_size, render_size, FULL_RES_REFL.load(Relaxed)) else {
        invalidate_for_frame(frame);
        static AMBIG: AtomicBool = AtomicBool::new(false);
        if !AMBIG.swap(true, Relaxed) {
            tracing::info!(
                source = format_args!("{}x{}", source_size[0], source_size[1]),
                "DLSS Ray Reconstruction: active reflection guide dimensions unavailable from resolve CBV (suppressing guide)"
            );
        }
        return;
    };
    let Some(host) = crate::host::host() else {
        invalidate_for_frame(frame);
        return;
    };
    let step = {
        let mut state = SNAPSHOT_TEX.lock().unwrap_or_else(|e| e.into_inner());
        state.try_acquire_existing(active, copy_format, frame)
    };
    let (installed, unused) = match step {
        AcquireStep::Ready(texture) => (Some(Installed { texture, retired: None }), None),
        AcquireStep::StaleOrInvalid => (None, None),
        AcquireStep::NeedAlloc { generation } => {
            // Allocate candidate texture completely outside `SNAPSHOT_TEX.lock()` so neither
            // `CreateCommittedResource` nor drops run under the mutex.
            let Some(candidate) = snapshot_texture(&host.device, active, copy_format) else {
                let mut state = SNAPSHOT_TEX.lock().unwrap_or_else(|e| e.into_inner());
                state.on_alloc_failed(active, copy_format, frame);
                return;
            };
            let mut state = SNAPSHOT_TEX.lock().unwrap_or_else(|e| e.into_inner());
            state.install(active, copy_format, frame, generation, candidate)
        }
    };
    drop(unused);
    let Some(Installed { texture: snap, retired }) = installed else {
        return;
    };
    // Retire any replaced texture via the command list outside `SNAPSHOT_TEX.lock()`
    // so in-flight GPU work finishes before release.
    if let Some(old) = retired {
        list.keep(&old);
    }
    let [to, back] = crate::barriers::around(texture, crate::barriers::WHOLE, layout, crate::barriers::ACCESS_COPY_SOURCE);
    let region = copy_box(active);
    // SAFETY: an open list; both textures live (held by the list below); the source goes to copy source and
    // back around the copy, ours from its rest state (`NON_PIXEL_SHADER_RESOURCE`, valid on both Direct and
    // Compute lists) to `COPY_DEST` and back.
    unsafe {
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&snap),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.list.ResourceBarrier(&[crate::host::transition(&snap, REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
        crate::barriers::record_textures(&list.list, std::slice::from_ref(&to));
        list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, Some(&region));
        crate::barriers::record_textures(&list.list, std::slice::from_ref(&back));
        list.list.ResourceBarrier(&[crate::host::transition(&snap, D3D12_RESOURCE_STATE_COPY_DEST, REST)]);
    }
    list.keep(&snap);
    list.hold(Box::new(copy));
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::info!(
            active = format_args!("{}x{}", active[0], active[1]),
            source = format_args!("{}x{}", source_size[0], source_size[1]),
            "DLSS Ray Reconstruction: the reflections' hit distance is taken at their temporal resolve (LARP_RR_HIT_DISTANCE)"
        );
    }
}

/// Non-consuming check whether a fresh, unsuppressed snapshot exists for the current frame
/// (tolerates `+/-FRESH_FRAMES` async `ORIGIN` and parallel recording skew).
pub(crate) fn has_fresh() -> bool {
    if !hit_distance_enabled() || crate::rrraw::replaces_hit() {
        return false;
    }
    let frame = crate::frame::current();
    let state = SNAPSHOT_TEX.lock().unwrap_or_else(|e| e.into_inner());
    state.has_fresh_for_frame(frame)
}

/// Returns the single persistent snapshot texture paired with its active guide dimensions and
/// format when fresh and unsuppressed for the current frame.
pub(crate) fn take_for_decode() -> Option<Snapshot> {
    if !hit_distance_enabled() || crate::rrraw::replaces_hit() {
        return None;
    }
    let frame = crate::frame::current();
    let result = {
        let state = SNAPSHOT_TEX.lock().unwrap_or_else(|e| e.into_inner());
        state.take_for_decode_for_frame(frame)
    };
    match result {
        Ok((texture, size, format)) => Some(Snapshot { texture, size, format }),
        Err(miss) => {
            note_take_miss(miss);
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_size_preserves_half_res_supports_full_res_and_suppresses_ambiguous_missing_cbv() {
        // GI-High / console half-res: full-size source texture with half-res active guide in CBV.
        assert_eq!(
            resolve_active_size([1920, 1080], Some([960.0, 540.0]), Some([1920, 1080])),
            Some([960, 540])
        );
        // GI-Ultra full-res: full-size source texture with full-res active guide in CBV.
        assert_eq!(
            resolve_active_size([1920, 1080], Some([1920.0, 1080.0]), Some([1920, 1080])),
            Some([1920, 1080])
        );
        assert_eq!(
            resolve_active_size([2688, 1560], Some([2688.0, 1560.0]), Some([2688, 1560])),
            Some([2688, 1560])
        );
        assert_eq!(
            resolve_active_size([3840, 2160], Some([3840.0, 2160.0]), Some([3840, 2160])),
            Some([3840, 2160])
        );
        // Unambiguous half-res source texture without CBV still resolves to source_size.
        assert_eq!(
            resolve_active_size([960, 540], None, Some([1920, 1080])),
            Some([960, 540])
        );
        // Ambiguous full-size source with missing/invalid CBV is suppressed (None) rather than
        // silently cropping a full-res GI-Ultra guide to the top-left quarter.
        assert_eq!(resolve_active_size([1920, 1080], None, Some([1920, 1080])), None);
        assert_eq!(resolve_active_size([1920, 1080], Some([f32::NAN, 1080.0]), Some([1920, 1080])), None);
        assert_eq!(resolve_active_size([1920, 1080], Some([4096.0, 2160.0]), Some([1920, 1080])), None);
        assert_eq!(resolve_active_size([0, 1080], Some([960.0, 540.0]), None), None);
        assert_eq!(resolve_active_size([1, 1], Some([1.0, 1.0]), None), Some([1, 1]));
    }

    #[test]
    fn resolve_active_size_for_tier_falls_back_to_half_or_full_when_cbv_missing() {
        // CBV unavailable on full-res source: GI-High (full_res=false) -> top-left quarter.
        assert_eq!(
            resolve_active_size_for_tier([2560, 1440], None, Some([2560, 1440]), false),
            Some([1280, 720])
        );
        assert_eq!(
            resolve_active_size_for_tier([2224, 1248], None, Some([2224, 1248]), false),
            Some([1112, 624])
        );
        // Odd dimensions round up via div_ceil(2).
        assert_eq!(
            resolve_active_size_for_tier([1921, 1081], None, Some([1921, 1081]), false),
            Some([961, 541])
        );
        // CBV unavailable on full-res source: GI-Ultra (full_res=true) -> full source_size.
        assert_eq!(
            resolve_active_size_for_tier([2560, 1440], None, Some([2560, 1440]), true),
            Some([2560, 1440])
        );
        assert_eq!(
            resolve_active_size_for_tier([3840, 2160], None, Some([3840, 2160]), true),
            Some([3840, 2160])
        );
        // Already half-res source texture is never halved twice even when full_res=false.
        assert_eq!(
            resolve_active_size_for_tier([960, 540], None, Some([1920, 1080]), false),
            Some([960, 540])
        );
        // Valid CBV still takes precedence over full_res_refl.
        assert_eq!(
            resolve_active_size_for_tier([1920, 1080], Some([960.0, 540.0]), Some([1920, 1080]), true),
            Some([960, 540])
        );
        // Corrupt / out-of-range CBV stays suppressed (None) instead of guessing.
        assert_eq!(
            resolve_active_size_for_tier([1920, 1080], Some([f32::NAN, 1080.0]), Some([1920, 1080]), false),
            None
        );
        assert_eq!(
            resolve_active_size_for_tier([1920, 1080], Some([4096.0, 2160.0]), Some([1920, 1080]), true),
            None
        );
        assert_eq!(resolve_active_size_for_tier([0, 1080], None, Some([1920, 1080]), false), None);

        // set_full_res_reflections toggles atomic state cleanly and resets to default false.
        set_full_res_reflections(true);
        assert!(FULL_RES_REFL.load(Relaxed));
        set_full_res_reflections(false);
        assert!(!FULL_RES_REFL.load(Relaxed));
    }

    #[test]
    fn copy_box_covers_all_four_quadrants_at_full_res_and_top_left_at_half_res() {
        let half = copy_box([960, 540]);
        assert_eq!((half.left, half.top, half.right, half.bottom, half.front, half.back), (0, 0, 960, 540, 0, 1));
        let full = copy_box([1920, 1080]);
        assert_eq!((full.left, full.top, full.right, full.bottom, full.front, full.back), (0, 0, 1920, 1080, 0, 1));
        for (qx, qy) in [(480u32, 270u32), (1440, 270), (480, 810), (1440, 810)] {
            assert!(qx >= full.left && qx < full.right);
            assert!(qy >= full.top && qy < full.bottom);
        }
        // Compute-queue legal rest state (no PIXEL_SHADER_RESOURCE bit).
        assert_eq!(REST.0 & D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0, 0);
        assert_ne!(REST.0 & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0, 0);
    }

    #[test]
    fn out_of_order_cpu_recording_has_100_percent_hit_rate_and_zero_misses() {
        let fmt = DXGI_FORMAT_R16G16B16A16_FLOAT;
        let size = [1280, 720];
        let mut state: SnapshotState<usize> = SnapshotState::new();
        let mut allocs = 0usize;
        let mut make = |_sz: [u32; 2], _f: DXGI_FORMAT| {
            allocs += 1;
            Some(allocs)
        };

        // Cold start on frame 100 allocates exactly 1 persistent texture.
        let first = state.acquire_for_test(size, fmt, 100, &mut make).unwrap();
        assert_eq!((first.texture, allocs, first.retired), (1, 1, None));
        assert_eq!(state.take_for_decode_for_frame(100), Ok((1, size, fmt)));

        // Case 1: `take_for_decode(N)` recorded BEFORE `snapshot(N)` (parallel subrender thread ahead).
        assert!(state.has_fresh_for_frame(101));
        assert_eq!(state.take_for_decode_for_frame(101), Ok((1, size, fmt)));
        let s101 = state.acquire_for_test(size, fmt, 101, |_, _| panic!("must reuse single texture")).unwrap();
        assert_eq!(s101.texture, 1);

        // Case 2: `snapshot(N+1)` recorded BEFORE `take_for_decode(N)` (the 30 Hz `already_consumed` strobe!).
        // Frame 103 snapshots before Frame 102's decode AND Frame 102's snapshot arrives after Frame 103.
        let s103 = state.acquire_for_test(size, fmt, 103, |_, _| panic!("must reuse single texture")).unwrap();
        assert_eq!(s103.texture, 1);
        let s102 = state.acquire_for_test(size, fmt, 102, |_, _| panic!("must reuse single texture")).unwrap();
        assert_eq!(s102.texture, 1);
        assert!(state.has_fresh_for_frame(102));
        assert_eq!(state.take_for_decode_for_frame(102), Ok((1, size, fmt)));
        assert!(state.has_fresh_for_frame(103));
        assert_eq!(state.take_for_decode_for_frame(103), Ok((1, size, fmt)));

        // Sustained 100-frame pipelined stream where `snapshot(N+1)` always lands before `take_for_decode(N)`:
        // 100% hit rate, 0 misses, single texture reused throughout.
        let mut misses = 0usize;
        for f in 104..204u64 {
            let s_next = state.acquire_for_test(size, fmt, f + 1, |_, _| panic!("must not realloc")).unwrap();
            assert_eq!(s_next.texture, 1);
            if state.take_for_decode_for_frame(f) != Ok((1, size, fmt)) {
                misses += 1;
            }
        }
        assert_eq!(misses, 0, "pipelined out-of-order recording must have 0 null_guide misses");
        assert_eq!(allocs, 1, "steady-state recording must allocate only 1 persistent texture");
    }

    #[test]
    fn menu_and_load_screen_gap_expires_after_fresh_frames() {
        let fmt = DXGI_FORMAT_R16G16B16A16_FLOAT;
        let size = [960, 540];
        let mut state: SnapshotState<usize> = SnapshotState::new();

        // Empty state reports NoSnapshot.
        assert!(!state.has_fresh_for_frame(100));
        assert_eq!(state.take_for_decode_for_frame(100), Err(TakeMiss::NoSnapshot));

        // Snapshot at frame 100 is fresh for abs_diff <= FRESH_FRAMES (98..=102).
        state.acquire_for_test(size, fmt, 100, |_, _| Some(7)).unwrap();
        for f in 98..=102u64 {
            assert!(state.has_fresh_for_frame(f), "frame {f} should be within FRESH_FRAMES=2");
            assert_eq!(state.take_for_decode_for_frame(f), Ok((7, size, fmt)));
        }

        // Gap > FRESH_FRAMES (menu / loading screen where 71883e40 stops running) expires cleanly.
        assert!(!state.has_fresh_for_frame(104));
        assert_eq!(
            state.take_for_decode_for_frame(104),
            Err(TakeMiss::FrameSkew { pub_frame: 100, current_frame: 104 })
        );
        assert!(!state.has_fresh_for_frame(96));
        assert_eq!(
            state.take_for_decode_for_frame(96),
            Err(TakeMiss::FrameSkew { pub_frame: 100, current_frame: 96 })
        );

        // `invalidate()` clears freshness across scene cut / reset without dropping cached texture.
        state.invalidate();
        assert!(!state.has_fresh_for_frame(100));
        assert_eq!(state.take_for_decode_for_frame(100), Err(TakeMiss::NoSnapshot));
        let reused = state.acquire_for_test(size, fmt, 105, |_, _| panic!("invalidate must retain texture")).unwrap();
        assert_eq!(reused.texture, 7);
        assert_eq!(state.take_for_decode_for_frame(105), Ok((7, size, fmt)));
    }

    #[test]
    fn a_one_frame_skew_past_the_window_carries_the_last_snapshot_instead_of_flapping_to_null() {
        let fmt = DXGI_FORMAT_R16G16B16A16_FLOAT;
        let size = [1920, 1080];
        let mut state: SnapshotState<usize> = SnapshotState::new();
        state.acquire_for_test(size, fmt, 200, |_, _| Some(11)).unwrap();

        let carried = 200 + FRESH_FRAMES + CARRY_FRAMES;
        assert!(state.has_fresh_for_frame(carried));
        assert_eq!(state.take_for_decode_for_frame(carried), Ok((11, size, fmt)));
        assert_eq!(
            state.take_for_decode_for_frame(carried + 1),
            Err(TakeMiss::FrameSkew { pub_frame: 200, current_frame: carried + 1 })
        );
        let behind = 200 - FRESH_FRAMES - CARRY_FRAMES;
        assert_eq!(state.take_for_decode_for_frame(behind), Ok((11, size, fmt)));
        assert_eq!(
            state.take_for_decode_for_frame(behind - 1),
            Err(TakeMiss::FrameSkew { pub_frame: 200, current_frame: behind - 1 })
        );

        state.acquire_for_test(size, fmt, carried, |_, _| panic!("steady state must reuse")).unwrap();
        assert_eq!(state.take_for_decode_for_frame(carried + 3), Ok((11, size, fmt)));

        state.invalidate_for_frame(carried + 3);
        assert_eq!(
            state.take_for_decode_for_frame(carried + 3),
            Err(TakeMiss::Suppressed { frame: carried + 3 })
        );

        assert!(state.acquire_for_test([1280, 720], fmt, carried + 4, |_, _| None).is_none());
        for f in carried + 4..=carried + 7 {
            assert!(!state.has_fresh_for_frame(f));
            assert_ne!(state.take_for_decode_for_frame(f), Ok((11, size, fmt)));
        }

        state.acquire_for_test(size, fmt, carried + 8, |_, _| Some(12)).unwrap();
        state.invalidate();
        assert_eq!(state.take_for_decode_for_frame(carried + 9), Err(TakeMiss::NoSnapshot));
        state.acquire_for_test(size, fmt, carried + 10, |_, _| Some(13)).unwrap();
        assert!(state.clear().is_some());
        assert_eq!(state.take_for_decode_for_frame(carried + 10), Err(TakeMiss::NoSnapshot));
    }

    #[test]
    fn single_frame_invalidation_suppresses_exact_frame_without_poisoning_adjacent_frames() {
        let fmt = DXGI_FORMAT_R16G16B16A16_FLOAT;
        let size = [1280, 720];
        let mut state: SnapshotState<usize> = SnapshotState::new();

        state.acquire_for_test(size, fmt, 99, |_, _| Some(42)).unwrap();

        // Frame 100 fails (`lookup_none` / `layout_none` / invalid CBV): suppress ONLY frame 100.
        state.invalidate_for_frame(100);
        assert!(!state.has_fresh_for_frame(100));
        assert_eq!(state.take_for_decode_for_frame(100), Err(TakeMiss::Suppressed { frame: 100 }));

        // Adjacent frame 101 is NOT poisoned (even before 101 snapshots, and after 101 snapshots).
        assert!(state.has_fresh_for_frame(101));
        assert_eq!(state.take_for_decode_for_frame(101), Ok((42, size, fmt)));

        // Pipelined frame 101 succeeding BEFORE delayed decode(100) still keeps frame 100 suppressed!
        state.acquire_for_test(size, fmt, 101, |_, _| panic!("must reuse")).unwrap();
        assert_eq!(state.take_for_decode_for_frame(100), Err(TakeMiss::Suppressed { frame: 100 }));
        assert_eq!(state.take_for_decode_for_frame(101), Ok((42, size, fmt)));

        // Once frame advances past `100 + FRESH_FRAMES`, stale suppression clears automatically.
        state.acquire_for_test(size, fmt, 103, |_, _| panic!("must reuse")).unwrap();
        assert_eq!(state.suppressed_frame, None);

        // Same-frame recovery clears suppression immediately.
        state.invalidate_for_frame(104);
        assert_eq!(state.take_for_decode_for_frame(104), Err(TakeMiss::Suppressed { frame: 104 }));
        state.acquire_for_test(size, fmt, 104, |_, _| panic!("must reuse")).unwrap();
        assert!(state.has_fresh_for_frame(104));
        assert_eq!(state.take_for_decode_for_frame(104), Ok((42, size, fmt)));

        // Older-frame invalidation does not clobber a newer frame's suppression.
        state.invalidate_for_frame(106);
        state.invalidate_for_frame(105);
        assert_eq!(state.take_for_decode_for_frame(106), Err(TakeMiss::Suppressed { frame: 106 }));
        assert_eq!(state.take_for_decode_for_frame(105), Ok((42, size, fmt)));
    }

    #[test]
    fn resize_format_change_and_clear_retire_previous_texture_outside_lock_without_early_drop() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Clone)]
        struct TrackedTex {
            size: [u32; 2],
            format: DXGI_FORMAT,
            _guard: Arc<DropGuard>,
        }
        struct DropGuard(Arc<AtomicUsize>);
        impl Drop for DropGuard {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let make = |counter: &Arc<AtomicUsize>| {
            let counter = Arc::clone(counter);
            move |size: [u32; 2], format: DXGI_FORMAT| {
                Some(TrackedTex {
                    size,
                    format,
                    _guard: Arc::new(DropGuard(Arc::clone(&counter))),
                })
            }
        };

        let rgba16f = DXGI_FORMAT_R16G16B16A16_FLOAT;
        let r16f = DXGI_FORMAT_R16_FLOAT;
        let dropped_960 = Arc::new(AtomicUsize::new(0));
        let dropped_2688 = Arc::new(AtomicUsize::new(0));
        let dropped_r16f = Arc::new(AtomicUsize::new(0));

        let mut state: SnapshotState<TrackedTex> = SnapshotState::new();
        let a0 = state.acquire_for_test([960, 540], rgba16f, 1, make(&dropped_960)).unwrap();
        assert!(a0.retired.is_none());
        assert_eq!(dropped_960.load(Ordering::SeqCst), 0);

        // Same-size/format acquire reuses without allocating or retiring.
        let a1 = state.acquire_for_test([960, 540], rgba16f, 2, |_, _| panic!("unexpected realloc")).unwrap();
        assert!(a1.retired.is_none());
        drop((a0, a1));

        // Failed resize alloc MUST invalidate obsolete 960x540 snapshot AND NOT drop it early!
        assert!(state.acquire_for_test([2688, 1560], rgba16f, 3, |_, _| None).is_none());
        assert_eq!(dropped_960.load(Ordering::SeqCst), 0, "failed resize must not drop old texture early");
        assert!(state.take_for_decode_for_frame(3).is_err(), "failed resize must invalidate obsolete snapshot");
        assert!(state.take_for_decode_for_frame(4).is_err(), "failed resize must keep obsolete snapshot invalid");

        // Successful resize 960x540 -> 2688x1560 returns old texture in `retired` for `list.keep(&old)`.
        let a2 = state.acquire_for_test([2688, 1560], rgba16f, 4, make(&dropped_2688)).unwrap();
        let flight_hold_960 = a2.retired.expect("previous 960x540 texture must be retired");
        assert_eq!((flight_hold_960.size, flight_hold_960.format), ([960, 540], rgba16f));
        drop(a2.texture);
        assert_eq!(dropped_960.load(Ordering::SeqCst), 0, "old texture must stay alive while flight holds it");

        // Stale older-frame resize (frame 3 with old size 960x540) cannot clobber frame 4's 2688x1560!
        assert!(state.acquire_for_test([960, 540], rgba16f, 3, |_, _| panic!("stale resize must not alloc")).is_none());
        assert_eq!(state.take_for_decode_for_frame(4).map(|(_, sz, fmt)| (sz, fmt)), Ok(([2688, 1560], rgba16f)));

        // Format change (RGBA16F -> R16F) retires 2688x1560 RGBA16F cleanly.
        let a3 = state.acquire_for_test([2688, 1560], r16f, 5, make(&dropped_r16f)).unwrap();
        let flight_hold_2688 = a3.retired.expect("previous RGBA16F texture must be retired on format change");
        assert_eq!((flight_hold_2688.size, flight_hold_2688.format), ([2688, 1560], rgba16f));
        drop(a3.texture);
        assert_eq!(dropped_2688.load(Ordering::SeqCst), 0);

        // Concurrent same-size peer install reuses winner and returns loser as `unused` to drop outside lock.
        let dropped_peer_a = Arc::new(AtomicUsize::new(0));
        let dropped_peer_b = Arc::new(AtomicUsize::new(0));
        let AcquireStep::NeedAlloc { generation: gen_peer } = state.try_acquire_existing([1920, 1080], rgba16f, 6) else {
            panic!("expected NeedAlloc");
        };
        let AcquireStep::NeedAlloc { generation: gen_peer2 } = state.try_acquire_existing([1920, 1080], rgba16f, 7) else {
            panic!("expected NeedAlloc for concurrent peer");
        };
        assert_eq!(gen_peer, gen_peer2);
        let cand_a = make(&dropped_peer_a)([1920, 1080], rgba16f).unwrap();
        let cand_b = make(&dropped_peer_b)([1920, 1080], rgba16f).unwrap();
        let (inst_a, unused_a) = state.install([1920, 1080], rgba16f, 6, gen_peer, cand_a);
        assert!(unused_a.is_none());
        let flight_hold_r16f = inst_a.expect("winner installs").retired.expect("r16f retired");
        let (inst_b, unused_b) = state.install([1920, 1080], rgba16f, 7, gen_peer2, cand_b);
        assert!(inst_b.is_some(), "peer thread with matching size/format must reuse winner");
        assert!(inst_b.unwrap().retired.is_none());
        assert!(unused_b.is_some(), "loser candidate must be returned to drop outside lock");
        assert_eq!(dropped_peer_b.load(Ordering::SeqCst), 0, "must not drop inside lock");
        drop(unused_b);
        assert_eq!(dropped_peer_b.load(Ordering::SeqCst), 1);

        // Out-of-lock allocation racing with `clear()` is rejected and returned outside lock.
        let dropped_stale = Arc::new(AtomicUsize::new(0));
        let AcquireStep::NeedAlloc { generation: gen_stale } = state.try_acquire_existing([3840, 2160], rgba16f, 8) else {
            panic!("expected NeedAlloc");
        };
        let cleared = state.clear().expect("clear returns live 1920x1080 texture for outside-lock retirement");
        assert_eq!(dropped_peer_a.load(Ordering::SeqCst), 0, "clear must not drop inside lock");
        let stale_cand = make(&dropped_stale)([3840, 2160], rgba16f).unwrap();
        let (inst_stale, unused_stale) = state.install([3840, 2160], rgba16f, 8, gen_stale, stale_cand);
        assert!(inst_stale.is_none(), "stale alloc after clear() must be rejected");
        assert!(unused_stale.is_some());
        assert!(state.take_for_decode_for_frame(8).is_err());
        drop(unused_stale);
        assert_eq!(dropped_stale.load(Ordering::SeqCst), 1);

        // Once flights and teardown retirement finish, every texture drops exactly once.
        drop(flight_hold_960);
        assert_eq!(dropped_960.load(Ordering::SeqCst), 1);
        drop(flight_hold_2688);
        assert_eq!(dropped_2688.load(Ordering::SeqCst), 1);
        drop(flight_hold_r16f);
        assert_eq!(dropped_r16f.load(Ordering::SeqCst), 1);
        drop(cleared);
        assert_eq!(dropped_peer_a.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn fg_camera_ring_requires_the_recording_view_and_tick_and_refuses_ambiguity() {
        let identity = std::array::from_fn(|r| std::array::from_fn(|c| f32::from(u8::from(r == c))));
        let pose = crate::rrraw::hit::Camera {
            world_to_view: identity, view_to_world: identity,
            position: [5000.0, 0.0, 0.0], projection: identity, jitter: [0.0; 2],
        };
        let n = FgResolveKey { recording: 100, tick: 7, depth: 42 };
        let next = FgResolveKey { recording: 101, ..n };
        let other_view = FgResolveKey { depth: 43, ..n };
        let mut ring = FgCameraRing::new();
        let get = |pose: &crate::rrraw::hit::Camera| Some(pose.position);
        for key in [next, other_view, n] {
            ring.note(FgResolve { key, pose });
        }
        assert_eq!(ring.take(n, get), Some(pose.position));
        assert_eq!(ring.take(n, get), None);
        assert_eq!(ring.take(next, get), Some(pose.position));
        ring.note(FgResolve { key: n, pose });
        assert_eq!(ring.take(FgResolveKey { tick: 8, ..n }, get), None);
        for _ in 0..2 {
            ring.note(FgResolve { key: next, pose });
        }
        assert_eq!(ring.take(next, get), None);
    }

    #[test]
    fn gpu_camera_ring_prevents_wrong_frame_on_all_inversions_disambiguates_with_hint_and_clears() {
        let cam = |x: f32| GpuCamera {
            world_to_view_lh: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [x, 0.0, 0.0, 1.0],
            ],
            scale: [1.0, 1.777],
        };
        let take = |ring: &mut GpuCameraRing, frame: u64, hint: Option<&[[f32; 4]; 4]>| -> Option<GpuCamera> {
            match ring.try_take_unambiguous(frame) {
                CameraTake::Found(c) => Some(c),
                CameraTake::Empty => None,
                CameraTake::Ambiguous => ring.resolve_ambiguous(frame, hint),
            }
        };

        // Normal non-inverted sequence: unambiguous fast path without needing a hint.
        let mut ring = GpuCameraRing::new();
        assert_eq!(ring.try_take_unambiguous(100), CameraTake::Empty);
        let cam100 = cam(10.0);
        let cam101 = cam(12.0);
        ring.note(cam100, 100);
        assert_eq!(ring.try_take_unambiguous(100), CameraTake::Found(cam100));
        assert_eq!(ring.try_take_unambiguous(100), CameraTake::Empty);
        ring.note(cam101, 101);
        assert_eq!(ring.try_take_unambiguous(102), CameraTake::Found(cam101)); // +1 ORIGIN skew

        // P1-1 regression: ALL 3 monotonic `c0 <= f1 <= c2` inversion cases MUST NEVER bind
        // Frame N+1's camera to Frame N!
        for (c0, f1, c2, c3) in [(100u64, 100u64, 100u64, 100u64), (100, 101, 101, 101), (100, 101, 102, 102)] {
            // (a) Without viewport hint: Frame N returns None (falls back safely), Frame N+1 gets cam_n1.
            let mut r_no_hint = GpuCameraRing::new();
            let cn = cam(1.0);
            let cn1 = cam(2.0);
            r_no_hint.note(cn, c0);
            r_no_hint.note(cn1, f1);
            assert_eq!(r_no_hint.try_take_unambiguous(c2), CameraTake::Ambiguous);
            assert_eq!(r_no_hint.resolve_ambiguous(c2, None), None, "must never bind N+1 to N ({c0},{f1},{c2})");
            assert_eq!(r_no_hint.try_take_unambiguous(c3), CameraTake::Found(cn1));

            // (b) With viewport hint (matching Frame N): Frame N gets exact cn, Frame N+1 gets exact cn1!
            let mut r_hint = GpuCameraRing::new();
            r_hint.note(cn, c0);
            r_hint.note(cn1, f1);
            assert_eq!(take(&mut r_hint, c2, Some(&cn.world_to_view_lh)), Some(cn));
            assert_eq!(r_hint.try_take_unambiguous(c3), CameraTake::Found(cn1));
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
        assert_eq!(r_sustained_hint.try_take_unambiguous(220), CameraTake::Found(cam(20.0)));

        // Stationary camera inversion on identical tick (`c0 == f1 == 300`, `cn == cn1`):
        // Both frames succeed on the fast path without needing a hint!
        let mut r_static = GpuCameraRing::new();
        let c_static = cam(5.0);
        r_static.note(c_static, 300);
        r_static.note(c_static, 300);
        assert_eq!(r_static.try_take_unambiguous(300), CameraTake::Found(c_static));
        assert_eq!(r_static.try_take_unambiguous(300), CameraTake::Found(c_static));
        assert_eq!(r_static.try_take_unambiguous(300), CameraTake::Empty);

        // R2 P1-1 regression (a): startup / skipped-dispatch backlog `{9, 10, 11}` WITH hint
        // drains all older entries immediately on frame 11 so frame 12 takes fast path.
        let mut r_skip_hint = GpuCameraRing::new();
        r_skip_hint.note(cam(9.0), 9);
        r_skip_hint.note(cam(10.0), 10);
        r_skip_hint.note(cam(11.0), 11);
        assert_eq!(take(&mut r_skip_hint, 11, Some(&cam(11.0).world_to_view_lh)), Some(cam(11.0)));
        r_skip_hint.note(cam(12.0), 12);
        assert_eq!(r_skip_hint.try_take_unambiguous(12), CameraTake::Found(cam(12.0)));

        // R2 P1-1 regression (b): startup backlog `{9, 10, 11}` WITHOUT hint drains on frame 11
        // so frame 12 recovers immediately to fast path instead of wedging forever!
        let mut r_skip_none3 = GpuCameraRing::new();
        r_skip_none3.note(cam(9.0), 9);
        r_skip_none3.note(cam(10.0), 10);
        r_skip_none3.note(cam(11.0), 11);
        assert_eq!(take(&mut r_skip_none3, 11, None), None);
        r_skip_none3.note(cam(12.0), 12);
        assert_eq!(r_skip_none3.try_take_unambiguous(12), CameraTake::Found(cam(12.0)));

        // R2 P1-1 regression (c): single skipped dispatch `{400, 401}` WITHOUT hint self-heals
        // by frame 403 instead of wedging permanently!
        let mut r_skip_none1 = GpuCameraRing::new();
        r_skip_none1.note(cam(400.0), 400); // skipped dispatch
        r_skip_none1.note(cam(401.0), 401);
        assert_eq!(take(&mut r_skip_none1, 401, None), None); // ambig #1: retires 400
        r_skip_none1.note(cam(402.0), 402);
        assert_eq!(take(&mut r_skip_none1, 402, None), None); // ambig #2: drains {401, 402}
        r_skip_none1.note(cam(403.0), 403);
        assert_eq!(r_skip_none1.try_take_unambiguous(403), CameraTake::Found(cam(403.0)));

        // R2 P2 regression: if a concurrent consumer shrinks an ambiguous set down to {cn1}
        // while Thread A (Frame N) was unlocked fetching `hint = cn`, Thread A must NOT accept
        // or consume `cn1`!
        let mut r_conc = GpuCameraRing::new();
        let cn = cam(1.0);
        let cn1 = cam(2.0);
        r_conc.note(cn, 450);
        r_conc.note(cn1, 450);
        assert_eq!(r_conc.try_take_unambiguous(450), CameraTake::Ambiguous); // Thread A sees Ambiguous
        assert_eq!(r_conc.resolve_ambiguous(450, None), None); // Thread B retires cn, leaving only cn1
        assert_eq!(
            r_conc.resolve_ambiguous(450, Some(&cn.world_to_view_lh)),
            None,
            "Thread A with hint=cn must reject sole remaining cn1 without consuming it"
        );
        assert_eq!(r_conc.try_take_unambiguous(450), CameraTake::Found(cn1));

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
        assert_eq!(r_exp.try_take_unambiguous(603), CameraTake::Empty);
        assert_eq!(r_exp.try_take_unambiguous(597), CameraTake::Empty);
        r_exp.clear();
        assert_eq!(r_exp.try_take_unambiguous(600), CameraTake::Empty);
    }

    #[test]
    fn checked_descriptor_handle_enforces_bound_heap_and_record_extent() {
        let heap_start = 0x1_0000_0000u64;
        // 256 descriptors * 32 B = 8192 B (covers VIEW +64 B and REFL_CBV +4128 B).
        let heap_end = heap_start + 256 * VIEW_DESCRIPTOR_BYTES;

        // Valid VIEW (+64 B) and REFL_CBV (+4128 B) inside bound heap.
        assert_eq!(checked_descriptor_handle(heap_start, VIEW.1, heap_start, heap_end), Some(heap_start + 64));
        assert_eq!(checked_descriptor_handle(heap_start, REFL_CBV.1, heap_start, heap_end), Some(heap_start + 4128));

        // Exact last descriptor slot (`heap_end - 32`): valid.
        let last_base_view = heap_end - VIEW_DESCRIPTOR_BYTES - VIEW.1 * 4;
        assert_eq!(
            checked_descriptor_handle(last_base_view, VIEW.1, heap_start, heap_end),
            Some(heap_end - VIEW_DESCRIPTOR_BYTES),
        );
        let last_base_cbv = heap_end - VIEW_DESCRIPTOR_BYTES - REFL_CBV.1 * 4;
        assert_eq!(
            checked_descriptor_handle(last_base_cbv, REFL_CBV.1, heap_start, heap_end),
            Some(heap_end - VIEW_DESCRIPTOR_BYTES),
        );

        // Partial record overrun (`record_end > heap_end`) MUST be rejected before read_record::<3>.
        assert_eq!(checked_descriptor_handle(last_base_view + 1, VIEW.1, heap_start, heap_end), None);
        assert_eq!(checked_descriptor_handle(last_base_view + 20, VIEW.1, heap_start, heap_end), None);
        assert_eq!(checked_descriptor_handle(last_base_cbv + 1, REFL_CBV.1, heap_start, heap_end), None);
        assert_eq!(checked_descriptor_handle(heap_end - 32, VIEW.1, heap_start, heap_end), None);

        // Small heap (e.g. 64 descriptors = 2048 B): VIEW (+64) fits, REFL_CBV (+4128) rejected cleanly.
        let small_end = heap_start + 64 * VIEW_DESCRIPTOR_BYTES;
        assert_eq!(checked_descriptor_handle(heap_start, VIEW.1, heap_start, small_end), Some(heap_start + 64));
        assert_eq!(checked_descriptor_handle(heap_start, REFL_CBV.1, heap_start, small_end), None);

        // Out-of-heap bases, null/degenerate heap, and u64 arithmetic overflow all return None.
        assert_eq!(checked_descriptor_handle(heap_start - 32, VIEW.1, heap_start, heap_end), None);
        assert_eq!(checked_descriptor_handle(heap_end, 0, heap_start, heap_end), None);
        assert_eq!(checked_descriptor_handle(heap_start, VIEW.1, 0, heap_end), None);
        assert_eq!(checked_descriptor_handle(heap_start, VIEW.1, heap_start, heap_start), None);
        assert_eq!(checked_descriptor_handle(u64::MAX - 16, VIEW.1, heap_start, heap_end), None);
        assert_eq!(checked_descriptor_handle(heap_start, u64::MAX, heap_start, heap_end), None);
    }

    #[test]
    fn checked_descriptor_handle_rejects_misaligned_and_reaches_both_overflow_branches() {
        let heap_start = 0x1_0000_0000u64;
        let heap_end = heap_start + 256 * VIEW_DESCRIPTOR_BYTES;

        // Interior / misaligned base (`heap_start + 4`, `+16`, `+28`) MUST be rejected (P1-1).
        for skew in [1u64, 4, 8, 16, 28, 31] {
            assert_eq!(checked_descriptor_handle(heap_start + skew, VIEW.1, heap_start, heap_end), None);
            assert_eq!(checked_descriptor_handle(heap_start + skew, REFL_CBV.1, heap_start, heap_end), None);
        }
        // Misaligned dword offset (not a multiple of 8 dwords = 32 bytes) MUST be rejected.
        assert_eq!(checked_descriptor_handle(heap_start, 1, heap_start, heap_end), None);
        assert_eq!(checked_descriptor_handle(heap_start, 7, heap_start, heap_end), None);

        // Explicitly reach both `checked_add` overflow branches with a valid in-heap aligned base (P3-3).
        let hi_start = u64::MAX - 255; // aligned span: 7 * 32 = 224 bytes fits; base near u64::MAX
        let hi_end = u64::MAX;
        let aligned_near_max = hi_start + 7 * VIEW_DESCRIPTOR_BYTES; // u64::MAX - 31 (in [hi_start, hi_end))
        assert!(aligned_near_max >= hi_start && aligned_near_max < hi_end);
        // 1) `base.checked_add(offset)` overflow (`aligned_near_max + 64` overflows u64).
        assert_eq!(checked_descriptor_handle(aligned_near_max, VIEW.1, hi_start, hi_end), None);
        // 2) `handle.checked_add(VIEW_DESCRIPTOR_BYTES)` overflow (`aligned_near_max + 0 + 32` overflows u64).
        assert_eq!(checked_descriptor_handle(aligned_near_max, 0, hi_start, hi_end), None);
    }

    #[test]
    fn read_cbv_refl_size_skips_gpu_owned_taken_region() {
        let mut buf = [1112.0_f32, 624.0_f32];
        let addr = buf.as_mut_ptr() as usize;
        assert_eq!(read_cbv_refl_size(addr as u64, 8), Some([1112.0, 624.0]));
        assert!(crate::regions::take(addr, 8));
        assert_eq!(read_cbv_refl_size(addr as u64, 8), None);
        assert!(crate::regions::untake(addr));
        assert_eq!(read_cbv_refl_size(addr as u64, 8), Some([1112.0, 624.0]));
    }

    #[test]
    fn hit_source_and_snapshot_format_rules() {
        assert_eq!(parse_hit_source(None), HitSource::PostSpatial);
        assert_eq!(parse_hit_source(Some("postspatial")), HitSource::PostSpatial);
        assert_eq!(parse_hit_source(Some("prespatial")), HitSource::PreSpatial);
        assert_eq!(parse_hit_source(Some("PRE")), HitSource::PreSpatial);
        assert_eq!(
            snapshot_format(DXGI_FORMAT_R16G16B16A16_FLOAT, HitSource::PostSpatial),
            Some(DXGI_FORMAT_R16G16B16A16_FLOAT)
        );
        assert_eq!(snapshot_format(DXGI_FORMAT_R16_FLOAT, HitSource::PostSpatial), None);
        assert_eq!(
            snapshot_format(DXGI_FORMAT_R16_FLOAT, HitSource::PreSpatial),
            Some(DXGI_FORMAT_R16_FLOAT)
        );
        assert_eq!(
            snapshot_format(DXGI_FORMAT_R32_FLOAT, HitSource::PreSpatial),
            Some(DXGI_FORMAT_R32_FLOAT)
        );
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
        words[48] = pos[0].to_bits();
        words[49] = pos[1].to_bits();
        words[50] = pos[2].to_bits();

        let cam = GpuCamera::of_constants(&words).expect("valid GPU camera CBV");
        assert_eq!(cam.scale, [1.25, 2.222]);
        // Camera position transforms to origin in view space.
        let p = [pos[0], pos[1], pos[2], 1.0f32];
        let origin: [f32; 4] = std::array::from_fn(|j| (0..4).map(|i| p[i] * cam.world_to_view_lh[i][j]).sum());
        for (a, e) in origin.iter().zip([0.0f32, 0.0, 0.0, 1.0]) {
            assert!((a - e).abs() < 1e-5, "origin mismatch: {origin:?}");
        }
        // Forward in GTA VI RH is -back = (0, 0, -1), which must map to +Z = (0, 0, +1) in LH view space!
        let ahead = [pos[0], pos[1], pos[2] - 1.0, 1.0f32];
        let ahead_view: [f32; 4] = std::array::from_fn(|j| (0..4).map(|i| ahead[i] * cam.world_to_view_lh[i][j]).sum());
        for (a, e) in ahead_view.iter().zip([0.0f32, 0.0, 1.0, 1.0]) {
            assert!((a - e).abs() < 1e-5, "forward +Z mismatch: {ahead_view:?}");
        }
        // Reject non-orthonormal garbage.
        words[0] = 5.0f32.to_bits();
        assert!(GpuCamera::of_constants(&words).is_none());
    }

    #[test]
    fn single_persistent_snapshot_texture_serializes_out_of_order_recorded_lists_on_direct_queue() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::core::Interface;

        let mut device: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device).unwrap() };
        let device = device.unwrap();

        let fmt = DXGI_FORMAT_R16G16B16A16_FLOAT;
        let size = [4u32, 1u32];
        let snap = snapshot_texture(&device, size, fmt).expect("snapshot texture");

        let make_buf = |ht: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
            let mut buf: Option<ID3D12Resource> = None;
            unsafe {
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: ht, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: 256,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_UNKNOWN,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut buf,
                    )
                    .unwrap();
            }
            buf.unwrap()
        };

        let fill_upload = |buf: &ID3D12Resource, pattern: [u16; 16]| unsafe {
            let mut ptr = std::ptr::null_mut();
            buf.Map(0, None, Some(&mut ptr)).unwrap();
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), ptr.cast::<u16>(), pattern.len());
            buf.Unmap(0, None);
        };

        let src_n = make_buf(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        let src_n1 = make_buf(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        let rb_n = make_buf(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        let rb_n1 = make_buf(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

        let pat_n: [u16; 16] = [0x4A00, 0x3C00, 0x4000, 0x4200, 0x4A01, 0, 0, 0, 0x4A02, 0, 0, 0, 0x4A03, 0, 0, 0];
        let pat_n1: [u16; 16] = [0x5200, 0x3800, 0x4400, 0x4600, 0x5201, 0, 0, 0, 0x5202, 0, 0, 0, 0x5203, 0, 0, 0];
        fill_upload(&src_n, pat_n);
        fill_upload(&src_n1, pat_n1);

        let buf_loc = |res: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(res) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: fmt,
                        Width: size[0],
                        Height: size[1],
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let tex_loc = |res: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(res) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };

        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let make_list = || -> (ID3D12CommandAllocator, ID3D12GraphicsCommandList) {
                let alloc: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .unwrap();
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                    .unwrap();
                (alloc, list)
            };

            let (_a0, prod_n) = make_list();
            let (_a1, prod_n1) = make_list();
            let (_a2, cons_n) = make_list();
            let (_a3, cons_n1) = make_list();

            let region = copy_box(size);
            let dst_snap = tex_loc(&snap);

            // Record Frame N producer.
            let src_n_loc = buf_loc(&src_n);
            prod_n.ResourceBarrier(&[crate::host::transition(&snap, REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
            prod_n.CopyTextureRegion(&dst_snap, 0, 0, 0, &src_n_loc, Some(&region));
            prod_n.ResourceBarrier(&[crate::host::transition(&snap, D3D12_RESOURCE_STATE_COPY_DEST, REST)]);
            prod_n.Close().unwrap();

            // Record Frame N+1 producer on CPU *BEFORE* Frame N consumer (exact pipelined subrender inversion!).
            let src_n1_loc = buf_loc(&src_n1);
            prod_n1.ResourceBarrier(&[crate::host::transition(&snap, REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
            prod_n1.CopyTextureRegion(&dst_snap, 0, 0, 0, &src_n1_loc, Some(&region));
            prod_n1.ResourceBarrier(&[crate::host::transition(&snap, D3D12_RESOURCE_STATE_COPY_DEST, REST)]);
            prod_n1.Close().unwrap();

            // Record Frame N consumer (reads single persistent `snap`).
            let rb_n_loc = buf_loc(&rb_n);
            cons_n.ResourceBarrier(&[crate::host::transition(&snap, REST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            cons_n.CopyTextureRegion(&rb_n_loc, 0, 0, 0, &dst_snap, Some(&region));
            cons_n.ResourceBarrier(&[crate::host::transition(&snap, D3D12_RESOURCE_STATE_COPY_SOURCE, REST)]);
            cons_n.Close().unwrap();

            // Record Frame N+1 consumer (reads single persistent `snap`).
            let rb_n1_loc = buf_loc(&rb_n1);
            cons_n1.ResourceBarrier(&[crate::host::transition(&snap, REST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            cons_n1.CopyTextureRegion(&rb_n1_loc, 0, 0, 0, &dst_snap, Some(&region));
            cons_n1.ResourceBarrier(&[crate::host::transition(&snap, D3D12_RESOURCE_STATE_COPY_SOURCE, REST)]);
            cons_n1.Close().unwrap();

            // Execute in Direct-queue frame order: [prod_n, cons_n, prod_n1, cons_n1].
            queue.ExecuteCommandLists(&[
                Some(prod_n.cast::<ID3D12CommandList>().unwrap()),
                Some(cons_n.cast::<ID3D12CommandList>().unwrap()),
                Some(prod_n1.cast::<ID3D12CommandList>().unwrap()),
                Some(cons_n1.cast::<ID3D12CommandList>().unwrap()),
            ]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }

            let read_rb = |buf: &ID3D12Resource| -> [u16; 16] {
                let mut ptr = std::ptr::null_mut();
                buf.Map(0, None, Some(&mut ptr)).unwrap();
                let mut out = [0u16; 16];
                std::ptr::copy_nonoverlapping(ptr.cast::<u16>(), out.as_mut_ptr(), out.len());
                buf.Unmap(0, None);
                out
            };

            assert_eq!(read_rb(&rb_n), pat_n, "Frame N consumer must read Frame N snapshot");
            assert_eq!(read_rb(&rb_n1), pat_n1, "Frame N+1 consumer must read Frame N+1 snapshot");
        }
    }
}
