use super::live_shaders::{self, Selected};
use super::camera::{Lens, WORDS};
use super::gpu::{
    self, BindlessDispatch, BindlessSceneBindings, Counted, Pass, Scene, Slot, Timestamps,
};
use super::lights::{MAX_PC_LIGHTS, PC_LIGHT_BYTES, PcLightFrame, PcLightRecord};
use super::radiance_cache::{self, ENTRIES};
use super::reservoir::{
    self, Budget, GiReservoir, LIGHT_CELLS, LIGHTS_PER_CELL, LightReservoir, uav_barrier,
};
use super::scene::PtSceneMetaCbv;
use super::{LiveExposure, config, frontdoor, lights, switches};
use crate::host::{Host, HostList, QueueFence, transition};
use crate::hostmem::Pool;
use std::mem::{offset_of, size_of};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::{Acquire, Release, Relaxed}};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use windows::Win32::Graphics::Direct3D12::*;

const FIRST_REUSE_UAV: u32 = reservoir::SCENE_ROOT_PARAMETER_START;
const META_BYTES: u64 = 512;
const SLOTS: usize = 8;
const PLACEMENT: u64 = 64 * 1024;
const MIB: f64 = 1024.0 * 1024.0;
const CELL_GRID: [i32; 3] = [64, 64, 16];
const CELL_WIDTH: f32 = 8.0;
const CELL_RESERVOIRS: u64 = LIGHT_CELLS as u64 * LIGHTS_PER_CELL as u64;
const ANCHOR_STEP: f64 = 256.0;
const ANCHOR_REACH: f64 = 1024.0;
const CUT_DISTANCE: f64 = 10.0;
const CUT_FACING: f32 = 0.5;
const RELIT_FACING: f32 = 0.995;
const RELIT_RATIO: f32 = 1.5;
const LONGEST_GAP: u64 = 8;
const NEW_LIGHT: u32 = 1 << 31;
const GONE: u32 = u32::MAX;
const FOLLOWED_LIGHT_MOVE: f32 = 2.0;
const STILL_LIGHT_MOVE: f32 = 0.05;
const STILL_LIGHT_POWER: f32 = 0.1;
const MOST_DISTURBED: usize = 128;
const ALL_DISTURBED: u32 = 1;
const SPLIT: u32 = 2;
const EARLY_RECORDED: u8 = 0;
const EARLY_SENT: u8 = 1;
const EARLY_CANCELLED: u8 = 2;
const SPLIT_WRITE_START: usize = STAGES.len();
const SPLIT_WRITE_END: usize = STAGES.len() + 1;
static SPLIT_PENDING: AtomicBool = AtomicBool::new(false);

const _: () = assert!(CELL_GRID[0] * CELL_GRID[1] * CELL_GRID[2] == LIGHT_CELLS as i32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Mode {
    pub(super) reservoirs: bool,
    pub(super) cache: bool,
}

impl Mode {
    pub(super) const OFF: Self = Self {
        reservoirs: false,
        cache: false,
    };

    pub(super) const BOTH: Self = Self { reservoirs: true, cache: true };

    pub(super) fn asked() -> Self {
        Self {
            reservoirs: reservoir::pt_reservoirs_enabled(),
            cache: radiance_cache::pt_radiance_cache_enabled(),
        }
    }

    fn supported(self, int64_ops: bool) -> Result<Self, Refused> {
        if !self.cache || int64_ops {
            return Ok(self);
        }
        refuse(Refused::CacheNoInt64Ops);
        if self.reservoirs {
            Ok(Self {
                cache: false,
                ..self
            })
        } else {
            Err(Refused::CacheNoInt64Ops)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum Refused {
    CacheNoInt64Ops,
    NoEye,
    NoPipeline,
    OverBudget,
    Retiring,
    NoMemory,
    NoSlot,
}

const REFUSALS: usize = Refused::NoSlot as usize + 1;
static REFUSED: [AtomicU64; REFUSALS] = [const { AtomicU64::new(0) }; REFUSALS];

fn refuse(why: Refused) {
    REFUSED[why as usize].fetch_add(1, Relaxed);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
enum Reset {
    First,
    Epoch,
    Lost,
    Switched,
    Resized,
    Rebased,
    Stalled,
    Cut,
    Relit,
}

const RESETS: usize = Reset::Relit as usize + 1;
static RESET: [[AtomicU64; RESETS]; 2] = [const { [const { AtomicU64::new(0) }; RESETS] }; 2];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum Stage {
    ClearCache,
    LightCells,
    InitialPath,
    TemporalGi,
    SpatialGi,
    ResolveCache,
    WriteGi,
}

const STAGES: [Stage; 7] = [
    Stage::ClearCache,
    Stage::LightCells,
    Stage::InitialPath,
    Stage::TemporalGi,
    Stage::SpatialGi,
    Stage::ResolveCache,
    Stage::WriteGi,
];
const MARKS: usize = STAGES.len() + 1;

const KERNELS: [&[u8]; 10] = [
    include_bytes!("shaders/pt_reuse_cache_clear.dxil"),
    include_bytes!("shaders/pt_reuse_cells.dxil"),
    include_bytes!("shaders/pt_reuse_initial_r.dxil"),
    include_bytes!("shaders/pt_reuse_initial_c.dxil"),
    include_bytes!("shaders/pt_reuse_initial_rc.dxil"),
    include_bytes!("shaders/pt_reuse_temporal.dxil"),
    include_bytes!("shaders/pt_reuse_spatial.dxil"),
    include_bytes!("shaders/pt_reuse_cache_resolve.dxil"),
    include_bytes!("shaders/pt_reuse_write_r.dxil"),
    include_bytes!("shaders/pt_reuse_write_c.dxil"),
];

const KERNEL_NAMES: [&str; KERNELS.len()] = [
    "pt_reuse_cache_clear",
    "pt_reuse_cells",
    "pt_reuse_initial_r",
    "pt_reuse_initial_c",
    "pt_reuse_initial_rc",
    "pt_reuse_temporal",
    "pt_reuse_spatial",
    "pt_reuse_cache_resolve",
    "pt_reuse_write_r",
    "pt_reuse_write_c",
];

pub(super) fn live_shaders() -> impl Iterator<Item = (&'static str, &'static [u8])> {
    KERNEL_NAMES.into_iter().zip(KERNELS)
}


impl Stage {
    fn runs(self, mode: Mode, clears_cache: bool) -> bool {
        match self {
            Self::ClearCache => mode.cache && clears_cache,
            Self::LightCells | Self::TemporalGi | Self::SpatialGi => mode.reservoirs,
            Self::ResolveCache => mode.cache,
            Self::InitialPath | Self::WriteGi => true,
        }
    }

    fn kernel(self, mode: Mode) -> usize {
        match self {
            Self::ClearCache => 0,
            Self::LightCells => 1,
            Self::InitialPath if !mode.cache => 2,
            Self::InitialPath if !mode.reservoirs => 3,
            Self::InitialPath => 4,
            Self::TemporalGi => 5,
            Self::SpatialGi => 6,
            Self::ResolveCache => 7,
            Self::WriteGi if mode.reservoirs => 8,
            Self::WriteGi => 9,
        }
    }

    fn groups(self, size: [u32; 2], mode: Mode) -> [u32; 3] {
        let size = match self {
            Self::InitialPath | Self::TemporalGi | Self::SpatialGi if mode.reservoirs => super::camera::trace_size(size),
            _ => size,
        };
        match self {
            Self::ClearCache | Self::ResolveCache => [1024, (ENTRIES / 64).div_ceil(1024), 1],
            Self::LightCells => [(CELL_RESERVOIRS / 64) as u32, 1, 1],
            _ => [size[0].div_ceil(8), size[1].div_ceil(8), 1],
        }
    }
}

fn kernel(device: &ID3D12Device, stage: Stage, mode: Mode) -> Option<&'static Pass> {
    static ROOT: OnceLock<ID3D12RootSignature> = OnceLock::new();
    static MADE: [OnceLock<Pass>; KERNELS.len()] = [const { OnceLock::new() }; KERNELS.len()];
    let index = stage.kernel(mode);
    if let Some(pass) = MADE[index].get() {
        return Some(pass);
    }
    gpu::supported(device).ok()?;
    if ROOT.get().is_none() {
        let _ = ROOT.set(unsafe { device.CreateRootSignature(0, KERNELS[index]) }.ok()?);
    }
    let pass = gpu::make_pass_on(device, ROOT.get()?, KERNELS[index])
        .inspect_err(|error| tracing::warn!(%error, ?stage, "PT reuse: no pipeline"))
        .ok()?;
    let _ = MADE[index].set(pass);
    MADE[index].get()
}

fn kernels(
    device: &ID3D12Device,
    mode: Mode,
) -> Result<[Option<Selected<'static, Pass>>; STAGES.len()], Refused> {
    let mut made = [const { None }; STAGES.len()];
    let live = live_shaders::active();
    for (pass, stage) in made.iter_mut().zip(STAGES) {
        if stage.runs(mode, true) {
            *pass = Some(live.as_ref().and_then(|live| live.pt(KERNEL_NAMES[stage.kernel(mode)]))
                .or_else(|| kernel(device, stage, mode).map(Selected::Builtin))
                .ok_or(Refused::NoPipeline)?);
        }
    }
    Ok(made)
}

fn int64_ops(device: &ID3D12Device) -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| radiance_cache::check_int64(device).is_ok())
}

const TALLIES: usize = tally::HISTORY_COUNT + 1;
static TALLY: [AtomicU64; TALLIES] = [const { AtomicU64::new(0) }; TALLIES];
static STAGE_NS: [AtomicU64; STAGES.len()] = [const { AtomicU64::new(0) }; STAGES.len()];
static TIMED_FRAMES: AtomicU64 = AtomicU64::new(0);
static ADMITTED: AtomicU64 = AtomicU64::new(0);
static SUBMITTED: AtomicU64 = AtomicU64::new(0);
static LOST: AtomicU64 = AtomicU64::new(0);
static MOST_RESIDENT: AtomicU64 = AtomicU64::new(0);

fn next_serial() -> u32 {
    static SERIAL: AtomicU32 = AtomicU32::new(0);
    loop {
        let serial = SERIAL.fetch_add(1, Relaxed).wrapping_add(1);
        if serial != 0 {
            return serial;
        }
    }
}

struct Fate(bool, u64);

impl Fate {
    fn signalled(mut self, fence: QueueFence) {
        self.0 = fence.queue == crate::queues::GRAPHICS && !matches!(fence.value, 0 | u64::MAX);
    }
}

impl Drop for Fate {
    fn drop(&mut self) {
        if self.0 {
            if self.1 == crate::diag_counters::epoch() {
                SUBMITTED.fetch_add(1, Relaxed);
            }
        } else {
            LOST.fetch_add(1, Relaxed);
        }
    }
}

type Sizes = [u64; 4];
const NO_BUFFERS: Sizes = [0; 4];
const RESERVOIRS: usize = 0;
const CACHE: usize = 1;
const PATH: usize = 2;

fn wanted(mode: Mode, size: [u32; 2]) -> [Sizes; 3] {
    let pixels = u64::from(size[0]) * u64::from(size[1]);
    let [w, h] = super::camera::trace_size(size);
    let traced = u64::from(w) * u64::from(h);
    let gi = (traced + 1) * size_of::<GiReservoir>() as u64;
    let cells = (CELL_RESERVOIRS + 1) * size_of::<LightReservoir>() as u64;
    let [keys, accumulated, resolved] = radiance_cache::BUFFER_SIZES;
    let pick = |on: bool, sizes: Sizes| if on { sizes } else { NO_BUFFERS };
    [
        pick(mode.reservoirs, [gi, gi, cells, cells]),
        pick(mode.cache, [keys + 8, accumulated, resolved, 0]),
        [if mode.reservoirs { traced * 4 } else if mode.cache { pixels * 4 } else { 0 }, 0, 0, 0],
    ]
}

fn cost(sizes: Sizes) -> u64 {
    sizes
        .iter()
        .map(|size| size.next_multiple_of(PLACEMENT))
        .sum()
}

fn budget(size: [u32; 2]) -> Budget {
    if u64::from(size[0]) * u64::from(size[1]) >= 2560 * 1440 {
        Budget::Quality
    } else {
        Budget::Balanced
    }
}

struct Buffers {
    sizes: Sizes,
    made: [Option<ID3D12Resource>; 4],
}

impl Buffers {
    fn new(host: &Host, sizes: Sizes) -> Option<Self> {
        let mut made = [const { None }; 4];
        for (buffer, size) in made.iter_mut().zip(sizes) {
            if size != 0 {
                *buffer = Some(host.uav_buffer(Pool::RayTracing, size)?);
            }
        }
        Some(Self { sizes, made })
    }

    fn address(&self, index: usize) -> Option<u64> {
        self.made[index]
            .as_ref()
            .map(|buffer| unsafe { buffer.GetGPUVirtualAddress() })
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Camera {
    pub(super) eye: [f32; 3],
    pub(super) lens: Lens,
}

#[derive(Clone, Copy)]
struct Past {
    serial: u32,
    index: u32,
    epoch: u64,
    lost: u64,
    switch: [u64; 2],
    size: [u32; 2],
    frame: u64,
    anchor: [f64; 3],
    camera: Camera,
    sun: [[f32; 3]; 2],
    first_cell: [i32; 3],
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn cosine(a: [f32; 3], b: [f32; 3]) -> f32 {
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

fn relit(before: [[f32; 3]; 2], after: [[f32; 3]; 2]) -> bool {
    let [was, is] = [before, after].map(|[to_sun, color]| {
        if dot(to_sun, to_sun) > 0.5 {
            color.iter().sum::<f32>()
        } else {
            0.0
        }
    });
    if was <= 0.0 && is <= 0.0 {
        return false;
    }
    was.max(is) > RELIT_RATIO * was.min(is) || cosine(before[0], after[0]) < RELIT_FACING
}

impl Past {
    fn eye(&self) -> [f64; 3] {
        self.camera.eye.map(f64::from)
    }

    fn anchored_eye(&self) -> [f32; 3] {
        let eye = self.eye();
        std::array::from_fn(|axis| (eye[axis] - self.anchor[axis]) as f32)
    }

    fn was_cut(&self, next: &Self) -> bool {
        let (from, to) = (self.eye(), next.eye());
        let apart: f64 = from.iter().zip(to).map(|(a, b)| (a - b) * (a - b)).sum();
        let facing = cosine(self.camera.lens.rays[2], next.camera.lens.rays[2]);
        !(apart <= CUT_DISTANCE * CUT_DISTANCE) || !(facing >= CUT_FACING)
    }

    fn reset_for(past: Option<&Self>, next: &Self, part: usize) -> Option<Reset> {
        let Some(past) = past else {
            return Some(Reset::First);
        };
        [
            (past.epoch != next.epoch, Reset::Epoch),
            (past.lost != next.lost, Reset::Lost),
            (past.switch[part] != next.switch[part], Reset::Switched),
            (past.size != next.size, Reset::Resized),
            (past.anchor != next.anchor, Reset::Rebased),
            (
                next.frame.saturating_sub(past.frame) > LONGEST_GAP,
                Reset::Stalled,
            ),
            (past.was_cut(next), Reset::Cut),
            (
                part == RESERVOIRS && relit(past.sun, next.sun),
                Reset::Relit,
            ),
        ]
        .into_iter()
        .find_map(|(happened, why)| happened.then_some(why))
    }
}

fn anchor_for(anchor: Option<[f64; 3]>, eye: [f64; 3]) -> [f64; 3] {
    anchor
        .filter(|anchor| {
            anchor
                .iter()
                .zip(eye)
                .all(|(a, e)| (e - a).abs() < ANCHOR_REACH)
        })
        .unwrap_or_else(|| eye.map(|v| (v / ANCHOR_STEP).floor() * ANCHOR_STEP))
}

fn first_cell(anchored_eye: [f32; 3]) -> [i32; 3] {
    std::array::from_fn(|axis| {
        (anchored_eye[axis] / CELL_WIDTH).floor() as i32 - CELL_GRID[axis] / 2
    })
}

#[derive(Clone, Copy, Debug)]
struct KnownLight {
    id: u32,
    index: u32,
    at: [f32; 3],
    radius: f32,
    power: f32,
}

#[derive(Default)]
struct LightBook {
    known: Vec<KnownLight>,
    next: Vec<KnownLight>,
    remap: Vec<u32>,
    is_new: Vec<bool>,
    disturbed: Vec<[f32; 4]>,
}

impl LightBook {
    fn follow(&mut self, records: &[PcLightRecord], from_anchor: [f64; 3], continues: bool) {
        self.next.clear();
        self.next
            .extend(records.iter().enumerate().map(|(index, light)| {
                let [r, g, b, intensity] = light.rgb_intensity;
                KnownLight {
                    id: light.meta[2],
                    index: index as u32,
                    at: std::array::from_fn(|axis| {
                        (f64::from(light.pos_radius[axis]) + from_anchor[axis]) as f32
                    }),
                    radius: light.pos_radius[3],
                    power: (r + g + b) * intensity,
                }
            }));
        self.next
            .sort_unstable_by_key(|light| (light.id, light.index));
        self.disturbed.clear();
        self.is_new.clear();
        self.is_new.resize(records.len(), true);
        if !continues {
            self.known.clear();
        }
        self.remap.clear();
        self.remap.resize(self.known.len(), GONE);
        if continues {
            self.match_known();
        }
        std::mem::swap(&mut self.known, &mut self.next);
    }

    fn match_known(&mut self) {
        let (mut old, mut new) = (0, 0);
        while old < self.known.len() || new < self.next.len() {
            let ids = [self.known.get(old), self.next.get(new)]
                .map(|light| light.map_or(u64::MAX, |l| u64::from(l.id)));
            let was = (ids[0] <= ids[1]).then(|| self.known[old]);
            let is = (ids[1] <= ids[0]).then(|| self.next[new]);
            old += usize::from(was.is_some());
            new += usize::from(is.is_some());
            if let (Some(was), Some(is)) = (was, is) {
                let step: [f32; 3] = std::array::from_fn(|axis| is.at[axis] - was.at[axis]);
                let moved = dot(step, step).sqrt() + (is.radius - was.radius).abs();
                if moved <= FOLLOWED_LIGHT_MOVE {
                    self.remap[was.index as usize] = is.index;
                    self.is_new[is.index as usize] = false;
                }
                let dimmed =
                    (is.power - was.power).abs() > STILL_LIGHT_POWER * was.power.max(is.power);
                if moved <= STILL_LIGHT_MOVE && !dimmed {
                    continue;
                }
            }
            for light in [was, is].into_iter().flatten() {
                if self.disturbed.len() <= MOST_DISTURBED {
                    let [x, y, z] = light.at;
                    self.disturbed.push([x, y, z, light.radius]);
                }
            }
        }
    }

    fn all_disturbed(&self) -> bool {
        self.disturbed.len() > MOST_DISTURBED
    }

    fn listed_disturbed(&self) -> &[[f32; 4]] {
        if self.all_disturbed() {
            &[]
        } else {
            &self.disturbed
        }
    }
}

struct LightMemory {
    upload: ID3D12Resource,
    data: *mut u8,
    local: ID3D12Resource,
    bytes: u64,
}

unsafe impl Send for LightMemory {}

struct LiveSlot {
    counted: Arc<Counted>,
    meta: ID3D12Resource,
    meta_data: *mut u8,
    clock: Option<Timestamps<{ MARKS + 1 }>>,
    split_held: AtomicBool,
    split_timing: AtomicBool,
    split_stats: OnceLock<Counted>,
    lights: Mutex<Option<LightMemory>>,
}

unsafe impl Send for LiveSlot {}
unsafe impl Sync for LiveSlot {}

impl LiveSlot {
    fn new(host: &Host) -> Result<Self, &'static str> {
        let (meta, meta_data) = host
            .upload_buffer(Pool::Upload, META_BYTES)
            .ok_or("no reuse constants")?;
        Ok(Self {
            counted: Arc::new(Counted::new(host, true)?),
            meta,
            meta_data,
            clock: Timestamps::new(host),
            split_held: AtomicBool::new(false),
            split_timing: AtomicBool::new(false),
            split_stats: OnceLock::new(),
            lights: Mutex::new(None),
        })
    }

    fn hold_lights(&self, host: &Host, bytes: u64) -> Option<()> {
        let mut lights = self.lights.lock().unwrap_or_else(|e| e.into_inner());
        if lights.as_ref().is_none_or(|memory| memory.bytes < bytes) {
            *lights = None;
            let bytes = bytes.next_power_of_two().max(PLACEMENT);
            let (upload, data) = host.upload_buffer(Pool::Upload, bytes)?;
            let local = host.uav_buffer(Pool::RayTracing, bytes)?;
            *lights = Some(LightMemory {
                upload,
                data,
                local,
                bytes,
            });
        }
        Some(())
    }

    fn write_meta(&self, meta: &ReuseMeta) {
        unsafe { self.meta_data.cast::<ReuseMeta>().write_unaligned(*meta) };
    }

    fn retire(&self) {
        let Some(counts) = self.counted.finished_counts() else {
            return;
        };
        let split = self.split_timing.load(Relaxed);
        if split && (counts[tally::SPLIT_SERIAL] == 0 || counts[tally::SPLIT_SERIAL] != counts[tally::SERIAL]) {
            return;
        }
        for (total, count) in TALLY.iter().zip(counts) {
            total.fetch_add(u64::from(count), Relaxed);
        }
        let Some(marks) = self.clock.as_ref().map(Timestamps::read) else {
            return;
        };
        let first_end = if split { SPLIT_WRITE_START } else { MARKS };
        if marks[0] == 0 || !marks[..first_end].is_sorted() {
            return;
        }
        let write = if split {
            let Some(ticks) = marks[SPLIT_WRITE_END].checked_sub(marks[SPLIT_WRITE_START]) else {
                return;
            };
            ticks
        } else {
            marks[MARKS - 1] - marks[MARKS - 2]
        };
        let freq = crate::host::capture_timestamp_freq(crate::queues::GRAPHICS);
        for (total, pair) in STAGE_NS[..STAGES.len() - 1].iter().zip(marks.windows(2)) {
            total.fetch_add(super::ticks_to_ns(pair[1] - pair[0], freq), Relaxed);
        }
        STAGE_NS[Stage::WriteGi as usize].fetch_add(super::ticks_to_ns(write, freq), Relaxed);
        TIMED_FRAMES.fetch_add(1, Relaxed);
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct ReuseMeta {
    scene: PtSceneMetaCbv,
    eye: [f32; 3],
    serial: u32,
    prev_eye: [f32; 3],
    prev_serial: u32,
    prev_ray_x: [f32; 3],
    prev_jitter_x: f32,
    prev_ray_y: [f32; 3],
    prev_jitter_y: f32,
    prev_ray_z: [f32; 3],
    cell_width: f32,
    cell_first: [i32; 3],
    prev_light_count: u32,
    cell_shift: [i32; 3],
    prev_cells_serial: u32,
    cache_epoch: u32,
    cache_entries: u32,
    remap_offset: u32,
    disturbed_offset: u32,
    disturbed_count: u32,
    flags: u32,
    prev_offset: [u32; 2],
}

const _: () = assert!(size_of::<ReuseMeta>() == 368 && size_of::<ReuseMeta>() as u64 <= META_BYTES);
const _: () =
    assert!(offset_of!(ReuseMeta, eye) == 224 && offset_of!(ReuseMeta, cache_epoch) == 336);

pub(super) struct Inputs<'a> {
    pub(super) slot: &'a Slot,
    pub(super) views: [D3D12_GPU_DESCRIPTOR_HANDLE; 4],
    pub(super) scene: Scene,
    pub(super) bindings: BindlessSceneBindings,
    pub(super) meta: PtSceneMetaCbv,
    pub(super) size: [u32; 2],
    pub(super) words: [u32; WORDS],
    pub(super) camera: Option<Camera>,
    pub(super) sun: [[f32; 3]; 2],
}

pub(super) struct ProbeInputs {
    pub(super) scene: Scene,
    pub(super) bindings: BindlessSceneBindings,
    pub(super) meta: PtSceneMetaCbv,
    pub(super) size: [u32; 2],
    pub(super) words: [u32; WORDS],
    pub(super) camera: Option<Camera>,
    pub(super) sun: [[f32; 3]; 2],
}

struct Prepared {
    slot: Arc<LiveSlot>,
    passes: [Option<Selected<'static, Pass>>; STAGES.len()],
    bindings: BindlessSceneBindings,
    uavs: [u64; reservoir::REUSE_ROOT_UAVS + 1],
    mode: Mode,
    clears_cache: bool,
    lit: bool,
    now: Past,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SplitKey {
    pub(super) viewport: u32,
    pub(super) render_id: u64,
    pub(super) size: [u32; 2],
}

struct SplitLoan {
    slot: Arc<LiveSlot>,
    _sets: [Option<Arc<Buffers>>; 3],
    early: AtomicU8,
}

impl Drop for SplitLoan {
    fn drop(&mut self) {
        self.slot.split_held.store(false, Release);
    }
}

struct EarlySignal(Arc<SplitLoan>);

impl EarlySignal {
    fn signal(self, fence: QueueFence) {
        if fence.queue == crate::queues::GRAPHICS && !matches!(fence.value, 0 | u64::MAX) {
            self.0.early.store(EARLY_SENT, Release);
        }
    }
}

impl Drop for EarlySignal {
    fn drop(&mut self) {
        let _ = self.0.early.compare_exchange(EARLY_RECORDED, EARLY_CANCELLED, Release, Relaxed);
    }
}

struct PendingWrite {
    key: SplitKey,
    epoch: u64,
    first_list: u64,
    frame: u64,
    loan: Arc<SplitLoan>,
    pass: Selected<'static, Pass>,
    words: [u32; WORDS],
    meta_cbv: u64,
    uavs: [u64; reservoir::REUSE_ROOT_UAVS + 1],
    fate: Fate,
}

impl PendingWrite {
    fn matches(&self, key: SplitKey, epoch: u64) -> bool {
        self.key == key && self.epoch == epoch && self.loan.early.load(Acquire) != EARLY_CANCELLED
    }
}

pub(super) struct ProbeReservoirs {
    pub(super) meta_cbv: u64,
    pub(super) gi_final: u64,
    pub(super) filtered: u64,
}

struct LightUse {
    gpu: u64,
    count: u32,
    known: u32,
    remap_offset: u32,
    disturbed_offset: u32,
    disturbed_count: u32,
    flags: u32,
}

pub(super) struct Live {
    sets: [Option<Arc<Buffers>>; 3],
    retired: Vec<(Weak<Buffers>, u64)>,
    slots: Vec<Arc<LiveSlot>>,
    past: [Option<Past>; 2],
    anchor: Option<[f64; 3]>,
    parity: usize,
    cache_epoch: u32,
    book: Option<LightBook>,
    pending: Option<PendingWrite>,
}

impl Live {
    pub(super) const fn new() -> Self {
        Self {
            sets: [const { None }; 3],
            retired: Vec::new(),
            slots: Vec::new(),
            past: [None; 2],
            anchor: None,
            parity: 0,
            cache_epoch: 0,
            book: None,
            pending: None,
        }
    }

    pub(super) fn resident_bytes(&self) -> u64 {
        let held: u64 = self.sets.iter().flatten().map(|set| cost(set.sizes)).sum();
        let leaving: u64 = self
            .retired
            .iter()
            .filter(|(set, _)| set.strong_count() > 0)
            .map(|(_, bytes)| bytes)
            .sum();
        held + leaving
    }

    fn drop_unlike(&mut self, wanted: [Sizes; 3]) {
        self.retired.retain(|(set, _)| set.strong_count() > 0);
        for (part, sizes) in wanted.into_iter().enumerate() {
            let set = &mut self.sets[part];
            if set.as_ref().is_none_or(|set| set.sizes == sizes) {
                continue;
            }
            if let Some(old) = set.take() {
                self.retired.push((Arc::downgrade(&old), cost(old.sizes)));
            }
            if let Some(past) = self.past.get_mut(part) {
                *past = None;
            }
        }
        self.retired.retain(|(set, _)| set.strong_count() > 0);
    }

    pub(super) fn keep_only(&mut self, mode: Mode) {
        if mode != Mode::BOTH {
            self.cancel_split(None);
        }
        let size = self
            .past
            .iter()
            .flatten()
            .next()
            .map_or([0; 2], |past| past.size);
        self.drop_unlike(wanted(mode, size));
        if !mode.reservoirs {
            self.book = None;
        }
        if mode == Mode::OFF {
            self.slots.iter().for_each(|slot| slot.retire());
            self.slots.clear();
        }
    }

    fn fit(&mut self, host: &Host, mode: Mode, size: [u32; 2], limit: u64) -> Result<(), Refused> {
        let wanted = wanted(mode, size);
        if wanted.into_iter().map(cost).sum::<u64>() > limit {
            return Err(Refused::OverBudget);
        }
        self.drop_unlike(wanted);
        let missing = |live: &Self| -> u64 {
            let sets = live.sets.iter().zip(wanted);
            sets.filter(|(set, _)| set.is_none())
                .map(|(_, sizes)| cost(sizes))
                .sum()
        };
        let new_bytes = missing(self);
        if new_bytes == 0 {
            return Ok(());
        }
        if self.resident_bytes() + new_bytes > limit {
            return Err(Refused::Retiring);
        }
        for (set, sizes) in self.sets.iter_mut().zip(wanted) {
            if set.is_none() && sizes != NO_BUFFERS {
                *set = Some(Arc::new(
                    Buffers::new(host, sizes).ok_or(Refused::NoMemory)?,
                ));
            }
        }
        let resident = self.resident_bytes();
        MOST_RESIDENT.fetch_max(resident, Relaxed);
        let [reservoirs, cache, path] = wanted.map(|sizes| cost(sizes) as f64 / MIB);
        tracing::info!(
            width = size[0],
            height = size[1],
            reservoirs_mib = reservoirs,
            cache_mib = cache,
            path_mib = path,
            resident_mib = resident as f64 / MIB,
            ceiling_mib = limit as f64 / MIB,
            "PT reuse: allocated its buffers"
        );
        Ok(())
    }

    fn take_slot(&mut self, host: &Host) -> Result<Arc<LiveSlot>, Refused> {
        self.slots.iter().for_each(|slot| slot.retire());
        self.slots
            .extract_if(.., |slot| slot.counted.lost())
            .for_each(crate::host::retire);
        gpu::free_or_new(
            &mut self.slots,
            SLOTS,
            |slot| !slot.split_held.load(Acquire) && slot.counted.free(),
            |_| LiveSlot::new(host),
        )
        .map_err(|_| Refused::NoSlot)
    }

    fn uavs(&self, unused: u64) -> [u64; reservoir::REUSE_ROOT_UAVS + 1] {
        let at =
            |part: usize, index: usize| self.sets[part].as_ref().and_then(|set| set.address(index));
        let (now, before) = (self.parity, 1 - self.parity);
        [
            at(RESERVOIRS, now).or(at(PATH, 0)),
            at(RESERVOIRS, before),
            at(RESERVOIRS, 2 + now),
            at(RESERVOIRS, 2 + before),
            at(CACHE, 0),
            at(CACHE, 1),
            at(CACHE, 2),
            at(PATH, 0),
        ]
        .map(|address| address.unwrap_or(unused))
    }

    fn lay_out_lights(
        &mut self,
        slot: &LiveSlot,
        list: &HostList,
        frame: &PcLightFrame,
        now: &Past,
        mode: Mode,
        continues: bool,
    ) -> Option<LightUse> {
        let memory = slot.lights.lock().unwrap_or_else(|e| e.into_inner());
        let memory = memory.as_ref()?;
        let origin = frame.camera_origin.map(f64::from);
        let eye = now.eye();
        let from_eye: [f32; 3] = std::array::from_fn(|axis| (origin[axis] - eye[axis]) as f32);
        let book = self.book.get_or_insert_default();
        if mode.reservoirs {
            book.follow(
                &frame.records,
                std::array::from_fn(|axis| origin[axis] - now.anchor[axis]),
                continues,
            );
        }
        let target = memory.data.cast::<PcLightRecord>();
        for (index, record) in frame.records.iter().enumerate() {
            let mut record = *record;
            for (at, step) in record.pos_radius.iter_mut().zip(from_eye) {
                *at += step;
            }
            if book.is_new.get(index).is_some_and(|is_new| *is_new) {
                record.meta[1] |= NEW_LIGHT;
            }
            unsafe { target.add(index).write_unaligned(record) };
        }
        let remap_offset = frame.records.len() * PC_LIGHT_BYTES;
        let disturbed_offset = remap_offset + 4 * book.remap.len();
        let disturbed = book.listed_disturbed();
        let anchored_eye = now.anchored_eye();
        unsafe {
            let remap = memory.data.add(remap_offset).cast::<u32>();
            std::ptr::copy_nonoverlapping(book.remap.as_ptr(), remap, book.remap.len());
            let spheres = memory.data.add(disturbed_offset).cast::<[f32; 4]>();
            for (index, [x, y, z, radius]) in disturbed.iter().copied().enumerate() {
                let [ex, ey, ez] = anchored_eye;
                spheres
                    .add(index)
                    .write_unaligned([x - ex, y - ey, z - ez, radius]);
            }
        }
        let bytes = disturbed_offset + size_of_val(disturbed);
        let cmd = list.list();
        let (common, written) = (D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        unsafe {
            cmd.ResourceBarrier(&[transition(&memory.local, common, written)]);
            cmd.CopyBufferRegion(&memory.local, 0, &memory.upload, 0, bytes as u64);
            cmd.ResourceBarrier(&[transition(&memory.local, written, gpu::READ)]);
        }
        Some(LightUse {
            gpu: unsafe { memory.local.GetGPUVirtualAddress() },
            count: frame.records.len() as u32,
            known: book.remap.len() as u32,
            remap_offset: remap_offset as u32,
            disturbed_offset: disturbed_offset as u32,
            disturbed_count: disturbed.len() as u32,
            flags: if book.all_disturbed() {
                ALL_DISTURBED
            } else {
                0
            },
        })
    }

    fn prepare(
        &mut self,
        host: &Host,
        list: &HostList,
        mode: Mode,
        lights: Option<&PcLightFrame>,
        inputs: &ProbeInputs,
        split: bool,
    ) -> Result<Prepared, Refused> {
        let camera = inputs
            .camera
            .filter(|camera| camera.eye.iter().all(|v| v.is_finite()))
            .ok_or(Refused::NoEye)?;
        let passes = kernels(&host.device, mode)?;
        self.fit(host, mode, inputs.size, budget(inputs.size).bytes())?;
        let lights = lights
            .filter(|frame| !frame.records.is_empty() && frame.records.len() <= MAX_PC_LIGHTS);
        let slot = self.take_slot(host)?;
        if split && slot.split_stats.get().is_none() {
            let stats = Counted::new(host, true).map_err(|_| Refused::NoMemory)?;
            let _ = slot.split_stats.set(stats);
        }
        if let Some(frame) = lights {
            let known = self.book.as_ref().map_or(0, |book| book.known.len());
            let bytes = frame.records.len() * PC_LIGHT_BYTES + 4 * known + 16 * MOST_DISTURBED;
            slot.hold_lights(host, bytes as u64)
                .ok_or(Refused::NoMemory)?;
        }

        let eye = camera.eye.map(f64::from);
        let anchor = anchor_for(self.anchor, eye);
        self.anchor = Some(anchor);
        let mut now = Past {
            serial: next_serial(),
            index: inputs.words[22],
            epoch: frontdoor::current_epoch(),
            lost: LOST.load(Relaxed),
            switch: [reservoir::switch_state(), radiance_cache::switch_state()],
            size: inputs.size,
            frame: crate::frame::current(),
            anchor,
            camera,
            sun: inputs.sun,
            first_cell: [0; 3],
        };
        now.first_cell = first_cell(now.anchored_eye());
        let runs = [mode.reservoirs, mode.cache];
        let resets: [Option<Reset>; 2] =
            std::array::from_fn(|part| Past::reset_for(self.past[part].as_ref(), &now, part));
        for part in [RESERVOIRS, CACHE] {
            if let Some(why) = resets[part].filter(|_| runs[part]) {
                RESET[part][why as usize].fetch_add(1, Relaxed);
            }
        }
        let clears_cache = mode.cache && resets[CACHE].is_some();
        if clears_cache {
            self.cache_epoch = now.serial;
        }
        let before =
            self.past[RESERVOIRS].filter(|_| mode.reservoirs && resets[RESERVOIRS].is_none());

        let lit = match lights {
            Some(frame) => self.lay_out_lights(&slot, list, frame, &now, mode, before.is_some()),
            None => {
                self.book = None;
                None
            }
        };
        let from = before.unwrap_or(now);
        let [prev_ray_x, prev_ray_y, prev_ray_z] = from.camera.lens.rays;
        let [prev_jitter_x, prev_jitter_y] = from.camera.lens.jitter;
        let mut scene = inputs.meta;
        scene.pc_light_count = lit.as_ref().map_or(0, |lit| lit.count);
        scene.scene_flags &= !super::scene::PT_SCENE_FLAG_LIGHTS_BOUND;
        if lit.is_some() {
            scene.scene_flags |= super::scene::PT_SCENE_FLAG_LIGHTS_BOUND;
        }
        scene.scene_flags |= super::scene::PT_SCENE_FLAG_FULL_ESTIMATOR;
        scene.diag_enabled = 0;
        slot.write_meta(&ReuseMeta {
            scene,
            eye: now.anchored_eye(),
            serial: now.serial,
            prev_eye: from.anchored_eye(),
            prev_serial: before.map_or(0, |past| past.serial),
            prev_ray_x,
            prev_jitter_x,
            prev_ray_y,
            prev_jitter_y,
            prev_ray_z,
            cell_width: CELL_WIDTH,
            cell_first: now.first_cell,
            prev_light_count: lit.as_ref().map_or(0, |lit| lit.known),
            cell_shift: std::array::from_fn(|axis| now.first_cell[axis] - from.first_cell[axis]),
            prev_cells_serial: before.map_or(0, |past| past.serial),
            cache_epoch: if mode.cache { self.cache_epoch } else { 0 },
            cache_entries: ENTRIES,
            remap_offset: lit.as_ref().map_or(0, |lit| lit.remap_offset),
            disturbed_offset: lit.as_ref().map_or(0, |lit| lit.disturbed_offset),
            disturbed_count: lit.as_ref().map_or(0, |lit| lit.disturbed_count),
            flags: lit.as_ref().map_or(0, |lit| lit.flags) | if split { SPLIT } else { 0 },
            prev_offset: super::camera::block_offset(from.index),
        });

        let bindings = BindlessSceneBindings {
            meta_cbv: unsafe { slot.meta.GetGPUVirtualAddress() },
            pc_lights: lit.as_ref().map_or(inputs.bindings.pc_lights, |lit| lit.gpu),
            diag_uav: slot.counted.counters(),
            ..inputs.bindings
        };
        let uavs = self.uavs(slot.counted.counters());
        Ok(Prepared { slot, passes, bindings, uavs, mode, clears_cache, lit: lit.is_some(), now })
    }

    fn advance(&mut self, p: &Prepared) {
        let runs = [p.mode.reservoirs, p.mode.cache];
        self.past = std::array::from_fn(|part| runs[part].then_some(p.now));
        if p.mode.reservoirs {
            self.parity ^= 1;
        }
        ADMITTED.fetch_add(1, Relaxed);
    }

    pub(super) fn run(
        &mut self,
        host: &Host,
        list: &HostList,
        asked: Mode,
        int64_ops: bool,
        lights: Option<&PcLightFrame>,
        inputs: &Inputs<'_>,
    ) -> Result<(), Refused> {
        if self.pending.is_some() {
            return Err(Refused::NoSlot);
        }
        let mode = asked.supported(int64_ops)?;
        let shared = ProbeInputs {
            scene: inputs.scene, bindings: inputs.bindings, meta: inputs.meta,
            size: inputs.size, words: inputs.words, camera: inputs.camera, sun: inputs.sun,
        };
        let p = self.prepare(host, list, mode, lights, &shared, false)?;
        let entry = p.passes[Stage::InitialPath as usize].as_deref().expect("initial path pipeline");
        let dispatch = BindlessDispatch {
            pass: entry, slot: inputs.slot, views: inputs.views, scene: inputs.scene,
            bindings: p.bindings, diag: None, size: inputs.size, words: inputs.words,
        };
        dispatch.keep(list);
        let cmd = list.list();
        p.slot.split_timing.store(false, Relaxed);
        p.slot.counted.clear(cmd);
        dispatch.begin(list);
        bind_reuse_uavs(cmd, p.uavs);
        record_stages(cmd, &p, inputs.size, STAGES.len());
        dispatch.finish(cmd);
        if let Some(clock) = &p.slot.clock {
            clock.resolve_range(cmd, 0..MARKS);
            clock.keep(list);
        }
        p.restore_lights(cmd);
        p.slot.counted.copy(cmd);
        for pass in p.passes.iter().flatten() {
            keep_pass(list, pass);
        }
        for set in self.sets.iter().flatten() {
            list.hold(Box::new(Arc::clone(set)));
        }
        list.hold(Box::new(Arc::clone(&p.slot)));
        let fate = Fate(false, p.slot.counted.lend(list));
        list.after_signal(move |fence| fate.signalled(fence));

        self.advance(&p);
        Ok(())
    }

    pub(super) fn start_split(
        &mut self,
        host: &Host,
        list: &HostList,
        key: SplitKey,
        inputs: &ProbeInputs,
        views: [D3D12_GPU_DESCRIPTOR_HANDLE; 2],
        lights: Option<&PcLightFrame>,
    ) -> Result<ProbeReservoirs, Refused> {
        if self.pending.is_some() {
            return Err(Refused::NoSlot);
        }
        let mut p = self.prepare(host, list, Mode::BOTH, lights, inputs, true)?;
        let scratch = p.slot.split_stats.get().expect("split stats");
        let first = p.passes[Stage::InitialPath as usize].as_deref().expect("initial path pipeline");
        let cmd = list.list();
        let [near, far] = inputs.scene.root_addresses();
        let b = p.bindings;
        inputs.scene.trace_after_builds(list);
        p.slot.counted.clear(cmd);
        scratch.put(&inputs.words);
        scratch.clear(cmd);
        unsafe {
            cmd.SetComputeRootSignature(&first.root);
            cmd.SetComputeRootConstantBufferView(0, scratch.constants());
            cmd.SetComputeRootShaderResourceView(1, near);
            cmd.SetComputeRootShaderResourceView(2, far);
            cmd.SetComputeRootUnorderedAccessView(3, scratch.counters());
            cmd.SetComputeRootDescriptorTable(4, views[0]);
            cmd.SetComputeRootDescriptorTable(5, views[1]);
            cmd.SetComputeRootUnorderedAccessView(8, b.pool);
            cmd.SetComputeRootUnorderedAccessView(9, b.near_positions.unwrap_or(b.pool));
            cmd.SetComputeRootUnorderedAccessView(10, b.far_positions.unwrap_or(b.pool));
            cmd.SetComputeRootConstantBufferView(11, b.meta_cbv);
            cmd.SetComputeRootShaderResourceView(12, b.hit_records);
            cmd.SetComputeRootShaderResourceView(13, b.slot_meta);
            cmd.SetComputeRootShaderResourceView(14, b.pc_lights);
            cmd.SetComputeRootShaderResourceView(15, b.exposure);
            cmd.SetComputeRootUnorderedAccessView(16, b.diag_uav);
        }
        bind_reuse_uavs(cmd, p.uavs);
        // ResolveCache ends with a UAV barrier covering both Step 1 inputs.
        record_stages(cmd, &p, key.size, Stage::WriteGi as usize);
        p.restore_lights(cmd);
        scratch.copy(cmd);
        p.slot.counted.leave_uav(cmd);
        if let Some(clock) = &p.slot.clock {
            clock.resolve_range(cmd, 0..SPLIT_WRITE_START);
        }
        for pass in p.passes[..Stage::WriteGi as usize].iter().flatten() {
            keep_pass(list, pass);
        }

        self.advance(&p);
        p.slot.split_held.store(true, Release);
        let loan = Arc::new(SplitLoan {
            slot: p.slot,
            _sets: self.sets.clone(),
            early: AtomicU8::new(EARLY_RECORDED),
        });
        let signal = EarlySignal(Arc::clone(&loan));
        list.hold(Box::new(Arc::clone(&loan)));
        list.after_signal(move |fence| signal.signal(fence));
        self.pending = Some(PendingWrite {
            key, epoch: p.now.epoch, first_list: list.id(), frame: p.now.frame, loan,
            pass: p.passes[Stage::WriteGi as usize].take().expect("write pipeline"),
            words: inputs.words, meta_cbv: b.meta_cbv, uavs: p.uavs,
            fate: Fate(false, crate::diag_counters::epoch()),
        });
        Ok(ProbeReservoirs { meta_cbv: b.meta_cbv, gi_final: p.uavs[1], filtered: p.uavs[7] })
    }

    fn cancel_split(&mut self, viewport: Option<u32>) {
        if self.pending.as_ref().is_some_and(|p| {
            viewport.is_none_or(|v| p.key.viewport == v)
                || p.epoch != frontdoor::current_epoch() || p.frame != crate::frame::current()
        }) {
            self.pending = None;
            SPLIT_PENDING.store(false, Release);
        }
    }

    fn finish_split(
        &mut self,
        host: &Host,
        list: &HostList,
        key: SplitKey,
        reads: [super::Source<'_>; 3],
        exposure: Option<LiveExposure>,
        ring: &mut Option<gpu::Ring>,
    ) -> Option<Result<ID3D12Resource, super::Refusal>> {
        let pending = self.pending.as_ref()?;
        if pending.key.viewport != key.viewport {
            return None;
        }
        let p = self.pending.take().expect("pending write");
        SPLIT_PENDING.store(false, Release);
        if !p.matches(key, frontdoor::current_epoch()) {
            return None;
        }
        Some(p.write(host, list, reads, exposure, ring))
    }

    #[cfg(test)]
    pub(super) fn record_split_write_for_test(
        &mut self,
        list: &HostList,
        key: SplitKey,
        slot: &Arc<Slot>,
        views: [D3D12_GPU_DESCRIPTOR_HANDLE; 4],
        exposure: u64,
    ) {
        let p = self.pending.take().expect("first gather");
        assert!(p.matches(key, frontdoor::current_epoch()));
        p.record(list, slot, views, exposure);
    }

    #[cfg(test)]
    pub(super) fn split_slot_held_for_test(&self) -> bool {
        self.slots.iter().any(|s| s.split_held.load(Acquire))
    }

    #[cfg(test)]
    pub(super) fn cancel_split_for_test(&mut self) {
        self.pending = None;
    }

    #[cfg(test)]
    pub(super) fn last_tally(&self) -> gpu::Counts {
        self.slots
            .iter()
            .filter_map(|slot| slot.counted.counts())
            .max_by_key(|counts| counts[tally::SERIAL])
            .expect("a frame that ran")
    }

    #[cfg(test)]
    pub(super) fn expect_unwritten_history(&mut self) {
        for past in self.past.iter_mut().flatten() {
            past.serial = next_serial();
        }
        self.cache_epoch = next_serial();
    }
}

impl Prepared {
    fn restore_lights(&self, cmd: &ID3D12GraphicsCommandList) {
        if self.lit
            && let Some(memory) = self.slot.lights.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
        {
            let back = transition(&memory.local, gpu::READ, D3D12_RESOURCE_STATE_COMMON);
            unsafe { cmd.ResourceBarrier(&[back]) };
        }
    }
}

impl PendingWrite {
    fn write(
        self,
        host: &Host,
        list: &HostList,
        reads: [super::Source<'_>; 3],
        exposure: Option<LiveExposure>,
        ring: &mut Option<gpu::Ring>,
    ) -> Result<ID3D12Resource, super::Refusal> {
        use super::{Lane, Refusal, ring_of_size};
        gpu::on_the_direct_queue(list).map_err(|_| Refusal::Dispatch)?;
        let exposure = exposure.and_then(|e| e.bind(list)).ok_or(Refusal::Dispatch)?;
        let output = ring_of_size(ring, Lane::Indirect, self.key.size).take(host).map_err(|_| Refusal::Dispatch)?;
        let views = output.bind_views(host, list, reads).ok_or(Refusal::Dispatch)?;
        for read in reads {
            list.keep(read.resource);
        }
        self.record(list, &output, views, exposure);
        Ok(output.texture().clone())
    }

    fn record(
        self,
        list: &HostList,
        output: &Arc<Slot>,
        views: [D3D12_GPU_DESCRIPTOR_HANDLE; 4],
        exposure: u64,
    ) {
        use super::Lane;
        let cmd = list.list();
        let slot = &self.loan.slot;
        let out = output.texture();
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        output.counted.put(&self.words);
        output.counted.clear(cmd);
        slot.counted.enter_uav(cmd);
        unsafe {
            cmd.ResourceBarrier(&[transition(out, gpu::READ, uav)]);
            cmd.SetComputeRootSignature(&self.pass.root);
            cmd.SetPipelineState(&self.pass.pso);
            cmd.SetComputeRootConstantBufferView(0, output.counted.constants());
            cmd.SetComputeRootUnorderedAccessView(3, output.counted.counters());
            for (param, view) in (4..).zip(views) {
                cmd.SetComputeRootDescriptorTable(param, view);
            }
            cmd.SetComputeRootConstantBufferView(11, self.meta_cbv);
            cmd.SetComputeRootShaderResourceView(15, exposure);
            cmd.SetComputeRootUnorderedAccessView(16, slot.counted.counters());
        }
        bind_reuse_uavs(cmd, self.uavs);
        order_writes(cmd);
        if let Some(clock) = &slot.clock {
            clock.mark(cmd, SPLIT_WRITE_START as u32);
        }
        let [x, y, z] = Stage::WriteGi.groups(self.key.size, Mode::BOTH);
        unsafe { cmd.Dispatch(x, y, z) };
        #[cfg(test)]
        STEPS.with_borrow_mut(|steps| steps.push(Step::Run(Stage::WriteGi)));
        order_writes(cmd);
        if let Some(clock) = &slot.clock {
            clock.mark(cmd, SPLIT_WRITE_END as u32);
            clock.resolve_range(cmd, SPLIT_WRITE_START..SPLIT_WRITE_END + 1);
        }
        unsafe { cmd.ResourceBarrier(&[transition(out, uav, gpu::READ)]) };
        output.counted.copy(cmd);
        slot.counted.copy(cmd);
        slot.split_timing.store(true, Relaxed);
        keep_pass(list, &self.pass);
        output.lend(list);
        slot.counted.lend_at(list, self.fate.1);

        let loan = self.loan;
        let fate = self.fate;
        let same_list = self.first_list == list.id();
        if !same_list {
            list.hold(Box::new(Arc::clone(&loan)));
        }
        list.after_signal(move |fence| {
            if loan.early.load(Acquire) == EARLY_SENT {
                fate.signalled(fence);
                if fence.queue == crate::queues::GRAPHICS && !matches!(fence.value, 0 | u64::MAX) {
                    super::SUBMITTED[Lane::Indirect as usize].fetch_add(1, Relaxed);
                    frontdoor::note_bounce_submitted();
                }
            }
        });
        frontdoor::note_bounce_admitted();
    }
}

fn keep_pass(list: &HostList, pass: &Selected<'static, Pass>) {
    list.keep(&pass.pso);
    if let Selected::Live(_) = pass {
        list.keep(&pass.root);
    }
}

fn bind_reuse_uavs(cmd: &ID3D12GraphicsCommandList, uavs: [u64; reservoir::REUSE_ROOT_UAVS + 1]) {
    for (parameter, address) in (FIRST_REUSE_UAV..).zip(uavs) {
        unsafe { cmd.SetComputeRootUnorderedAccessView(parameter, address) };
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(test)]
pub(super) enum Step {
    Barrier,
    Run(Stage),
}

#[cfg(test)]
thread_local! {
    pub(super) static STEPS: std::cell::RefCell<Vec<Step>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn order_writes(cmd: &ID3D12GraphicsCommandList) {
    unsafe { uav_barrier(cmd) };
    #[cfg(test)]
    STEPS.with_borrow_mut(|steps| steps.push(Step::Barrier));
}

fn record_stages(cmd: &ID3D12GraphicsCommandList, p: &Prepared, size: [u32; 2], end: usize) {
    let mark = |index: usize| {
        if let Some(clock) = &p.slot.clock {
            clock.mark(cmd, index as u32);
        }
    };
    order_writes(cmd);
    mark(0);
    for (stage, pass) in STAGES.into_iter().zip(&p.passes).take(end) {
        if let Some(pass) = pass.as_deref().filter(|_| stage.runs(p.mode, p.clears_cache)) {
            let [x, y, z] = stage.groups(size, p.mode);
            unsafe {
                cmd.SetPipelineState(&pass.pso);
                cmd.Dispatch(x, y, z);
            }
            #[cfg(test)]
            STEPS.with_borrow_mut(|steps| steps.push(Step::Run(stage)));
            order_writes(cmd);
        }
        mark(stage as usize + 1);
    }
}

pub(super) static LIVE: Mutex<Live> = Mutex::new(Live::new());

pub(super) fn start_probe_split(
    host: &Host,
    list: &HostList,
    key: SplitKey,
    inputs: &ProbeInputs,
    views: [D3D12_GPU_DESCRIPTOR_HANDLE; 2],
) -> Option<ProbeReservoirs> {
    if Mode::asked() != Mode::BOTH || !int64_ops(&host.device) {
        return None;
    }
    let lights = lights::usable_lights();
    let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    match live.start_split(host, list, key, inputs, views, lights.as_deref()) {
        Ok(reservoirs) => {
            SPLIT_PENDING.store(true, Release);
            Some(reservoirs)
        }
        Err(why) => {
            refuse(why);
            None
        }
    }
}

pub(super) fn finish_probe_split(
    list: &HostList, key: SplitKey, reads: [super::Source<'_>; 3], exposure: Option<LiveExposure>,
) -> Option<Result<ID3D12Resource, super::Refusal>> {
    if !SPLIT_PENDING.load(Acquire) {
        return None;
    }
    let host = crate::host::host()?;
    let mut ring = super::RINGS[super::Lane::Indirect as usize].lock().unwrap_or_else(|e| e.into_inner());
    LIVE.lock().unwrap_or_else(|e| e.into_inner()).finish_split(host, list, key, reads, exposure, &mut ring)
}

pub(super) fn cancel_probe_split(viewport: Option<u32>) {
    if viewport.is_none() || SPLIT_PENDING.load(Acquire) {
        LIVE.lock().unwrap_or_else(|e| e.into_inner()).cancel_split(viewport);
    }
}

pub(super) fn trace(
    host: &Host,
    list: &HostList,
    asked: Mode,
    inputs: &Inputs<'_>,
) -> bool {
    if asked == Mode::OFF {
        return false;
    }
    let staged = lights::usable_lights();
    let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    let outcome = live.run(
        host,
        list,
        asked,
        int64_ops(&host.device),
        staged.as_deref(),
        inputs,
    );
    if let Err(why) = outcome
        && why != Refused::CacheNoInt64Ops
    {
        refuse(why);
    }
    outcome.is_ok()
}

pub(super) fn release_unasked() {
    let traces = match frontdoor::indirect_owner() {
        Some(config::Owner::GiOnly) => true,
        Some(config::Owner::PathTracing(_)) => switches::real_bounce_asked(),
        _ => false,
    };
    let kept = if traces { Mode::asked() } else { Mode::OFF };
    LIVE.lock()
        .unwrap_or_else(|e| e.into_inner())
        .keep_only(kept);
}

pub(super) fn warm(host: &Host) {
    let Ok(mode) = Mode::asked().supported(int64_ops(&host.device)) else {
        return;
    };
    if mode != Mode::OFF && kernels(&host.device, mode).is_err() {
        tracing::warn!("PT reuse: its pipelines are made as frames need them");
    }
}

pub(super) mod tally {
    pub(crate) const LIGHT_CELLS: usize = 0;
    pub(crate) const INITIAL_PATH: usize = 1;
    pub(crate) const TEMPORAL_GI: usize = 2;
    pub(crate) const SPATIAL_GI: usize = 3;
    pub(crate) const CACHE_RESOLVE: usize = 4;
    pub(crate) const WRITE_GI: usize = 5;
    pub(crate) const CACHE_RESET: usize = 6;
    pub(crate) const RESERVOIR_RESET: usize = 7;
    pub(crate) const CACHE_HIT: usize = 8;
    pub(crate) const CACHE_MISS: usize = 9;
    pub(crate) const JACOBIAN_REJECT: usize = 10;
    pub(crate) const STALE_REFUSED: usize = 11;
    pub(crate) const TEMPORAL_REUSED: usize = 12;
    pub(crate) const TEMPORAL_REJECTED: usize = 13;
    pub(crate) const TEMPORAL_OCCLUDED: usize = 14;
    pub(crate) const SPATIAL_REUSED: usize = 15;
    pub(crate) const SPATIAL_OCCLUDED: usize = 16;
    pub(crate) const LIGHT_REUSED: usize = 17;
    pub(crate) const LIGHT_VANISHED: usize = 18;
    pub(crate) const CELL_LIT: usize = 19;
    pub(crate) const CELL_OUTSIDE: usize = 20;
    pub(crate) const CACHE_TRAINED: usize = 21;
    pub(crate) const CACHE_EVICTED: usize = 22;
    pub(crate) const CACHE_FULL: usize = 23;
    pub(crate) const CACHE_CONTENDED: usize = 24;
    pub(crate) const CACHE_ENTRIES: usize = 25;
    pub(crate) const CACHE_EXPIRED: usize = 26;
    pub(crate) const DIRTY_CELLS: usize = 27;
    pub(crate) const LIT_PIXELS: usize = 28;
    pub(crate) const CACHE_REFUSED: usize = 29;
    pub(crate) const HISTORY_COUNT: usize = 30;
    pub(crate) const SERIAL: usize = 31;
    pub(crate) const SPLIT_SERIAL: usize = 32;
}

pub(super) fn retire_samples() {
    let live = LIVE.lock().unwrap_or_else(|error| error.into_inner());
    live.slots.iter().for_each(|slot| slot.retire());
}

pub(super) fn counter_snapshot(reset: bool) -> serde_json::Value {
    static LOST_BASE: AtomicU64 = AtomicU64::new(0);
    let live = LIVE.lock().unwrap_or_else(|error| error.into_inner());
    live.slots.iter().for_each(|slot| slot.retire());
    let count = |value| crate::diag_counters::count(value, reset);
    let tallies = TALLY.each_ref().map(count);
    let refusals = REFUSED.each_ref().map(count);
    let lost = LOST.load(Relaxed);
    let baseline = if reset { LOST_BASE.swap(lost, Relaxed) } else { LOST_BASE.load(Relaxed) };
    let frames = count(&TIMED_FRAMES);
    let [clear, cells, initial, temporal, spatial, resolve, write] =
        STAGE_NS.each_ref().map(|ns| count(ns) as f64 / (frames.max(1) as f64 * 1e6));
    let work = serde_json::json!({
            "temporal_reused": tallies[tally::TEMPORAL_REUSED],
            "temporal_rejected": tallies[tally::TEMPORAL_REJECTED],
            "temporal_occluded": tallies[tally::TEMPORAL_OCCLUDED],
            "history_samples": tallies[tally::HISTORY_COUNT],
            "spatial_reused": tallies[tally::SPATIAL_REUSED],
            "spatial_occluded": tallies[tally::SPATIAL_OCCLUDED],
            "jacobian_rejects": tallies[tally::JACOBIAN_REJECT],
            "cell_lights_reused": tallies[tally::LIGHT_REUSED],
            "cell_lights_vanished": tallies[tally::LIGHT_VANISHED],
            "cell_lit_hits": tallies[tally::CELL_LIT],
            "hits_outside_cells": tallies[tally::CELL_OUTSIDE],
            "dirty_cells": tallies[tally::DIRTY_CELLS],
            "lit_pixels": tallies[tally::LIT_PIXELS],
            "cache_hits": tallies[tally::CACHE_HIT],
            "cache_misses": tallies[tally::CACHE_MISS],
            "cache_refused": tallies[tally::CACHE_REFUSED],
            "cache_trained": tallies[tally::CACHE_TRAINED],
            "cache_evicted": tallies[tally::CACHE_EVICTED],
            "cache_full": tallies[tally::CACHE_FULL],
            "cache_contended": tallies[tally::CACHE_CONTENDED],
            "cache_entry_frames": tallies[tally::CACHE_ENTRIES],
            "cache_expired": tallies[tally::CACHE_EXPIRED],
    });
    serde_json::json!({
        "admitted": count(&ADMITTED),
        "submitted": count(&SUBMITTED),
        "lost": lost - baseline,
        "resident_mib": live.resident_bytes() as f64 / MIB,
        "most_resident_mib": count(&MOST_RESIDENT) as f64 / MIB,
        "frames": frames,
        "clear_ms": clear,
        "light_cells_ms": cells,
        "initial_path_ms": initial,
        "temporal_gi_ms": temporal,
        "spatial_gi_ms": spatial,
        "cache_resolve_ms": resolve,
        "write_gi_ms": write,
        "total_ms": clear + cells + initial + temporal + spatial + resolve + write,
        "light_cell_dispatches": tallies[tally::LIGHT_CELLS],
        "initial_path_dispatches": tallies[tally::INITIAL_PATH],
        "temporal_gi_dispatches": tallies[tally::TEMPORAL_GI],
        "spatial_gi_dispatches": tallies[tally::SPATIAL_GI],
        "cache_resolve_dispatches": tallies[tally::CACHE_RESOLVE],
        "write_gi_dispatches": tallies[tally::WRITE_GI],
        "reservoir_resets": tallies[tally::RESERVOIR_RESET],
        "cache_resets": tallies[tally::CACHE_RESET],
        "stale_history_refused": tallies[tally::STALE_REFUSED],
        "work": work,
        "cache_no_int64_ops": refusals[Refused::CacheNoInt64Ops as usize],
        "refused_no_eye": refusals[Refused::NoEye as usize],
        "refused_no_pipeline": refusals[Refused::NoPipeline as usize],
        "refused_over_budget": refusals[Refused::OverBudget as usize],
        "refused_retiring": refusals[Refused::Retiring as usize],
        "refused_no_memory": refusals[Refused::NoMemory as usize],
        "refused_no_slot": refusals[Refused::NoSlot as usize],
    })
}

pub(super) fn report() {
    let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    live.slots.iter().for_each(|slot| slot.retire());
    let refused = |why: Refused| REFUSED[why as usize].load(Relaxed);
    let admitted = ADMITTED.load(Relaxed);
    if admitted == 0 && REFUSED.iter().all(|count| count.load(Relaxed) == 0) {
        return;
    }
    let count = |index: usize| TALLY[index].load(Relaxed);
    let resets =
        |why: Reset| [RESERVOIRS, CACHE].map(|part| RESET[part][why as usize].load(Relaxed));
    tracing::info!(
        admitted,
        submitted = SUBMITTED.load(Relaxed),
        lost = LOST.load(Relaxed),
        light_cell_dispatches = count(tally::LIGHT_CELLS),
        initial_path_dispatches = count(tally::INITIAL_PATH),
        temporal_gi_dispatches = count(tally::TEMPORAL_GI),
        spatial_gi_dispatches = count(tally::SPATIAL_GI),
        cache_resolve_dispatches = count(tally::CACHE_RESOLVE),
        write_gi_dispatches = count(tally::WRITE_GI),
        reservoir_resets = count(tally::RESERVOIR_RESET),
        cache_resets = count(tally::CACHE_RESET),
        stale_history_refused = count(tally::STALE_REFUSED),
        cache_no_int64_ops = refused(Refused::CacheNoInt64Ops),
        refused_no_eye = refused(Refused::NoEye),
        refused_no_pipeline = refused(Refused::NoPipeline),
        refused_over_budget = refused(Refused::OverBudget),
        refused_retiring = refused(Refused::Retiring),
        refused_no_memory = refused(Refused::NoMemory),
        refused_no_slot = refused(Refused::NoSlot),
        most_resident_mib = MOST_RESIDENT.load(Relaxed) as f64 / MIB,
        "PT reuse summary"
    );
    tracing::info!(
        temporal_reused = count(tally::TEMPORAL_REUSED),
        temporal_rejected = count(tally::TEMPORAL_REJECTED),
        temporal_occluded = count(tally::TEMPORAL_OCCLUDED),
        history_samples = count(tally::HISTORY_COUNT),
        spatial_reused = count(tally::SPATIAL_REUSED),
        spatial_occluded = count(tally::SPATIAL_OCCLUDED),
        jacobian_rejects = count(tally::JACOBIAN_REJECT),
        cell_lights_reused = count(tally::LIGHT_REUSED),
        cell_lights_vanished = count(tally::LIGHT_VANISHED),
        cell_lit_hits = count(tally::CELL_LIT),
        hits_outside_cells = count(tally::CELL_OUTSIDE),
        dirty_cells = count(tally::DIRTY_CELLS),
        truncated_lights = lights::truncated_lights_count(),
        lit_pixels = count(tally::LIT_PIXELS),
        "PT reuse reservoirs"
    );
    tracing::info!(
        cache_hits = count(tally::CACHE_HIT),
        cache_misses = count(tally::CACHE_MISS),
        cache_refused = count(tally::CACHE_REFUSED),
        cache_trained = count(tally::CACHE_TRAINED),
        cache_evicted = count(tally::CACHE_EVICTED),
        cache_full = count(tally::CACHE_FULL),
        cache_contended = count(tally::CACHE_CONTENDED),
        cache_entry_frames = count(tally::CACHE_ENTRIES),
        cache_expired = count(tally::CACHE_EXPIRED),
        "PT reuse radiance cache"
    );
    tracing::info!(
        first = ?resets(Reset::First),
        epoch = ?resets(Reset::Epoch),
        lost = ?resets(Reset::Lost),
        switched = ?resets(Reset::Switched),
        resized = ?resets(Reset::Resized),
        rebased = ?resets(Reset::Rebased),
        stalled = ?resets(Reset::Stalled),
        cut = ?resets(Reset::Cut),
        relit = ?resets(Reset::Relit),
        "PT reuse resets, reservoirs then cache"
    );
    let frames = TIMED_FRAMES.load(Relaxed);
    let per_frame = frames.max(1) as f64 * 1e6;
    let stage_ms = STAGE_NS
        .each_ref()
        .map(|ns| ns.load(Relaxed) as f64 / per_frame);
    let [
        clear_ms,
        light_cells_ms,
        initial_path_ms,
        temporal_gi_ms,
        spatial_gi_ms,
        cache_resolve_ms,
        write_gi_ms,
    ] = stage_ms;
    tracing::info!(
        frames,
        clear_ms,
        light_cells_ms,
        initial_path_ms,
        temporal_gi_ms,
        spatial_gi_ms,
        cache_resolve_ms,
        write_gi_ms,
        total_ms = stage_ms.iter().sum::<f64>(),
        "PT reuse GPU time per frame"
    );
}

#[cfg(test)]
pub(super) fn timed_stages() -> (u64, [u64; STAGES.len()]) {
    (
        TIMED_FRAMES.load(Relaxed),
        STAGE_NS.each_ref().map(|ns| ns.load(Relaxed)),
    )
}

#[cfg(test)]
mod tests;
