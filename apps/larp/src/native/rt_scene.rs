use super::{
    pt_frontdoor::{BVH_NEAR_RADIUS, INSERTED_BVH_SETTINGS, REQUESTED_BVH_SETTINGS},
    reflection_cut::read,
};
use anyhow::{Result, ensure};
use larp_gpu::pt::plants;
use std::fmt::Write;
use std::sync::{
    Mutex, MutexGuard,
    atomic::{
        AtomicBool, AtomicU32, AtomicU64, AtomicUsize,
        Ordering::{Acquire, Relaxed, Release},
    },
};

const MAIN_SCENE: usize = 0x8527dc8;
const TIER_SETTING: usize = 0x6ade5bc;
const OBJECT_MASKS: usize = 0x7b98e08 + 0x98;

const BUILD_JUMP: usize = 0x5c1364d;
const BUILD: usize = 0x5c137b0;
const INSERT_CALL: usize = 0x16efab6;
const INSERT: usize = 0x3261fd0;
const LIGHTS_JUMP: usize = 0x12e2bb0;
const LIGHTS: usize = 0x550c7c0;
const CELLS_COPY_CALL: usize = 0x550d12b;
const COPY: usize = 0x5f40560;

const FAR_CAP_STORE: usize = 0xcbfa68;
const FAR_CAP_IMMEDIATE: usize = 4;
const FAR_CAP_CODE: [u8; 8] = [0xc7, 0x44, 0x87, 0x08, 0x40, 0x00, 0x00, 0x00];
const FAR_PARTITION: usize = 3;
const STOCK_FAR_CAP: u32 = 64;
const RAISED_FAR_CAP: u32 = 256;
const SCENE_CAPS: usize = 0x88;

const DROP_BRANCH: usize = 0x4e93fda;
const NEXT_PARTITION: usize = 0x4e93e06;
const DROP_CODE: [u8; 15] =
    [0xc4, 0x42, 0xa1, 0xf7, 0xec, 0xc4, 0xe2, 0x90, 0xf2, 0xdb, 0xe9, 0x1d, 0xfe, 0xff, 0xff];

const PLANT_WIND_ON: usize = 0x44;
const PLANT_WIND_REACH: usize = 0x48;
const PLANT_CELL: usize = 0x4c;
const PLANT_WIND_METRES: f32 = 48.0;
const DYNAMIC_STRUCTURES: usize = 0x840d8ec;
const LARGE_STRUCTURE_POOL: usize = 0x84207d8;
const SIZE_STRUCTURES_CALL: usize = 0xbfb0d8;
const SIZE_STRUCTURES: usize = 0x325e740;
const LARGE_POOL_TIER: u32 = 3;
const HIGH_TIER: u32 = 2;
const ROOMY_CARD: u64 = 10_240 << 20;
const ANIMATED_OBJECT_FILTER: usize = 0x840d8e2;
const INSTANCE_CAP: usize = 0x20;
const INSTANCES: usize = 0x24;

const BVH_TIER: usize = 0x128;
const HIGHEST_TIER: u32 = 4;
const MOST_PARTITIONS: usize = 64;
const SCENES_BETWEEN_REPORTS: u64 = 1800;

const CELL_BYTES: usize = 20;
const CELL_COUNT_AT: usize = 16;
const CELLS_BYTES: usize = 13500 * CELL_BYTES;
const CELL_CAPACITY: u32 = 8;

static BASE: AtomicUsize = AtomicUsize::new(0);
static TOTALS: Mutex<Totals> = Mutex::new(Totals::new());
static TELEMETRY: AtomicBool = AtomicBool::new(false);
static FAR_CAP: AtomicU32 = AtomicU32::new(STOCK_FAR_CAP);
static PLANTS_OVERRIDDEN: AtomicBool = AtomicBool::new(false);
static CARD_BYTES: AtomicU64 = AtomicU64::new(0);
static CAP_CHECK_DUE: AtomicBool = AtomicBool::new(false);
static CAP_NOT_TAKEN: AtomicU64 = AtomicU64::new(0);
static AFTER_DROP: AtomicUsize = AtomicUsize::new(0);
static DROPPED: [AtomicU64; MOST_PARTITIONS] = [const { AtomicU64::new(0) }; MOST_PARTITIONS];

fn base() -> usize {
    BASE.load(Acquire)
}

fn totals() -> MutexGuard<'static, Totals> {
    TOTALS.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct BvhSettings {
    tier: u32,
    near_radius: f32,
    extended_near: f32,
    ped_budget: u32,
    emitter_radius: f32,
}

impl BvhSettings {
    unsafe fn of(settings: usize) -> Self {
        unsafe {
            Self {
                tier: read(settings + BVH_TIER),
                near_radius: read(settings + BVH_NEAR_RADIUS),
                extended_near: read(settings + 0x40),
                ped_budget: read(settings + 0x70),
                emitter_radius: read(settings + 0x110),
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Partitions {
    count: usize,
    accepted: [u32; MOST_PARTITIONS],
    caps: [u32; MOST_PARTITIONS],
}

impl Partitions {
    unsafe fn of(scene: usize) -> Option<Self> {
        unsafe {
            let count = read::<u32>(scene + 0x10c);
            let vectors = [0x30, 0x80].map(|at| (read::<u32>(scene + at + 4), read::<usize>(scene + at + 8)));
            if !(1..=MOST_PARTITIONS as u32).contains(&count)
                || vectors.iter().any(|&(len, data)| len < count || data == 0 || data % 4 != 0)
            {
                return None;
            }
            let count = count as usize;
            let [accepted, caps] = vectors.map(|(_, data)| {
                std::array::from_fn(|i| if i < count { read::<u32>(data + 4 * i) } else { 0 })
            });
            Some(Self { count, accepted, caps })
        }
    }

    fn full(&self, i: usize) -> bool {
        self.caps[i] != 0 && self.accepted[i] >= self.caps[i]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct SceneSample {
    setting: u32,
    built: BvhSettings,
    active: BvhSettings,
    instances: u32,
    instance_cap: u32,
    partitions: Option<Partitions>,
}

impl SceneSample {
    unsafe fn of(scene: usize, setting: u32, phase: u8) -> Self {
        let active = if phase & 6 == 0 { REQUESTED_BVH_SETTINGS } else { INSERTED_BVH_SETTINGS };
        unsafe {
            Self {
                setting,
                built: BvhSettings::of(scene + REQUESTED_BVH_SETTINGS),
                active: BvhSettings::of(scene + active),
                instances: read(scene + INSTANCES),
                instance_cap: read(scene + INSTANCE_CAP),
                partitions: Partitions::of(scene),
            }
        }
    }
}

#[derive(Debug, Default, PartialEq)]
struct Peak {
    last: u32,
    most: u32,
}

impl Peak {
    const fn new() -> Self {
        Self { last: 0, most: 0 }
    }

    fn note(&mut self, now: u32) {
        self.last = now;
        self.most = self.most.max(now);
    }
}

struct Totals {
    scenes: u64,
    unreadable: u64,
    last: Option<SceneSample>,
    instances: Peak,
    accepted_most: [u32; MOST_PARTITIONS],
    full_scenes: [u64; MOST_PARTITIONS],
    light_passes: u64,
    lights: Peak,
    cell_passes: u64,
    full_cells: Peak,
}

impl Totals {
    const fn new() -> Self {
        Self {
            scenes: 0,
            unreadable: 0,
            last: None,
            instances: Peak::new(),
            accepted_most: [0; MOST_PARTITIONS],
            full_scenes: [0; MOST_PARTITIONS],
            light_passes: 0,
            lights: Peak::new(),
            cell_passes: 0,
            full_cells: Peak::new(),
        }
    }

    fn scene(&mut self, sample: SceneSample) {
        self.scenes += 1;
        self.instances.note(sample.instances);
        match &sample.partitions {
            Some(partitions) => {
                for i in 0..partitions.count {
                    self.accepted_most[i] = self.accepted_most[i].max(partitions.accepted[i]);
                    self.full_scenes[i] += u64::from(partitions.full(i));
                }
            }
            None => self.unreadable += 1,
        }
        self.last = Some(sample);
    }

    fn partition_text(&self) -> String {
        let mut text = String::new();
        if let Some(partitions) = self.last.and_then(|sample| sample.partitions) {
            for i in 0..partitions.count {
                let (last, cap) = (partitions.accepted[i], partitions.caps[i]);
                let _ = write!(text, "{i}:{last}/{cap} most {} full {}; ", self.accepted_most[i], self.full_scenes[i]);
            }
        }
        text
    }

    fn report(&self, when: &str) {
        let Some(sample) = &self.last else {
            tracing::info!(
                when,
                light_passes = self.light_passes,
                dropped = ?dropped(MOST_PARTITIONS),
                "RT scene: no main scene was filled"
            );
            return;
        };
        tracing::info!(
            when,
            scenes = self.scenes,
            requested_tier = ?larp_hle::settings::asked_bvh_tier(),
            setting_tier = sample.setting,
            built = ?sample.built,
            active = ?sample.active,
            instances = sample.instances,
            instances_most = self.instances.most,
            instance_cap = sample.instance_cap,
            unreadable_partitions = self.unreadable,
            partitions = self.partition_text(),
            dropped = ?dropped(sample.partitions.map_or(MOST_PARTITIONS, |partitions| partitions.count)),
            far_cap = FAR_CAP.load(Relaxed),
            cap_not_taken = CAP_NOT_TAKEN.load(Relaxed),
            "RT scene"
        );
        tracing::info!(
            when,
            light_passes = self.light_passes,
            lights = self.lights.last,
            lights_most = self.lights.most,
            cell_passes = self.cell_passes,
            full_cells = self.full_cells.last,
            full_cells_most = self.full_cells.most,
            "RT local lights"
        );
    }
}

fn report_exit() {
    totals().report("exit");
}

fn dropped(count: usize) -> Vec<u64> {
    DROPPED[..count].iter().map(|partition| partition.load(Relaxed)).collect()
}

#[unsafe(naked)]
extern "C" fn count_drop() {
    core::arch::naked_asm!(
        "cmp r11, {partitions}",
        "jae 2f",
        "lea r13, [rip + {dropped}]",
        "lock inc qword ptr [r13 + r11*8]",
        "2:",
        "shlx r13, r12, r11",
        "andn rbx, r13, rbx",
        "jmp qword ptr [rip + {after}]",
        partitions = const MOST_PARTITIONS,
        dropped = sym DROPPED,
        after = sym AFTER_DROP,
    )
}

unsafe fn count_drops(image: usize) -> Result<()> {
    ensure!(
        unsafe { read::<[u8; 15]>(image + DROP_BRANCH) } == DROP_CODE,
        "unexpected RT partition drop branch at {DROP_BRANCH:#x}"
    );
    AFTER_DROP.store(image + NEXT_PARTITION, Release);
    unsafe { larp_loader::replace(image + DROP_BRANCH, &DROP_CODE, count_drop as *const () as usize) }
        .map_err(|e| anyhow::anyhow!("RT partition drop branch {DROP_BRANCH:#x} failed {e:?}"))
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum CapRefusal {
    BytesChanged,
    SceneExists,
    NotWritten,
}

impl CapRefusal {
    fn name(self) -> &'static str {
        match self {
            Self::BytesChanged => "cap_bytes_changed",
            Self::SceneExists => "scene_exists",
            Self::NotWritten => "cap_not_written",
        }
    }
}

fn asks_raised_cap(value: Option<&str>) -> bool {
    value.is_some_and(|value| value.trim().parse() == Ok(RAISED_FAR_CAP))
}

unsafe fn raise_far_cap(image: usize) -> Result<(), CapRefusal> {
    let store = image + FAR_CAP_STORE;
    if unsafe { read::<[u8; 8]>(store) } != FAR_CAP_CODE {
        return Err(CapRefusal::BytesChanged);
    }
    if unsafe { read::<usize>(image + MAIN_SCENE) } != 0 {
        return Err(CapRefusal::SceneExists);
    }
    let mut raised = FAR_CAP_CODE;
    raised[FAR_CAP_IMMEDIATE..].copy_from_slice(&RAISED_FAR_CAP.to_le_bytes());
    unsafe { larp_loader::patch(store, &FAR_CAP_CODE, &raised) }.map_err(|_| CapRefusal::NotWritten)
}

unsafe fn far_cap_of(scene: usize) -> Option<u32> {
    let caps = unsafe { read::<usize>(scene + SCENE_CAPS) };
    (caps != 0).then(|| unsafe { read(caps + 4 * FAR_PARTITION) })
}

unsafe fn check_far_cap(scene: usize) {
    if !CAP_CHECK_DUE.load(Relaxed) || !CAP_CHECK_DUE.swap(false, Relaxed) {
        return;
    }
    let found = unsafe { far_cap_of(scene) };
    if found == Some(RAISED_FAR_CAP) {
        tracing::info!(cap = RAISED_FAR_CAP, "RT scene: partition 3 has the raised cap");
    } else {
        CAP_NOT_TAKEN.fetch_add(1, Relaxed);
        tracing::error!(?found, wanted = RAISED_FAR_CAP, "RT scene: cap_not_taken");
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PlantSettings {
    wind: u8,
    reach: f32,
    cell: f32,
}

impl PlantSettings {
    const EVERY_PLANT_SWAYING: Self = Self { wind: 1, reach: PLANT_WIND_METRES, cell: 0.0 };

    unsafe fn of(settings: usize) -> Self {
        unsafe {
            Self {
                wind: read(settings + PLANT_WIND_ON),
                reach: read(settings + PLANT_WIND_REACH),
                cell: read(settings + PLANT_CELL),
            }
        }
    }

    unsafe fn store(self, settings: usize) {
        unsafe {
            ((settings + PLANT_WIND_ON) as *mut u8).write(self.wind);
            ((settings + PLANT_WIND_REACH) as *mut f32).write(self.reach);
            ((settings + PLANT_CELL) as *mut f32).write(self.cell);
        }
    }
}

unsafe fn shape_plants(scene: usize, sun_needs_every_plant: bool) -> PlantSettings {
    unsafe {
        let plants = if sun_needs_every_plant {
            PlantSettings::EVERY_PLANT_SWAYING
        } else {
            PlantSettings::of(scene + REQUESTED_BVH_SETTINGS)
        };
        plants.store(scene + INSERTED_BVH_SETTINGS);
        plants
    }
}

fn dynamic_structure_limit(large_pool: u8) -> u32 {
    if large_pool != 0 { 1024 } else { 384 }
}

unsafe extern "system" fn size_structures(tier: u32) {
    let large = wants_large_pool(tier, larp_gpu::pt::light_tracing_asked(), CARD_BYTES.load(Acquire));
    unsafe { size_structures_in(base(), tier, large) };
    tracing::info!(tier, large, "RT scene: structure pools sized");
}

fn wants_large_pool(tier: u32, light_traced: bool, card_bytes: u64) -> bool {
    tier >= HIGH_TIER || light_traced || card_bytes >= ROOMY_CARD
}

unsafe fn size_structures_in(image: usize, tier: u32, large: bool) {
    unsafe {
        let original: unsafe extern "system" fn(u32) = std::mem::transmute(image + SIZE_STRUCTURES);
        original(if large { LARGE_POOL_TIER } else { tier });
        ((image + ANIMATED_OBJECT_FILTER) as *mut u8).write(u8::from(tier == LARGE_POOL_TIER));
    }
}

unsafe fn note_filled_scene(scene: usize, plants: PlantSettings) {
    unsafe {
        plants::note_filled_scene(plants::FilledScene {
            wind: plants.wind != 0,
            dynamic_structures: [
                read(base() + DYNAMIC_STRUCTURES),
                dynamic_structure_limit(read(base() + LARGE_STRUCTURE_POOL)),
            ],
            instances: [read(scene + INSTANCES), read(scene + INSTANCE_CAP)],
        });
    }
}

unsafe extern "system" fn insert(scene: usize) {
    unsafe {
        let original: unsafe extern "system" fn(usize) = std::mem::transmute(base() + INSERT);
        if scene == 0 || scene != read::<usize>(base() + MAIN_SCENE) {
            original(scene);
            return;
        }
        let sun = plants::sun_needs_every_plant();
        let plants = if sun {
            PLANTS_OVERRIDDEN.store(true, Relaxed);
            Some(shape_plants(scene, true))
        } else {
            if PLANTS_OVERRIDDEN.load(Relaxed) && PLANTS_OVERRIDDEN.swap(false, Relaxed) {
                shape_plants(scene, false);
                plants::clear_wind_override();
            }
            None
        };
        original(scene);
        if let Some(plants) = plants {
            note_filled_scene(scene, plants);
        }
        check_far_cap(scene);
        if !TELEMETRY.load(Relaxed) {
            return;
        }
        let phase = larp_loader::title_tls_block().map_or(0, |tls| read::<u8>(tls + 0x12d8));
        let sample = SceneSample::of(scene, read(base() + TIER_SETTING), phase);
        let mut totals = totals();
        if totals.scenes == 0 {
            tracing::info!(masks = read::<u8>(base() + OBJECT_MASKS), "RT scene: upscaler object masks");
        }
        totals.scene(sample);
        if totals.scenes % SCENES_BETWEEN_REPORTS == 0 {
            totals.report("running");
        }
    }
}

unsafe extern "system" fn lights(pass: usize) -> usize {
    unsafe {
        {
            let mut totals = totals();
            totals.light_passes += 1;
            totals.lights.note(read(pass + 0x1204));
        }
        let original: unsafe extern "system" fn(usize) -> usize = std::mem::transmute(base() + LIGHTS);
        original(pass)
    }
}

fn full_cells(cells: &[u8]) -> u32 {
    let full = |cell: &&[u8]| cell[CELL_COUNT_AT..] == CELL_CAPACITY.to_le_bytes();
    cells.chunks_exact(CELL_BYTES).filter(full).count() as u32
}

unsafe extern "system" fn copy_cells(to: *mut u8, from: *const u8, len: usize) -> *mut u8 {
    unsafe {
        if len == CELLS_BYTES {
            let full = full_cells(std::slice::from_raw_parts(from, len));
            let mut totals = totals();
            totals.cell_passes += 1;
            totals.full_cells.note(full);
        }
        let original: unsafe extern "system" fn(*mut u8, *const u8, usize) -> *mut u8 =
            std::mem::transmute(base() + COPY);
        original(to, from, len)
    }
}

fn set_tier() -> Option<u32> {
    let base = base();
    (base != 0).then(|| unsafe { read::<u32>(base + TIER_SETTING) }).filter(|tier| *tier <= HIGHEST_TIER)
}

unsafe extern "system" fn build_highest_tier(_asked: u32) -> usize {
    unsafe {
        let original: unsafe extern "system" fn(u32) -> usize = std::mem::transmute(base() + BUILD);
        original(HIGHEST_TIER)
    }
}

fn forces_highest_tier(value: Option<&str>) -> bool {
    value.is_some_and(|value| value.trim().parse() == Ok(HIGHEST_TIER))
}

fn live<T: Copy + Default>(at: usize) -> Option<T> {
    use windows_sys::Win32::System::{Diagnostics::Debug::ReadProcessMemory, Threading::GetCurrentProcess};
    let (mut value, mut done) = (T::default(), 0);
    let read = unsafe {
        ReadProcessMemory(GetCurrentProcess(), at as _, (&raw mut value).cast(), size_of::<T>(), &mut done)
    };
    (read != 0 && done == size_of::<T>()).then_some(value)
}

fn tier_in_use(main_scene: usize) -> Option<u32> {
    let settings = live::<usize>(main_scene).filter(|scene| *scene != 0)? + INSERTED_BVH_SETTINGS;
    let filled = live::<f32>(settings + BVH_NEAR_RADIUS)? > 0.0;
    live::<u32>(settings + BVH_TIER).filter(|tier| filled && *tier <= HIGHEST_TIER)
}

fn running_tier() -> Option<u32> {
    tier_in_use(base() + MAIN_SCENE)
}

pub(super) struct Edge {
    pub(super) at: usize,
    pub(super) to: usize,
    pub(super) hook: usize,
    pub(super) jump: bool,
}

impl Edge {
    pub(super) fn bytes(&self) -> [u8; 5] {
        let mut bytes = [if self.jump { 0xe9 } else { 0xe8 }; 5];
        bytes[1..].copy_from_slice(&((self.to as i32) - (self.at as i32) - 5).to_le_bytes());
        bytes
    }
}

pub(super) unsafe fn place(image: usize, edges: &[Edge]) -> Result<()> {
    for edge in edges {
        ensure!(
            unsafe { read::<[u8; 5]>(image + edge.at) } == edge.bytes(),
            "unexpected RT edge at {:#x}",
            edge.at
        );
    }
    for edge in edges {
        let place = if edge.jump { larp_loader::jmp_site } else { larp_loader::call_site };
        unsafe { place(image + edge.at, &edge.bytes(), edge.hook) }
            .map_err(|e| anyhow::anyhow!("RT edge {:#x} failed {e:?}", edge.at))?;
    }
    Ok(())
}

fn edges(force_highest_tier: bool, telemetry: bool) -> Vec<Edge> {
    let mut edges = vec![
        Edge { at: INSERT_CALL, to: INSERT, hook: insert as *const () as usize, jump: false },
        Edge { at: SIZE_STRUCTURES_CALL, to: SIZE_STRUCTURES, hook: size_structures as *const () as usize, jump: false },
    ];
    if force_highest_tier {
        edges.push(Edge { at: BUILD_JUMP, to: BUILD, hook: build_highest_tier as *const () as usize, jump: true });
    }
    if telemetry {
        edges.extend([
            Edge { at: LIGHTS_JUMP, to: LIGHTS, hook: lights as *const () as usize, jump: true },
            Edge { at: CELLS_COPY_CALL, to: COPY, hook: copy_cells as *const () as usize, jump: false },
        ]);
    }
    edges
}

pub(super) unsafe fn install(image: usize) -> Result<()> {
    BASE.store(image, Release);
    CARD_BYTES.store(larp_gpu::sysprobe::adapter_info().map_or(0, |(_, bytes)| bytes), Release);
    let force = forces_highest_tier(std::env::var("LARP_BVH_TIER_FORCE").ok().as_deref());
    larp_hle::settings::set_bvh_tier_readers(larp_hle::settings::BvhTierReaders {
        set: set_tier,
        running: running_tier,
        forced: force,
    });
    let telemetry = std::env::var_os("LARP_RT_TELEMETRY").is_some_and(|value| value == "1");
    let raised_cap = asks_raised_cap(std::env::var("LARP_BVH_P3_CAP").ok().as_deref())
        && match unsafe { raise_far_cap(image) } {
            Ok(()) => true,
            Err(refusal) => {
                tracing::error!(why = refusal.name(), "RT scene: the partition 3 cap stays at its own value");
                false
            }
        };
    if raised_cap {
        FAR_CAP.store(RAISED_FAR_CAP, Relaxed);
        CAP_CHECK_DUE.store(true, Release);
    }
    TELEMETRY.store(telemetry, Release);
    unsafe { place(image, &edges(force, telemetry))? };
    if telemetry {
        unsafe { count_drops(image)? };
        larp_hle::modules::lifecycle::log_at_exit(report_exit);
    }
    tracing::info!(force, telemetry, raised_cap, "RT scene hooks in place");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Scene {
        bytes: Vec<u64>,
        accepted: Vec<u32>,
        caps: Vec<u32>,
    }

    impl Scene {
        fn new(accepted: &[u32], caps: &[u32]) -> Self {
            let mut scene = Self { bytes: vec![0; 0x100], accepted: accepted.to_vec(), caps: caps.to_vec() };
            scene.put(0x10c, accepted.len() as u32);
            scene.put(0x34, accepted.len() as u32);
            scene.put(0x84, caps.len() as u32);
            scene.put(0x38, scene.accepted.as_ptr() as usize);
            scene.put(0x88, scene.caps.as_ptr() as usize);
            scene
        }

        fn at(&self) -> usize {
            self.bytes.as_ptr() as usize
        }

        fn put<T: Copy>(&mut self, at: usize, value: T) {
            assert!(at + size_of::<T>() <= self.bytes.len() * 8);
            unsafe { self.bytes.as_mut_ptr().cast::<u8>().add(at).cast::<T>().write_unaligned(value) };
        }

        fn settings(&mut self, at: usize, tier: u32, near_radius: f32) {
            self.put(at + 0x128, tier);
            self.put(at + 0xe4, near_radius);
            self.put(at + 0x40, 600.0f32);
            self.put(at + 0x70, 16u32);
            self.put(at + 0x110, near_radius);
        }

        fn sample(&self, phase: u8) -> SceneSample {
            unsafe { SceneSample::of(self.at(), 4, phase) }
        }
    }

    #[test]
    fn only_the_scene_fill_and_the_structure_sizes_are_hooked_until_more_is_asked_for() {
        let hooked = |force, telemetry| edges(force, telemetry).iter().map(|edge| edge.at).collect::<Vec<_>>();
        assert_eq!(hooked(false, false), [INSERT_CALL, SIZE_STRUCTURES_CALL]);
        assert_eq!(hooked(true, false), [INSERT_CALL, SIZE_STRUCTURES_CALL, BUILD_JUMP]);
        assert_eq!(hooked(false, true), [INSERT_CALL, SIZE_STRUCTURES_CALL, LIGHTS_JUMP, CELLS_COPY_CALL]);
        for (value, raised) in [(None, false), (Some(""), false), (Some("64"), false), (Some("512"), false), (Some(" 256 "), true)] {
            assert_eq!(asks_raised_cap(value), raised, "{value:?}");
        }
        for (value, forced) in [
            (None, false),
            (Some(""), false),
            (Some("0"), false),
            (Some("3"), false),
            (Some("5"), false),
            (Some("ultra+"), false),
            (Some(" 4 "), true),
        ] {
            assert_eq!(forces_highest_tier(value), forced, "{value:?}");
        }
    }

    #[test]
    fn the_guarded_edges_are_the_bytes_of_the_supported_build() {
        let expected = [
            (INSERT_CALL, [0xe8, 0x15, 0x25, 0xb7, 0x01]),
            (SIZE_STRUCTURES_CALL, [0xe8, 0x63, 0x36, 0x66, 0x02]),
            (BUILD_JUMP, [0xe9, 0x5e, 0x01, 0x00, 0x00]),
            (LIGHTS_JUMP, [0xe9, 0x0b, 0x9c, 0x22, 0x04]),
            (CELLS_COPY_CALL, [0xe8, 0x30, 0x34, 0xa3, 0x00]),
        ];
        let found: Vec<_> = edges(true, true).iter().map(|edge| (edge.at, edge.bytes())).collect();
        assert_eq!(found, expected);
    }

    #[test]
    fn a_sample_reads_the_built_and_the_active_settings_apart() {
        let mut scene = Scene::new(&[5, 7, 64], &[8, 7, 64]);
        scene.settings(0x140, 4, 300.0);
        scene.settings(0x2b0, 2, 250.0);
        scene.put(0x20, 32768u32);
        scene.put(0x24, 76u32);
        let copied = scene.sample(2);
        assert_eq!((copied.built.tier, copied.built.near_radius), (4, 300.0));
        assert_eq!((copied.active.tier, copied.active.near_radius), (2, 250.0));
        assert_eq!((copied.active.extended_near, copied.active.ped_budget, copied.active.emitter_radius), (600.0, 16, 250.0));
        assert_eq!((copied.instances, copied.instance_cap), (76, 32768));
        assert_eq!(scene.sample(1).active.tier, 4);
        let partitions = copied.partitions.unwrap();
        assert_eq!(partitions.count, 3);
        assert_eq!([0, 1, 2].map(|i| partitions.full(i)), [false, true, true]);
    }

    #[test]
    fn the_sun_gets_every_plant_and_gives_the_title_its_own_values_back() {
        let mut scene = Scene::new(&[1], &[1]);
        scene.settings(REQUESTED_BVH_SETTINGS, 3, 240.0);
        scene.settings(INSERTED_BVH_SETTINGS, 3, 240.0);
        for (at, value) in [(0x140, 0u32), (0x2b0, 0x4040_4000)] {
            scene.put(at + PLANT_WIND_ON, value);
            scene.put(at + PLANT_CELL, 5.0f32);
        }
        let before = scene.bytes.clone();
        for full in [true, false, true, false] {
            let shaped = unsafe { shape_plants(scene.at(), full) };
            let mut expected = before.clone();
            let words = expected.as_mut_ptr().cast::<u8>();
            let (wind, reach, cell) = if full { (1u8, 48.0f32, 0.0f32) } else { (0, 0.0, 5.0) };
            unsafe {
                words.add(0x2f4).write(wind);
                words.add(0x2f8).cast::<f32>().write(reach);
                words.add(0x2fc).cast::<f32>().write(cell);
            }
            assert_eq!(scene.bytes, expected, "{full}");
            assert_eq!(shaped, PlantSettings { wind, reach, cell });
        }
    }

    #[test]
    fn plants_the_title_already_sways_keep_their_own_reach_without_the_sun() {
        let scene = Scene::new(&[1], &[1]);
        let own = PlantSettings { wind: 1, reach: 32.0, cell: 6.0 };
        unsafe {
            own.store(scene.at() + REQUESTED_BVH_SETTINGS);
            assert_eq!(shape_plants(scene.at(), true), PlantSettings::EVERY_PLANT_SWAYING);
            assert_eq!(shape_plants(scene.at(), false), own);
            assert_eq!(PlantSettings::of(scene.at() + INSERTED_BVH_SETTINGS), own);
        }
    }

    #[test]
    fn the_structure_limit_follows_the_pool_the_title_made() {
        assert_eq!([0, 1].map(dynamic_structure_limit), [384, 1024]);
    }

    #[test]
    fn a_partition_table_that_does_not_hold_together_is_not_followed() {
        for (at, value) in [(0x10c, 0u32), (0x10c, 65), (0x10c, 4), (0x34, 2), (0x84, 2)] {
            let mut scene = Scene::new(&[1, 2, 3], &[4, 4, 4]);
            assert!(scene.sample(0).partitions.is_some());
            scene.put(at, value);
            assert_eq!(scene.sample(0).partitions, None, "{at:#x} {value}");
        }
        for at in [0x38, 0x88] {
            for pointer in [0usize, 0x1001] {
                let mut scene = Scene::new(&[1, 2, 3], &[4, 4, 4]);
                scene.put(at, pointer);
                assert_eq!(scene.sample(0).partitions, None, "{at:#x} {pointer:#x}");
            }
        }
    }

    #[test]
    fn totals_keep_the_peaks_and_count_the_scenes_at_their_caps() {
        let mut totals = Totals::new();
        for accepted in [[8u32, 1], [3, 1], [8, 2]] {
            totals.scene(Scene::new(&accepted, &[8, 64]).sample(0));
        }
        assert_eq!((totals.scenes, totals.unreadable), (3, 0));
        assert_eq!(totals.accepted_most[..2], [8, 2]);
        assert_eq!(totals.full_scenes[..2], [2, 0]);
        assert_eq!(totals.partition_text(), "0:8/8 most 8 full 2; 1:2/64 most 2 full 0; ");
    }

    #[test]
    fn only_cells_holding_eight_lights_are_full() {
        let mut cells = vec![0u8; CELLS_BYTES];
        assert_eq!(full_cells(&cells), 0);
        for (cell, count) in [(0usize, 8u32), (7, 7), (13499, 8), (20, 0)] {
            let at = cell * CELL_BYTES;
            cells[at..at + 16].fill(8);
            cells[at + 16..at + 20].copy_from_slice(&count.to_le_bytes());
        }
        assert_eq!(full_cells(&cells), 2);
    }

    #[test]
    fn the_running_tier_is_read_only_from_a_filled_scene() {
        let mut scene = Scene::new(&[1], &[1]);
        let pointer = scene.at();
        let main = &raw const pointer as usize;
        assert_eq!(tier_in_use(main), None);
        scene.settings(0x2b0, 4, 300.0);
        assert_eq!(tier_in_use(main), Some(4));
        scene.settings(0x2b0, 9, 300.0);
        assert_eq!(tier_in_use(main), None);
        let nowhere = [0usize, 0x10];
        for pointer in &nowhere {
            assert_eq!(tier_in_use(pointer as *const usize as usize), None);
        }
        assert_eq!(tier_in_use(0x10), None);
    }

    struct Image(usize);

    impl Image {
        const BYTES: usize = (MAIN_SCENE + 8).next_multiple_of(0x1_0000);

        fn new() -> Self {
            use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
            let at = unsafe {
                VirtualAlloc(std::ptr::null(), Self::BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE)
            } as usize;
            assert_ne!(at, 0);
            let image = Self(at);
            image.put(FAR_CAP_STORE, &FAR_CAP_CODE);
            image.put(FAR_CAP_STORE + FAR_CAP_CODE.len(), &[0xc3]);
            image.put(DROP_BRANCH, &DROP_CODE);
            image
        }

        fn put(&self, at: usize, bytes: &[u8]) {
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (self.0 + at) as *mut u8, bytes.len()) };
        }

        fn store_code(&self) -> [u8; 8] {
            unsafe { read(self.0 + FAR_CAP_STORE) }
        }

        fn initialised_caps(&self) -> [u32; 4] {
            let mut caps = [0x8000u32, 0x8000, 256, 0];
            unsafe {
                std::arch::asm!(
                    "call {store}",
                    store = in(reg) self.0 + FAR_CAP_STORE,
                    in("rdi") caps.as_mut_ptr(),
                    in("rax") 1usize,
                );
            }
            caps
        }
    }

    impl Drop for Image {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            unsafe { VirtualFree(self.0 as _, 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn the_title_keeps_its_plant_settings_while_the_sun_is_off_and_after_handback() {
        const COPY_CELL_TO_INSTANCES_AND_RETURN: [u8; 10] = [0x8b, 0x81, 0xfc, 0x02, 0x00, 0x00, 0x89, 0x41, 0x24, 0xc3];
        let image = Image::new();
        image.put(INSERT, &COPY_CELL_TO_INSTANCES_AND_RETURN);
        let scenes = [(); 2].map(|()| {
            let mut scene = Scene::new(&[1], &[1]);
            scene.put(REQUESTED_BVH_SETTINGS + PLANT_CELL, 5.0f32);
            scene.put(INSERTED_BVH_SETTINGS + PLANT_CELL, 9.0f32);
            scene
        });
        image.put(MAIN_SCENE, &scenes[0].at().to_le_bytes());
        BASE.store(image.0, Release);
        let fill = || scenes.each_ref().map(|scene| unsafe {
            insert(scene.at());
            read::<f32>(scene.at() + INSTANCES)
        });
        let stock = fill();

        // Simulate an override left by the last sun-enabled insert.
        unsafe { shape_plants(scenes[0].at(), true) };
        PLANTS_OVERRIDDEN.store(true, Relaxed);
        let restored = fill();
        unsafe {
            ((scenes[0].at() + INSERTED_BVH_SETTINGS + PLANT_CELL) as *mut f32).write(7.0);
        }
        let stock_again = fill();
        BASE.store(0, Release);
        assert_eq!(stock, [9.0, 9.0]);
        assert_eq!(restored, [5.0, 9.0]);
        assert_eq!(stock_again, [7.0, 9.0]);
    }

    #[test]
    fn only_a_small_card_on_a_low_tier_without_path_tracing_keeps_the_small_structure_pool() {
        const MIB: u64 = 1 << 20;
        for card in [0, 6_144 * MIB, 8_192 * MIB, ROOMY_CARD - 1] {
            assert_eq!([0, 1, 2, 3, 4].map(|tier| wants_large_pool(tier, false, card)), [false, false, true, true, true], "{card}");
            assert_eq!([0, 1, 2, 3, 4].map(|tier| wants_large_pool(tier, true, card)), [true; 5], "{card}");
        }
        for card in [ROOMY_CARD, 11_994 * MIB, 32_768 * MIB] {
            assert_eq!([0, 1, 2, 3, 4].map(|tier| wants_large_pool(tier, false, card)), [true; 5], "{card}");
        }
    }

    #[test]
    fn a_large_pool_uses_the_titles_tier_3_sizes_and_a_small_one_the_tiers_own() {
        let image = Image::new();
        let from = |end: usize, to: usize| ((to - (SIZE_STRUCTURES + end)) as i32).to_le_bytes();
        let mut store_tier_3_and_the_filter_and_return = vec![0x83, 0xf9, 0x03, 0x0f, 0x94, 0x05];
        store_tier_3_and_the_filter_and_return.extend(from(10, LARGE_STRUCTURE_POOL));
        store_tier_3_and_the_filter_and_return.extend([0xc6, 0x05]);
        store_tier_3_and_the_filter_and_return.extend(from(17, ANIMATED_OBJECT_FILTER));
        store_tier_3_and_the_filter_and_return.extend([0x01, 0xc3]);
        image.put(SIZE_STRUCTURES, &store_tier_3_and_the_filter_and_return);
        let sized = |large| {
            [0, 1, 2, 3, 4].map(|tier| unsafe {
                size_structures_in(image.0, tier, large);
                [LARGE_STRUCTURE_POOL, ANIMATED_OBJECT_FILTER].map(|at| read::<u8>(image.0 + at))
            })
        };
        assert_eq!(sized(true), [[1, 0], [1, 0], [1, 0], [1, 1], [1, 0]]);
        assert_eq!(sized(false)[..2], [[0, 0], [0, 0]]);
    }

    #[test]
    fn the_scene_is_made_with_the_raised_cap_and_the_other_caps_are_its_own() {
        let image = Image::new();
        assert_eq!(image.initialised_caps(), [0x8000, 0x8000, 256, 64]);
        assert_eq!(unsafe { raise_far_cap(image.0) }, Ok(()));
        assert_eq!(image.initialised_caps(), [0x8000, 0x8000, 256, 256]);
    }

    #[test]
    fn any_other_cap_store_is_refused_untouched() {
        for i in 0..FAR_CAP_CODE.len() {
            let image = Image::new();
            let mut other = FAR_CAP_CODE;
            other[i] ^= 1;
            image.put(FAR_CAP_STORE, &other);
            let refused = unsafe { raise_far_cap(image.0) };
            assert_eq!(refused.map_err(CapRefusal::name), Err("cap_bytes_changed"), "byte {i}");
            assert_eq!(image.store_code(), other);
        }
    }

    #[test]
    fn a_scene_that_exists_keeps_the_cap_its_memory_was_made_for() {
        let image = Image::new();
        image.put(MAIN_SCENE, &0x1000usize.to_le_bytes());
        let refused = unsafe { raise_far_cap(image.0) };
        assert_eq!(refused.map_err(CapRefusal::name), Err("scene_exists"));
        assert_eq!(image.store_code(), FAR_CAP_CODE);
    }

    #[test]
    fn a_cap_the_scene_did_not_take_is_counted_once() {
        let taken = Scene::new(&[0; 4], &[0x8000, 0x8000, 256, 256]);
        let stock = Scene::new(&[0; 4], &[0x8000, 0x8000, 256, 64]);
        let count = |scene: &Scene| {
            let before = CAP_NOT_TAKEN.load(Relaxed);
            CAP_CHECK_DUE.store(true, Relaxed);
            unsafe {
                check_far_cap(scene.at());
                check_far_cap(scene.at());
            }
            CAP_NOT_TAKEN.load(Relaxed) - before
        };
        assert_eq!([count(&taken), count(&stock)], [0, 1]);
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Registers {
        rbx: u64,
        r11: u64,
        r12: u64,
        r13: u64,
        rax: u64,
        rcx: u64,
        rdx: u64,
        rbp: u64,
        rsi: u64,
        rdi: u64,
        r8: u64,
        r9: u64,
        r10: u64,
        r14: u64,
        r15: u64,
        flags: u64,
    }

    impl Registers {
        fn new(mask: u64, partition: u64) -> Self {
            let [rax, rcx, rdx, rbp, rsi, rdi, r8, r9, r10, r14, r15] =
                std::array::from_fn(|i| 0x1111_2222_3333_0000 + i as u64);
            Self {
                rbx: mask, r11: partition, r12: 1, r13: 7, rax, rcx, rdx, rbp, rsi, rdi, r8, r9, r10, r14, r15, flags: 0,
            }
        }
    }

    #[unsafe(naked)]
    unsafe extern "system" fn run_with(registers: *mut Registers, branch: usize) {
        core::arch::naked_asm!(
            "push rbx", "push rbp", "push rsi", "push rdi", "push r12", "push r13", "push r14", "push r15",
            "push rcx",
            "push rdx",
            "mov rbx, [rcx]", "mov r11, [rcx + 8]", "mov r12, [rcx + 16]", "mov r13, [rcx + 24]",
            "mov rax, [rcx + 32]", "mov rdx, [rcx + 48]", "mov rbp, [rcx + 56]", "mov rsi, [rcx + 64]",
            "mov rdi, [rcx + 72]", "mov r8, [rcx + 80]", "mov r9, [rcx + 88]", "mov r10, [rcx + 96]",
            "mov r14, [rcx + 104]", "mov r15, [rcx + 112]", "mov rcx, [rcx + 40]",
            "jmp qword ptr [rsp]",
        )
    }

    #[unsafe(naked)]
    unsafe extern "system" fn ran() {
        core::arch::naked_asm!(
            "pushfq",
            "push rax",
            "mov rax, [rsp + 24]",
            "mov [rax], rbx", "mov [rax + 8], r11", "mov [rax + 16], r12", "mov [rax + 24], r13",
            "mov [rax + 40], rcx", "mov [rax + 48], rdx", "mov [rax + 56], rbp", "mov [rax + 64], rsi",
            "mov [rax + 72], rdi", "mov [rax + 80], r8", "mov [rax + 88], r9", "mov [rax + 96], r10",
            "mov [rax + 104], r14", "mov [rax + 112], r15",
            "pop rcx", "mov [rax + 32], rcx",
            "pop rcx", "mov [rax + 120], rcx",
            "add rsp, 16",
            "pop r15", "pop r14", "pop r13", "pop r12", "pop rdi", "pop rsi", "pop rbp", "pop rbx",
            "ret",
        )
    }

    #[test]
    fn a_dropped_membership_is_counted_exactly_and_the_loop_sees_the_same_registers() {
        fn leave(image: &Image) {
            let mut jump = vec![0xff, 0x25, 0, 0, 0, 0];
            jump.extend((ran as *const () as usize).to_le_bytes());
            image.put(NEXT_PARTITION, &jump);
        }
        let (own, counted) = (Image::new(), Image::new());
        leave(&own);
        leave(&counted);
        unsafe { count_drops(counted.0) }.unwrap();
        let run = |image: &Image, mask: u64, partition: u64| {
            let mut registers = Registers::new(mask, partition);
            unsafe { run_with(&mut registers, image.0 + DROP_BRANCH) };
            registers
        };
        let before = dropped(MOST_PARTITIONS);
        let mut expected = before.clone();
        for (partition, times) in [(0u64, 0u64), (1, 1), (3, 200), (63, 2)] {
            for i in 0..times {
                let mask = if i == 0 { 1 << partition } else { 0xffff_0000_0000_000f | i << 8 | 1 << partition };
                let (as_made, as_hooked) = (run(&own, mask, partition), run(&counted, mask, partition));
                assert_eq!(as_hooked, as_made);
                assert_eq!(as_hooked.rbx, mask & !(1 << partition));
            }
            expected[partition as usize] += times;
        }
        assert_eq!(dropped(MOST_PARTITIONS), expected);
        assert_eq!(run(&counted, u64::MAX, 64), run(&own, u64::MAX, 64));
        assert_eq!(dropped(MOST_PARTITIONS), expected);
    }

    #[test]
    fn another_drop_branch_is_refused() {
        let image = Image::new();
        image.put(DROP_BRANCH + 14, &[0xfe]);
        assert!(unsafe { count_drops(image.0) }.is_err());
    }
}
