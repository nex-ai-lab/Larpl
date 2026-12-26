#[path = "pt_frontdoor/probe_resolve.rs"]
mod probe_resolve;

use super::reflection_cut::{
    backing, call, context, global, open, read, resource, slot, srv, target_extent, view_extent,
};
use anyhow::{Result, ensure};
use larp_gpu::{
    pt::{self, KeyLight, LightFallback, Material, Refusal},
    rrdecode::frontdoor::{GuideStream, RR_PT_TARGETS, keeps_wet_targets, register_rr_pt_targets},
};
use std::sync::{
    Mutex, OnceLock,
    atomic::{
        AtomicBool, AtomicU64, AtomicUsize,
        Ordering::{AcqRel, Acquire, Relaxed, Release},
    },
};

const SUN_GETTER_BYTES: [u8; 13] = [
    0xc5, 0xf8, 0x28, 0x05, 0x18, 0xec, 0x2d, 0x03, 0xc5, 0xf8, 0x29, 0x01, 0xc3,
];
const KILL_XBOX_GI_CALL_RVA: usize = 0x22a3b5;
const KILL_XBOX_GI_CALLEE_RVA: usize = 0x229b60;
const FLAGS_LIFETIME_RVA: usize = 0xcd17a0;
const FLAGS_LIFETIME_BYTES: [u8; 5] = [0xb9, 0x46, 0x00, 0x55, 0x00];
const FLAGS_LIFETIME_DEDICATED: [u8; 5] = [0xb9, 0x00, 0x00, 0x00, 0x00];

static BASE: AtomicUsize = AtomicUsize::new(0);
fn base() -> usize {
    BASE.load(Acquire)
}

static KILL_XBOX_GI: OnceLock<bool> = OnceLock::new();
static DIAG_DUMP: OnceLock<bool> = OnceLock::new();
static DIAG_DUMPED: AtomicBool = AtomicBool::new(false);

fn kill_xbox_gi_enabled() -> bool {
    *KILL_XBOX_GI
        .get_or_init(|| std::env::var_os("LARP_PT_DIAG_KILL_XBOX_GI").as_deref() == Some("1".as_ref()))
}

fn diag_dump_enabled() -> bool {
    *DIAG_DUMP.get_or_init(|| std::env::var_os("LARP_PT_DIAG_DUMP").as_deref() == Some("1".as_ref()))
}

unsafe extern "system" fn kill_xbox_gi_hook() -> u8 {
    if !pt::is_active() {
        let original: unsafe extern "system" fn() -> u8 =
            unsafe { std::mem::transmute(base() + KILL_XBOX_GI_CALLEE_RVA) };
        return unsafe { original() };
    }
    0
}

struct Pending {
    material: Material,
    ctx: usize,
    stream: GuideStream,
    render_id: u64,
    epoch: u64,
}

static PENDING: Mutex<[Option<Pending>; 2]> = Mutex::new([const { None }; 2]);
static WET_CAPTURED_SERIAL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

static TARGETS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static RENDER: AtomicU64 = AtomicU64::new(1);
static JITTER: Mutex<[Option<Jitter>; 2]> = Mutex::new([None; 2]);

struct Gate {
    healthy: AtomicBool,
    latched: AtomicU64,
}

impl Gate {
    const fn new() -> Self {
        Self { healthy: AtomicBool::new(false), latched: AtomicU64::new(0) }
    }

    fn clear(&self) {
        self.healthy.store(false, Release);
        self.latched.store(0, Release);
    }

    fn wrote(&self, healthy: bool) {
        self.healthy.store(healthy, Release);
    }

    fn latch(&self, serial: u64) -> bool {
        let healthy = self.healthy.load(Acquire);
        if healthy {
            self.latched.store(serial, Release);
        }
        healthy
    }

    fn latched(&self, serial: u64) -> bool {
        self.latched.load(Acquire) == serial
    }
}

static GATES: [Gate; 2] = [const { Gate::new() }; 2];

fn distrust_targets() {
    GATES.iter().for_each(|gate| gate.wrote(false));
}

fn reset_state() {
    *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = [const { None }; 2];
    WET_CAPTURED_SERIAL.iter().for_each(|serial| serial.store(0, Release));
    *JITTER.lock().unwrap_or_else(|e| e.into_inner()) = [None; 2];
    GATES.iter().for_each(Gate::clear);
    probe_resolve::on_reset();
}

static LIGHTING_SLOT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static SLOT_NONE_BIND: AtomicU64 = AtomicU64::new(0);
static SLOT_NONE_MASKS: AtomicU64 = AtomicU64::new(0);
static SLOT_NONE_LIGHTING: AtomicU64 = AtomicU64::new(0);
static LAYER_SKIP_LIGHTING: AtomicU64 = AtomicU64::new(0);
static FALLBACK_FAILED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn report_frontdoor_exit() {
    if base() == 0 {
        return;
    }
    tracing::info!(
        lighting_slot0 = LIGHTING_SLOT[0].load(Relaxed),
        lighting_slot1 = LIGHTING_SLOT[1].load(Relaxed),
        slot_none_bind = SLOT_NONE_BIND.load(Relaxed),
        slot_none_masks = SLOT_NONE_MASKS.load(Relaxed),
        slot_none_lighting = SLOT_NONE_LIGHTING.load(Relaxed),
        layer_skip_lighting = LAYER_SKIP_LIGHTING.load(Relaxed),
        fallback_failed_gi = FALLBACK_FAILED[0].load(Relaxed),
        fallback_failed_sun = FALLBACK_FAILED[1].load(Relaxed),
        "PT frontdoor diagnostics"
    );
}

fn is_layer_zero() -> bool {
    let Some(tls) = larp_loader::title_tls_block() else {
        return false;
    };
    unsafe { read::<u32>(tls + 0x9a0) == 0 }
}

const GUIDE_TARGETS: [usize; 3] = [0x9188b40, 0x9188b48, 0x9188b50];
const WET_TARGETS: [usize; 4] = [0x7665bc0, 0x876e980, 0x876e988, 0x8d41f58];
const LIT_TARGETS: [usize; 3] = [0x876a1f0, 0x876a1f8, 0x84dcc30];
const POOL_EXEMPT: usize = GUIDE_TARGETS.len()
    + WET_TARGETS.len()
    + LIT_TARGETS.len()
    + TARGETS.len()
    + probe_resolve::HISTORY_TARGETS.len();
const _: () = assert!(POOL_EXEMPT <= RR_PT_TARGETS);

fn pool_exempt_ids(
    guided: bool,
    traced: bool,
    probes: bool,
    resource_at: impl Fn(usize) -> usize,
    outputs: [usize; TARGETS.len()],
) -> [usize; POOL_EXEMPT] {
    let mut ids = [0; POOL_EXEMPT];
    let at = |wanted: bool, rva: usize| if wanted { resource_at(rva) } else { 0 };
    let found = GUIDE_TARGETS
        .into_iter()
        .chain(WET_TARGETS)
        .map(|rva| at(guided || traced, rva))
        .chain(LIT_TARGETS.map(|rva| at(traced, rva)))
        .chain(outputs.map(|id| if traced { id } else { 0 }))
        .chain(probe_resolve::HISTORY_TARGETS.map(|rva| at(traced && probes, rva)));
    ids.iter_mut().zip(found).for_each(|(slot, id)| *slot = id);
    ids
}

pub(super) unsafe fn publish_pool_exempt_targets() {
    let traced = base() != 0 && pt::wants_targets();
    register_rr_pt_targets(&pool_exempt_ids(
        keeps_wet_targets(),
        traced,
        pt::retire_probe_resolve_requested(),
        |rva| unsafe { resource(global(rva)) },
        TARGETS.each_ref().map(|target| unsafe { resource(target.load(Acquire)) }),
    ));
}

type Jitter = ([f32; 2], u64);

fn jitter_of(slot: usize) -> Option<Jitter> {
    JITTER.lock().unwrap_or_else(|e| e.into_inner())[slot]
}

fn render_key() -> Option<(u32, u64)> {
    let s = slot()?;
    let (_, serial) = jitter_of(s)?;
    Some((s as u32, serial))
}

fn render_serial() -> Option<u64> {
    render_key().map(|(_, serial)| serial)
}

pub(super) fn note_jitter(i: usize, value: [f32; 2], inverted: bool) {
    if !pt::owns_indirect() && !pt::reads_material() {
        return;
    }
    if base() != 0 && i < 2 {
        JITTER.lock().unwrap_or_else(|e| e.into_inner())[i] =
            inverted.then_some((value, RENDER.fetch_add(1, Relaxed)));
    }
}

unsafe fn enabled() -> bool {
    unsafe { read::<u8>(base() + 0x876a0d8) == 1 && read::<u8>(base() + 0x876a180) == 1 }
}

unsafe fn target_valid(i: usize) -> Option<usize> {
    let target = TARGETS[i].load(Acquire);
    (target != 0 && unsafe { backing(target) } != 0 && unsafe { srv(target) }.is_some())
        .then_some(target)
}

unsafe fn stock_light_view_ok(i: usize) -> bool {
    if i == 0 {
        let j = unsafe { read::<u32>(base() + 0x876a128) };
        if j > 1 {
            return false;
        }
        let k = (1 - j) as usize;
        let view = unsafe { global(0x876a210 + 8 * k) };
        view != 0 && unsafe { backing(view) == backing(global(0x876a1f0 + 8 * k)) }
    } else {
        unsafe { srv(global(0x84dcc30)) }.is_some()
    }
}

unsafe fn latch(i: usize) -> Option<usize> {
    let Some(s) = slot() else {
        SLOT_NONE_BIND.fetch_add(1, Relaxed);
        return None;
    };
    let (_, serial) = jitter_of(s)?;
    let target = unsafe { target_valid(i)? };
    if !pt::wants_lighting() || !pt::lighting_enabled(serial)[i] {
        return None;
    }
    if i == 0 && !unsafe { enabled() } {
        return None;
    }
    if !unsafe { stock_light_view_ok(i) } {
        return None;
    }
    GATES[i].latch(serial).then_some(target)
}

unsafe fn latched(i: usize) -> Option<usize> {
    let serial = render_serial()?;
    let target = unsafe { target_valid(i)? };
    GATES[i].latched(serial).then_some(target)
}

unsafe extern "system" fn indirect_view() -> usize {
    unsafe {
        let original: unsafe extern "system" fn() -> usize =
            std::mem::transmute(base() + 0x55beea0);
        let stock = original();
        if !pt::owns_indirect() {
            return stock;
        }
        if let Some(target) = latch(0)
            && let Some(view) = srv(target)
        {
            return view;
        }
        stock
    }
}

unsafe extern "system" fn indirect_transition_view() -> usize {
    unsafe {
        let original: unsafe extern "system" fn() -> usize =
            std::mem::transmute(base() + 0x55beea0);
        let stock = original();
        if !pt::owns_indirect() {
            return stock;
        }
        if let Some(target) = latched(0)
            && let Some(view) = srv(target)
        {
            return view;
        }
        stock
    }
}

unsafe extern "system" fn sun_bind() {
    unsafe {
        if pt::is_active()
            && let Some(target) = latch(1)
        {
            let bind: unsafe extern "system" fn(u32, usize) =
                std::mem::transmute(base() + 0x4e2f6f0);
            let key = u32::from(read::<u16>(base() + 0x8fcf874));
            bind(key, backing(target));
            return;
        }
        call(0x1d9830);
    }
}

unsafe extern "system" fn sun_target() -> usize {
    unsafe {
        if pt::is_active()
            && let Some(target) = latched(1)
        {
            return target;
        }
        let original: unsafe extern "system" fn() -> usize =
            std::mem::transmute(base() + 0x3293020);
        original()
    }
}

pub(super) unsafe fn read_wet(ctx: usize) {
    pt::read_wet(|| unsafe {
        if !pt::reads_material()
            || context() != Some(ctx)
            || (!pt::is_active() && !render_key().is_some_and(|(viewport, serial)| {
                WET_CAPTURED_SERIAL[viewport as usize].load(Acquire) == serial
            }))
        {
            return None;
        }
        let m = snapshot()?;
        let coat = global(0x876e980 + 8 * m.index as usize);
        let coat_view = read::<usize>(backing(coat) + 0x28);
        super::reflection_cut::transition(ctx, coat_view, 0x103);
        super::reflection_cut::transition(ctx, global(0x8d41f78), 0x103);
        Some(m)
    });
}

unsafe fn snapshot() -> Option<Material> {
    unsafe {
        let viewport = slot()? as u32;
        let index = read::<u32>(base() + 0x876e190);
        if index > 1 {
            return None;
        }
        let offset = 8 * index as usize;
        let targets = [
            global(0x7665bc0),
            global(0x876e980 + offset),
            global(0x8d41f58),
        ];
        let [d, c, f] = targets;
        let size = target_extent(d)?;
        let ids = targets.map(|t| resource(t));
        if ids.contains(&0)
            || targets
                .iter()
                .any(|&t| target_extent(t) != Some(size) || (read::<u8>(t + 0x12) >> 1) & 15 != 0)
            || read::<u8>(c + 0x13) != 87
            || !matches!(read::<u8>(f + 0x13), 118 | 20)
        {
            return None;
        }
        let count = read::<u16>(base() + 0xa943ab8);
        if [c, f]
            .iter()
            .any(|&t| read::<u16>(backing(t) + 0x12).wrapping_sub(1) >= count)
        {
            return None;
        }
        let coat_srv = read::<usize>(backing(c) + 0x28);
        let flags_srv = global(0x8d41f78);
        for (view, id) in [
            (global(0x876e990 + offset), ids[1]),
            (coat_srv, ids[1]),
            (global(0x8d41f70), ids[2]),
            (flags_srv, ids[2]),
        ] {
            if resource(view) != id || view_extent(view) != Some(size) {
                return None;
            }
        }
        if !pt::wet_views(ids, [coat_srv, flags_srv].map(|v| read::<u64>(v + 0x18))) {
            return None;
        }
        Some(Material {
            viewport,
            size,
            ids,
            index,
        })
    }
}

unsafe extern "system" fn masks(ctx: usize, x: u32, y: u32, z: u32) {
    unsafe {
        if !pt::reads_material() {
            let original: unsafe extern "system" fn(usize, u32, u32, u32) =
                std::mem::transmute(base() + 0x56a20);
            original(ctx, x, y, z);
            return;
        }
        let s = slot();
        if let Some(i) = s {
            PENDING.lock().unwrap_or_else(|e| e.into_inner())[i] = None;
        } else {
            SLOT_NONE_MASKS.fetch_add(1, Relaxed);
        }
        let mut active_stream = None;
        if let Some(i) = s
            && context() == Some(ctx)
        {
            if pt::is_active() {
                pt::begin(i as u32);
            }
            if let Some((_, render_id)) = render_key()
                && let Some(m) = snapshot()
                && z == 1
                && [x, y] == m.size.map(|n| n.div_ceil(8))
            {
                pt::track_material_stencil(m.ids[2]);
                let stream = GuideStream::default();
                stream.before_dispatch(open(ctx), m.ids);
                active_stream = Some(stream.clone());
                PENDING.lock().unwrap_or_else(|e| e.into_inner())[m.viewport as usize] =
                    Some(Pending {
                        material: m,
                        ctx,
                        stream,
                        render_id,
                        epoch: pt::current_epoch(),
                    });
            }
        }
        let original: unsafe extern "system" fn(usize, u32, u32, u32) =
            std::mem::transmute(base() + 0x56a20);
        original(ctx, x, y, z);
        if let Some(stream) = active_stream {
            stream.after_dispatch(open(ctx));
        }
    }
}

fn publish_wet(ctx: usize, p: Pending) {
    let cur_render = render_serial();
    if p.render_id == 0 || cur_render != Some(p.render_id) || p.epoch != pt::current_epoch() {
        return;
    }
    unsafe {
        if snapshot() != Some(p.material) {
            return;
        }
        let capture = &WET_CAPTURED_SERIAL[p.material.viewport as usize];
        if capture.load(Acquire) == p.render_id {
            return;
        }
        let coat = global(0x876e980 + 8 * p.material.index as usize);
        let coat_srv = read::<usize>(backing(coat) + 0x28);
        super::reflection_cut::transition(ctx, coat_srv, 0x103);
        super::reflection_cut::transition(ctx, global(0x8d41f78), 0x103);
        if pt::material(open(ctx), p.material, Some(p.stream)) {
            capture.store(p.render_id, Release);
        }
    }
}

unsafe extern "system" fn mask_pass() {
    unsafe {
        call(0x35d9a60);
        if !pt::reads_material() {
            return;
        }
        let Some(ctx) = context() else { return };
        let Some(s) = slot() else { return };
        let taken = PENDING.lock().unwrap_or_else(|e| e.into_inner())[s].take();
        if let Some(p) = taken
            && p.ctx == ctx
        {
            publish_wet(ctx, p);
        }
    }
}

unsafe extern "system" fn paired() {
    unsafe {
        if pt::is_active()
            && enabled()
            && let Some((v, serial)) = render_key()
            && WET_CAPTURED_SERIAL[v as usize].load(Acquire) != serial
            && let Some(size) = target_extent(global(0x7665bc0))
        {
            pt::material(
                0,
                Material {
                    viewport: v,
                    size,
                    ids: [resource(global(0x7665bc0)), 0, 0],
                    index: 0,
                },
                None,
            );
        }
        if !probe_resolve::should_skip_second_gather() {
            call(0x356f2b0);
        }
    }
}

fn time_probe<const SITE: usize>(run: impl FnOnce()) {
    let command = context().map_or(0, |ctx| unsafe { open(ctx) });
    let start = pt::probe_timing::begin(command, SITE);
    run();
    if let Some(start) = start {
        let command = context().map_or(0, |ctx| unsafe { read(ctx + 0x127c8) });
        start.end(command);
    }
}

unsafe extern "system" fn timed_probe<const SITE: usize, const CALLEE: usize>() {
    time_probe::<SITE>(|| unsafe { call(CALLEE) });
}

unsafe extern "system" fn first_probe_gather() {
    if !probe_resolve::try_admit_first_gather() {
        unsafe { call(0x356ec40) };
    }
}

unsafe extern "system" fn timed_first_probe_gather() {
    if !probe_resolve::try_admit_first_gather() {
        time_probe::<5>(|| unsafe { call(0x356ec40) });
    }
}

unsafe extern "system" fn timed_paired_probe() {
    time_probe::<6>(|| unsafe { paired() });
}

unsafe extern "system" fn temporal_probe_resolve() {
    if !probe_resolve::take_skip_temporal_resolve() {
        unsafe { call(0x356fd10) };
    }
}

unsafe extern "system" fn timed_temporal_probe_resolve() {
    if !probe_resolve::take_skip_temporal_resolve() {
        time_probe::<7>(|| unsafe { call(0x356fd10) });
    }
}

pub(super) const MAIN_RT_SELECTOR_GETTER_RVA: usize = 0x5154180;
pub(super) const MAIN_RT_SELECTOR_RVA: usize = 0x8527e02;

pub(super) fn partition_pair(count: u32, first: u32, selector: u32, expected: u8) -> Option<[usize; 2]> {
    (first == 0
        && selector != 0
        && selector == u32::from(expected)
        && selector < count
        && count <= 64)
        .then_some([0, selector as usize])
}

pub(super) const INSERTED_BVH_SETTINGS: usize = 0x2b0;
pub(super) const REQUESTED_BVH_SETTINGS: usize = 0x140;
pub(super) const BVH_NEAR_RADIUS: usize = 0xe4;

unsafe fn near_radius(scene: usize) -> Option<f32> {
    [INSERTED_BVH_SETTINGS, REQUESTED_BVH_SETTINGS]
        .map(|settings| unsafe { read::<f32>(scene + settings + BVH_NEAR_RADIUS) })
        .into_iter()
        .find(|radius| radius.is_finite() && *radius > 0.0)
}

unsafe fn direct_scene() -> Option<pt::SceneHandle> {
    unsafe {
        let scene_ptr = global(0x8527dc8);
        if scene_ptr == 0 {
            return None;
        }
        let get_selector: unsafe extern "system" fn() -> u8 =
            std::mem::transmute(base() + MAIN_RT_SELECTOR_GETTER_RVA);
        let sel = get_selector();
        let expected = read::<u8>(base() + MAIN_RT_SELECTOR_RVA);
        let count = read::<u32>(scene_ptr + 0x10c);
        let pair = partition_pair(count, 0, u32::from(sel), expected)?;
        let views = read::<usize>(scene_ptr + 8);
        let builds = read::<usize>(scene_ptr + 0x18);
        let valid: unsafe extern "system" fn(usize, u32) -> u8 =
            std::mem::transmute(base() + 0x4fd8570);
        if views == 0
            || builds == 0
            || read::<u32>(scene_ptr + 4) < count
            || read::<u32>(scene_ptr + 0x14) < count
            || pair.iter().any(|&i| valid(scene_ptr, i as u32) == 0)
        {
            return None;
        }
        let roots = pair.map(|i| read::<u64>(builds + 0x70 * i + 0x18));
        let handles = pair.map(|i| read::<u64>(read::<usize>(views + 8 * i) + 0x18));
        pt::resolve_scene(handles, roots, near_radius(scene_ptr)?)
    }
}

const LIVE_EXPOSURE_BUFFER_RVA: usize = 0x50ccad0;

struct ExposureBuffer {
    view: usize,
    live: pt::LiveExposure,
}

impl ExposureBuffer {
    unsafe fn of(buffer: usize) -> Option<Self> {
        if buffer == 0 {
            return None;
        }
        unsafe {
            let bytes = u64::from(read::<u32>(buffer + 0x08)) * u64::from(read::<u16>(buffer + 0x0c) & 0xfff);
            let view = read::<usize>(buffer + 0x28);
            if bytes == 0 || view == 0 || backing(view) != buffer {
                return None;
            }
            Some(Self { view, live: pt::LiveExposure { view_handle: read(view + 0x18), bytes } })
        }
    }

    unsafe fn current() -> Option<Self> {
        unsafe {
            let live_buffer: unsafe extern "system" fn() -> usize =
                std::mem::transmute(base() + LIVE_EXPOSURE_BUFFER_RVA);
            Self::of(live_buffer())
        }
    }

    unsafe fn read_by_shaders(self, ctx: usize) -> pt::LiveExposure {
        unsafe { super::reflection_cut::transition(ctx, self.view, 0x103) };
        self.live
    }
}

fn key_light_of(direction: [f32; 4], sun: [f32; 4], strength: f32, tint: [f32; 4]) -> Option<KeyLight> {
    let [direction, sun, tint] = [direction, sun, tint].map(|[x, y, z, _]| [x, y, z]);
    let dot = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
    let unit = direction.iter().all(|v| v.is_finite())
        && (0.98..1.02).contains(&dot(direction, direction));
    let lengths = (dot(direction, direction) * dot(sun, sun)).sqrt();
    unit.then(|| KeyLight {
        direction,
        radiance: tint.map(|v| v * strength),
        is_sun: dot(direction, sun) > 0.9999 * lengths,
    })
}

unsafe fn key_light() -> Option<KeyLight> {
    let vector = |rva: usize| unsafe { read::<[f32; 4]>(base() + rva) };
    let [direction, strength, tint] = [0x8617f90, 0x8617fa0, 0x8617fb0].map(vector);
    key_light_of(direction, vector(0x8617e50), strength[0], tint)
}

pub(super) fn create_targets() {
    if base() == 0 {
        return;
    }
    if !pt::wants_targets() {
        unsafe { destroy_targets() };
        return;
    }
    GATES.iter().for_each(Gate::clear);
    unsafe {
        let Some([width, height]) = target_extent(global(0x9188b48)) else {
            return;
        };
        let init: unsafe extern "system" fn(*mut u8, u8, u16, u16, u8, u8, u8, u16, u8) =
            std::mem::transmute(base() + 0x501f4a0);
        let create: unsafe extern "system" fn(
            u64,
            *const u64,
            usize,
            *const u8,
            *const [u32; 4],
            usize,
            u32,
            *mut [u32; 4],
        ) -> usize = std::mem::transmute(base() + 0x1647940);
        for (i, format) in TARGET_FORMATS.into_iter().enumerate() {
            if !lane_wants_target(i, pt::is_active()) {
                release_target(i);
                continue;
            }
            let mut desc = [0u8; 16];
            init(
                desc.as_mut_ptr(),
                format,
                width as u16,
                height as u16,
                1,
                0,
                0xff,
                1,
                1,
            );
            let old = TARGETS[i].load(Acquire);
            let mut extra = [0u32; 4];
            let target = create(0, &0, old, desc.as_ptr(), &[0; 4], 0, 0x88, &mut extra);
            TARGETS[i].store(target, Release);
        }
        pt::warm_targets([width, height]);
    }
}

const TARGET_FORMATS: [u8; 2] = [10, 61];

fn lane_wants_target(i: usize, path_tracing: bool) -> bool {
    i == 0 || path_tracing
}

unsafe fn release_target(i: usize) {
    let target = TARGETS[i].swap(0, AcqRel);
    if target != 0 {
        let release: unsafe extern "system" fn(usize) =
            unsafe { std::mem::transmute(base() + 0x529c130) };
        unsafe { release(target) };
    }
}

pub(super) unsafe fn destroy_targets() {
    if base() == 0 || TARGETS.iter().all(|slot| slot.load(Acquire) == 0) {
        return;
    }
    for i in 0..TARGETS.len() {
        unsafe { release_target(i) };
    }
    pt::reset();
}

unsafe fn stock_light_view(i: usize) -> Result<usize, Refusal> {
    if i == 0 {
        if !unsafe { enabled() } {
            return Err(Refusal::GiGatesOff);
        }
        let j = unsafe { read::<u32>(base() + 0x876a128) };
        if j > 1 {
            return Err(Refusal::Surface);
        }
        let k = (1 - j) as usize;
        let view = unsafe { global(0x876a210 + 8 * k) };
        if view == 0 || unsafe { backing(view) != backing(global(0x876a1f0 + 8 * k)) } {
            return Err(Refusal::Surface);
        }
        Ok(view)
    } else {
        unsafe { srv(global(0x84dcc30)) }.ok_or(Refusal::Surface)
    }
}

unsafe fn diag_dump_once() {
    if !diag_dump_enabled() || DIAG_DUMPED.swap(true, AcqRel) {
        return;
    }
    #[derive(Clone, Copy)]
    enum Kind {
        View,
        Texture,
        RawPtr,
    }
    unsafe {
        let describe = |label: &str, ptr: usize, kind: Kind| {
            if ptr == 0 {
                eprintln!("[pt_diag_dump] {label}: ptr=0x0");
                return;
            }
            match kind {
                Kind::RawPtr => {
                    eprintln!("[pt_diag_dump] {label}: raw_ptr={ptr:#x}");
                }
                Kind::View => {
                    let r = resource(ptr);
                    if r != 0
                        && let Some(d) = pt::describe_title_id(r)
                    {
                        eprintln!("[pt_diag_dump] {label}: ptr={ptr:#x} view_res={r:#x} {d}");
                    } else {
                        eprintln!("[pt_diag_dump] {label}: ptr={ptr:#x} view_res={r:#x} (unmapped)");
                    }
                }
                Kind::Texture => {
                    let direct_r = read::<usize>(ptr + 0x20);
                    if direct_r != 0
                        && let Some(d) = pt::describe_title_id(direct_r)
                    {
                        eprintln!("[pt_diag_dump] {label}: ptr={ptr:#x} tex_res={direct_r:#x} {d}");
                    } else {
                        eprintln!("[pt_diag_dump] {label}: ptr={ptr:#x} tex_res={direct_r:#x} (unmapped)");
                    }
                }
            }
        };
        for (label, rva, kind) in [
            ("ic_0x50d16f0", 0x50d16f0usize, Kind::Texture),
            ("ic_0x50d1940", 0x50d1940, Kind::View),
            ("ic_0x50d18e0", 0x50d18e0, Kind::Texture),
            ("ic_0x50d1890", 0x50d1890, Kind::View),
            ("ic_0x50d17d0", 0x50d17d0, Kind::Texture),
            ("ic_0x50d1820", 0x50d1820, Kind::View),
            ("ic_0x50d1730", 0x50d1730, Kind::Texture),
            ("ic_0x50d1710", 0x50d1710, Kind::Texture),
        ] {
            let getter: unsafe extern "system" fn(u8) -> usize =
                std::mem::transmute(base() + rva);
            describe(label, getter(0), kind);
        }
        let get_exp: unsafe extern "system" fn() -> usize = std::mem::transmute(base() + 0x50ccad0);
        describe("exposure_0x50ccad0", get_exp(), Kind::RawPtr);
        for (label, rva) in [
            ("sun_0x8617e50", 0x8617e50usize),
            ("sun_0x8617f90", 0x8617f90),
            ("sun_0x8617fa0", 0x8617fa0),
            ("sun_0x8617fb0", 0x8617fb0),
        ] {
            let vals = read::<[f32; 4]>(base() + rva);
            eprintln!("[pt_diag_dump] {label}: {vals:?}");
        }
        if let Some(tls) = larp_loader::title_tls_block() {
            let s = usize::from(read::<u8>(tls + 0x1110)) + usize::from(read::<u8>(tls + 0x1294));
            let k = read::<u32>(base() + 0x876aa30);
            let e = read::<u32>(base() + 0x8767724);
            let j = read::<u32>(base() + 0x876a128);
            eprintln!("[pt_diag_dump] slots s={s} k={k} e={e} j={j}");
            if s < 6 {
                let entry = base() + 0x8fca6c0 + 0x154 * s;
                let dir = read::<[f32; 3]>(entry + 0x110);
                let rgb = read::<[f32; 3]>(entry + 0x12c);
                eprintln!("[pt_diag_dump] sun_slot[{s}]: dir={dir:?} rgb={rgb:?}");
            }
        }
    }
}

unsafe fn fallback_light(i: usize, cached_scene: Option<pt::SceneHandle>) -> bool {
    unsafe {
        let Some(ctx) = context() else {
            pt::record_refusal(Refusal::NoContext);
            return false;
        };
        let output = TARGETS[i].load(Acquire);
        let Some(result) = srv(output) else {
            pt::record_refusal(Refusal::NoTarget);
            return false;
        };
        let old = match stock_light_view(i) {
            Ok(view) => view,
            Err(why) => {
                pt::record_refusal(why);
                return false;
            }
        };
        let depth_t = global(0x7665bc0);
        let Some(size) = target_extent(depth_t) else {
            pt::record_refusal(Refusal::Surface);
            return false;
        };
        let (Some(d), Some(n)) = (srv(depth_t), srv(global(0x9188b48))) else {
            pt::record_refusal(Refusal::Surface);
            return false;
        };
        let views = [d, n, old, result];
        let count = read::<u16>(base() + 0xa943ab8);
        if views.iter().any(|&view| {
            backing(view) == 0 || read::<u16>(backing(view) + 0x12).wrapping_sub(1) >= count
        }) {
            pt::record_refusal(Refusal::Surface);
            return false;
        }
        for view in views {
            super::reflection_cut::transition(ctx, view, 0x103);
        }
        let input = LightFallback {
            size,
            ids: views.map(|t| resource(t)),
            handles: [old, result].map(|t| read(t + 0x18)),
            scene: cached_scene,
            is_sun: i == 1,
        };
        match pt::lighting_fallback(open(ctx), input) {
            Ok(()) => true,
            Err(why) => {
                pt::record_refusal(why);
                false
            }
        }
    }
}

fn light_frame<S: Clone>(
    gates: &[Gate; 2],
    serial: Option<u64>,
    fills_unbound: bool,
    wanted: impl FnOnce(u64) -> [bool; 2],
    resolve: impl FnOnce() -> Option<S>,
    mut trace: impl FnMut(usize, Option<S>) -> bool,
    mut fallback: impl FnMut(usize, Option<S>) -> bool,
) {
    let Some(serial) = serial else {
        gates.iter().for_each(|gate| gate.wrote(false));
        return;
    };
    let wanted = wanted(serial);
    let bound = gates.each_ref().map(|gate| gate.latched(serial));
    let scene = if wanted.contains(&true) || bound.contains(&true) { resolve() } else { None };
    for (i, gate) in gates.iter().enumerate() {
        let traced = wanted[i] && trace(i, scene.clone());
        let fills = bound[i] || (wanted[i] && fills_unbound);
        let wrote = traced || (fills && fallback(i, scene.clone()));
        gate.wrote(wanted[i] && wrote);
        if bound[i] && !wrote {
            FALLBACK_FAILED[i].fetch_add(1, Relaxed);
        }
    }
}

unsafe fn trace_light(
    i: usize,
    s: usize,
    (jitter, render_id): Jitter,
    cached_scene: Option<pt::SceneHandle>,
) -> bool {
    unsafe {
        let Some(ctx) = context() else {
            pt::record_refusal(Refusal::NoContext);
            return false;
        };
        let output = TARGETS[i].load(Acquire);
        let Some(result) = srv(output) else {
            pt::record_refusal(Refusal::NoTarget);
            return false;
        };
        let old = match stock_light_view(i) {
            Ok(view) => view,
            Err(why) => {
                pt::record_refusal(why);
                return false;
            }
        };
        let depth_t = global(0x7665bc0);
        let Some(size) = target_extent(depth_t) else {
            pt::record_refusal(Refusal::Surface);
            return false;
        };
        let (Some(d), Some(n)) = (srv(depth_t), srv(global(0x9188b48))) else {
            pt::record_refusal(Refusal::Surface);
            return false;
        };
        let views = [d, n, old, result];
        let count = read::<u16>(base() + 0xa943ab8);
        if views.iter().any(|&view| {
            backing(view) == 0 || read::<u16>(backing(view) + 0x12).wrapping_sub(1) >= count
        }) {
            pt::record_refusal(Refusal::Surface);
            return false;
        }
        let viewport_at = base() + 0xa94bbb0 + 0x730 * s;
        let [near, far, fov_degrees, aspect] = read::<[f32; 4]>(viewport_at + 0x6d0);
        let camera = larp_gpu::dlssfg::Camera {
            matrix: read(viewport_at + 0xc0),
            near,
            far,
            fov_degrees,
            aspect,
        };
        for view in views {
            super::reflection_cut::transition(ctx, view, 0x103);
        }
        let exposure = (i == 0 && pt::real_bounce_enabled())
            .then(|| ExposureBuffer::current())
            .flatten()
            .map(|buffer| buffer.read_by_shaders(ctx));
        let hit_scene = pt::hit_scene_needed()
            .then(|| super::pt_scene_hook::current_hit_scene())
            .flatten();
        let input = pt::Light {
            viewport: s as u32,
            render_id,
            size,
            ids: views.map(|t| resource(t)),
            handles: [old, result].map(|t| read(t + 0x18)),
            scene: cached_scene,
            camera,
            jitter,
            sun: if i == 1 || pt::real_bounce_enabled() {
                key_light().map(|light| light.direction)
            } else {
                None
            },
            sun_radiance: if i == 0 && pt::real_bounce_enabled() {
                key_light().filter(|light| light.is_sun).map(|light| light.radiance)
            } else {
                None
            },
            exposure,
            hit_scene,
            is_sun: i == 1,
        };
        pt::lighting(open(ctx), input)
    }
}

unsafe extern "system" fn lighting() {
    if !pt::owns_indirect() {
        unsafe { call(0x35db660) };
        return;
    }
    match slot() {
        Some(s) => {
            LIGHTING_SLOT[s].fetch_add(1, Relaxed);
            if is_layer_zero() {
                unsafe { diag_dump_once() };
                let sample = jitter_of(s);
                light_frame(
                    &GATES,
                    sample.map(|(_, serial)| serial),
                    pt::is_active(),
                    |serial| {
                        let policy = pt::lighting_policy(serial, unsafe { key_light() });
                        if pt::wants_lighting() { policy } else { [false; 2] }
                    },
                    || unsafe { direct_scene() },
                    |i, scene| sample.is_some_and(|sample| unsafe { trace_light(i, s, sample, scene) }),
                    |i, scene| unsafe { fallback_light(i, scene) },
                );
                pt::probe_step1::cancel_reuse(Some(s as u32));
            } else {
                distrust_targets();
                LAYER_SKIP_LIGHTING.fetch_add(1, Relaxed);
            }
        }
        None => {
            distrust_targets();
            SLOT_NONE_LIGHTING.fetch_add(1, Relaxed);
        }
    }
    unsafe { call(0x35db660) };
}

fn direct_scene_resolver() -> Option<pt::SceneHandle> {
    if base() == 0 {
        return None;
    }
    unsafe { direct_scene() }
}

pub(super) unsafe fn install(image: usize) -> Result<()> {
    if !pt::install(render_key) {
        return Ok(());
    }
    pt::install_scene_resolver(direct_scene_resolver);
    pt::install_reset_hook(reset_state);
    ensure!(
        unsafe { read::<[u8; 13]>(image + 0x5339370) } == SUN_GETTER_BYTES,
        "unexpected sun getter bytes at 0x5339370"
    );
    ensure!(
        unsafe { read::<[u8; 5]>(image + FLAGS_LIFETIME_RVA) } == FLAGS_LIFETIME_BYTES,
        "unexpected flags lifetime bytes at {:#x}",
        FLAGS_LIFETIME_RVA
    );
    let telemetry = std::env::var_os("LARP_RT_TELEMETRY").is_some_and(|value| value == "1");
    let paired = if telemetry { timed_paired_probe } else { paired };
    let gather = if telemetry { timed_first_probe_gather } else { first_probe_gather };
    let temporal = if telemetry {
        timed_temporal_probe_resolve
    } else {
        temporal_probe_resolve
    };
    let mut sites = vec![
        (0x35d999cusize, 0x56a20usize, masks as *const () as usize),
        (0x15b5826, 0x35d9a60, mask_pass as *const () as usize),
        (0x15b6333, 0x356ec40, gather as *const () as usize),
        (0x15b6338, 0x356f2b0, paired as *const () as usize),
        (0x15b633d, 0x356fd10, temporal as *const () as usize),
        (0x15b6596, 0x35db660, lighting as *const () as usize),
        (0x20667b, 0x55beea0, indirect_view as *const () as usize),
        (
            0x35db817,
            0x55beea0,
            indirect_transition_view as *const () as usize,
        ),
        (0x1d9615, 0x1d9830, sun_bind as *const () as usize),
        (0x35dbf42, 0x3293020, sun_target as *const () as usize),
    ];
    if telemetry {
        macro_rules! timed_site {
            ($index:literal, $site:literal, $callee:literal) => {
                ($site, $callee, timed_probe::<$index, $callee> as *const () as usize)
            };
        }
        sites.extend([
            timed_site!(0, 0x15b4b7b, 0x3566be0),
            timed_site!(1, 0x15b571c, 0x35717f0),
            timed_site!(2, 0x15b5758, 0x3571820),
            timed_site!(3, 0x15b62dc, 0x3571aa0),
            timed_site!(4, 0x15b62f5, 0x3572850),
        ]);
        larp_hle::modules::lifecycle::log_at_exit(pt::probe_timing::report_exit);
    }
    if kill_xbox_gi_enabled() {
        sites.push((
            KILL_XBOX_GI_CALL_RVA,
            KILL_XBOX_GI_CALLEE_RVA,
            kill_xbox_gi_hook as *const () as usize,
        ));
    }
    let sites: Vec<_> = sites
        .into_iter()
        .map(|(rva, dst, hook)| {
            let mut bytes = [0xe8; 5];
            bytes[1..].copy_from_slice(&((dst as i32) - (rva as i32) - 5).to_le_bytes());
            (image + rva, bytes, hook)
        })
        .collect();
    for &(at, expected, _) in &sites {
        ensure!(
            unsafe { read::<[u8; 5]>(at) } == expected,
            "unexpected PT edge at {:#x}",
            at - image
        );
    }
    BASE.store(image, Release);
    for (at, bytes, hook) in sites {
        unsafe { larp_loader::call_site(at, &bytes, hook) }
            .map_err(|e| anyhow::anyhow!("PT edge {:#x} failed {e:?}", at - image))?;
    }
    unsafe {
        larp_loader::patch(
            image + FLAGS_LIFETIME_RVA,
            &FLAGS_LIFETIME_BYTES,
            &FLAGS_LIFETIME_DEDICATED,
        )
    }
    .map_err(|e| anyhow::anyhow!("PT flags lifetime patch failed {e:?}"))?;
    pt::publish();
    larp_hle::modules::lifecycle::log_at_exit(pt::report_exit);
    larp_hle::modules::lifecycle::log_at_exit(report_frontdoor_exit);
    larp_hle::modules::lifecycle::log_at_exit(probe_resolve::report_exit);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn the_pool_exempt_targets_follow_who_reads_them() {
        let ids = |guided, traced, probes| pool_exempt_ids(guided, traced, probes, |rva| rva, [0x10, 0x20]);
        let named = |guided, traced, probes| -> std::collections::BTreeSet<usize> {
            ids(guided, traced, probes).into_iter().filter(|&id| id != 0).collect()
        };
        let guided = [0x9188b40, 0x9188b48, 0x9188b50, 0x7665bc0, 0x876e980, 0x876e988, 0x8d41f58];
        let lit = [0x876a1f0, 0x876a1f8, 0x84dcc30, 0x10, 0x20];
        assert!(named(false, false, true).is_empty());
        assert_eq!(named(true, false, true), guided.into());
        assert_eq!(named(true, true, false), guided.into_iter().chain(lit).collect());
        assert_eq!(named(false, true, false), named(true, true, false), "a tracer reads the guides without ray reconstruction");
        let probes = [
            0x876a270, 0x876a278, 0x876a2b0, 0x876a2b8, 0x876a290, 0x876a298, 0x876e8f0, 0x876e8f8, 0x876e330, 0x876a240,
            0x876a248, 0x876a310, 0x876a318,
        ];
        let all = named(true, true, true);
        assert_eq!(all, guided.into_iter().chain(lit).chain(probes).collect());
        assert_eq!(all.len(), POOL_EXEMPT, "every target has one slot");
        let [on, off] = [ids(true, true, true), ids(true, true, false)];
        assert!(on.iter().zip(&off).all(|(a, b)| a == b || *b == 0), "a target keeps its slot");
    }

    #[test]
    fn the_exposure_is_as_long_as_its_buffer_says_and_only_seen_through_its_own_view() {
        const HANDLE: u64 = 0x1234_5678_9ab0;
        let [buffer, view] = [(); 2].map(|()| [const { Cell::new(0u64) }; 8]);
        let (at, shown) = (buffer.as_ptr() as usize, view.as_ptr() as usize);
        let place = |count: u32, stride_word: u32| buffer[1].set(u64::from(stride_word) << 32 | u64::from(count));
        let found = || unsafe { ExposureBuffer::of(at) };
        buffer[5].set(shown as u64);
        view[1].set(at as u64);
        view[3].set(HANDLE);
        for (count, stride_word, bytes) in [(1, 0x10, 16), (4, 0x7010, 64), (3, 0xf00c, 36)] {
            place(count, stride_word);
            let found = found().expect("a live buffer");
            assert_eq!(found.view, shown);
            assert_eq!(found.live, pt::LiveExposure { view_handle: HANDLE, bytes });
        }
        for (count, stride_word) in [(0, 0x10), (4, 0x7000)] {
            place(count, stride_word);
            assert!(found().is_none(), "an empty buffer");
        }
        place(4, 0x10);
        view[1].set(0);
        assert!(found().is_none(), "a view of something else");
        buffer[5].set(0);
        assert!(found().is_none(), "no view");
        assert!(unsafe { ExposureBuffer::of(0) }.is_none(), "no buffer");
    }

    fn frame(gate: &Gate, serial: u64, lighting: impl FnOnce() -> bool) -> bool {
        let bound = gate.latch(serial);
        gate.wrote(lighting());
        assert_eq!(gate.latched(serial), bound, "the transition edges follow the bind");
        bound
    }

    #[test]
    fn the_bind_before_the_lighting_write_takes_the_target_from_the_second_frame_on() {
        let gate = Gate::new();
        assert!(!frame(&gate, 1, || true), "frame 1 binds the stock light");
        assert!(frame(&gate, 2, || true));
        assert!(frame(&gate, 3, || true));
        assert!(frame(&gate, 4, || false), "a failed write is known only after its bind");
        assert!(!frame(&gate, 5, || true), "and gives the next frame the stock light");
        assert!(frame(&gate, 6, || true));
    }

    #[derive(Debug, Default, PartialEq)]
    struct Work {
        planned: u32,
        resolved: u32,
        traced: Vec<usize>,
        filled: Vec<usize>,
    }

    fn lit(gates: &[Gate; 2], serial: Option<u64>, path_traced: bool, wants: [bool; 2], traces: bool) -> Work {
        let work = std::cell::RefCell::new(Work::default());
        light_frame(
            gates,
            serial,
            path_traced,
            |_| {
                work.borrow_mut().planned += 1;
                wants
            },
            || {
                work.borrow_mut().resolved += 1;
                Some(())
            },
            |i, _| {
                work.borrow_mut().traced.push(i);
                traces
            },
            |i, _| {
                work.borrow_mut().filled.push(i);
                true
            },
        );
        work.into_inner()
    }

    #[test]
    fn a_frame_without_jitter_costs_no_scene_no_rays_and_no_copy() {
        for path_traced in [false, true] {
            let gates = [const { Gate::new() }; 2];
            gates[0].wrote(true);
            for _ in 0..3 {
                assert_eq!(lit(&gates, None, path_traced, [true; 2], true), Work::default());
                assert!(!gates[0].latch(1), "nothing was written to bind");
            }
        }
    }

    #[test]
    fn a_held_pass_with_nothing_bound_resolves_and_copies_nothing() {
        for path_traced in [false, true] {
            let gates = [const { Gate::new() }; 2];
            let held = lit(&gates, Some(1), path_traced, [false; 2], true);
            assert_eq!(held, Work { planned: 1, ..Work::default() });
        }
    }

    #[test]
    fn standalone_occlusion_copies_the_stock_light_only_into_a_bound_target() {
        let gates = [const { Gate::new() }; 2];
        let wants = [true, false];
        let refused = Work { planned: 1, resolved: 1, traced: vec![0], filled: vec![] };
        for serial in 1..4 {
            assert!(!gates[0].latch(serial));
            assert_eq!(lit(&gates, Some(serial), false, wants, false), refused, "unbound, so no copy");
        }
        assert_eq!(lit(&gates, Some(4), false, wants, true), refused);
        assert!(gates[0].latch(5));
        assert_eq!(lit(&gates, Some(5), false, wants, false), Work { filled: vec![0], ..refused });
        assert!(gates[0].latch(6));
        let held = lit(&gates, Some(6), false, [false; 2], false);
        assert_eq!(held, Work { planned: 1, resolved: 1, traced: vec![], filled: vec![0] });
        assert!(!gates[0].latch(7), "a held pass is not bound again");
    }

    #[test]
    fn path_tracing_still_fills_a_refused_target_for_the_next_bind() {
        let gates = [const { Gate::new() }; 2];
        let work = lit(&gates, Some(1), true, [true; 2], false);
        assert_eq!(work, Work { planned: 1, resolved: 1, traced: vec![0, 1], filled: vec![0, 1] });
        assert!(gates.iter().all(|gate| gate.latch(2)));
    }

    #[test]
    fn the_key_light_is_the_sun_only_where_it_points_at_the_sun() {
        let sun = [0.4277, -0.3309, 0.8412, 0.0];
        let white = [1.0; 4];
        let day = key_light_of(sun, sun, 96660.14, white).unwrap();
        assert!(day.is_sun);
        assert_eq!(day.direction, [0.4277, -0.3309, 0.8412]);
        assert_eq!(day.radiance, [96660.14; 3]);
        let moon = key_light_of([0.0, 0.6, 0.8, 0.0], sun, 0.3, white).unwrap();
        assert!(!moon.is_sun);
        for scale in [0.5, 0.993, 1.007, 20000.0] {
            let scaled = sun.map(|v| v * scale);
            assert!(key_light_of(sun, scaled, 96660.14, white).unwrap().is_sun, "{scale}");
            assert!(!key_light_of([0.0, 0.6, 0.8, 0.0], scaled, 0.3, white).unwrap().is_sun, "{scale}");
        }
        for scale in [0.993, 1.007] {
            assert!(key_light_of(sun.map(|v| v * scale), sun, 96660.14, white).unwrap().is_sun, "{scale}");
        }
        for unusable in [[0.0; 4], [f32::NAN; 4], [f32::INFINITY; 4]] {
            assert!(!key_light_of(sun, unusable, 96660.14, white).unwrap().is_sun, "{unusable:?}");
        }
        assert!(key_light_of([0.0; 4], sun, 1.0, white).is_none());
        assert!(key_light_of([f32::NAN, 0.0, 1.0, 0.0], sun, 1.0, white).is_none());
    }

    #[test]
    fn a_mid_frame_capture_clear_keeps_the_bound_target_and_a_frame_reset_drops_it() {
        pt::install_reset_hook(reset_state);
        reset_state();
        JITTER.lock().unwrap()[0] = Some(([0.25, -0.25], 7));
        for gate in &GATES {
            gate.wrote(true);
            assert!(gate.latch(7));
        }
        let epoch = pt::current_epoch();

        larp_gpu::rrdecode::frontdoor::clear_captures();

        assert_eq!(pt::current_epoch(), epoch);
        assert_eq!(JITTER.lock().unwrap()[0], Some(([0.25, -0.25], 7)));
        assert!(GATES.iter().all(|gate| gate.latched(7) && gate.healthy.load(Acquire)));

        pt::reset();

        assert!(pt::current_epoch() > epoch);
        assert_eq!(JITTER.lock().unwrap()[0], None);
        assert!(GATES.iter().all(|gate| !gate.latched(7) && !gate.latch(8)));
    }

    #[test]
    fn standalone_occlusion_makes_the_indirect_target_only() {
        assert_eq!([0, 1].map(|i| lane_wants_target(i, false)), [true, false]);
        assert_eq!([0, 1].map(|i| lane_wants_target(i, true)), [true, true]);
        assert_eq!(TARGET_FORMATS[0], 10);
    }

    #[test]
    fn the_near_radius_is_the_one_the_scene_was_filled_with() {
        let mut scene = vec![0u8; 0x420];
        let at = scene.as_ptr() as usize;
        assert_eq!(unsafe { near_radius(at) }, None);
        scene[0x224..0x228].copy_from_slice(&250f32.to_le_bytes());
        assert_eq!(unsafe { near_radius(at) }, Some(250.0));
        scene[0x394..0x398].copy_from_slice(&300f32.to_le_bytes());
        assert_eq!(unsafe { near_radius(at) }, Some(300.0));
        scene[0x394..0x398].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(unsafe { near_radius(at) }, Some(250.0));
    }

    #[test]
    fn only_the_bound_main_partitions_in_order() {
        assert_eq!(partition_pair(4, 0, 1, 1), Some([0, 1]));
        for args in [
            (4, 1, 0, 1),
            (4, 0, 0, 0),
            (4, 0, 2, 1),
            (1, 0, 1, 1),
            (65, 0, 1, 1),
        ] {
            assert_eq!(partition_pair(args.0, args.1, args.2, args.3), None);
        }
    }
}
