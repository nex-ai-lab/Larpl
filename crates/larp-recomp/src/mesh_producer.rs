#![cfg_attr(not(windows), allow(dead_code))]

pub mod contract;
mod native;
mod resolve;
mod segment;
#[cfg(test)]
pub(crate) mod tests;
mod verify;
mod walk;

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use crate::sga_record::{
    ContextClass, DIRTY_CALLBACK_BITS, DIRTY_GFX_TABLES_REBIND, DIRTY_ROOT_ARGS, DIRTY_STENCIL_REF,
    DIRTY_TABLE_BITS, ROOT_INDEX_UNUSED, ROOT_TABLES, ctx_field, indirect_item, layout_field,
    merge_dirty, title_rva,
};
use crate::tables::{CapturePlans, CapturedTable, MAX_TABLE_ROWS};
use contract::{DrawRow, MeshSink};

#[cfg(windows)]
pub use native::install;
pub use verify::observe_leaf;

/// How `LARP_NATIVE_MESH_PRODUCER` engages the producer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProducerMode {
    Off,
    Depth,
    #[default]
    On,
    Verify,
}

impl ProducerMode {
    pub const ENV: &'static str = "LARP_NATIVE_MESH_PRODUCER";

    pub fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            None => Self::On,
            Some(text) if text.eq_ignore_ascii_case("depth") => Self::Depth,
            Some(text) if text.eq_ignore_ascii_case("on") => Self::On,
            Some(text) if text.eq_ignore_ascii_case("verify") => Self::Verify,
            _ => Self::Off,
        }
    }

    pub fn from_env() -> Self {
        Self::parse(std::env::var(Self::ENV).ok().as_deref())
    }

    const fn takes_color(self) -> bool {
        matches!(self, Self::On | Self::Verify)
    }
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MeshEmitKind {
    #[default]
    DirectGroups = 0,
    Indirect32BSlot = 1,
    Indirect16BSlot = 2,
}

pub mod record_flag {
    pub const KIND_MASK: u32 = 0b11;
    pub const HAS_VARYING_VIEW: u32 = 1 << 2;
    /// The pass writes depth and no color.
    pub const DEPTH_ONLY: u32 = 1 << 3;
    pub const VIEW_IS_SRV: u32 = 1 << 4;
    pub const ARGS_BY_RESOURCE: u32 = 1 << 5;
}

/// A pixel shader to classify, as the title's shader object describes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelProgram {
    pub object: usize,
    pub container: usize,
    pub container_len: u32,
    /// The title's 64-bit hash of the container.
    pub hash: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PixelTraits {
    pub writes_uav: bool,
}

/// Returns what a pixel shader can do, or `None` when that is not proven.
pub type PixelClassifier = fn(PixelProgram) -> Option<PixelTraits>;

static SINK: OnceLock<&'static dyn MeshSink> = OnceLock::new();
static CLASSIFIER: OnceLock<PixelClassifier> = OnceLock::new();
static INSTALLED: OnceLock<ProducerMode> = OnceLock::new();

const REMEMBERED_PIXELS: usize = 4096;
type PixelMemory = [AtomicU64; REMEMBERED_PIXELS];

fn remembered(
    memory: &PixelMemory,
    program: PixelProgram,
    classify: impl FnOnce(PixelProgram) -> Option<PixelTraits>,
) -> Option<PixelTraits> {
    const STATE: u64 = 0b11;
    const FREE: u64 = 1;
    const WRITES: u64 = 2;
    const UNPROVEN: u64 = 3;
    let slot = &memory[(program.hash >> 2) as usize % REMEMBERED_PIXELS];
    let held = slot.load(Relaxed);
    let state = if held & STATE != 0 && (held ^ program.hash) & !STATE == 0 {
        held & STATE
    } else {
        let state = match classify(program) {
            None => UNPROVEN,
            Some(PixelTraits { writes_uav: true }) => WRITES,
            Some(PixelTraits { writes_uav: false }) => FREE,
        };
        slot.store(program.hash & !STATE | state, Relaxed);
        state
    };
    (state != UNPROVEN).then_some(PixelTraits {
        writes_uav: state == WRITES,
    })
}

/// Registers the emitter once; false if one is registered already.
pub fn register_sink(sink: &'static dyn MeshSink) -> bool {
    SINK.set(sink).is_ok()
}

/// Registers the pixel shader classifier once. Without one, depth-only segments with a pixel
/// shader keep the title's order.
pub fn register_pixel_classifier(classifier: PixelClassifier) -> bool {
    CLASSIFIER.set(classifier).is_ok()
}

/// Draws one segment holds at most, the title's own cull ring limit.
pub const MAX_SEGMENT_DRAWS: usize = 0x400;
/// Distinct pipelines one segment holds at most.
pub const MAX_SEGMENT_PIPELINES: usize = 64;
const MAX_RING_MESHLETS: u32 = 0x8_0000;

macro_rules! stats {
    ($($name:ident),* $(,)?) => {
        #[allow(non_camel_case_types)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(usize)]
        #[allow(clippy::upper_case_acronyms)]
        enum Stat { $($name),*, COUNT }

        /// Totals of the finished lists of every worker.
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct ProducerCounters { $(pub $name: u64),* }

        impl ProducerCounters {
            fn read(cells: &Totals) -> Self {
                Self { $($name: cells[Stat::$name as usize].load(Relaxed)),* }
            }
        }
    };
}

stats! {
    lists_seen,
    lists_native,
    lists_nested,
    lists_without_context,
    lists_setup,
    lists_forced_pipeline,
    lists_without_depth,
    lists_visibility,
    static_runs_seen,
    static_runs_native,
    static_runs_single_raw,
    static_runs_single_native,
    static_runs_single_planned,
    static_runs_empty,
    instanced_handlers_native,
    instanced_handlers_declined,
    title_methods,
    unknown_handlers,
    native_flag_raster,
    native_flag_kind,
    native_flag_views,
    native_flag_split,
    draws_held,
    draws_direct,
    draws_nothing,
    draws_coalesced,
    draws_coalesced_far,
    material_stamps,
    rows_captured,
    rows_reused,
    capture_plan_recompiles,
    fences_hit,
    fence_transition,
    fence_predicate,
    fence_handler,
    fence_state,
    fence_draws,
    fence_pipelines,
    fence_order,
    fence_rows,
    fence_ctx_view,
    fence_submit,
    fence_end,
    decline_list_callback,
    decline_view_heap,
    decline_static_callback,
    decline_static_culler,
    decline_static_technique,
    decline_static_program,
    decline_static_ring,
    decline_static_state,
    decline_handler_time,
    decline_handler_replay,
    decline_handler_flags,
    decline_handler_barrier,
    decline_handler_phase,
    decline_handler_second_pass,
    decline_word_index,
    segments_regrouped,
    segments_one_pipeline,
    segments_ordered,
    ordered_color,
    ordered_depth_state,
    ordered_stencil_write,
    ordered_pixel_unclassified,
    ordered_pixel_uav,
    ordered_program,
    pso_runs_before,
    pso_runs_after,
    batches_emitted,
    table_0_diff,
    table_1_diff,
    table_2_diff,
    table_3_diff,
    draw_view_diff,
    item_const_diff,
    persistent_table_diff,
    root_srv_diff,
    shared_const_diff,
    arg_buf_diff,
    quad_mask_diff,
    diff_pso_or_first,
    ordered_not_adjacent,
    table_dirty_unused,
    sink_batches,
    unemitted_batches,
    unemitted_batch_draws,
    unemitted_no_meshlets,
    unemitted_no_mesh_stage,
    unemitted_arguments,
    unemitted_roots,
    null_pipeline_draws,
    verify_handlers,
    verify_static_runs,
    verify_expected,
    verify_expected_instanced,
    verify_expected_static,
    verify_leaves,
    verify_matched,
    verify_args_mismatches,
    verify_program_mismatches,
    verify_state_mismatches,
    verify_view_mismatches,
    verify_word_mismatches,
    verify_missing,
    verify_extra,
    verify_extra_instanced,
    verify_extra_static,
    verify_skipped,
    verify_outside_scope,
}

const STATS: usize = Stat::COUNT as usize;
type Totals = [AtomicU64; STATS];
static TOTALS: Totals = [const { AtomicU64::new(0) }; STATS];

const UNKNOWN_CAPACITY: usize = 32;
type Unknown = [(AtomicU64, AtomicU64); UNKNOWN_CAPACITY];
static UNKNOWN_VTABLES: Unknown =
    [const { (AtomicU64::new(0), AtomicU64::new(0)) }; UNKNOWN_CAPACITY];
static UNKNOWN_CALLBACKS: Unknown =
    [const { (AtomicU64::new(0), AtomicU64::new(0)) }; UNKNOWN_CAPACITY];
static UNKNOWN_CULLERS: [(AtomicU64, AtomicU64); 8] =
    [const { (AtomicU64::new(0), AtomicU64::new(0)) }; 8];

fn note_unknown(table: &[(AtomicU64, AtomicU64)], rva: u64) -> bool {
    for (key, hits) in table {
        let seen = key.load(Relaxed);
        if seen != 0 {
            if seen == rva {
                hits.fetch_add(1, Relaxed);
                return false;
            }
            continue;
        }
        let (held, first) = match key.compare_exchange(0, rva, Relaxed, Relaxed) {
            Ok(_) => (rva, true),
            Err(held) => (held, false),
        };
        if held == rva {
            hits.fetch_add(1, Relaxed);
            return first;
        }
    }
    false
}

fn noted(table: &'static [(AtomicU64, AtomicU64)]) -> impl Iterator<Item = (u64, u64)> {
    table
        .iter()
        .map(|(rva, hits)| (rva.load(Relaxed), hits.load(Relaxed)))
        .take_while(|&(rva, _)| rva != 0)
}

mod handler_flag {
    pub const TRANSITION: u8 = 1 << 0;
    pub const RASTER: u8 = 1 << 1;
    pub const KIND: u8 = 1 << 2;
    pub const VIEWS: u8 = 1 << 3;
    pub const SPLIT: u8 = 1 << 4;
    pub const EXTRA_PASS: u8 = 1 << 5;
    pub const NAMES: [&str; 6] = [
        "transition",
        "raster",
        "kind",
        "views",
        "split",
        "extra_pass",
    ];
}

type FlagDeclines = [AtomicU64; 1 << handler_flag::NAMES.len()];
static FLAG_DECLINES: FlagDeclines = [const { AtomicU64::new(0) }; 1 << handler_flag::NAMES.len()];

fn flag_breakdown(declines: &FlagDeclines) -> String {
    let mut line = String::new();
    for (mask, hits) in declines.iter().enumerate() {
        let hits = hits.load(Relaxed);
        if hits == 0 {
            continue;
        }
        let names: Vec<_> = handler_flag::NAMES
            .iter()
            .enumerate()
            .filter(|(bit, _)| mask >> bit & 1 != 0)
            .map(|(_, name)| *name)
            .collect();
        line.push_str(&format!(" {}={hits}", names.join("+")));
    }
    line
}

type TitleMethodHits = [AtomicU64; TITLE_DRAW_METHODS.len()];
static TITLE_METHOD_HITS: TitleMethodHits = [const { AtomicU64::new(0) }; TITLE_DRAW_METHODS.len()];

fn title_method_breakdown(hits: &TitleMethodHits) -> String {
    let mut line = String::new();
    for (rva, hits) in TITLE_DRAW_METHODS.iter().zip(hits) {
        line.push_str(&format!(" {rva:#x}={}", hits.load(Relaxed)));
    }
    line
}

pub fn counters() -> ProducerCounters {
    ProducerCounters::read(&TOTALS)
}

/// Vtable RVAs of the unrecognized handlers met, each with its hits.
pub fn unknown_vtables() -> impl Iterator<Item = (u64, u64)> {
    noted(&UNKNOWN_VTABLES)
}

/// Logs the exit summary; silent unless the producer was installed.
pub fn summary() {
    let Some(mode) = INSTALLED.get() else { return };
    tracing::info!("mesh_producer mode={mode:?} {:?}", counters());
    for (rva, hits) in unknown_vtables() {
        tracing::info!("mesh_producer unknown_handler vtable_rva={rva:#x} hits={hits}");
    }
    for (rva, hits) in noted(&UNKNOWN_CALLBACKS) {
        tracing::info!("mesh_producer unknown_dirty_callback rva={rva:#x} hits={hits}");
    }
    for (rva, hits) in noted(&UNKNOWN_CULLERS) {
        tracing::info!("mesh_producer unknown_culler rva={rva:#x} hits={hits}");
    }
    let flags = flag_breakdown(&FLAG_DECLINES);
    tracing::info!("mesh_producer declined_handler_flags{flags}");
    let methods = title_method_breakdown(&TITLE_METHOD_HITS);
    tracing::info!("mesh_producer title_method_hits{methods}");
}

mod rva {
    pub const DRAW_LIST: usize = 0x13_9bb0;
    pub const STATIC_RUN: usize = 0x43c_5df0;
    pub const INSTANCED_HANDLER: usize = 0x35a_4d50;
    pub const HANDLER_KIND_BYTE: usize = 0x508_7310;
    pub const PUBLISH_CONSTANTS: usize = 0x4e3_0830;
    pub const ENTER_LIST: usize = 0xc_4de0;
    pub const LEAVE_LIST: usize = 0x4f5_da20;
    pub const SUBMIT_DUE: usize = 0x4e8_8f60;
    pub const GUARD_WAIT: usize = 0x3_7a50;
    pub const SUBMIT_NOW: usize = 0x5_6cb0;
    pub const RELEASE_VIEW: usize = 0x4430;
    pub const HOLD_CONSTANTS: usize = 0x6b10;
    pub const UPLOAD_CONSTANTS: usize = 0x4e3_d460;
    pub const PLACE_VIEW: usize = 0x4d9_dcc0;
    pub const SET_NO_TRANSFORM: usize = 0x559_43c0;
    pub const SET_LAYER_BITS: usize = 0x4ef_be60;
    pub const SET_OBJECT_WORD: usize = 0x550_dc10;
    pub const SET_MIRRORED: usize = 0x557_ec50;
    pub const SET_OBJECT_TAG: usize = 0x557_d730;
    pub const SET_FADE: usize = 0x4e5_7340;
    pub const SET_FADE_KIND: usize = 0x4e5_5390;
    pub const SET_COVERAGE: usize = 0x4e5_65a0;
    pub const SET_SHADE: usize = 0x4e5_5600;
    pub const SET_OPACITY: usize = 0x4e5_5d80;
    pub const SET_GEOMETRY_INDEX: usize = 0x4f4_dc10;
    pub const OVERRIDE_RASTER: usize = 0x4ec_bc80;
    pub const RESTORE_RASTER: usize = 0x4ea_64c0;
    pub const BIND_OBJECT_TEXTURE: usize = 0x261_ddc0;
    pub const BIND_OBJECT_BUFFER: usize = 0x261_f0f0;
    pub const BIND_KIND_BUFFER: usize = 0x35a_4d30;
    pub const FIND_OBJECT: usize = 0x4e9_29d0;
    pub const FRUSTUM_CULLER: usize = 0x4f3_7260;
    pub const PLANE_CULLER: usize = 0x4f3_6fd0;
    pub const GEOMETRY_CULLERS: [usize; 3] = [FRUSTUM_CULLER, 0x329_a110, PLANE_CULLER];
    pub const LAYER_TABLE_LOAD: usize = 0x4e5_5309;
    pub const VISIBILITY_TABLE_LOAD: usize = 0x55a_d139;

    pub const RASTER_CULL_MODES: usize = 0x75a_5070 + 0x36d;
    pub const DEPTH_STATES: usize = 0x75a_58d0;
    pub const GEOMETRY_CODE: usize = 0x75e_8ec2;
    pub const CULL_BANKS: usize = 0x840_62d0;
    pub const ARGUMENT_RINGS: usize = 0x840_62f0;
    pub const SPLIT_ALLOWED: usize = 0x876_fea0;
    pub const NO_INSTANCE_VIEW: usize = 0x876_fea8;
    pub const INSTANCE_CODES: usize = 0x8f0_2db0;
    pub const NO_MASK_VIEW: usize = 0x8f2_3590;
    pub const HANDLER_VIEW_CODES: usize = 0x908_f720;
    pub const TEXTURE_INDICES_CODE: usize = 0x760_e1e2;
    pub const TEXTURE_SLOTS: usize = 0x9c3_e108;
    pub const SPLIT_GEOMETRY: usize = 0x9c4_c1d0;
    pub const FRAME_COUNTER: usize = 0xa94_37ac;
    pub const DESCRIPTOR_BASE: usize = 0xa94_3aa0;
    pub const TEXTURE_INDEX_BASE: usize = 0xa94_3aa8;
}

mod tls_field {
    pub const INITIALIZED: usize = 0x8;
    pub const LOD_SUPPRESSION: usize = 0x7b1;
    pub const HOLD_FLAGS: usize = 0x8a0;
    pub const FLUSH_FLAGS: usize = 0x8a1;
    pub const RING: usize = 0x8a4;
    pub const BANKS: usize = 0x8b0;
    pub const CULL_ENTRIES: usize = 0x8f0;
    pub const CULL_INDICES: usize = 0x8f8;
    pub const TRANSFORM_ROWS: usize = 0x900;
    pub const CULL_LIMIT: usize = 0x90c;
    pub const CULL_NEXT: usize = 0x910;
    pub const TRANSFORM_NEXT: usize = 0x91c;
    pub const EXTENDED_WORD: usize = 0x944;
    pub const OTHER_TRANSFORM: usize = 0x948;
    pub const SETUP_PASS: usize = 0x95d;
    pub const FADE_VIEW: usize = 0xa08;
    pub const MASK_VIEW: usize = 0xa10;
    pub const TIME_SHIFTED: usize = 0xa34;
    pub const REPLAY_KIND: usize = 0xac0;
    pub const PHASE: usize = 0x10e8;
    pub const MATERIAL_FILTER: usize = 0x1118;
    pub const ONLY_GEOMETRY: usize = 0x1138;
    pub const DRAW_NOTIFIER: usize = 0x1148;
    pub const DRAW_NOTIFIER_ARGS: usize = 0x1160;
    pub const SPLIT_DRAWS: usize = 0x1178;
    pub const TECHNIQUE_RULE: usize = 0x11f8;
    pub const GEOMETRY_CULLER: usize = 0x1200;
    pub const GEOMETRY_INDEX: usize = 0x1210;
    pub const GEOMETRY_FILTER: usize = 0x1218;
    pub const MATERIAL: usize = 0x1220;
    pub const WORKER_SLOT: usize = 0x1294;
    pub const FORCED_MATERIAL: usize = 0x1298;
    pub const CONTEXT: usize = 0x12a8;
    pub const TRANSFORM: usize = 0x12b8;
    pub const PASS_INDEX: usize = 0x12c0;
    pub const PASS_KNOWN: usize = 0x12c1;
}

mod ctx_state {
    pub const SLOTS: usize = 0x40;
    pub const SLOT_SIZES: usize = 0x6200;
    pub const CONSTANT_SIZES: usize = 0x70c0;
    pub const HELD_VIEWS: usize = 0xe800;
    pub const VERTEX_DECLARATION: usize = 0x12320;
    pub const FORCED_PIPELINE: usize = 0x12330;
    pub const QUAD_MASK: usize = 0x12360;
    pub const RASTER: usize = 0x1236c;
    pub const DEPTH_STENCIL: usize = 0x1236e;
    pub const BLEND: usize = 0x12378;
    pub const SAMPLE: usize = 0x1237a;
    pub const SHADING_RATE: usize = 0x12380;
    pub const RASTER_APPLIED: usize = 0x123ec;
    pub const DEPTH_STENCIL_APPLIED: usize = 0x123ee;
    pub const DEPTH_TARGET: usize = 0x12680;
    pub const DEPTH_READ_ONLY: usize = 0x12688;
    pub const TARGET_COUNT: usize = 0x1268c;
    pub const TECHNIQUE_SETS: usize = 0x12740;
    pub const TECHNIQUE: usize = 0x12743;
    pub const PASS: usize = 0x12748;
    pub const PENDING_BARRIERS: usize = 0x12780 + 0x1b1a0;
}

mod program_field {
    pub const GEOMETRY_STAGE: usize = 0x8;
    pub const PIXEL: usize = 0x10;
    pub const OTHER_STAGES: [usize; 3] = [0x18, 0x20, 0x28];
    pub const TOPOLOGY: usize = 0x79;
}

mod pass_field {
    pub const SIZE: usize = 0x18;
    pub const RASTER: usize = 0x6;
    pub const DEPTH_STENCIL: usize = 0x7;
    pub const BLEND: usize = 0x8;
    pub const STENCIL_REF: usize = 0x9;
    pub const FLAGS: usize = 0xa;
    pub const WORD: usize = 0xb;
}

mod shader_field {
    pub const CONTAINER: usize = 0x8;
    pub const HASH: usize = 0x18;
    pub const CONTAINER_LEN: usize = 0x20;
    pub const FLAGS: usize = 0x50;
}

mod filter_field {
    pub const PREDICATE: usize = 0x0;
    pub const TRANSITION: usize = 0x8;
    pub const VIEW: usize = 0x10;
    pub const REQUIRED_MASK: usize = 0x40;
    pub const EXCLUDED_MASK: usize = 0x44;
    pub const REQUIRED_FLAGS: usize = 0x48;
    pub const EXCLUDED_FLAGS: usize = 0x4a;
    pub const ASKS_KIND: usize = 0x4c;
}

const HANDLER_KIND_SLOT: usize = 0x50;
const HANDLER_DRAW_SLOT: usize = 0x30;
const HANDLER_KIND: usize = 0x121;
const ENTRY_SIZE: usize = 0x20;
const TITLE_DRAW_METHODS: [usize; 26] = [
    0x4ea_cca0, 0x35b_7040, 0x182_3fd0, 0x35a_5670, 0x35a_7220, 0xd8_a230, 0x35a_6030, 0x35a_6520,
    0x35a_6690, 0x35a_6530, 0x35a_3710, 0x35a_6cd0, 0x35a_c2e0, 0x35b_06f0, 0x35a_85f0,
    0xd8_a130, 0x203_25f0, 0x35b_2a00, 0x12b_b560, 0x182_3ef0, 0x35a_3630, 0x35a_7020, 0x35a_9a50,
    0x35b_0da0, 0x35b_3840, 0x35b_3a10,
];

const MESH_STAGE_FLAGS: u64 = 0x0300_0000_0000_0000;
const PIPELINE_BIT: u64 = DIRTY_GFX_TABLES_REBIND;
const TOPOLOGY_BIT: u64 = 1 << 18;
const RASTER_BIT: u64 = 1 << 19;
const DEPTH_STENCIL_BIT: u64 = 1 << 20;
const BLEND_BIT: u64 = 1 << 21;
const DECLARATION_BIT: u64 = 1 << 23;
const VERTEX_SLOT_BIT: u64 = 1 << 29;
const STATE_BITS: u64 = PIPELINE_BIT
    | TOPOLOGY_BIT
    | RASTER_BIT
    | DEPTH_STENCIL_BIT
    | BLEND_BIT
    | DECLARATION_BIT
    | DIRTY_STENCIL_REF
    | 1 << 31;
const HARD_BITS: u64 = 0x5c40_0000;
const GUARD_HOLD: u32 = 0x0400_0000;

const DEPTH_STATE_CAPACITY: usize = 270;
const MAX_ROOT_VIEWS: usize = 8;
const MAX_ROOT_CONSTANTS: usize = 16;
const ITEM_CONSTANTS: usize = 4;
const MESHLETS_PER_ENTRY: u32 = 64;
const CULL_ENTRY_SIZE: usize = 24;
const TRANSFORM_ROW_SIZE: usize = 48;
const DIRECT_WORD: u32 = 0x1000_0000;
const HEAP_WORD: u32 = 0x0800_0000;

#[inline(always)]
unsafe fn read<T: Copy>(address: usize) -> T {
    unsafe { (address as *const T).read_unaligned() }
}

#[inline(always)]
unsafe fn write<T>(address: usize, value: T) {
    unsafe { (address as *mut T).write_unaligned(value) }
}

#[inline(always)]
unsafe fn shared(address: usize) -> u32 {
    unsafe { AtomicU32::from_ptr(address as *mut u32).load(Relaxed) }
}

unsafe fn or_u64(address: usize, bits: u64) {
    unsafe { write(address, read::<u64>(address) | bits) }
}

const TABLE_LOAD_LEN: usize = 7;
const LOAD_TABLE_IN_RCX: [u8; 3] = [0x48, 0x8d, 0x0d];

fn loaded_table(load: usize, code: [u8; TABLE_LOAD_LEN]) -> Option<usize> {
    let [a, b, c, distance @ ..] = code;
    ([a, b, c] == LOAD_TABLE_IN_RCX)
        .then(|| (load + TABLE_LOAD_LEN).wrapping_add_signed(i32::from_le_bytes(distance) as isize))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct WorkerTables {
    layers: usize,
    visibility_modes: usize,
}

impl WorkerTables {
    unsafe fn named_by_title(image: impl Fn(usize) -> usize) -> Result<Self, usize> {
        let table = |rva| {
            let load = image(rva);
            loaded_table(load, unsafe { read(load) }).ok_or(load)
        };
        Ok(Self {
            layers: table(rva::LAYER_TABLE_LOAD)?,
            visibility_modes: table(rva::VISIBILITY_TABLE_LOAD)?,
        })
    }

    unsafe fn layer(self, tls: usize) -> u32 {
        unsafe { read(self.layers + 4 * worker_slot(tls)) }
    }

    unsafe fn visibility_mode(self, tls: usize) -> u32 {
        unsafe { read(self.visibility_modes + 4 * worker_slot(tls)) }
    }
}

unsafe fn worker_slot(tls: usize) -> usize {
    unsafe { read::<u8>(tls + tls_field::WORKER_SLOT).into() }
}

/// One of the title's three mesh draw leaves with its arguments.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LeafCall {
    pub kind: MeshEmitKind,
    /// Direct: thread groups. 32-byte slots: byte offset past the item's own.
    pub amount: u32,
    /// 32-byte slots: the title's buffer item. 16-byte slots: the argument address.
    pub target: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum TitleSetting {
    NoTransform,
    LayerBits(u32),
    ObjectWord(u32),
    Mirrored(u32),
    ObjectTag(u32),
    Fade(u32),
    FadeKind(u32),
    Coverage(u32),
    Shade(f32),
    Opacity(f32),
    GeometryIndex(u32),
    OverrideRaster { view_phase: bool, view: usize },
    RestoreRaster,
    ObjectMaps { ctx: usize, maps: usize },
    KindMaps { ctx: usize, maps: usize },
}

trait Host: Copy {
    fn static_single(self) -> bool;
    fn diff_diag(self) -> bool;
    fn image(self, rva: usize) -> usize;
    fn worker_tables(self) -> WorkerTables;
    fn tls(self) -> usize;
    fn totals(self) -> &'static Totals;
    fn flag_declines(self) -> &'static FlagDeclines;
    fn title_method_hits(self) -> &'static TitleMethodHits;
    fn sink(self) -> Option<&'static dyn MeshSink>;
    fn classify(self, program: PixelProgram) -> Option<PixelTraits>;
    unsafe fn walk_original(self, call: &WalkCall);
    unsafe fn static_original(self, call: &StaticCall);
    unsafe fn enter_list(self) -> u32;
    unsafe fn leave_list(self, saved: u32);
    unsafe fn predicate(self, function: usize, call: &WalkCall, entry: PredicateEntry) -> bool;
    unsafe fn transition(self, function: usize, call: &WalkCall, from: u16, to: u16);
    unsafe fn handler_kind(self, method: usize, handler: usize) -> u8;
    unsafe fn draw_entry(self, method: usize, handler: usize, view: usize);
    unsafe fn set(self, setting: TitleSetting);
    unsafe fn cull(self, culler: usize, bounds: usize) -> u32;
    unsafe fn find_object(self, id: u32) -> usize;
    unsafe fn submit_due(self, ctx: usize) -> bool;
    unsafe fn guard_wait(self, guard: usize);
    unsafe fn submit_now(self, ctx: usize);
    unsafe fn ensure_list(self, ctx: usize);
    unsafe fn pre_bind(self, ctx: usize);
    unsafe fn publish_constants(self, callback: usize, ctx: usize, dirty: u64, user: u64);
    unsafe fn flush_state(self, ctx: usize, dirty: u64);
    unsafe fn capture_table(
        self,
        ctx: usize,
        plans: &mut CapturePlans,
        layout: usize,
        out: &mut [DrawRow],
        heap: (u64, u32),
    ) -> CapturedTable;
    unsafe fn release_view(self, ctx: usize, slot: usize);
    unsafe fn hold_constants(self, ctx: usize, slot: usize, memory: usize);
    unsafe fn upload_constants(self, ctx: usize, code: u16, source: usize, size: u16) -> usize;
    unsafe fn place_view(self, ctx: usize, code: u16, view: PlacedView);
    unsafe fn bind_material_params(self, material: usize, ctx: usize, bindings: usize);
}

#[derive(Clone, Copy)]
struct WalkCall {
    list: usize,
    mode: u32,
    phase_mask: u32,
    a4: u32,
    a5: u32,
    a6: u32,
    filter: usize,
    a8: u32,
}

#[derive(Clone, Copy)]
struct PredicateEntry {
    lod: u32,
    distance: f32,
    handler: usize,
    flags: u32,
}

#[derive(Clone, Copy)]
struct StaticCall {
    set: usize,
    technique: u32,
    first: i32,
    last: i32,
    group: usize,
    mask: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PlacedView {
    address: u64,
    bytes: u64,
    stride: u64,
}
