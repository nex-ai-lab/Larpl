//! Live per-call parity for `LARP_SGA_RECORD=check` and `LARP_SGA_STEP3=check`.
//!
//! Each wrapped title entry forecasts the commands its native body would record, runs the title's
//! own body with the command list's function table tapped, and compares the forecast with what the
//! title recorded through slot calls and inline packets. The title's result is always the one returned.
//! The `LARP_SGA_STEP4B=check` entries call the device instead of a list and are heard through the
//! device tap of `sga_device_tap`.

use std::cell::RefCell;
use std::ops::Range;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};
use std::sync::{Mutex, OnceLock, PoisonError, RwLock};

use super::sga_record::{
    Baked, ContextClass, Drift, FlushEnv, Memory, Named, ParityError, ProcessMemory, RecordCmd, RootHeaders, RootStage,
    STEP2_TARGETS, SlotCall, Wire, compare_all, ctx_field, decode_cached_resource, decode_ia_state, decode_indirect_item,
    flush_compute_state, flush_root_args, list_field, list_slot, parse_packets, plan_draw, single_indirect, title_rva,
};
use super::sga_device_tap;
use super::sga_step3::{self, Step3Cmd, Step3Kind};
use super::sga_step4::{self, Step4Cmd, Step4Target};
use super::sga_step4b;
use super::sga_step5;
use super::sga_step5_b2;

const STEP2_COUNT: usize = 22;
const STEP3_COUNT: usize = 6;
const STEP4_COUNT: usize = 17;
const STEP4B_COUNT: usize = 21;
const STEP5_B1_COUNT: usize = 19;
const STEP5_B2_COUNT: usize = sga_step5_b2::NATIVE_TARGET_COUNT;
const STEP5_COUNT: usize = STEP5_B1_COUNT + STEP5_B2_COUNT;

pub const SITE_COUNT: usize = STEP2_COUNT + STEP3_COUNT + STEP4_COUNT + STEP4B_COUNT + STEP5_COUNT;

#[allow(dead_code)]
fn site_counts_match_their_target_arrays() {
    let _: &[super::sga_record::Step2Target; STEP2_COUNT] = &super::sga_record::STEP2_TARGETS;
    let _: &[sga_step3::Step3Target; STEP3_COUNT] = &sga_step3::NATIVE_TARGETS;
    let _: &[Step4Target; STEP4_COUNT] = &sga_step4::NATIVE_TARGETS;
    let _: &[sga_step4b::Step4bTarget; STEP4B_COUNT] = &sga_step4b::NATIVE_TARGETS;
    let _: &[sga_step5::Step5Target; STEP5_B1_COUNT] = &sga_step5::NATIVE_TARGETS;
    let _: &[sga_step5_b2::Step5B2Target; STEP5_B2_COUNT] = &sga_step5_b2::NATIVE_TARGETS;
}

pub(crate) const STEP2_SITES: Range<usize> = 0..STEP2_COUNT;
pub(crate) const STEP3_SITES: Range<usize> = STEP2_COUNT..STEP2_COUNT + STEP3_COUNT;
pub(crate) const STEP4_SITES: Range<usize> = STEP3_SITES.end..STEP3_SITES.end + STEP4_COUNT;
pub(crate) const STEP4B_SITES: Range<usize> = STEP4_SITES.end..STEP4_SITES.end + STEP4B_COUNT;
pub(crate) const STEP5_B1_SITES: Range<usize> = STEP4B_SITES.end..STEP4B_SITES.end + STEP5_B1_COUNT;
pub(crate) const STEP5_B2_SITES: Range<usize> = STEP5_B1_SITES.end..SITE_COUNT;
pub(crate) const STEP5_SITES: Range<usize> = STEP4B_SITES.end..SITE_COUNT;

const MAX_STREAM_BYTES: usize = 1 << 20;
const ROOT_HEADER_COUNT: usize = 128;
const SUMMARY_FROM: u64 = 4096;

fn device_kind(site: usize) -> Option<sga_step4b::Step4bKind> {
    STEP4B_SITES.contains(&site).then(|| sga_step4b::NATIVE_TARGETS[site - STEP4B_SITES.start].kind)
}

fn step5_target(site: usize) -> Option<&'static sga_step5::Step5Target> {
    STEP5_B1_SITES.contains(&site).then(|| &sga_step5::NATIVE_TARGETS[site - STEP5_B1_SITES.start])
}

fn step5_b2_target(site: usize) -> Option<&'static sga_step5_b2::Step5B2Target> {
    STEP5_B2_SITES.contains(&site).then(|| &sga_step5_b2::NATIVE_TARGETS[site - STEP5_B2_SITES.start])
}

fn baked(site: usize) -> &'static Baked {
    if let Some(target) = step5_target(site) {
        return &target.baked;
    }
    if let Some(target) = step5_b2_target(site) {
        return &target.baked;
    }
    if STEP4B_SITES.contains(&site) {
        return &sga_step4b::NATIVE_TARGETS[site - STEP4B_SITES.start].baked;
    }
    match Probe::of(site) {
        Probe::Step3(step3) => &sga_step3::NATIVE_TARGETS[step3].baked,
        Probe::Step4(step4) => &sga_step4::NATIVE_TARGETS[step4].baked,
        _ => &STEP2_TARGETS[site].baked,
    }
}

/// The site wrapping the title entry at `rva`.
pub fn site_of(rva: usize) -> Option<usize> {
    (0..SITE_COUNT).find(|site| baked(*site).rva == rva)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Signature {
    Draw,
    DrawIndexed,
    DispatchComputeList,
    DispatchGfxList,
    Mesh,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Probe {
    RootArgs,
    IaState,
    Dispatch(ContextClass),
    ReapplyCached,
    SetCached,
    ComputeState(ContextClass),
    Draw,
    DrawIndexedSingle,
    DrawIndexed,
    DispatchMesh,
    IndirectItem { class: ContextClass, signature: Signature, gated: bool },
    IndirectHeap { class: ContextClass, signature: Signature, gated: bool, offset: bool },
    Step3(usize),
    Step4(usize),
}

const fn item(class: ContextClass, signature: Signature, gated: bool) -> Probe {
    Probe::IndirectItem { class, signature, gated }
}

const fn heap(class: ContextClass, signature: Signature, gated: bool) -> Probe {
    Probe::IndirectHeap { class, signature, gated, offset: false }
}

const STEP2_PROBES: [Probe; STEP2_COUNT] = [
    Probe::RootArgs,
    Probe::IaState,
    Probe::Dispatch(ContextClass::Gfx),
    Probe::ReapplyCached,
    item(ContextClass::Compute, Signature::DispatchComputeList, false),
    Probe::Draw,
    Probe::Dispatch(ContextClass::Compute),
    Probe::DrawIndexedSingle,
    Probe::SetCached,
    Probe::ComputeState(ContextClass::Gfx),
    Probe::ComputeState(ContextClass::Compute),
    item(ContextClass::Gfx, Signature::DispatchGfxList, false),
    Probe::IndirectHeap { class: ContextClass::Gfx, signature: Signature::DispatchGfxList, gated: false, offset: true },
    heap(ContextClass::Compute, Signature::DispatchComputeList, false),
    Probe::DrawIndexed,
    item(ContextClass::Gfx, Signature::Draw, true),
    heap(ContextClass::Gfx, Signature::Draw, true),
    item(ContextClass::Gfx, Signature::DrawIndexed, true),
    heap(ContextClass::Gfx, Signature::DrawIndexed, true),
    item(ContextClass::Gfx, Signature::Mesh, true),
    Probe::DispatchMesh,
    heap(ContextClass::Gfx, Signature::Mesh, true),
];

const ROOT_ARG_SLOTS: [usize; 4] = [
    list_slot::GRAPHICS_ROOT_TABLE,
    list_slot::GRAPHICS_ROOT_CONSTANTS,
    list_slot::GRAPHICS_ROOT_SRV,
    list_slot::GRAPHICS_ROOT_UAV,
];
const COMPUTE_ROOT_ARG_SLOTS: [usize; 4] = [
    list_slot::COMPUTE_ROOT_TABLE,
    list_slot::COMPUTE_ROOT_CONSTANTS,
    list_slot::COMPUTE_ROOT_SRV,
    list_slot::COMPUTE_ROOT_UAV,
];
const IA_STATE_SLOTS: [usize; 4] =
    [list_slot::PRIMITIVE_TOPOLOGY, list_slot::INDEX_BUFFER, list_slot::VERTEX_BUFFERS, list_slot::STENCIL_REF];
const COMPUTE_STATE_SLOTS: [usize; 6] = [
    list_slot::PIPELINE_STATE,
    list_slot::COMPUTE_ROOT_SIGNATURE,
    list_slot::COMPUTE_ROOT_TABLE,
    list_slot::COMPUTE_ROOT_CONSTANTS,
    list_slot::COMPUTE_ROOT_SRV,
    list_slot::COMPUTE_ROOT_UAV,
];
const DRAW_SLOTS: [usize; 2] = [list_slot::DRAW_INSTANCED, list_slot::DRAW_INDEXED_INSTANCED];

impl Probe {
    fn of(site: usize) -> Self {
        if STEP4_SITES.contains(&site) {
            Self::Step4(site - STEP4_SITES.start)
        } else if STEP3_SITES.contains(&site) {
            Self::Step3(site - STEP3_SITES.start)
        } else {
            STEP2_PROBES[site]
        }
    }

    fn step4(self) -> Option<&'static Step4Target> {
        match self {
            Self::Step4(step4) => Some(&sga_step4::NATIVE_TARGETS[step4]),
            _ => None,
        }
    }

    fn slots(self) -> &'static [usize] {
        match self {
            Self::RootArgs => &ROOT_ARG_SLOTS,
            Self::IaState => &IA_STATE_SLOTS,
            Self::Dispatch(_) => &[list_slot::DISPATCH],
            Self::ReapplyCached | Self::SetCached => &[list_slot::SHADING_RATE_IMAGE],
            Self::ComputeState(_) => &COMPUTE_STATE_SLOTS,
            Self::Draw => &DRAW_SLOTS,
            Self::DrawIndexedSingle | Self::DrawIndexed => &[list_slot::DRAW_INDEXED_INSTANCED],
            Self::DispatchMesh => &[list_slot::DISPATCH_MESH],
            Self::IndirectItem { .. } | Self::IndirectHeap { .. } => &[list_slot::EXECUTE_INDIRECT],
            Self::Step3(step3) => std::slice::from_ref(&sga_step3::NATIVE_TARGETS[step3].slot),
            Self::Step4(step4) => sga_step4::NATIVE_TARGETS[step4].kind.slots(),
        }
    }

    fn gated(self) -> bool {
        match self {
            Self::Draw | Self::DrawIndexedSingle | Self::DrawIndexed | Self::DispatchMesh => true,
            Self::IndirectItem { gated, .. } | Self::IndirectHeap { gated, .. } => gated,
            _ => false,
        }
    }

    fn class(self) -> ContextClass {
        match self {
            Self::Dispatch(class)
            | Self::ComputeState(class)
            | Self::IndirectItem { class, .. }
            | Self::IndirectHeap { class, .. } => class,
            Self::Step3(step3) => sga_step3::NATIVE_TARGETS[step3].class,
            _ => ContextClass::Gfx,
        }
    }

    fn has_packets(self) -> bool {
        !matches!(self, Self::Step3(_) | Self::Step4(_))
    }

    fn forecast_goes_stale_on_list_open(self) -> bool {
        matches!(self, Self::RootArgs | Self::IaState | Self::ComputeState(_))
    }

    fn list(self, mem: &dyn Memory, args: [u64; 5]) -> usize {
        let first = args[0] as usize;
        let in_buffer = || mem.u64(first + sga_step3::buffer_field::COMMAND_LIST) as usize;
        match self {
            Self::Step3(step3) => match sga_step3::NATIVE_TARGETS[step3].kind {
                Step3Kind::Close | Step3Kind::BarrierFlush => in_buffer(),
                Step3Kind::Reset => first,
                Step3Kind::Copy => mem.u64(first + ContextClass::Gfx.command_list()) as usize,
            },
            Self::Step4(step4) => sga_step4::watched_list(mem, &sga_step4::NATIVE_TARGETS[step4], args[0]),
            probe => mem.u64(first + probe.class().command_list()) as usize,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Globals {
    pub(crate) image: usize,
    pub(crate) signature_draw: usize,
    pub(crate) signature_draw_indexed: usize,
    pub(crate) signature_dispatch_compute_list: usize,
    pub(crate) signature_dispatch_gfx_list: usize,
    pub(crate) signature_mesh: usize,
    pub(crate) indirect_heap_buffer: usize,
    pub(crate) indirect_heap_base: usize,
    pub(crate) step4: sga_step4::Addresses,
    pub(crate) step4b: sga_step4b::Addresses,
    pub(crate) step5: sga_step5::Addresses,
    pub(crate) step5_b2: sga_step5_b2::AddressesB2,
}

impl Globals {
    pub(crate) const fn from_image(base: usize) -> Self {
        Self {
            image: base,
            signature_draw: base + title_rva::SIGNATURE_DRAW,
            signature_draw_indexed: base + title_rva::SIGNATURE_DRAW_INDEXED,
            signature_dispatch_compute_list: base + title_rva::SIGNATURE_DISPATCH_COMPUTE_LIST,
            signature_dispatch_gfx_list: base + title_rva::SIGNATURE_DISPATCH_GFX_LIST,
            signature_mesh: base + title_rva::SIGNATURE_MESH,
            indirect_heap_buffer: base + title_rva::INDIRECT_HEAP_BUFFER,
            indirect_heap_base: base + title_rva::INDIRECT_HEAP_BASE,
            step4: sga_step4::Addresses::from_image(base),
            step4b: sga_step4b::Addresses::from_image(base),
            step5: sga_step5::Addresses::from_image(base),
            step5_b2: sga_step5_b2::AddressesB2::from_image(base),
        }
    }

    const fn signature(&self, signature: Signature) -> usize {
        match signature {
            Signature::Draw => self.signature_draw,
            Signature::DrawIndexed => self.signature_draw_indexed,
            Signature::DispatchComputeList => self.signature_dispatch_compute_list,
            Signature::DispatchGfxList => self.signature_dispatch_gfx_list,
            Signature::Mesh => self.signature_mesh,
        }
    }
}

static GLOBALS: OnceLock<Globals> = OnceLock::new();

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Expected {
    Record(RecordCmd),
    Step3(Step3Cmd),
    Step4(Step4Cmd),
}

impl Expected {
    fn called(&self) -> Named {
        match self {
            Self::Record(cmd) => cmd.fields(),
            Self::Step3(cmd) => cmd.fields(),
            Self::Step4(cmd) => cmd.fields(),
        }
    }

    fn packed(&self, mem: &dyn Memory, image: usize) -> Option<Named> {
        match self {
            Self::Record(cmd) => cmd.wire(mem, image).map(|wire| wire.fields()),
            Self::Step3(_) | Self::Step4(_) => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct Forecast {
    pub(crate) cmds: Vec<Expected>,
    pub(crate) gated: bool,
    pub(crate) fresh: Vec<(usize, usize)>,
}

struct Forecaster<'a> {
    mem: &'a dyn Memory,
    journal: Vec<(usize, u64)>,
    cmds: Vec<RecordCmd>,
    fresh: Vec<(usize, usize)>,
}

impl<'a> Forecaster<'a> {
    fn new(mem: &'a dyn Memory) -> Self {
        Self { mem, journal: Vec::new(), cmds: Vec::new(), fresh: Vec::new() }
    }
}

impl FlushEnv for Forecaster<'_> {
    fn u8(&self, address: usize) -> u8 {
        self.mem.u8(address)
    }

    fn u16(&self, address: usize) -> u16 {
        self.mem.u16(address)
    }

    fn u32(&self, address: usize) -> u32 {
        self.mem.u32(address)
    }

    fn u64(&self, address: usize) -> u64 {
        match self.journal.iter().rev().find(|(at, _)| *at == address) {
            Some((_, value)) => *value,
            None => self.mem.u64(address),
        }
    }

    fn set_u64(&mut self, address: usize, value: u64) {
        self.journal.push((address, value));
    }

    fn copy(&mut self, _from: usize, _to: usize, _len: usize) {}

    fn command_list(&mut self, ctx: usize, class: ContextClass) -> usize {
        self.mem.u64(ctx + class.command_list()) as usize
    }

    fn pre_bind(&mut self, _ctx: usize, _class: ContextClass) {}

    fn fresh_table(&mut self, _ctx: usize, _class: ContextClass, _layout: usize, _descriptors: u32, cached_at: usize) -> u64 {
        self.fresh.push((self.cmds.len(), cached_at));
        0
    }

    fn emit(&mut self, _list: usize, cmd: RecordCmd) {
        self.cmds.push(cmd);
    }
}

fn heap_indirect(globals: &Globals, mem: &dyn Memory, signature: Signature, address: u64) -> RecordCmd {
    single_indirect(
        mem.u64(globals.signature(signature)),
        mem.u64(globals.indirect_heap_buffer),
        address.wrapping_sub(mem.u64(globals.indirect_heap_base)),
    )
}

pub(crate) fn forecast(globals: &Globals, mem: &dyn Memory, site: usize, args: [u64; 5]) -> Forecast {
    let probe = Probe::of(site);
    let [first, b, c, d, e] = args;
    let ctx = first as usize;
    let low = |value: u64| value as u32;
    let mut fresh = Vec::new();
    let mut flushed = |flush: &dyn Fn(&mut Forecaster)| {
        let mut env = Forecaster::new(mem);
        flush(&mut env);
        fresh = std::mem::take(&mut env.fresh);
        env.cmds
    };
    let record: Vec<RecordCmd> = match probe {
        Probe::RootArgs => flushed(&|env| flush_root_args(env, ctx, b)),
        Probe::ComputeState(class) => flushed(&|env| flush_compute_state(env, ctx, class)),
        Probe::IaState => {
            let mut cmds = Vec::new();
            decode_ia_state(mem, ctx, b, |cmd| cmds.push(cmd));
            cmds
        }
        Probe::Dispatch(_) => vec![RecordCmd::Dispatch { x: low(b), y: low(c), z: low(d) }],
        Probe::ReapplyCached => {
            let object = mem.u64(ctx + ctx_field::CACHED_RESOURCE) as usize;
            let bound = object != 0 && mem.u64(ctx + ContextClass::Gfx.command_list()) != 0;
            bound.then(|| decode_cached_resource(mem, object)).into_iter().collect()
        }
        Probe::SetCached if mem.u64(ctx + ctx_field::CACHED_RESOURCE) == b => Vec::new(),
        Probe::SetCached => vec![decode_cached_resource(mem, b as usize)],
        Probe::Draw => vec![plan_draw(mem.u8(ctx + ctx_field::TOPOLOGY), low(b), low(c), low(d)).cmd],
        Probe::DrawIndexedSingle => vec![RecordCmd::DrawIndexedInstanced {
            index_count: low(b),
            instance_count: 1,
            start_index: low(c),
            base_vertex: low(d) as i32,
            start_instance: 0,
        }],
        Probe::DrawIndexed => vec![RecordCmd::DrawIndexedInstanced {
            index_count: low(b),
            instance_count: low(c),
            start_index: low(d),
            base_vertex: low(e) as i32,
            start_instance: 0,
        }],
        Probe::DispatchMesh => vec![RecordCmd::DispatchMesh { x: low(b), y: 1, z: 1 }],
        Probe::IndirectItem { .. } if b == 0 => Vec::new(),
        Probe::IndirectItem { signature, .. } => {
            let (arguments, offset) = decode_indirect_item(mem, b as usize, low(c));
            vec![single_indirect(mem.u64(globals.signature(signature)), arguments, offset)]
        }
        Probe::IndirectHeap { signature, offset, .. } => {
            let address = if offset { b.wrapping_add(low(c) as u64) } else { b };
            vec![heap_indirect(globals, mem, signature, address)]
        }
        Probe::Step3(step3) => {
            let cmds = sga_step3::forecast(mem, &sga_step3::NATIVE_TARGETS[step3], [first, b]);
            return Forecast { cmds: cmds.into_iter().map(Expected::Step3).collect(), gated: false, fresh };
        }
        Probe::Step4(step4) => {
            let cmds = sga_step4::forecast(mem, &globals.step4, &sga_step4::NATIVE_TARGETS[step4], [first, b]);
            return Forecast { cmds: cmds.into_iter().map(Expected::Step4).collect(), gated: false, fresh };
        }
    };
    Forecast { cmds: record.into_iter().map(Expected::Record).collect(), gated: probe.gated(), fresh }
}

fn settle(mem: &dyn Memory, ctx: usize, forecast: Forecast) -> Vec<Expected> {
    if forecast.gated && mem.u64(ctx + ctx_field::PIPELINE) == 0 {
        return Vec::new();
    }
    let mut cmds = forecast.cmds;
    for (index, cached_at) in forecast.fresh {
        if let Some(Expected::Record(RecordCmd::RootDescriptorTable { base, .. })) = cmds.get_mut(index) {
            *base = mem.u64(cached_at);
        }
    }
    cmds
}

const TAPPED: [usize; 33] = [
    sga_step3::list_slot::CLOSE,
    list_slot::DRAW_INSTANCED,
    list_slot::DRAW_INDEXED_INSTANCED,
    list_slot::DISPATCH,
    list_slot::PRIMITIVE_TOPOLOGY,
    list_slot::STENCIL_REF,
    list_slot::PIPELINE_STATE,
    list_slot::COMPUTE_ROOT_SIGNATURE,
    list_slot::COMPUTE_ROOT_TABLE,
    list_slot::GRAPHICS_ROOT_TABLE,
    list_slot::COMPUTE_ROOT_CONSTANTS,
    list_slot::GRAPHICS_ROOT_CONSTANTS,
    list_slot::COMPUTE_ROOT_SRV,
    list_slot::GRAPHICS_ROOT_SRV,
    list_slot::COMPUTE_ROOT_UAV,
    list_slot::GRAPHICS_ROOT_UAV,
    list_slot::INDEX_BUFFER,
    list_slot::VERTEX_BUFFERS,
    list_slot::EXECUTE_INDIRECT,
    sga_step3::list_slot::COPY_RESOURCE_X,
    list_slot::SHADING_RATE_IMAGE,
    list_slot::DISPATCH_MESH,
    sga_step3::list_slot::RESET_X,
    sga_step3::list_slot::BARRIER_GROUPS,
    sga_step4::list_slot::SET_DESCRIPTOR_HEAPS,
    sga_step4::list_slot::PACKED_STATE,
    sga_step4::list_slot::PIPELINE_SYNC,
    sga_step5::list_slot::BEGIN_QUERY,
    sga_step5::list_slot::END_QUERY,
    sga_step5::list_slot::RESOLVE_QUERY_DATA,
    sga_step5::list_slot::WRITE_VALUE32,
    sga_step5::list_slot::WRITE_VALUE64,
    sga_step5::list_slot::WAIT_VALUE64,
];

pub(crate) type SlotFn = unsafe extern "win64" fn(*mut usize, u64, u64, u64, u64, u64, u64) -> u64;

struct Tap {
    table: usize,
    originals: [usize; TAPPED.len()],
    state: TapState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TapState {
    serial: usize,
    blind: bool,
}

static TAPS: RwLock<Vec<Tap>> = RwLock::new(Vec::new());
static TAP_SERIAL: AtomicUsize = AtomicUsize::new(0);

fn tap_state(table: usize) -> Option<TapState> {
    let taps = TAPS.read().unwrap_or_else(PoisonError::into_inner);
    taps.iter().find(|tap| tap.table == table).map(|tap| tap.state)
}

fn tapped_original(table: usize, index: usize) -> usize {
    let taps = TAPS.read().unwrap_or_else(PoisonError::into_inner);
    taps.iter().find(|tap| tap.table == table).map_or(0, |tap| tap.originals[index])
}

#[cfg(windows)]
static WRITE_ENTRY_LOCK: Mutex<()> = Mutex::new(());

#[cfg(windows)]
pub(crate) unsafe fn write_entry(at: usize, value: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let _guard = WRITE_ENTRY_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let mut old = 0;
    unsafe {
        if VirtualProtect(at as *const _, size_of::<usize>(), PAGE_READWRITE, &mut old) == 0 {
            return false;
        }
        (*(at as *const AtomicUsize)).store(value, Release);
        let _ = VirtualProtect(at as *const _, size_of::<usize>(), old, &mut old);
    }
    true
}

#[cfg(not(windows))]
pub(crate) unsafe fn write_entry(at: usize, value: usize) -> bool {
    unsafe { (*(at as *const AtomicUsize)).store(value, Release) };
    true
}

unsafe fn tap(table: usize) -> TapState {
    if let Some(state) = tap_state(table) {
        return state;
    }
    let mut taps = TAPS.write().unwrap_or_else(PoisonError::into_inner);
    if let Some(tap) = taps.iter().find(|tap| tap.table == table) {
        return tap.state;
    }
    let originals = TAPPED.map(|slot| unsafe { ((table + slot) as *const usize).read() });
    let pending = TapState { serial: usize::MAX, blind: false };
    taps.push(Tap { table, originals, state: pending });
    let mut blind = false;
    for (slot, spy) in TAPPED.iter().zip(spies()) {
        blind |= !unsafe { write_entry(table + slot, spy) };
    }
    let state = TapState { serial: TAP_SERIAL.fetch_add(1, AcqRel) + 1, blind };
    if let Some(tap) = taps.last_mut() {
        tap.state = state;
    }
    state
}

struct Seen {
    list: usize,
    put: usize,
    named: Option<Named>,
}

struct Open {
    slots: &'static [usize],
    seen: Vec<Seen>,
    nested: Vec<(usize, Range<usize>)>,
}

thread_local! {
    static SPANS: RefCell<Vec<Open>> = const { RefCell::new(Vec::new()) };
}

fn observe(list: usize, slot: usize, args: [u64; 6]) {
    let _ = SPANS.try_with(|spans| {
        let Ok(mut spans) = spans.try_borrow_mut() else {
            return;
        };
        let Some(open) = spans.iter_mut().rev().find(|open| open.slots.contains(&slot)) else {
            return;
        };
        let mem = unsafe { ProcessMemory::new() };
        let call = SlotCall { slot, args };
        let named = match RecordCmd::from_slot_call(&call, &mem) {
            Ok(cmd) => Some(cmd.fields()),
            Err(_) => match Step3Cmd::from_slot_call(&call, &mem) {
                Ok(cmd) => Some(cmd.fields()),
                Err(_) => match Step4Cmd::from_slot_call(&call, &mem) {
                    Ok(cmd) => Some(cmd.fields()),
                    Err(_) => sga_step5::decode_list_call(&call).map(|cmd| cmd.fields()),
                },
            },
        };
        open.seen.push(Seen { list, put: mem.u64(list + list_field::PUT) as usize, named });
    });
}

unsafe extern "win64" fn spy<const INDEX: usize>(this: *mut usize, a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 {
    let original = tapped_original(unsafe { this.read() }, INDEX);
    observe(this as usize, TAPPED[INDEX], [a, b, c, d, e, f]);
    if original == 0 {
        return 0;
    }
    unsafe { std::mem::transmute::<usize, SlotFn>(original)(this, a, b, c, d, e, f) }
}

macro_rules! indexed {
    ($function:ident: $($index:literal)*) => {
        [$($function::<$index> as *const () as usize),*]
    };
}

pub(crate) use indexed;

fn spies() -> [usize; TAPPED.len()] {
    indexed!(spy: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32)
}

fn open_span(slots: &'static [usize]) {
    let _ = SPANS.try_with(|spans| spans.borrow_mut().push(Open { slots, seen: Vec::new(), nested: Vec::new() }));
}

fn close_span(list: usize, written: Range<usize>) -> Option<Open> {
    SPANS
        .try_with(|spans| {
            let mut spans = spans.borrow_mut();
            let open = spans.pop();
            if let Some(parent) = spans.last_mut().filter(|_| list != 0 && !written.is_empty()) {
                parent.nested.push((list, written));
            }
            open
        })
        .ok()
        .flatten()
}

fn wire_slots(wire: &Wire) -> &'static [usize] {
    match wire {
        Wire::PrimitiveTopology { .. } => &[list_slot::PRIMITIVE_TOPOLOGY],
        Wire::StencilRef { .. } => &[list_slot::STENCIL_REF],
        Wire::IndexBuffer { .. } => &[list_slot::INDEX_BUFFER],
        Wire::VertexBuffers { .. } => &[list_slot::VERTEX_BUFFERS],
        Wire::DrawInstanced { .. } => &[list_slot::DRAW_INSTANCED],
        Wire::DrawIndexedInstanced { .. } => &[list_slot::DRAW_INDEXED_INSTANCED],
        Wire::Dispatch { .. } => &[list_slot::DISPATCH],
        Wire::RootArg { stage: RootStage::Graphics, .. } => &ROOT_ARG_SLOTS,
        Wire::RootArg { stage: RootStage::Compute, .. } => &COMPUTE_ROOT_ARG_SLOTS,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Verdict {
    Matched,
    Mismatched(Vec<Drift>),
    Unverified,
}

impl Verdict {
    fn with_state(self, mut state: Vec<Drift>) -> Self {
        match self {
            verdict if state.is_empty() => verdict,
            Self::Mismatched(mut drifts) => {
                drifts.append(&mut state);
                Self::Mismatched(drifts)
            }
            Self::Matched | Self::Unverified => Self::Mismatched(state),
        }
    }
}

struct Entry {
    list: usize,
    put: usize,
    serial: usize,
    blind: bool,
}

struct Heard {
    at: usize,
    packet: bool,
    named: Named,
}

fn packets_heard(mem: &dyn Memory, list: usize, written: Range<usize>, open: &Open) -> Option<Vec<Heard>> {
    if written.is_empty() {
        return Some(Vec::new());
    }
    let bytes = unsafe { std::slice::from_raw_parts(written.start as *const u8, written.len()) };
    let packets = parse_packets(bytes).ok()?;
    let headers = RootHeaders::read(mem, list, ROOT_HEADER_COUNT);
    let mut heard = Vec::new();
    let mut at = written.start;
    for packet in &packets {
        let here = at;
        at += 4 + 4 * packet.payload.len();
        if open.nested.iter().any(|(nested, range)| *nested == list && range.contains(&here)) {
            continue;
        }
        match Wire::from_packet(packet, &headers) {
            Ok(wire) if wire_slots(&wire).iter().any(|slot| open.slots.contains(slot)) => {
                heard.push(Heard { at: here, packet: true, named: wire.fields() });
            }
            Ok(_) | Err(ParityError::UnknownOpcode { .. }) => {}
            Err(_) => return None,
        }
    }
    Some(heard)
}

fn judge(globals: &Globals, mem: &dyn Memory, site: usize, args: [u64; 5], entry: &Entry, forecast: Forecast, open: Open) -> Verdict {
    let probe = Probe::of(site);
    if entry.blind {
        return Verdict::Unverified;
    }
    let list = if entry.list != 0 { entry.list } else { probe.list(mem, args) };
    let mut heard = Vec::new();
    if entry.list == 0 && list != 0 {
        let state = unsafe { tap(mem.u64(list) as usize) };
        let blind_to_packets = probe.has_packets() && mem.u64(list + list_field::PUT) < mem.u64(list + list_field::LIMIT);
        if state.blind || state.serial > entry.serial || blind_to_packets || probe.forecast_goes_stale_on_list_open() {
            return Verdict::Unverified;
        }
    } else if list != 0 && probe.has_packets() {
        let end = mem.u64(list + list_field::PUT) as usize;
        if end < entry.put || end - entry.put > MAX_STREAM_BYTES {
            return Verdict::Unverified;
        }
        match packets_heard(mem, list, entry.put..end, &open) {
            Some(packets) => heard = packets,
            None => return Verdict::Unverified,
        }
    }
    let wrote_packets = !heard.is_empty();
    for seen in open.seen {
        if list != 0 && seen.list != list {
            continue;
        }
        let Some(named) = seen.named else {
            return Verdict::Unverified;
        };
        heard.push(Heard { at: seen.put, packet: false, named });
    }
    heard.sort_by_key(|item| (item.at, item.packet));

    let mut expected = settle(mem, args[0] as usize, forecast);
    let unbound_index_buffer = Expected::Record(RecordCmd::IndexBuffer { view: None });
    if wrote_packets && !heard.iter().any(|item| !item.packet && item.named.0 == "IndexBuffer") {
        expected.retain(|cmd| *cmd != unbound_index_buffer);
    }
    let native = expected
        .iter()
        .enumerate()
        .map(|(index, cmd)| match heard.get(index) {
            Some(item) if item.packet => cmd.packed(mem, globals.image).unwrap_or_else(|| cmd.called()),
            _ => cmd.called(),
        })
        .collect();
    match compare_all(native, heard.into_iter().map(|item| item.named).collect()) {
        Ok(()) => Verdict::Matched,
        Err(drifts) => Verdict::Mismatched(drifts),
    }
}

struct Counters {
    calls: AtomicU64,
    matched: AtomicU64,
    mismatched: AtomicU64,
    unverified: AtomicU64,
}

impl Counters {
    #[allow(clippy::declare_interior_mutable_const)]
    const ZERO: Self = Self {
        calls: AtomicU64::new(0),
        matched: AtomicU64::new(0),
        mismatched: AtomicU64::new(0),
        unverified: AtomicU64::new(0),
    };
}

static COUNTERS: [Counters; SITE_COUNT] = [Counters::ZERO; SITE_COUNT];
static FIRST_MISMATCH: [Mutex<Option<Vec<Drift>>>; SITE_COUNT] = [const { Mutex::new(None) }; SITE_COUNT];
static TRAMPS: [AtomicUsize; SITE_COUNT] = [const { AtomicUsize::new(0) }; SITE_COUNT];

/// One site's counters at a point in time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SiteCounts {
    pub calls: u64,
    pub matched: u64,
    pub mismatched: u64,
    pub unverified: u64,
}

/// The counters of `site`.
pub fn counts(site: usize) -> SiteCounts {
    let counters = &COUNTERS[site];
    SiteCounts {
        calls: counters.calls.load(Relaxed),
        matched: counters.matched.load(Relaxed),
        mismatched: counters.mismatched.load(Relaxed),
        unverified: counters.unverified.load(Relaxed),
    }
}

/// The field differences of the first call of `site` whose recording drifted from the title's.
pub fn first_mismatch(site: usize) -> Option<Vec<Drift>> {
    FIRST_MISMATCH[site].lock().unwrap_or_else(PoisonError::into_inner).clone()
}

/// The wrapped sites that ran, each as the title entry it wraps and its counters.
pub fn summary() -> Vec<(&'static Baked, SiteCounts)> {
    (0..SITE_COUNT).map(|site| (baked(site), counts(site))).filter(|(_, seen)| seen.calls != 0).collect()
}

static EXIT_SUMMARISED: AtomicBool = AtomicBool::new(false);

fn exit_summary() -> Option<Vec<(&'static Baked, SiteCounts)>> {
    if EXIT_SUMMARISED.swap(true, AcqRel) { None } else { Some(summary()) }
}

/// Logs one line per wrapped site that ran.
pub fn log_summary() {
    log_sites(summary());
}

/// Logs the summary on the first exit path that reaches it and nothing on a later one.
pub fn log_exit_summary() {
    if let Some(sites) = exit_summary() {
        log_sites(sites);
        sga_step5::log_batch_check_summaries();
    }
}

fn log_sites(sites: Vec<(&'static Baked, SiteCounts)>) {
    for (baked, seen) in sites {
        tracing::info!(
            site = baked.export,
            rva = format_args!("{:#x}", baked.rva),
            calls = seen.calls,
            matched = seen.matched,
            mismatched = seen.mismatched,
            unverified = seen.unverified,
            "sga live check summary"
        );
    }
}

fn count(site: usize, verdict: Verdict) {
    let counters = &COUNTERS[site];
    match verdict {
        Verdict::Matched => counters.matched.fetch_add(1, Relaxed),
        Verdict::Unverified => counters.unverified.fetch_add(1, Relaxed),
        Verdict::Mismatched(drifts) => {
            let mut first = FIRST_MISMATCH[site].lock().unwrap_or_else(PoisonError::into_inner);
            if first.is_none() {
                let baked = baked(site);
                for drift in &drifts {
                    tracing::warn!(
                        site = baked.export,
                        rva = format_args!("{:#x}", baked.rva),
                        command = drift.command,
                        field = drift.field,
                        element = drift.element,
                        native = format_args!("{:#x}", drift.native),
                        xbox = format_args!("{:#x}", drift.xbox),
                        "sga live check: first mismatch"
                    );
                }
                *first = Some(drifts);
            }
            counters.mismatched.fetch_add(1, Relaxed)
        }
    };
    let calls = counters.calls.fetch_add(1, Relaxed) + 1;
    if calls >= SUMMARY_FROM && calls.is_power_of_two() {
        log_summary();
    }
}

pub(crate) unsafe fn checked(site: usize, globals: &Globals, args: [u64; 5], original: impl FnOnce() -> u64) -> u64 {
    let mem = unsafe { ProcessMemory::new() };
    let probe = Probe::of(site);
    let list = probe.list(&mem, args);
    let mut entry = Entry { list, put: 0, serial: TAP_SERIAL.load(Acquire), blind: false };
    if list != 0 {
        entry.blind = unsafe { tap(mem.u64(list) as usize) }.blind;
        entry.put = mem.u64(list + list_field::PUT) as usize;
    }
    let step4_device = probe.step4().filter(|target| !target.kind.device_slots().is_empty());
    let device_hears = step4_device.is_some_and(|target| unsafe {
        sga_step4::tap_device(&mem, &globals.step4, target.kind, args)
    });
    let forecast = forecast(globals, &mem, site, args);
    let before = probe.step4().map(|target| (target, sga_step4::snapshot(&mem, &globals.step4, target, args)));
    open_span(probe.slots());
    if let Some(target) = step4_device {
        sga_device_tap::listen(target.kind.device_slots(), sga_step4::decode_device_call);
    }
    let result = original();
    let device_heard = step4_device.and_then(|_| sga_device_tap::heard());
    let end = if list == 0 { 0 } else { mem.u64(list + list_field::PUT) as usize };
    let Some(open) = close_span(list, entry.put..end.max(entry.put)) else {
        count(site, Verdict::Unverified);
        return result;
    };
    let state = match &before {
        Some((target, before)) => sga_step4::state_drift(&mem, &globals.step4, target, args, before, result),
        None => Vec::new(),
    };
    let verdict = if let Some(target) = step4_device {
        match (sga_step4::device_forecast(&mem, &globals.step4, target, args, result), device_heard) {
            (Some(expected), Some(heard)) if device_hears => match compare_all(expected, heard) {
                Ok(()) => Verdict::Matched,
                Err(drifts) => Verdict::Mismatched(drifts),
            },
            _ => Verdict::Unverified,
        }
    } else {
        judge(globals, &mem, site, args, &entry, forecast, open)
    };
    count(site, verdict.with_state(state));
    result
}

pub(crate) unsafe fn checked_device(site: usize, globals: &Globals, args: [u64; 6], original: impl FnOnce() -> u64) -> u64 {
    let Some(kind) = device_kind(site) else {
        return original();
    };
    let mem = unsafe { ProcessMemory::new() };
    let at = &globals.step4b;
    let hears = unsafe { sga_step4b::tap_device(&mem, at, kind) };
    let before = sga_step4b::snapshot(&mem, kind, args);
    sga_device_tap::listen(kind.slots(), kind.decoder());
    let result = original();
    let heard = sga_device_tap::heard();
    let returned = kind.returned(result);
    let verdict = match (sga_step4b::expected(&mem, at, kind, args, &before, result), heard) {
        (Some(effects), Some(heard)) if hears => {
            let calls = match compare_all(effects.calls_through(kind.slots()), heard) {
                Ok(()) => Verdict::Matched,
                Err(drifts) => Verdict::Mismatched(drifts),
            };
            calls.with_state(effects.drift(&mem, kind.name(), returned))
        }
        (Some(effects), _) => Verdict::Unverified.with_state(effects.drift(&mem, kind.name(), returned)),
        (None, _) => Verdict::Unverified,
    };
    count(site, verdict);
    result
}

#[cfg(windows)]
fn live_title_tls_block() -> usize {
    if larp_loader::title_tls_index().is_some() {
        unsafe { super::sync::current_title_tls_block() as usize }
    } else {
        0
    }
}

#[cfg(not(windows))]
fn live_title_tls_block() -> usize {
    0
}

pub(crate) unsafe fn checked_step5_with_tls(
    site: usize,
    globals: &Globals,
    args: &[u64],
    tls_block: usize,
    original: impl FnOnce() -> u64,
) -> u64 {
    let Some(target) = step5_target(site) else {
        return original();
    };
    let kind = target.kind;
    let mem = unsafe { ProcessMemory::new() };
    let at = &globals.step5;
    let before = sga_step5::snapshot(&mem, at, kind, args, tls_block);

    if !kind.device_slots().is_empty() {
        let hears = unsafe { sga_step5::tap_device(&mem, at, kind) };
        sga_device_tap::listen(kind.device_slots(), sga_step5::decode_device_call_named);
        let result = original();
        let heard = sga_device_tap::heard();
        let verdict = match (sga_step5::forecast_device_calls(&mem, at, kind, args, &before), heard) {
            (Some(expected), Some(heard)) if hears => {
                let calls = match compare_all(expected, heard) {
                    Ok(()) => Verdict::Matched,
                    Err(drifts) => Verdict::Mismatched(drifts),
                };
                match sga_step5::verify_state(&mem, at, kind, args, &before, result) {
                    sga_step5::StateCheck::Matched => calls,
                    sga_step5::StateCheck::Unverified => Verdict::Unverified,
                    sga_step5::StateCheck::Mismatched(drifts) => calls.with_state(drifts),
                }
            }
            _ => Verdict::Unverified,
        };
        count(site, verdict);
        return result;
    }

    if !kind.list_slots().is_empty() {
        let list = kind.watched_list(&mem, args[0]);
        let mut blind = false;
        if list != 0 {
            let tbl = mem.u64(list) as usize;
            blind = tbl == 0 || unsafe { tap(tbl) }.blind;
        }
        open_span(kind.list_slots());
        let result = original();
        let open = close_span(0, 0..0);
        let verdict = match (sga_step5::forecast_list_calls(&mem, at, kind, args, &before), open) {
            (Some(expected), Some(open)) => {
                if expected.is_empty() && open.seen.is_empty() {
                    Verdict::Matched
                } else if list == 0 || blind {
                    Verdict::Unverified
                } else {
                    let actual: Vec<_> = open.seen.into_iter().filter_map(|s| s.named).collect();
                    match sga_step5::compare_list_named(&expected, &actual) {
                        Ok(()) => Verdict::Matched,
                        Err(drifts) => Verdict::Mismatched(drifts),
                    }
                }
            }
            _ => Verdict::Unverified,
        };
        count(site, verdict);
        return result;
    }

    let result = original();
    let verdict = match sga_step5::verify_state(&mem, at, kind, args, &before, result) {
        sga_step5::StateCheck::Matched => Verdict::Matched,
        sga_step5::StateCheck::Unverified => Verdict::Unverified,
        sga_step5::StateCheck::Mismatched(drifts) => Verdict::Mismatched(drifts),
    };
    count(site, verdict);
    result
}

pub(crate) unsafe fn checked_step5_b2(
    site: usize,
    globals: &Globals,
    args: &[u64],
    original: impl FnOnce() -> u64,
) -> u64 {
    let Some(target) = step5_b2_target(site) else {
        return original();
    };
    let kind = target.kind;
    let mem = unsafe { ProcessMemory::new() };
    let at = &globals.step5_b2;
    let before = sga_step5_b2::snapshot(&mem, at, kind, args);

    if !kind.device_slots().is_empty() {
        let dev = mem.u64(at.device) as usize;
        let hears = dev != 0 && {
            let tbl = mem.u64(dev) as usize;
            tbl != 0 && unsafe { sga_device_tap::DeviceTap::install(tbl) }
        };
        sga_device_tap::listen(kind.device_slots(), sga_step5_b2::decode_device);
        let result = original();
        let heard = sga_device_tap::heard();
        let verdict = match (sga_step5_b2::expected_device(kind, &before), heard) {
            (Some(expected), Some(heard)) if hears => {
                let calls = match compare_all(expected, heard) {
                    Ok(()) => Verdict::Matched,
                    Err(drifts) => Verdict::Mismatched(drifts),
                };
                match sga_step5_b2::verify_state(&mem, at, kind, args, &before, result) {
                    sga_step5::StateCheck::Matched => calls,
                    sga_step5::StateCheck::Unverified => Verdict::Unverified,
                    sga_step5::StateCheck::Mismatched(drifts) => calls.with_state(drifts),
                }
            }
            _ => Verdict::Unverified,
        };
        count(site, verdict);
        return result;
    }

    let result = original();
    let verdict = match sga_step5_b2::verify_state(&mem, at, kind, args, &before, result) {
        sga_step5::StateCheck::Matched => Verdict::Matched,
        sga_step5::StateCheck::Unverified => Verdict::Unverified,
        sga_step5::StateCheck::Mismatched(drifts) => Verdict::Mismatched(drifts),
    };
    count(site, verdict);
    result
}

type TitleFn = unsafe extern "win64" fn(u64, u64, u64, u64, u64, u64) -> u64;
type TitleFn9 = unsafe extern "win64" fn(u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64;
type TitleFn10 = unsafe extern "win64" fn(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64;

unsafe extern "win64" fn runner<const SITE: usize>(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 {
    let original = super::bridge::host_original(baked(SITE).rva).unwrap_or_else(|| TRAMPS[SITE].load(Acquire));
    if original == 0 {
        return 0;
    }
    let original = unsafe { std::mem::transmute::<usize, TitleFn>(original) };
    let title = || unsafe { original(a, b, c, d, e, f) };
    match GLOBALS.get() {
        Some(globals) if STEP5_B2_SITES.contains(&SITE) => unsafe {
            checked_step5_b2(SITE, globals, &[a, b, c, d, e, f], title)
        },
        Some(globals) if STEP5_B1_SITES.contains(&SITE) => unsafe {
            checked_step5_with_tls(SITE, globals, &[a, b, c, d, e, f], live_title_tls_block(), title)
        },
        Some(globals) if STEP4B_SITES.contains(&SITE) => unsafe { checked_device(SITE, globals, [a, b, c, d, e, f], title) },
        Some(globals) => unsafe { checked(SITE, globals, [a, b, c, d, e], title) },
        None => title(),
    }
}

unsafe extern "win64" fn runner9<const SITE: usize>(
    a: u64,
    b: u64,
    c: u64,
    d: u64,
    e: u64,
    f: u64,
    g: u64,
    h: u64,
    i: u64,
) -> u64 {
    let original = super::bridge::host_original(baked(SITE).rva).unwrap_or_else(|| TRAMPS[SITE].load(Acquire));
    if original == 0 {
        return 0;
    }
    let original = unsafe { std::mem::transmute::<usize, TitleFn9>(original) };
    let title = || unsafe { original(a, b, c, d, e, f, g, h, i) };
    match GLOBALS.get() {
        Some(globals) => unsafe {
            checked_step5_with_tls(SITE, globals, &[a, b, c, d, e, f, g, h, i], live_title_tls_block(), title)
        },
        None => title(),
    }
}

unsafe extern "win64" fn runner10<const SITE: usize>(
    a: u64,
    b: u64,
    c: u64,
    d: u64,
    e: u64,
    f: u64,
    g: u64,
    h: u64,
    i: u64,
    j: u64,
) -> u64 {
    let original = super::bridge::host_original(baked(SITE).rva).unwrap_or_else(|| TRAMPS[SITE].load(Acquire));
    if original == 0 {
        return 0;
    }
    let original = unsafe { std::mem::transmute::<usize, TitleFn10>(original) };
    let title = || unsafe { original(a, b, c, d, e, f, g, h, i, j) };
    match GLOBALS.get() {
        Some(globals) => unsafe {
            checked_step5_b2(SITE, globals, &[a, b, c, d, e, f, g, h, i, j], title)
        },
        None => title(),
    }
}

const BUFFER_NEW_RW_SITE: usize = STEP5_B1_SITES.start + 1;
const TEX_CREATE_OR_REUSE_SITE: usize = STEP5_B2_SITES.start + 2;

const _: () = {
    assert!(
        sga_step5::NATIVE_TARGETS[BUFFER_NEW_RW_SITE - STEP5_B1_SITES.start].baked.rva
            == sga_step5::title_rva::BUFFER_NEW_RW
    );
    assert!(
        sga_step5_b2::NATIVE_TARGETS[TEX_CREATE_OR_REUSE_SITE - STEP5_B2_SITES.start].baked.rva
            == sga_step5_b2::title_rva::TEX_CREATE_OR_REUSE
    );
};

fn runners() -> [usize; SITE_COUNT] {
    let mut table = indexed!(
        runner: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40
        41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65
        66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84
        85 86 87 88 89 90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107
    );
    table[BUFFER_NEW_RW_SITE] = runner9::<BUFFER_NEW_RW_SITE> as *const () as usize;
    table[TEX_CREATE_OR_REUSE_SITE] = runner10::<TEX_CREATE_OR_REUSE_SITE> as *const () as usize;
    table
}

#[cfg(windows)]
pub(crate) unsafe fn install(base: usize, size: usize, sites: Range<usize>) -> usize {
    let _ = GLOBALS.set(Globals::from_image(base));
    let runners = runners();
    let mut installed = 0;
    for site in sites {
        let baked = baked(site);
        if device_kind(site).is_some_and(sga_step4b::Step4bKind::host_owned) {
            tracing::info!(
                site = baked.export,
                rva = format_args!("{:#x}", baked.rva),
                "sga live check: skipped host-owned entry (replaced by larp::pieces)"
            );
            continue;
        }
        if super::bridge::recomp_owns(baked.rva) {
            tracing::info!(site = baked.export, rva = format_args!("{:#x}", baked.rva), "sga live check: entry already owned, left as it is");
            continue;
        }
        let (prologue, fallback_len) = if let Some(t) = step5_target(site) {
            (t.verify_prologue(), t.fallback_len)
        } else if let Some(t) = step5_b2_target(site) {
            (t.verify_prologue(), t.fallback_len)
        } else {
            (baked.prologue.as_slice(), None)
        };
        let target = super::FunctionTarget { name: baked.export, offset: baked.rva, prologue, replacement: runners[site] };
        match unsafe { super::install_wrapper_with_len(base, size, &target, &TRAMPS[site], fallback_len) } {
            super::RecompStatus::Done => installed += 1,
            status => {
                tracing::warn!(site = baked.export, rva = format_args!("{:#x}", baked.rva), ?status, "sga live check: wrapper refused");
            }
        }
    }
    installed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sga_record::{
        DIRTY_INDEX_BUFFER, DIRTY_STENCIL_REF, FORMAT_R16_UINT, IndexBufferView, RootViewKind, TOPOLOGY_TRIANGLE_FAN, buffer_field,
        cached_object, layout_field, packet,
    };
    use crate::sga_step3::{BarrierGroup, COPY_WHOLE_RESOURCE_FLAGS, copied_object};

    const TITLE_RESULT: u64 = 0xfeed_f00d;
    const CTX_BYTES: usize = 0x4_8000;
    const COMPUTE_SHIFT: usize = crate::sga_record::COMPUTE_CONTEXT_SHIFT;

    unsafe extern "win64" fn sink(
        _this: *mut usize,
        _a: u64,
        _b: u64,
        _c: u64,
        _d: u64,
        _e: u64,
        _f: u64,
        _g: u64,
    ) -> u64 {
        0
    }

    fn block(bytes: usize) -> usize {
        Box::leak(vec![0u64; bytes.div_ceil(8)].into_boxed_slice()).as_mut_ptr() as usize
    }

    fn poke<T>(at: usize, value: T) {
        unsafe { (at as *mut T).write_unaligned(value) }
    }

    fn peek(at: usize) -> u64 {
        unsafe { (at as *const u64).read_unaligned() }
    }

    fn table() -> usize {
        Box::leak(Box::new([sink as *const () as usize; 160])).as_mut_ptr() as usize
    }

    fn list_with_room(table: usize, dwords: usize) -> usize {
        let list = block(0x600);
        let stream = block(0x100);
        poke(list, table as u64);
        poke(list + list_field::PUT, stream as u64);
        poke(list + list_field::LIMIT, (stream + 4 * dwords) as u64);
        list
    }

    fn list() -> usize {
        list_with_room(table(), 0)
    }

    fn ctx(class: ContextClass, list: usize) -> usize {
        let ctx = block(CTX_BYTES);
        poke(ctx + class.command_list(), list as u64);
        ctx
    }

    fn call(list: usize, slot: usize, args: &[u64]) -> u64 {
        let mut padded = [0u64; 7];
        padded[..args.len()].copy_from_slice(args);
        let [a, b, c, d, e, f, g] = padded;
        unsafe {
            let table = (list as *const usize).read();
            let method = std::mem::transmute::<usize, sga_device_tap::DeviceSlotFn>(((table + slot) as *const usize).read());
            method(list as *mut usize, a, b, c, d, e, f, g)
        }
    }

    fn write_packet(list: usize, header: u32, payload: &[u32]) {
        let put = peek(list + list_field::PUT) as usize;
        poke(put, header);
        for (index, dword) in payload.iter().enumerate() {
            poke(put + 4 + 4 * index, *dword);
        }
        poke(list + list_field::PUT, (put + 4 + 4 * payload.len()) as u64);
    }

    const fn header(opcode: u8, dwords: u32) -> u32 {
        (dwords - 1) << 16 | (opcode as u32) << 8
    }

    fn site(rva: usize) -> usize {
        site_of(rva).unwrap()
    }

    fn list_sites() -> Range<usize> {
        0..STEP4_SITES.end
    }

    fn run_returning(site: usize, globals: &Globals, args: &[u64], title: impl FnOnce() -> u64) -> u64 {
        let mut padded = [0u64; 5];
        padded[..args.len()].copy_from_slice(args);
        unsafe { checked(site, globals, padded, title) }
    }

    fn run(site: usize, globals: &Globals, args: &[u64], title: impl FnOnce()) -> u64 {
        run_returning(site, globals, args, || {
            title();
            TITLE_RESULT
        })
    }

    fn bound_heaps(main: u64, sampler: u64) -> Globals {
        let wrappers = block(0x100);
        let step4 = sga_step4::Addresses { main_heap_wrapper: wrappers, sampler_heap_wrapper: wrappers + 0x80, ..Default::default() };
        poke(wrappers + sga_step4::heap_wrapper::HEAP, main);
        poke(wrappers + 0x80 + sga_step4::heap_wrapper::HEAP, sampler);
        Globals { step4, ..Globals::default() }
    }

    struct LowPageTraps(ProcessMemory);

    impl LowPageTraps {
        fn mapped(address: usize) -> usize {
            assert!(address >= 0x1_0000, "read of unmapped {address:#x}");
            address
        }
    }

    impl Memory for LowPageTraps {
        fn u8(&self, address: usize) -> u8 {
            self.0.u8(Self::mapped(address))
        }

        fn u16(&self, address: usize) -> u16 {
            self.0.u16(Self::mapped(address))
        }

        fn u32(&self, address: usize) -> u32 {
            self.0.u32(Self::mapped(address))
        }

        fn u64(&self, address: usize) -> u64 {
            self.0.u64(Self::mapped(address))
        }
    }

    fn tally(calls: u64, matched: u64, mismatched: u64, unverified: u64) -> SiteCounts {
        SiteCounts { calls, matched, mismatched, unverified }
    }

    const fn drift(command: usize, field: &'static str, element: u32, native: u64, xbox: u64) -> Drift {
        Drift { command, field, element, native, xbox }
    }

    #[test]
    fn every_site_has_the_probe_of_its_title_entry() {
        assert_eq!(STEP2_SITES.len(), STEP2_TARGETS.len());
        assert_eq!(STEP3_SITES.len(), sga_step3::NATIVE_TARGETS.len());
        for (site, target) in STEP2_TARGETS.iter().enumerate() {
            assert_eq!(Probe::of(site).class(), target.class, "{:#x}", target.baked.rva);
            assert_eq!(site_of(target.baked.rva), Some(site));
        }
        for (step3, target) in sga_step3::NATIVE_TARGETS.iter().enumerate() {
            let site = STEP3_SITES.start + step3;
            assert_eq!(site_of(target.baked.rva), Some(site));
            assert_eq!(Probe::of(site).slots(), [target.slot]);
        }
        let probe_at = |rva| Probe::of(site(rva));
        assert_eq!(probe_at(0x3_2130), Probe::RootArgs);
        assert_eq!(probe_at(0x3_2520), Probe::IaState);
        assert_eq!(probe_at(0x5_75f0), Probe::ReapplyCached);
        assert_eq!(probe_at(0x248_c140), Probe::SetCached);
        assert_eq!(probe_at(0xb_fa70), Probe::Draw);
        assert_eq!(probe_at(0x27_4750), Probe::DrawIndexedSingle);
        assert_eq!(probe_at(0x248_ce00), Probe::DrawIndexed);
        assert_eq!(probe_at(0x555_e640), Probe::DispatchMesh);
        assert_eq!(probe_at(0x9_4360), item(ContextClass::Compute, Signature::DispatchComputeList, false));
        assert_eq!(probe_at(0x248_ca90), item(ContextClass::Gfx, Signature::DispatchGfxList, false));
        assert_eq!(probe_at(0x248_cd20), heap(ContextClass::Compute, Signature::DispatchComputeList, false));
        assert_eq!(probe_at(0x248_d000), item(ContextClass::Gfx, Signature::Draw, true));
        assert_eq!(probe_at(0x248_d1b0), heap(ContextClass::Gfx, Signature::Draw, true));
        assert_eq!(probe_at(0x248_d350), item(ContextClass::Gfx, Signature::DrawIndexed, true));
        assert_eq!(probe_at(0x248_d500), heap(ContextClass::Gfx, Signature::DrawIndexed, true));
        assert_eq!(probe_at(0x4e3_3e10), item(ContextClass::Gfx, Signature::Mesh, true));
        assert_eq!(probe_at(0x555_e800), heap(ContextClass::Gfx, Signature::Mesh, true));
        let every_slot_is_tapped = list_sites().all(|site| Probe::of(site).slots().iter().all(|slot| TAPPED.contains(slot)));
        assert!(every_slot_is_tapped);
        assert_eq!(STEP4B_SITES.len(), sga_step4b::NATIVE_TARGETS.len());
        for (step4b, target) in sga_step4b::NATIVE_TARGETS.iter().enumerate() {
            let site = STEP4B_SITES.start + step4b;
            assert_eq!(site_of(target.baked.rva), Some(site));
            assert_eq!(device_kind(site), Some(target.kind));
            assert!(target.kind.slots().iter().all(|slot| sga_device_tap::TAPPED.contains(slot)), "{:#x}", target.baked.rva);
        }
        assert_eq!((0..STEP4B_SITES.start).find_map(device_kind), None);
    }

    #[test]
    fn a_matching_slot_call_counts_matched_and_the_title_result_is_returned() {
        let site = site(0x5_6a20);
        let list = list();
        let ctx = ctx(ContextClass::Gfx, list);
        let result = run(site, &Globals::default(), &[ctx as u64, 3, 4, 5], || {
            call(list, list_slot::DISPATCH, &[3, 4, 5]);
        });
        assert_eq!(result, TITLE_RESULT);
        assert_eq!(counts(site), tally(1, 1, 0, 0));
        assert_eq!(first_mismatch(site), None);
    }

    #[test]
    fn a_single_drifted_field_is_counted_and_named_and_the_title_result_still_returned() {
        let site = site(0x13_e340);
        let list = list();
        let ctx = ctx(ContextClass::Compute, list);
        let result = run(site, &Globals::default(), &[ctx as u64, 3, 4, 5], || {
            call(list, list_slot::DISPATCH, &[3, 4, 6]);
        });
        assert_eq!(result, TITLE_RESULT);
        assert_eq!(counts(site), tally(1, 0, 1, 0));
        assert_eq!(first_mismatch(site), Some(vec![drift(0, "z", 0, 5, 6)]));
        run(site, &Globals::default(), &[ctx as u64, 3, 4, 5], || {
            call(list, list_slot::DISPATCH, &[9, 4, 5]);
        });
        assert_eq!(counts(site), tally(2, 0, 2, 0));
        assert_eq!(first_mismatch(site), Some(vec![drift(0, "z", 0, 5, 6)]));
    }

    #[test]
    fn a_command_the_title_never_recorded_is_a_mismatch() {
        let site = site(0x9_4360);
        let list = list();
        let ctx = ctx(ContextClass::Compute, list);
        let signature = block(8);
        poke(signature, 0x51_6000u64);
        let globals = Globals { signature_dispatch_compute_list: signature, ..Globals::default() };
        let item = block(0x40);
        poke(item + 0x10, 0x40u16);
        poke(item + 0x14, 0x100u32);
        poke(item + 0x20, 0x9_0000_2000u64);
        let args = [ctx as u64, item as u64, 0x20];
        run(site, &globals, &args, || {
            call(list, list_slot::EXECUTE_INDIRECT, &[0x51_6000, 1, 0x9_0000_2000, 0x120, 0, 0]);
        });
        assert_eq!(counts(site), tally(1, 1, 0, 0));
        run(site, &globals, &args, || {});
        assert_eq!(counts(site), tally(2, 1, 1, 0));
        assert_eq!(first_mismatch(site), Some(vec![drift(0, "command_count", 0, 1, 0)]));
    }

    #[test]
    fn a_drifted_packet_dword_is_counted_and_named() {
        let site = site(0x27_4750);
        let list = list_with_room(table(), 32);
        let ctx = ctx(ContextClass::Gfx, list);
        poke(ctx + ctx_field::PIPELINE, 0x7000u64);
        let args = [ctx as u64, 36, 12, 7];
        let draw = header(packet::DRAW_INDEXED, 5);
        run(site, &Globals::default(), &args, || {
            write_packet(list, header(0x99, 2), &[0xdead, 0xbeef]);
            write_packet(list, draw, &[1, 12, 36, 7, 0]);
        });
        assert_eq!(counts(site), tally(1, 1, 0, 0));
        run(site, &Globals::default(), &args, || write_packet(list, draw, &[1, 12, 36, 8, 0]));
        assert_eq!(counts(site), tally(2, 1, 1, 0));
        assert_eq!(first_mismatch(site), Some(vec![drift(0, "base_vertex", 0, 7, 8)]));
    }

    #[test]
    fn a_slot_call_keeps_its_place_among_packets() {
        let site = site(0x3_2520);
        let list = list_with_room(table(), 32);
        let ctx = ctx(ContextClass::Gfx, list);
        let buffer = block(0x40);
        poke(buffer + buffer_field::ELEMENT_COUNT, 100u32);
        poke(buffer + buffer_field::ELEMENT_SIZE, 2u16);
        poke(buffer + buffer_field::GPU_ADDRESS, 0x9000_1000u64);
        poke(ctx + ctx_field::INDEX_BUFFER, buffer as u64);
        poke(ctx + ctx_field::STENCIL_REF, 0x80u32);
        let view = block(16);
        poke(view, IndexBufferView { location: 0x9000_1000, size: 200, format: FORMAT_R16_UINT });
        let args = [ctx as u64, DIRTY_INDEX_BUFFER | DIRTY_STENCIL_REF];
        let stencil = header(packet::STENCIL_REF, 1);
        run(site, &Globals::default(), &args, || {
            call(list, list_slot::INDEX_BUFFER, &[view as u64]);
            write_packet(list, stencil, &[0x80]);
        });
        assert_eq!(counts(site), tally(1, 1, 0, 0));
        run(site, &Globals::default(), &args, || {
            write_packet(list, stencil, &[0x80]);
            call(list, list_slot::INDEX_BUFFER, &[view as u64]);
        });
        assert_eq!(counts(site), tally(2, 1, 1, 0));
        assert_eq!(first_mismatch(site), Some(vec![drift(0, "kind", 0, 0, 0), drift(1, "kind", 0, 0, 0)]));
    }

    #[test]
    fn a_list_made_during_the_call_is_unverified_until_its_table_is_tapped() {
        let site = site(0x248_c140);
        let table = table();
        let object = block(0x40);
        poke(object + cached_object::RESOURCE, 0x66_0000u64);
        let set = |ctx: usize| {
            run(site, &Globals::default(), &[ctx as u64, object as u64], || {
                let list = list_with_room(table, 0);
                poke(ctx + ContextClass::Gfx.command_list(), list as u64);
                poke(ctx + ctx_field::CACHED_RESOURCE, object as u64);
                call(list, list_slot::SHADING_RATE_IMAGE, &[0x66_0000]);
            })
        };
        assert_eq!(set(ctx(ContextClass::Gfx, 0)), TITLE_RESULT);
        assert_eq!(counts(site), tally(1, 0, 0, 1));
        set(ctx(ContextClass::Gfx, 0));
        assert_eq!(counts(site), tally(2, 1, 0, 1));
        let same = ctx(ContextClass::Gfx, list_with_room(table, 0));
        poke(same + ctx_field::CACHED_RESOURCE, object as u64);
        run(site, &Globals::default(), &[same as u64, object as u64], || {});
        assert_eq!(counts(site), tally(3, 2, 0, 1));
        assert_eq!(first_mismatch(site), None);
    }

    #[test]
    fn the_cached_resource_is_reapplied_only_onto_a_live_list() {
        let site = site(0x5_75f0);
        let list = list();
        let object = block(0x40);
        poke(object + cached_object::RESOURCE, 0x77_0000u64);
        let bound = ctx(ContextClass::Gfx, list);
        poke(bound + ctx_field::CACHED_RESOURCE, object as u64);
        run(site, &Globals::default(), &[bound as u64], || {
            call(list, list_slot::SHADING_RATE_IMAGE, &[0x77_0000]);
        });
        let listless = ctx(ContextClass::Gfx, 0);
        poke(listless + ctx_field::CACHED_RESOURCE, object as u64);
        run(site, &Globals::default(), &[listless as u64], || {});
        assert_eq!(counts(site), tally(2, 2, 0, 0));
        run(site, &Globals::default(), &[bound as u64], || {
            call(list, list_slot::SHADING_RATE_IMAGE, &[0x77_0001]);
        });
        assert_eq!(counts(site), tally(3, 2, 1, 0));
        assert_eq!(first_mismatch(site), Some(vec![drift(0, "resource", 0, 0x77_0000, 0x77_0001)]));
    }

    #[test]
    fn a_quad_draw_is_expected_indexed_and_only_with_a_pipeline_bound() {
        let site = site(0xb_fa70);
        let list = list();
        let ctx = ctx(ContextClass::Gfx, list);
        poke(ctx + ctx_field::TOPOLOGY, TOPOLOGY_TRIANGLE_FAN);
        let args = [ctx as u64, 8, 2, 40];
        run(site, &Globals::default(), &args, || {});
        assert_eq!(counts(site), tally(1, 1, 0, 0));
        poke(ctx + ctx_field::PIPELINE, 0x7000u64);
        run(site, &Globals::default(), &args, || {
            call(list, list_slot::DRAW_INDEXED_INSTANCED, &[18, 2, 0, 40, 0]);
        });
        assert_eq!(counts(site), tally(2, 2, 0, 0));
        run(site, &Globals::default(), &args, || {
            call(list, list_slot::DRAW_INSTANCED, &[8, 2, 40, 0]);
        });
        assert_eq!(counts(site), tally(3, 2, 1, 0));
        assert_eq!(first_mismatch(site), Some(vec![drift(0, "kind", 0, 0, 0)]));
    }

    #[test]
    fn a_heap_indirect_dispatch_is_expected_at_its_offset_into_the_heap() {
        let site = site(0x248_cbe0);
        let list = list();
        let ctx = ctx(ContextClass::Gfx, list);
        let cells = block(24);
        poke(cells, 0x51_7000u64);
        poke(cells + 8, 0x9_0000_0000u64);
        poke(cells + 16, 0x4_0000_0000u64);
        let globals = Globals {
            signature_dispatch_gfx_list: cells,
            indirect_heap_buffer: cells + 8,
            indirect_heap_base: cells + 16,
            ..Globals::default()
        };
        let args = [ctx as u64, 0x4_0000_1000, 0x30];
        run(site, &globals, &args, || {
            call(list, list_slot::EXECUTE_INDIRECT, &[0x51_7000, 1, 0x9_0000_0000, 0x1030, 0, 0]);
        });
        assert_eq!(counts(site), tally(1, 1, 0, 0));
        run(site, &globals, &args, || {
            call(list, list_slot::EXECUTE_INDIRECT, &[0x51_7000, 1, 0x9_0000_0000, 0x1000, 0, 0]);
        });
        assert_eq!(counts(site), tally(2, 1, 1, 0));
        assert_eq!(first_mismatch(site), Some(vec![drift(0, "arguments_offset", 0, 0x1030, 0x1000)]));
    }

    #[test]
    fn a_compute_state_flush_is_forecast_without_touching_the_context() {
        let site = site(0x248_c6b0);
        let list = list();
        let ctx = ctx(ContextClass::Compute, list);
        let layout = block(0x200);
        let table_layout = block(0x20);
        poke(table_layout + layout_field::TABLE_DESCRIPTORS, 3u16);
        poke(ctx + ctx_field::COMPUTE_LAYOUT, layout as u64);
        poke(layout + layout_field::COMPUTE_PIPELINE, 0x70_5000u64);
        poke(layout + layout_field::COMPUTE_SIGNATURE, 0x70_6000u64);
        poke(layout + layout_field::COMPUTE_TABLE_LAYOUTS, table_layout as u64);
        poke(layout + layout_field::COMPUTE_TABLE_INDICES, [2u8, 0xff, 0xff, 0xff]);
        poke(layout + layout_field::COMPUTE_SRV_INDEX, 4u8);
        poke(layout + layout_field::COMPUTE_SRV_COUNT, 1u8);
        poke(layout + layout_field::COMPUTE_CONSTANTS_INDEX, 5u8);
        poke(layout + layout_field::COMPUTE_CONSTANTS_COUNT, 2u8);
        poke(ctx + ctx_field::PENDING_DIRTY, 1u64);
        poke(ctx + ctx_field::COMPUTE_ROOT_SRVS, 0x3_0000_1000u64);
        let constants = ctx + ctx_field::COMPUTE_ROOT_CONSTANTS - COMPUTE_SHIFT;
        poke(constants, [0x11u32, 0x22]);
        let cached_table = ctx + ctx_field::GFX_CACHED_TABLES - COMPUTE_SHIFT;
        let before: Vec<u64> = (0..CTX_BYTES / 8).map(|word| peek(ctx + 8 * word)).collect();

        let mem = unsafe { ProcessMemory::new() };
        let forecast = forecast(&Globals::default(), &mem, site, [ctx as u64, 0, 0, 0, 0]);
        let root = |cmd: RecordCmd| Expected::Record(cmd);
        assert_eq!(
            forecast,
            Forecast {
                cmds: vec![
                    root(RecordCmd::PipelineState { pipeline: 0x70_5000 }),
                    root(RecordCmd::ComputeRootSignature { signature: 0x70_6000 }),
                    root(RecordCmd::RootDescriptorTable { stage: RootStage::Compute, index: 2, base: 0 }),
                    root(RecordCmd::RootView { stage: RootStage::Compute, kind: RootViewKind::Srv, index: 4, address: 0x3_0000_1000 }),
                    root(RecordCmd::RootConstants { stage: RootStage::Compute, index: 5, values: vec![0x11, 0x22], dest_offset: 0 }),
                ],
                gated: false,
                fresh: vec![(2, cached_table)],
            }
        );
        let after: Vec<u64> = (0..CTX_BYTES / 8).map(|word| peek(ctx + 8 * word)).collect();
        assert_eq!(before, after);

        let title = |words: [u32; 2]| {
            run(site, &Globals::default(), &[ctx as u64], || {
                call(list, list_slot::PIPELINE_STATE, &[0x70_5000]);
                call(list, list_slot::COMPUTE_ROOT_SIGNATURE, &[0x70_6000]);
                poke(cached_table, 0xab_c000u64);
                call(list, list_slot::COMPUTE_ROOT_TABLE, &[2, 0xab_c000]);
                call(list, list_slot::COMPUTE_ROOT_SRV, &[4, 0x3_0000_1000]);
                let sent = block(8);
                poke(sent, words);
                call(list, list_slot::COMPUTE_ROOT_CONSTANTS, &[5, 2, sent as u64, 0]);
            })
        };
        title([0x11, 0x22]);
        assert_eq!(counts(site), tally(1, 1, 0, 0));
        title([0x11, 0x23]);
        assert_eq!(counts(site), tally(2, 1, 1, 0));
        assert_eq!(first_mismatch(site), Some(vec![drift(4, "value", 1, 0x22, 0x23)]));
    }

    #[test]
    fn a_close_and_the_barrier_flush_inside_it_are_each_judged_on_their_own_calls() {
        let close = site(sga_step3::title_rva::CLOSE_GFX_LIST);
        let flush = site(sga_step3::title_rva::FLUSH_GFX_BARRIERS);
        let list = list();
        let buffer = block(0x1_b200);
        poke(buffer + sga_step3::buffer_field::COMMAND_LIST, list as u64);
        poke(buffer + sga_step3::buffer_field::BARRIER_GROUP_COUNT, 2u32);
        let groups = buffer + sga_step3::buffer_field::BARRIER_GROUPS;
        poke(groups, [BarrierGroup { kind: 1, count: 3, barriers: 0xb000 }, BarrierGroup { kind: 0, count: 1, barriers: 0xb100 }]);
        let closes = |sent: u64| {
            run(close, &Globals::default(), &[buffer as u64], || {
                run(flush, &Globals::default(), &[buffer as u64], || {
                    call(list, sga_step3::list_slot::BARRIER_GROUPS, &[sent, groups as u64]);
                });
                call(list, sga_step3::list_slot::CLOSE, &[]);
            })
        };
        assert_eq!(closes(2), TITLE_RESULT);
        assert_eq!(counts(close), tally(1, 1, 0, 0));
        assert_eq!(counts(flush), tally(1, 1, 0, 0));
        closes(1);
        assert_eq!(counts(close), tally(2, 2, 0, 0));
        assert_eq!(counts(flush), tally(2, 1, 1, 0));
        assert_eq!(first_mismatch(flush), Some(vec![drift(0, "field_count", 0, 7, 4)]));
        assert_eq!(first_mismatch(close), None);
    }

    #[test]
    fn a_state_flush_that_opens_its_list_is_unverified_not_mismatched() {
        let stale = [0x3_2130, 0x3_2520, 0x248_c2a0, 0x248_c6b0].map(site);
        let goes_stale: Vec<usize> = list_sites().filter(|site| Probe::of(*site).forecast_goes_stale_on_list_open()).collect();
        assert_eq!(goes_stale, stale);

        let table = table();
        unsafe { tap(table) };
        let mem = unsafe { ProcessMemory::new() };
        let opened = |ctx: usize| {
            let list = list_with_room(table, 0);
            poke(ctx + ContextClass::Gfx.command_list(), list as u64);
            list
        };

        let compute_state = site(0x248_c2a0);
        let ctx = ctx(ContextClass::Gfx, 0);
        let layout = block(0x200);
        poke(ctx + ctx_field::COMPUTE_LAYOUT, layout as u64);
        poke(layout + layout_field::COMPUTE_PIPELINE, 0x70_5000u64);
        poke(layout + layout_field::COMPUTE_SIGNATURE, 0x70_6000u64);
        poke(layout + layout_field::COMPUTE_TABLE_INDICES, [0xffu8; 4]);
        poke(ctx + ctx_field::PIPELINE, 0x70_5000u64);
        poke(ctx + ctx_field::COMPUTE_SIGNATURE, 0x70_6000u64);
        let args = [ctx as u64];
        assert_eq!(forecast(&Globals::default(), &mem, compute_state, [ctx as u64, 0, 0, 0, 0]), Forecast::default());
        let binds = |list: usize| {
            call(list, list_slot::PIPELINE_STATE, &[0x70_5000]);
            call(list, list_slot::COMPUTE_ROOT_SIGNATURE, &[0x70_6000]);
            poke(ctx + ctx_field::PIPELINE, 0x70_5000u64);
            poke(ctx + ctx_field::COMPUTE_SIGNATURE, 0x70_6000u64);
        };
        run(compute_state, &Globals::default(), &args, || binds(opened(ctx)));
        assert_eq!(counts(compute_state), tally(1, 0, 0, 1));
        let list = peek(ctx + ContextClass::Gfx.command_list()) as usize;
        run(compute_state, &Globals::default(), &args, || binds(list));
        assert_eq!(counts(compute_state), tally(2, 0, 1, 1));
        assert_eq!(first_mismatch(compute_state), Some(vec![drift(0, "command_count", 0, 0, 2)]));
        poke(ctx + ctx_field::PIPELINE, 0u64);
        poke(ctx + ctx_field::COMPUTE_SIGNATURE, 0u64);
        run(compute_state, &Globals::default(), &args, || binds(list));
        assert_eq!(counts(compute_state), tally(3, 1, 1, 1));

        let root_args = site(0x3_2130);
        let ctx = self::ctx(ContextClass::Gfx, 0);
        let layout = block(0x200);
        poke(ctx + ctx_field::GFX_PIPELINE_LAYOUT, layout as u64);
        poke(layout + layout_field::GFX_TABLE_INDICES, [1u8, 0xff, 0xff, 0xff]);
        let cached_table = ctx + ctx_field::GFX_CACHED_TABLES;
        poke(cached_table, 0xab_c000u64);
        let args = [ctx as u64, 0];
        assert_eq!(forecast(&Globals::default(), &mem, root_args, [ctx as u64, 0, 0, 0, 0]), Forecast::default());
        let rebinds = |list: usize| {
            poke(cached_table, 0xcd_e000u64);
            call(list, list_slot::GRAPHICS_ROOT_TABLE, &[1, 0xcd_e000]);
        };
        run(root_args, &Globals::default(), &args, || rebinds(opened(ctx)));
        assert_eq!(counts(root_args), tally(1, 0, 0, 1));
        let list = peek(ctx + ContextClass::Gfx.command_list()) as usize;
        run(root_args, &Globals::default(), &args, || rebinds(list));
        assert_eq!(counts(root_args), tally(2, 0, 1, 1));
        assert_eq!(first_mismatch(root_args), Some(vec![drift(0, "command_count", 0, 0, 1)]));
    }

    #[test]
    fn a_close_that_opens_a_list_only_for_queued_barriers_is_still_judged() {
        let close = site(sga_step3::title_rva::CLOSE_COMPUTE_LIST);
        let flush = site(sga_step3::title_rva::FLUSH_COMPUTE_BARRIERS);
        let table = table();
        unsafe { tap(table) };
        let buffer = block(0x1_b200);
        let open_list = buffer + sga_step3::buffer_field::COMMAND_LIST;
        let queued = buffer + sga_step3::buffer_field::BARRIER_GROUP_COUNT;
        let groups = buffer + sga_step3::buffer_field::BARRIER_GROUPS;
        poke(groups, BarrierGroup { kind: 1, count: 3, barriers: 0xb000 });
        let closes = |closed: bool| {
            poke(queued, 1u32);
            run(close, &Globals::default(), &[buffer as u64], || {
                let list = list_with_room(table, 0);
                run(flush, &Globals::default(), &[buffer as u64], || {
                    poke(open_list, list as u64);
                    call(list, sga_step3::list_slot::BARRIER_GROUPS, &[1, groups as u64]);
                    poke(queued, 0u32);
                });
                if closed {
                    call(list, sga_step3::list_slot::CLOSE, &[]);
                }
                poke(open_list, 0u64);
            })
        };
        assert_eq!(closes(true), TITLE_RESULT);
        assert_eq!(counts(close), tally(1, 1, 0, 0));
        assert_eq!(counts(flush), tally(1, 1, 0, 0));
        closes(false);
        assert_eq!(counts(close), tally(2, 1, 1, 0));
        assert_eq!(first_mismatch(close), Some(vec![drift(0, "command_count", 0, 1, 0)]));
        assert_eq!(counts(flush), tally(2, 2, 0, 0));
        assert_eq!(first_mismatch(flush), None);
    }

    #[test]
    fn a_reset_with_a_drifted_argument_is_counted_and_named() {
        let site = site(sga_step3::title_rva::RESET_LIST);
        let list = list();
        let args = [list as u64, 0xa110_c000];
        run(site, &Globals::default(), &args, || {
            call(list, sga_step3::list_slot::RESET_X, &[0xa110_c000, 0, 0]);
        });
        assert_eq!(counts(site), tally(1, 1, 0, 0));
        run(site, &Globals::default(), &args, || {
            call(list, sga_step3::list_slot::RESET_X, &[0xa110_c000, 1, 0]);
        });
        assert_eq!(counts(site), tally(2, 1, 1, 0));
        assert_eq!(first_mismatch(site), Some(vec![drift(0, "pipeline", 0, 0, 1)]));
    }

    #[test]
    fn a_whole_resource_copy_with_a_drifted_source_is_counted_and_named() {
        let site = site(sga_step3::title_rva::COPY_WHOLE_RESOURCE);
        let list = list();
        let ctx = ctx(ContextClass::Gfx, list);
        let storage = block(0x40);
        poke(storage + copied_object::RESOURCE, 0xc0_1000u64);
        let object = block(0x20);
        poke(object + copied_object::STORAGE, storage as u64);
        let args = [ctx as u64, object as u64];
        let flags = COPY_WHOLE_RESOURCE_FLAGS as u64;
        run(site, &Globals::default(), &args, || {
            call(list, sga_step3::list_slot::COPY_RESOURCE_X, &[0xc0_1000, 0xc0_1000, flags]);
        });
        assert_eq!(counts(site), tally(1, 1, 0, 0));
        run(site, &Globals::default(), &args, || {
            call(list, sga_step3::list_slot::COPY_RESOURCE_X, &[0xc0_1000, 0xc0_2000, flags]);
        });
        assert_eq!(counts(site), tally(2, 1, 1, 0));
        assert_eq!(first_mismatch(site), Some(vec![drift(0, "src", 0, 0xc0_1000, 0xc0_2000)]));
    }

    #[test]
    fn every_step_4_entry_is_a_site_with_its_own_runner_and_tapped_slots() {
        use std::collections::BTreeSet;

        assert_eq!(STEP4_SITES.len(), sga_step4::NATIVE_TARGETS.len());
        assert_eq!((STEP4_SITES.start, STEP4_SITES.end, STEP4B_SITES.end, SITE_COUNT), (28, 45, 66, 108));
        assert_eq!(STEP5_B1_SITES.len(), sga_step5::NATIVE_TARGETS.len());
        assert_eq!(STEP5_B2_SITES.len(), sga_step5_b2::NATIVE_TARGETS.len());
        assert_eq!(STEP5_SITES.len(), sga_step5::NATIVE_TARGETS.len() + sga_step5_b2::NATIVE_TARGETS.len());
        for (step5, target) in sga_step5::NATIVE_TARGETS.iter().enumerate() {
            let site = STEP5_B1_SITES.start + step5;
            assert_eq!(site_of(target.baked.rva), Some(site));
            assert_eq!(baked(site), &target.baked);
            assert!(target.kind.list_slots().iter().all(|slot| TAPPED.contains(slot)));
            assert!(target.kind.device_slots().iter().all(|slot| sga_device_tap::TAPPED.contains(slot)));
        }
        for (step5_b2, target) in sga_step5_b2::NATIVE_TARGETS.iter().enumerate() {
            let site = STEP5_B2_SITES.start + step5_b2;
            assert_eq!(site_of(target.baked.rva), Some(site));
            assert_eq!(baked(site), &target.baked);
            assert!(target.kind.device_slots().iter().all(|slot| sga_device_tap::TAPPED.contains(slot)));
        }
        for (step4, target) in sga_step4::NATIVE_TARGETS.iter().enumerate() {
            let site = STEP4_SITES.start + step4;
            let probe = Probe::of(site);
            assert_eq!(site_of(target.baked.rva), Some(site));
            assert_eq!(probe, Probe::Step4(step4));
            assert_eq!(probe.step4(), Some(target));
            assert_eq!(probe.slots(), target.kind.slots());
            assert!(
                target.kind.device_slots().iter().all(|slot| sga_device_tap::TAPPED.contains(slot)),
                "{:#x}",
                target.baked.rva
            );
            assert_eq!(baked(site), &target.baked);
            assert!(!probe.has_packets() && !probe.gated() && !probe.forecast_goes_stale_on_list_open());
        }
        assert!((0..STEP4_SITES.start).all(|site| Probe::of(site).step4().is_none()));
        let distinct = |entries: &[usize]| entries.iter().collect::<BTreeSet<_>>().len();
        assert_eq!(distinct(&runners()), SITE_COUNT);
        assert_eq!(distinct(&spies()), TAPPED.len());
        assert_eq!(distinct(&TAPPED), TAPPED.len());
    }

    #[test]
    fn state_drift_makes_any_verdict_a_mismatch_and_no_drift_leaves_it_alone() {
        let state = vec![drift(0, "cursor", 0, 0, 4)];
        let heard = vec![drift(0, "heap", 1, 2, 3)];
        for verdict in [Verdict::Matched, Verdict::Unverified, Verdict::Mismatched(heard.clone())] {
            assert_eq!(verdict.clone().with_state(Vec::new()), verdict);
        }
        assert_eq!(Verdict::Matched.with_state(state.clone()), Verdict::Mismatched(state.clone()));
        assert_eq!(Verdict::Unverified.with_state(state.clone()), Verdict::Mismatched(state.clone()));
        assert_eq!(Verdict::Mismatched(heard.clone()).with_state(state.clone()), Verdict::Mismatched([heard, state].concat()));
    }

    #[test]
    fn a_heap_rebind_is_judged_on_the_heaps_it_binds_and_the_shadows_it_clears() {
        let site = site(sga_step4::title_rva::GFX_SET_HEAPS);
        let list = list();
        let ctx = ctx(ContextClass::Gfx, list);
        let buffer = ctx + ContextClass::Gfx.command_buffer();
        let globals = bound_heaps(0x4ea9_0001, 0x4ea9_0002);
        let shadow = buffer + sga_step4::buffer_field::TABLE_SHADOW + 8;
        let binds = |heaps: Option<[u64; 2]>, left: u64| {
            poke(shadow, 0xdddd_u64);
            run(site, &globals, &[buffer as u64], || {
                if let Some(heaps) = &heaps {
                    call(list, sga_step4::list_slot::SET_DESCRIPTOR_HEAPS, &[2, heaps.as_ptr() as u64]);
                }
                poke(shadow, left);
            })
        };
        assert_eq!(binds(Some([0x4ea9_0001, 0x4ea9_0002]), 0), TITLE_RESULT);
        assert_eq!(counts(site), tally(1, 1, 0, 0));
        binds(Some([0x4ea9_0001, 0x4ea9_0009]), 7);
        assert_eq!(counts(site), tally(2, 1, 1, 0));
        let unbound = drift(0, "heap", 1, 0x4ea9_0002, 0x4ea9_0009);
        assert_eq!(first_mismatch(site), Some(vec![unbound, drift(0, "table_shadow", 1, 0, 7)]));
        binds(Some([0x4ea9_0001, 0x4ea9_0002]), 7);
        assert_eq!(counts(site), tally(3, 1, 2, 0));
        binds(None, 0);
        assert_eq!(counts(site), tally(4, 1, 3, 0));
        poke(ctx + sga_step4::ctx_field::HEAP_STATE, sga_step4::HEAP_STATE_KEEPS_HEAPS);
        binds(None, 0);
        assert_eq!(counts(site), tally(5, 2, 3, 0));
        binds(Some([0x4ea9_0001, 0x4ea9_0002]), 0);
        assert_eq!(counts(site), tally(6, 2, 4, 0));
    }

    #[test]
    fn a_packed_state_is_judged_on_the_word_it_sends_and_the_value_it_caches() {
        let site = site(sga_step4::title_rva::SET_PACKED_STATE);
        let list = list();
        let ctx = ctx(ContextClass::Gfx, list);
        let cached = ctx + sga_step4::ctx_field::PACKED_STATE;
        let sets = |value: u32, sent: Option<u32>, kept: u32| {
            run(site, &Globals::default(), &[ctx as u64, value as u64], || {
                if let Some(sent) = sent {
                    let words = [1u32, sent];
                    call(list, sga_step4::list_slot::PACKED_STATE, &[words.as_ptr() as u64]);
                }
                poke(cached, kept);
            })
        };
        assert_eq!(sets(0xaabb_ccdd, Some(0xaacc_bbdd), 0xaabb_ccdd), TITLE_RESULT);
        assert_eq!(counts(site), tally(1, 1, 0, 0));
        sets(0xaabb_ccdd, None, 0xaabb_ccdd);
        assert_eq!(counts(site), tally(2, 2, 0, 0));
        sets(0x1122_3344, Some(0x1122_3344), 0x1122_3344);
        assert_eq!(counts(site), tally(3, 2, 1, 0));
        assert_eq!(first_mismatch(site), Some(vec![drift(0, "value", 0, 0x1133_2244, 0x1122_3344)]));
        sets(5, Some(5), 6);
        assert_eq!(counts(site), tally(4, 2, 2, 0));
        sets(6, None, 6);
        assert_eq!(counts(site), tally(5, 3, 2, 0));
        sets(7, None, 7);
        assert_eq!(counts(site), tally(6, 3, 3, 0));
    }

    #[test]
    fn a_pipeline_sync_is_judged_on_all_four_arguments() {
        let site = site(sga_step4::title_rva::PIPELINE_SYNC);
        let list = list();
        let ctx = ctx(ContextClass::Gfx, list);
        let syncs = |mask: u64| {
            run(site, &Globals::default(), &[ctx as u64], || {
                call(list, sga_step4::list_slot::PIPELINE_SYNC, &[0xc280, 0x2_0000, 0, mask]);
            })
        };
        assert_eq!(syncs(0xffff_ffff_ff00), TITLE_RESULT);
        assert_eq!(counts(site), tally(1, 1, 0, 0));
        syncs(0xffff_ffff_ff01);
        assert_eq!(counts(site), tally(2, 1, 1, 0));
        assert_eq!(first_mismatch(site), Some(vec![drift(0, "mask", 0, 0xffff_ffff_ff00, 0xffff_ffff_ff01)]));
        run(site, &Globals::default(), &[ctx as u64], || {});
        assert_eq!(counts(site), tally(3, 1, 2, 0));
    }

    #[test]
    fn an_entry_that_calls_no_list_method_is_judged_on_the_state_it_leaves_and_keeps_its_own_result() {
        let site = site(sga_step4::title_rva::LIST_RING_TAKE);
        let ring = block(0x40);
        let slots = block(0x20) as u64;
        let cursor = ring + sga_step4::list_ring::CURSOR;
        poke(ring + sga_step4::list_ring::SLOTS, slots);
        poke(ring + sga_step4::list_ring::CAPACITY, 4u32);
        let takes = |from: u32, to: u32, slot: u64| {
            poke(cursor, from);
            run_returning(site, &Globals::default(), &[ring as u64, 0, 0], || {
                poke(cursor, to);
                slot
            })
        };
        assert_eq!(takes(1, 2, slots + 8), slots + 8);
        assert_eq!(takes(3, 0, slots + 24), slots + 24);
        assert_eq!(counts(site), tally(2, 2, 0, 0));
        assert_eq!(takes(3, 4, slots + 24), slots + 24);
        assert_eq!(counts(site), tally(3, 2, 1, 0));
        assert_eq!(first_mismatch(site), Some(vec![drift(0, "cursor", 0, 0, 4)]));
    }

    #[test]
    fn opening_a_list_and_the_heap_rebind_inside_it_are_each_judged_on_their_own() {
        let open = site(sga_step4::title_rva::ENSURE_COMPUTE_LIST);
        let rebind = site(sga_step4::title_rva::COMPUTE_SET_HEAPS);
        let table = table();
        unsafe { tap(table) };
        let globals = bound_heaps(0x4ea9_0001, 0x4ea9_0002);
        let ctx = ctx(ContextClass::Compute, 0);
        let buffer = ctx + ContextClass::Compute.command_buffer();
        let allocator = block(0x30) as u64;
        let opens = |sampler: u64, keeps_allocator: bool| {
            poke(buffer + sga_step4::buffer_field::COMMAND_LIST, 0u64);
            poke(buffer + sga_step4::buffer_field::ALLOCATOR, allocator);
            run(open, &globals, &[buffer as u64], || {
                let list = list_with_room(table, 0);
                let slot = block(8);
                poke(slot, list as u64);
                poke(buffer + sga_step4::buffer_field::LIST_SLOT, slot as u64);
                poke(buffer + sga_step4::buffer_field::COMMAND_LIST, list as u64);
                if !keeps_allocator {
                    poke(buffer + sga_step4::buffer_field::ALLOCATOR, 0u64);
                }
                run(rebind, &globals, &[buffer as u64], || {
                    let heaps = [0x4ea9_0001, sampler];
                    call(list, sga_step4::list_slot::SET_DESCRIPTOR_HEAPS, &[2, heaps.as_ptr() as u64]);
                });
            })
        };
        assert_eq!(opens(0x4ea9_0002, true), TITLE_RESULT);
        assert_eq!(counts(open), tally(1, 1, 0, 0));
        assert_eq!(counts(rebind), tally(1, 1, 0, 0));
        opens(0x4ea9_0003, true);
        assert_eq!(counts(open), tally(2, 2, 0, 0));
        assert_eq!(counts(rebind), tally(2, 1, 1, 0));
        assert_eq!(first_mismatch(rebind), Some(vec![drift(0, "heap", 1, 0x4ea9_0002, 0x4ea9_0003)]));
        opens(0x4ea9_0002, false);
        assert_eq!(counts(open), tally(3, 2, 1, 0));
        assert_eq!(first_mismatch(open), Some(vec![drift(0, "allocator_kept", 0, 1, 0)]));
        assert_eq!(counts(rebind), tally(3, 2, 1, 0));
    }

    #[test]
    fn an_indirect_item_call_without_an_item_forecasts_nothing_and_reads_no_item() {
        let mem = LowPageTraps(unsafe { ProcessMemory::new() });
        let signature = block(8);
        poke(signature, 0x51_6000u64);
        let globals = Globals {
            signature_draw: signature,
            signature_draw_indexed: signature,
            signature_dispatch_compute_list: signature,
            signature_dispatch_gfx_list: signature,
            signature_mesh: signature,
            ..Globals::default()
        };
        let items = [0x9_4360, 0x248_ca90, 0x248_d000, 0x248_d350, 0x4e3_3e10].map(site);
        let item_sites: Vec<usize> = list_sites().filter(|site| matches!(Probe::of(*site), Probe::IndirectItem { .. })).collect();
        assert_eq!(item_sites, items);
        let item = block(0x40);
        poke(item + 0x10, 0x40u16);
        poke(item + 0x14, 0x100u32);
        poke(item + 0x20, 0x9_0000_2000u64);
        for site in items {
            let probe = Probe::of(site);
            let ctx = ctx(probe.class(), 0) as u64;
            let nothing = Forecast { gated: probe.gated(), ..Forecast::default() };
            assert_eq!(forecast(&globals, &mem, site, [ctx, 0, 0x20, 0, 0]), nothing);
            assert_eq!(forecast(&globals, &mem, site, [ctx, item as u64, 0x20, 0, 0]).cmds.len(), 1);
        }
    }

    #[test]
    fn the_summary_lists_exactly_the_sites_that_ran_with_their_counters() {
        let site = site(sga_step4::title_rva::FENCE_CREATE);
        let listed = || summary().into_iter().find(|(entry, _)| entry.rva == sga_step4::title_rva::FENCE_CREATE);
        assert_eq!(listed(), None);
        let dev = block(0x40);
        poke(dev, table() as u64);
        let dev_cell = block(8);
        poke(dev_cell, dev as u64);
        let iid_fence = block(0x10);
        let globals = Globals {
            step4: sga_step4::Addresses { device: dev_cell, iid_fence, ..Default::default() },
            ..Globals::default()
        };
        let mut out = 0u64;
        assert_eq!(
            run_returning(site, &globals, &[], || {
                call(dev, sga_device_tap::device_slot::CREATE_FENCE, &[0, sga_step4::FENCE_SHARED as u64, iid_fence as u64, &raw mut out as u64]);
                0xfe9c_e000
            }),
            0xfe9c_e000
        );
        run_returning(site, &globals, &[0x1, 0x3], || {
            call(dev, sga_device_tap::device_slot::CREATE_FENCE, &[0, sga_step4::FENCE_SHARED as u64, iid_fence as u64, &raw mut out as u64]);
            0
        });
        assert_eq!(listed(), Some((baked(site), tally(2, 2, 0, 0))));
        assert!(summary().iter().all(|(_, seen)| seen.calls != 0));
    }

    #[test]
    fn the_exit_summary_lists_the_sites_that_ran_once_and_nothing_after() {
        let site = site(sga_step4::title_rva::COMPUTE_TABLE_ALLOC);
        let out = block(8);
        poke(out, 0x7ab1_e000u64);
        run_returning(site, &Globals::default(), &[0, out as u64, 4], || 0x7ab1_e000);
        let first = exit_summary().unwrap_or_default();
        assert!(first.contains(&(baked(site), tally(1, 1, 0, 0))));
        assert!(first.iter().all(|(_, seen)| seen.calls != 0));
        assert!(exit_summary().is_none());
        assert!(summary().contains(&(baked(site), tally(1, 1, 0, 0))));
    }

    #[test]
    fn a_tapped_table_still_reaches_the_methods_it_held() {
        unsafe extern "win64" fn echo(_this: *mut usize, a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 {
            a + 2 * b + 3 * c + 4 * d + 5 * e + 6 * f
        }
        let table = table();
        for slot in TAPPED {
            poke(table + slot, echo as *const () as usize);
        }
        let list = list_with_room(table, 0);
        assert_eq!(unsafe { tap(table) }, unsafe { tap(table) });
        for slot in TAPPED {
            assert_ne!(peek(table + slot), echo as *const () as u64, "{slot:#x}");
            assert_eq!(call(list, slot, &[1, 2, 3, 4, 5, 6]), 91, "{slot:#x}");
        }
        assert_eq!(peek(table + 0x50), sink as *const () as u64);
    }
    const DEVICE_RESOURCE: u64 = 0x4e50_0000;
    const DEVICE_DESC: u64 = 0xde5c_0000;
    const DEVICE_HANDLE: u64 = 0x4a4d_1e00;
    const SAMPLER_DISTANCE: u64 = 0x40_0000;
    const RAW_FORMAT: usize = 0x27;
    const BUFFER_SHAPE: u64 = 0x1_0001_0000_0001;

    struct Device {
        device: usize,
        globals: Globals,
    }

    fn device(writes_views_itself: bool) -> Device {
        let device = block(0x40);
        let cells = block(0x100);
        poke(device, table() as u64);
        poke(device + sga_step4b::device_field::WRITES_VIEWS_ITSELF, writes_views_itself as u8);
        poke(cells, device as u64);
        poke(cells + 8, SAMPLER_DISTANCE);
        poke(cells + 0x80, device as u64);
        let step4b = sga_step4b::Addresses {
            device: cells,
            sampler_distance: cells + 8,
            ring_gpu_base: cells + 0x10,
            ring_address_base: cells + 0x18,
            ring_base: cells + 0x20,
            default_views: cells + 0x28,
            placing_device: cells + 0x80,
            remap_base: cells + 0x88,
            remap_len: cells + 0x90,
            remap_to: cells + 0x98,
            buffer_samples: cells + 0xa0,
            pool_count: cells + 0xa8,
            resource_iid: cells + 0xb0,
            format_bits: block(0x200),
            format_layouts: block(0x200),
        };
        poke(step4b.format_bits + 4 * (RAW_FORMAT - 1), 32u32);
        poke(step4b.format_layouts + 4 * (RAW_FORMAT - 1), 22u32);
        Device { device, globals: Globals { step4b, ..Globals::default() } }
    }

    fn no_device() -> Globals {
        let cells = block(0x40);
        let step4b = sga_step4b::Addresses { device: cells, sampler_distance: cells + 8, ..Default::default() };
        Globals { step4b, ..Globals::default() }
    }

    fn run_device_returning(site: usize, globals: &Globals, args: &[u64], title: impl FnOnce() -> u64) -> u64 {
        let mut padded = [0u64; 6];
        padded[..args.len()].copy_from_slice(args);
        unsafe { checked_device(site, globals, padded, title) }
    }

    fn run_device(site: usize, globals: &Globals, args: &[u64], title: impl FnOnce()) -> u64 {
        run_device_returning(site, globals, args, || {
            title();
            TITLE_RESULT
        })
    }

    fn entries(table: usize) -> Vec<u64> {
        (0..160).map(|index| peek(table + 8 * index)).collect()
    }

    #[test]
    fn only_a_device_check_with_a_device_taps_its_table_and_then_exactly_the_tapped_entries() {
        let site = site(sga_step4b::title_rva::DSV_CREATE);
        let Device { device, globals } = device(true);
        let table = peek(device) as usize;
        let untouched = entries(table);
        let view = block(0x40);
        let texture = block(0x60);
        poke(view + sga_step4b::target_view::TEXTURE, texture as u64);
        let args = [view as u64, block(0x20) as u64];
        run_device(site, &no_device(), &args, || {});
        assert_eq!(entries(table), untouched);
        assert_eq!(counts(site), tally(1, 0, 0, 1));
        run_device(site, &globals, &args, || {});
        let tapped = entries(table);
        let changed: Vec<usize> = (0..160).filter(|index| tapped[*index] != untouched[*index]).map(|index| 8 * index).collect();
        assert_eq!(changed, sga_device_tap::TAPPED);
        assert_eq!(counts(site), tally(2, 0, 1, 1));
    }

    #[test]
    fn a_matching_device_call_counts_matched_and_a_single_drifted_argument_is_named() {
        let site = site(sga_step4b::title_rva::SRV_CREATE);
        let Device { device, globals } = device(true);
        let views = |handle: Option<u64>| {
            run_device(site, &globals, &[DEVICE_RESOURCE, DEVICE_DESC, DEVICE_HANDLE], || {
                if let Some(handle) = handle {
                    call(device, sga_device_tap::device_slot::SHADER_RESOURCE_VIEW, &[DEVICE_RESOURCE, DEVICE_DESC, handle]);
                }
            })
        };
        assert_eq!(views(Some(DEVICE_HANDLE)), TITLE_RESULT);
        assert_eq!(counts(site), tally(1, 1, 0, 0));
        assert_eq!(views(Some(DEVICE_HANDLE + 0x20)), TITLE_RESULT);
        assert_eq!(counts(site), tally(2, 1, 1, 0));
        assert_eq!(first_mismatch(site), Some(vec![drift(0, "handle", 0, DEVICE_HANDLE, DEVICE_HANDLE + 0x20)]));
        views(None);
        assert_eq!(counts(site), tally(3, 1, 2, 0));
        call(device, sga_device_tap::device_slot::SHADER_RESOURCE_VIEW, &[1, 2, 3]);
        assert_eq!(counts(site), tally(3, 1, 2, 0));
    }

    #[test]
    fn a_view_made_with_no_device_to_hear_is_unverified_whatever_the_title_did() {
        let site = site(sga_step4b::title_rva::UAV_CREATE);
        let globals = no_device();
        assert_eq!(run_device(site, &globals, &[DEVICE_RESOURCE, DEVICE_DESC, DEVICE_HANDLE], || {}), TITLE_RESULT);
        assert_eq!(counts(site), tally(1, 0, 0, 1));
        assert_eq!(first_mismatch(site), None);
    }

    #[test]
    fn a_sampler_and_the_publish_inside_it_are_each_judged_on_their_own_device_call() {
        let sampler = site(sga_step4b::title_rva::SAMPLER_CREATE);
        let publish = site(sga_step4b::title_rva::PUBLISH_RECORD);
        let Device { device, globals } = device(true);
        let copies = |to: u64| {
            call(device, sga_device_tap::device_slot::COPY_DESCRIPTORS, &[1, to, DEVICE_HANDLE, 1]);
        };
        let makes = |to: u64| {
            run_device(sampler, &globals, &[DEVICE_DESC, DEVICE_HANDLE], || {
                call(device, sga_device_tap::device_slot::SAMPLER, &[DEVICE_DESC, DEVICE_HANDLE]);
                run_device(publish, &globals, &[DEVICE_HANDLE, 1], || copies(to));
            })
        };
        assert_eq!(makes(DEVICE_HANDLE + SAMPLER_DISTANCE), TITLE_RESULT);
        assert_eq!((counts(sampler), counts(publish)), (tally(1, 1, 0, 0), tally(1, 1, 0, 0)));
        makes(DEVICE_HANDLE + 8);
        assert_eq!((counts(sampler), counts(publish)), (tally(2, 2, 0, 0), tally(2, 1, 1, 0)));
        assert_eq!(first_mismatch(publish), Some(vec![drift(0, "to", 0, DEVICE_HANDLE + SAMPLER_DISTANCE, DEVICE_HANDLE + 8)]));
        assert_eq!(first_mismatch(sampler), None);

        run_device(publish, &globals, &[DEVICE_HANDLE, 0], || {});
        assert_eq!(counts(publish), tally(3, 2, 1, 0));
        run_device(publish, &no_device(), &[DEVICE_HANDLE, 0], || {});
        assert_eq!(counts(publish), tally(4, 2, 1, 1));
        run_device(publish, &globals, &[DEVICE_HANDLE, 0], || copies(DEVICE_HANDLE + SAMPLER_DISTANCE));
        assert_eq!(counts(publish), tally(5, 2, 2, 1));
    }

    #[test]
    fn a_target_view_is_judged_on_the_description_it_builds_and_the_handle_it_keeps() {
        let site = site(sga_step4b::title_rva::RTV_CREATE);
        let Device { device, globals } = device(true);
        let view = block(0x40);
        let texture = block(0x60);
        let params = block(0x20);
        poke(view + sga_step4b::target_view::TEXTURE, texture as u64);
        poke(texture + sga_step4b::texture_field::RESOURCE, DEVICE_RESOURCE);
        poke(texture + sga_step4b::texture_field::KIND, 1u8);
        poke(texture + sga_step4b::texture_field::ARRAY_SIZE, 1u16);
        poke(texture + sga_step4b::texture_field::FORMAT, 0x1cu8);
        poke(params, 2u32);
        let makes = |desc: [u64; 3], kept: u64| {
            poke(view + sga_step4b::target_view::HANDLE, 0u64);
            run_device(site, &globals, &[view as u64, params as u64], || {
                poke(view + sga_step4b::target_view::HANDLE, kept);
                call(device, sga_device_tap::device_slot::RENDER_TARGET_VIEW, &[DEVICE_RESOURCE, desc.as_ptr() as u64, DEVICE_HANDLE]);
            })
        };
        assert_eq!(makes([0x4_0000_001c, 2, 0], DEVICE_HANDLE), TITLE_RESULT);
        assert_eq!(counts(site), tally(1, 1, 0, 0));
        makes([0x4_0000_001c, 3, 0], DEVICE_HANDLE);
        assert_eq!(counts(site), tally(2, 1, 1, 0));
        assert_eq!(first_mismatch(site), Some(vec![drift(0, "desc", 1, 2, 3)]));
        makes([0x4_0000_001c, 2, 0], DEVICE_HANDLE + 0x20);
        assert_eq!(counts(site), tally(3, 1, 2, 0));
    }

    struct Slot {
        buffer: u64,
        context: usize,
        record: usize,
        views: usize,
    }

    fn slot(class: ContextClass, index: usize) -> Slot {
        let context = block(0x1_3000);
        let record = context + sga_step4b::ctx_field::CBV_RECORDS + index * sga_step4::cbv_record::SIZE;
        let views = block(0x10);
        poke(record + sga_step4::cbv_record::HEADER, 0xdead_5fffu32);
        poke(record + sga_step4::cbv_record::HANDLE, views as u64);
        Slot { buffer: (context + class.command_buffer()) as u64, context, record, views }
    }

    impl Slot {
        fn rewrite(&self, count: u32, offset: u32) {
            poke(self.record + sga_step4b::cbv_slot::COUNT, count);
            poke(self.record + sga_step4::cbv_record::HEADER, 0x5010u16);
            poke(self.record + sga_step4b::cbv_slot::OFFSET, offset);
            poke(self.record + sga_step4::cbv_record::RESOURCE, 0u64);
        }

        fn mark(&self, index: usize, dirty: u64) {
            poke(self.context + sga_step4b::ctx_field::DIRTY, dirty);
            poke(self.context + sga_step4b::ctx_field::CBV_TABLE + 8 * index, self.record as u64);
        }

        fn reset(&self) {
            poke(self.record + sga_step4::cbv_record::HEADER, 0xdead_5fffu32);
            poke(self.context + sga_step4b::ctx_field::DIRTY, 1u64);
        }
    }

    #[test]
    fn a_ring_address_slot_is_judged_on_the_state_it_leaves_and_the_slot_inside_it_on_its_own() {
        const RING_ADDRESS_BASE: u64 = 0x7_0000_0000;
        let outer = site(sga_step4b::title_rva::GFX_CBV_SLOT_AT_RING_ADDRESS);
        let inner = site(sga_step4b::title_rva::GFX_CBV_SLOT_AT);
        let Device { globals, .. } = device(false);
        poke(globals.step4b.ring_address_base, RING_ADDRESS_BASE);
        let slot = slot(ContextClass::Gfx, 5);
        let sets = |dirty: u64| {
            slot.reset();
            run_device(outer, &globals, &[slot.buffer, 0x16, RING_ADDRESS_BASE + 0x120, 0x235], || {
                run_device(inner, &globals, &[slot.buffer, 0x16, RING_ADDRESS_BASE, 0x120, 0x235], || {
                    slot.rewrite(0x23, 0x120);
                    poke(slot.views, [RING_ADDRESS_BASE + 0x120 + 0x10_0000_0000_0000, 0x2_403c_0000_0024]);
                    slot.mark(5, dirty);
                });
            })
        };
        assert_eq!(sets(0x4001), TITLE_RESULT);
        assert_eq!((counts(outer), counts(inner)), (tally(1, 1, 0, 0), tally(1, 1, 0, 0)));
        sets(0x2001);
        assert_eq!((counts(outer), counts(inner)), (tally(2, 1, 1, 0), tally(2, 1, 1, 0)));
        assert_eq!(first_mismatch(outer), Some(vec![drift(0, "dirty", 0, 0x4001, 0x2001)]));
        assert_eq!(first_mismatch(inner), first_mismatch(outer));
    }

    #[test]
    fn a_slot_viewed_by_the_device_is_judged_on_the_view_it_asks_for() {
        const BASE: u64 = 0x9_0000_0000;
        let site = site(sga_step4b::title_rva::COMPUTE_CBV_SLOT_AT);
        let Device { device, globals } = device(true);
        let slot = slot(ContextClass::Compute, 3);
        let sets = |size: u32| {
            slot.reset();
            run_device(site, &globals, &[slot.buffer, 0xd, BASE, 0x40, 0x101], || {
                slot.rewrite(0x10, 0x40);
                slot.mark(3, 0x2001);
                let desc = [BASE + 0x40, size as u64];
                call(device, sga_device_tap::device_slot::CONSTANT_BUFFER_VIEW, &[desc.as_ptr() as u64, slot.views as u64]);
            })
        };
        assert_eq!(sets(0x110), TITLE_RESULT);
        assert_eq!(counts(site), tally(1, 1, 0, 0));
        sets(0x100);
        assert_eq!(counts(site), tally(2, 1, 1, 0));
        assert_eq!(first_mismatch(site), Some(vec![drift(0, "size", 0, 0x110, 0x100)]));
    }

    #[test]
    fn a_slot_filled_from_data_is_judged_from_the_ring_bytes_the_title_kept_and_the_record_it_returns() {
        const RING_BASE: u64 = 0x5_0000_0000;
        const RING_GPU_BASE: u64 = 0x9_0000_0000;
        let site = site(sga_step4b::title_rva::GFX_CBV_SLOT_FROM_DATA);
        let Device { device, globals } = device(true);
        poke(globals.step4b.ring_base, RING_BASE);
        poke(globals.step4b.ring_gpu_base, RING_GPU_BASE);
        let slot = slot(ContextClass::Gfx, 7);
        let fills = |result: u64| {
            slot.reset();
            run_device_returning(site, &globals, &[slot.buffer, 7, 0xda7a, 0x31], || {
                poke(slot.context + sga_step4b::ctx_field::KEPT_CBV + 8 * 7, RING_BASE + 0x480);
                slot.rewrite(3, 0x480);
                let desc = [RING_GPU_BASE + 0x480, 0x40];
                call(device, sga_device_tap::device_slot::CONSTANT_BUFFER_VIEW, &[desc.as_ptr() as u64, slot.views as u64]);
                result
            })
        };
        assert_eq!(fills(slot.record as u64), slot.record as u64);
        assert_eq!(counts(site), tally(1, 1, 0, 0));
        assert_eq!(fills(0), 0);
        assert_eq!(counts(site), tally(2, 1, 1, 0));
        assert_eq!(first_mismatch(site), Some(vec![drift(0, "result", 0, slot.record as u64, 0)]));
    }

    #[test]
    fn a_default_view_is_judged_on_its_copy_and_a_texture_placed_from_its_info_is_unverified() {
        let site = site(sga_step4b::title_rva::TEXTURE_DEFAULT_VIEW);
        let Device { device, globals } = device(true);
        let texture = block(0x60);
        let record = block(0x20);
        let default_view = block(0x20) as u64;
        poke(texture + sga_step4b::texture_field::KIND, 2u8);
        poke(texture + sga_step4b::texture_field::VIEW_RECORD, record as u64);
        poke(record + sga_step4b::view_record::HANDLE, DEVICE_HANDLE);
        poke(globals.step4b.default_views + 8 * 2, default_view);
        let views = |from: u64| {
            run_device(site, &globals, &[texture as u64, 3, 4], || {
                call(device, sga_device_tap::device_slot::COPY_DESCRIPTORS, &[1, DEVICE_HANDLE, from, 0]);
            })
        };
        assert_eq!(views(default_view), TITLE_RESULT);
        assert_eq!(counts(site), tally(1, 1, 0, 0));
        views(default_view + 0x20);
        assert_eq!(counts(site), tally(2, 1, 1, 0));
        assert_eq!(first_mismatch(site), Some(vec![drift(0, "from", 0, default_view, default_view + 0x20)]));
        poke(texture + sga_step4b::texture_field::PLACED_SIZE, 0x40u32);
        views(default_view + 0x20);
        assert_eq!(counts(site), tally(3, 1, 1, 1));
    }

    #[test]
    fn a_placed_view_is_judged_on_the_descriptions_and_the_handle_it_passes_on() {
        let site = site(sga_step4b::title_rva::PLACED_SRV_CREATE);
        let Device { device, globals } = device(true);
        let places = |handle: u64| {
            run_device(site, &globals, &[DEVICE_RESOURCE, DEVICE_DESC, DEVICE_HANDLE], || {
                call(device, sga_device_tap::device_slot::PLACED_SHADER_RESOURCE_VIEW, &[DEVICE_RESOURCE, DEVICE_DESC, handle]);
            })
        };
        assert_eq!(places(DEVICE_HANDLE), TITLE_RESULT);
        assert_eq!(counts(site), tally(1, 1, 0, 0));
        places(DEVICE_HANDLE + 0x20);
        assert_eq!(counts(site), tally(2, 1, 1, 0));
        assert_eq!(first_mismatch(site), Some(vec![drift(0, "handle", 0, DEVICE_HANDLE, DEVICE_HANDLE + 0x20)]));
    }

    struct Views {
        buffer: u64,
        context: usize,
        record: usize,
    }

    fn views(class: ContextClass, records: usize, index: usize) -> Views {
        let context = block(CTX_BYTES);
        let buffer = context + class.command_buffer();
        let record = buffer + records + index * sga_step4b::view_slot::SIZE;
        poke(record + sga_step4b::view_slot::HANDLE, DEVICE_HANDLE);
        Views { buffer: buffer as u64, context, record }
    }

    #[test]
    fn a_buffer_slot_is_judged_on_the_placed_view_it_describes_and_the_slot_state_it_leaves() {
        let srv = site(sga_step4b::title_rva::GFX_SRV_SLOT_BUFFER_AT);
        let uav = site(sga_step4b::title_rva::COMPUTE_UAV_SLOT_BUFFER_AT);
        let Device { device, globals } = device(true);
        let shader = views(ContextClass::Gfx, sga_step4b::view_slot::SRV_RECORDS, 5);
        let reads = |elements: u64, dirty: u64| {
            poke(shader.context + sga_step4b::ctx_field::DIRTY, 1u64);
            run_device(srv, &globals, &[shader.buffer, 0x16, 0x1234, 0x100, 0, 0x27], || {
                poke(shader.context + sga_step4b::ctx_field::SRV_TABLE + 8 * 5, shader.record as u64);
                poke(shader.context + sga_step4b::ctx_field::DIRTY, dirty);
                let resource = [1u64, 0, 0x100, BUFFER_SHAPE, 0, 0, 0];
                let view = [0x1_0000_0027u64, 0x1688, 0, elements, 1, 0x1234, 22, 0];
                let placed = [resource.as_ptr() as u64, view.as_ptr() as u64, DEVICE_HANDLE];
                call(device, sga_device_tap::device_slot::PLACED_SHADER_RESOURCE_VIEW, &placed);
            })
        };
        assert_eq!(reads(0x40, 5), TITLE_RESULT);
        assert_eq!(counts(srv), tally(1, 1, 0, 0));
        reads(0x41, 5);
        assert_eq!(counts(srv), tally(2, 1, 1, 0));
        assert_eq!(first_mismatch(srv), Some(vec![drift(0, "view", 3, 0x40, 0x41)]));
        reads(0x40, 3);
        assert_eq!(counts(srv), tally(3, 1, 2, 0));

        let unordered = views(ContextClass::Compute, sga_step4b::view_slot::UAV_RECORDS, 5);
        let writes = |address: u64, bound: u64| {
            poke(unordered.context + sga_step4b::ctx_field::DIRTY, 1u64);
            run_device(uav, &globals, &[unordered.buffer, 0x16, 0x1234, 0x100, 8, 0x27], || {
                poke(unordered.context + sga_step4b::ctx_field::UAV_TABLE + 8 * 5, bound);
                poke(unordered.context + sga_step4b::ctx_field::DIRTY, 0x41u64);
                let resource = [1u64, 0, 0x100, BUFFER_SHAPE, 0, 0, 0x2_0004];
                let view = [0x1_0000_0027u64, 0, 0x8_0000_0020, 0, 0, address, 0, 0];
                let placed = [resource.as_ptr() as u64, view.as_ptr() as u64, DEVICE_HANDLE];
                call(device, sga_device_tap::device_slot::PLACED_UNORDERED_ACCESS_VIEW, &placed);
            })
        };
        writes(0x1234, unordered.record as u64);
        assert_eq!(counts(uav), tally(1, 1, 0, 0));
        writes(0x1234, 0);
        assert_eq!(counts(uav), tally(2, 1, 1, 0));
        assert_eq!(first_mismatch(uav), Some(vec![drift(0, "slot", 0, unordered.record as u64, 0)]));
        writes(0x1238, unordered.record as u64);
        assert_eq!(counts(uav), tally(3, 1, 2, 0));
    }

    #[test]
    fn a_view_slot_filled_from_data_is_judged_from_the_ring_bytes_the_title_kept() {
        const KEPT: u64 = 0x5_0000_0480;
        let site = site(sga_step4b::title_rva::COMPUTE_SRV_SLOT_FROM_DATA);
        let Device { device, globals } = device(true);
        let slot = views(ContextClass::Compute, sga_step4b::view_slot::SRV_RECORDS, 7);
        let fills = |viewed: u64| {
            run_device_returning(site, &globals, &[slot.buffer, 7, 0xda7a, 0x102], || {
                poke(slot.context + sga_step4b::ctx_field::KEPT_SRV + 8 * 7, KEPT);
                let resource = [1u64, 0, 0x102, BUFFER_SHAPE, 0, 0, 0];
                let view = [0x1_0000_0027u64, 0x1688, 0, 0x40, 1, viewed, 22, 0];
                let placed = [resource.as_ptr() as u64, view.as_ptr() as u64, DEVICE_HANDLE];
                call(device, sga_device_tap::device_slot::PLACED_SHADER_RESOURCE_VIEW, &placed);
                slot.record as u64
            })
        };
        assert_eq!(fills(KEPT), slot.record as u64);
        assert_eq!(counts(site), tally(1, 1, 0, 0));
        fills(KEPT + 0x10);
        assert_eq!(counts(site), tally(2, 1, 1, 0));
        assert_eq!(first_mismatch(site), Some(vec![drift(0, "view", 5, KEPT, KEPT + 0x10)]));
    }

    #[test]
    fn a_created_buffer_is_judged_on_its_placement_and_what_it_keeps_and_a_failed_one_is_unverified() {
        let site = site(sga_step4b::title_rva::BUFFER_CREATE);
        let Device { device, globals } = device(true);
        let buffer = block(0x40);
        poke(buffer + sga_step4b::buffer_field::ELEMENTS, 7u32);
        poke(buffer + sga_step4b::buffer_field::STRIDE, 3u16);
        poke(buffer + sga_step4b::buffer_field::USAGE, 0x208u16);
        let out = (buffer + sga_step4b::buffer_field::RESOURCE) as u64;
        let iid = globals.step4b.resource_iid as u64;
        let makes = |state: u64, result: u64| {
            poke(buffer + sga_step4b::buffer_field::POOL, 0x08u8);
            run_device_returning(site, &globals, &[buffer as u64], || {
                poke(buffer + sga_step4b::buffer_field::POOL, 0x0cu8);
                poke(buffer + sga_step4b::buffer_field::ADDRESS, 0x1234u64);
                poke(buffer + sga_step4b::buffer_field::VIEW, 0x1234u64);
                let desc = [1u64, 0, 21, BUFFER_SHAPE, 0, 0, 0, 0];
                call(device, sga_device_tap::device_slot::PLACED_RESOURCE, &[0x1234, desc.as_ptr() as u64, state, 0, iid, out]);
                result
            })
        };
        assert_eq!(makes(0xffff_ffff, 0xffff_ff01), 0xffff_ff01);
        assert_eq!(counts(site), tally(1, 1, 0, 0));
        makes(0xffff_fffe, 1);
        assert_eq!(counts(site), tally(2, 1, 1, 0));
        assert_eq!(first_mismatch(site), Some(vec![drift(0, "state", 0, 0xffff_ffff, 0xffff_fffe)]));
        makes(0xffff_fffe, 0xffff_ff00);
        assert_eq!(counts(site), tally(3, 1, 1, 1));
        poke(globals.step4b.placing_device, 0u64);
        makes(0xffff_ffff, 1);
        assert_eq!(counts(site), tally(4, 1, 1, 2));
        poke(globals.step4b.placing_device, block(8) as u64);
        makes(0xffff_ffff, 1);
        assert_eq!(counts(site), tally(5, 1, 1, 3));
    }

    #[test]
    fn step_4_b1_creators_are_judged_on_their_tapped_device_calls() {
        let dev = block(0x40);
        poke(dev, table() as u64);
        let dev_cell = block(8);
        poke(dev_cell, dev as u64);
        let props_global = block(0x20);
        poke(props_global, [3u32, 0, 0, 1]);
        let sample_global = block(8);
        poke(sample_global, 0x1u64);
        let heap_desc_global = block(0x10);
        poke(heap_desc_global, [0u32, 0x100, 0, 1]);
        let main_wrapper = block(0x40);
        let ring_res = block(8);
        poke(ring_res, 0x7171_0000u64);
        let step4 = sga_step4::Addresses {
            device: dev_cell,
            ring_resource: ring_res,
            main_heap_wrapper: main_wrapper,
            buffer_heap_desc: heap_desc_global,
            readback_heap_properties: props_global,
            readback_sample: sample_global,
            iid_allocator: block(0x10),
            iid_heap: block(0x10),
            iid_query_heap: block(0x10),
            iid_resource: block(0x10),
            ..Default::default()
        };
        let globals = Globals { step4, ..Globals::default() };

        // 1. AllocatorCreate (0x48) — device is args[1], checks matched + mismatched kind.
        let alloc_site = site(sga_step4::title_rva::ALLOCATOR_CREATE);
        let entry = block(0x30);
        let made_alloc = 0xa110_c000u64;
        run_returning(alloc_site, &globals, &[entry as u64, dev as u64, 2], || {
            let mut out = 0u64;
            call(dev, sga_device_tap::device_slot::CREATE_COMMAND_ALLOCATOR, &[2, step4.iid_allocator as u64, &raw mut out as u64]);
            poke(entry + sga_step4::allocator_entry::ALLOCATOR, made_alloc);
            poke(entry + sga_step4::allocator_entry::USERS, 1u32);
            poke(entry + sga_step4::allocator_entry::PENDING, 0u32);
            poke(entry + sga_step4::allocator_entry::KIND, 2u32);
            poke(entry + sga_step4::allocator_entry::NEXT, 0u32);
            made_alloc
        });
        assert_eq!(counts(alloc_site), tally(1, 1, 0, 0));
        run_returning(alloc_site, &globals, &[entry as u64, dev as u64, 2], || {
            let mut out = 0u64;
            call(dev, sga_device_tap::device_slot::CREATE_COMMAND_ALLOCATOR, &[3, step4.iid_allocator as u64, &raw mut out as u64]);
            made_alloc
        });
        assert_eq!(counts(alloc_site), tally(2, 1, 1, 0));
        assert_eq!(first_mismatch(alloc_site), Some(vec![drift(0, "kind", 0, 2, 3)]));

        // 2. QueryCreate (0x138 + 0xd8 with 7 args and upper-dword stack garbage in desc[0]/desc[6]).
        let query_site = site(sga_step4::title_rva::QUERY_CREATE);
        let query = block(0x80);
        poke(query + sga_step4::query_object::COUNT, 16u32);
        poke(query + sga_step4::query_object::STRIDE, 8u16);
        poke(query + sga_step4::query_object::KIND, sga_step4::query_object::KIND_OCCLUSION);
        run_returning(query_site, &globals, &[query as u64], || {
            let qdesc = [sga_step4::query_object::HEAP_OCCLUSION, 16, 1];
            call(
                dev,
                sga_device_tap::device_slot::CREATE_QUERY_HEAP,
                &[qdesc.as_ptr() as u64, step4.iid_query_heap as u64, (query + sga_step4::query_object::HEAP) as u64],
            );
            let props = [3u32, 0, 0, 1, 1];
            let rdesc = [
                0xdead_beef_0000_0001u64,
                0,
                128,
                sga_step4::READBACK_BUFFER_SHAPE,
                1,
                1,
                0xbaad_f00d_0000_0000u64,
            ];
            call(
                dev,
                sga_device_tap::device_slot::CREATE_COMMITTED_RESOURCE,
                &[
                    props.as_ptr() as u64,
                    0,
                    rdesc.as_ptr() as u64,
                    sga_step4::READBACK_STATE_COPY_DEST as u64,
                    0,
                    step4.iid_resource as u64,
                    (query + sga_step4::query_object::READBACK) as u64,
                ],
            );
            poke(query + sga_step4::query_object::TAG, sga_step4::query_object::TAG_OCCLUSION);
            poke(query + sga_step4::query_object::HEAP, 0x9ea9u64);
            poke(query + sga_step4::query_object::READBACK, 0x4eadu64);
            1
        });
        assert_eq!(counts(query_site), tally(1, 1, 0, 0));
        // Failed GPU QueryCreate counts Unverified (not Mismatched).
        poke(query + sga_step4::query_object::HEAP, 0u64);
        poke(query + sga_step4::query_object::READBACK, 0u64);
        run_returning(query_site, &globals, &[query as u64], || 0);
        assert_eq!(counts(query_site), tally(2, 1, 0, 1));

        // 3. MainHeapCreate (0x78) nesting HeapWrapperCreate (0x78 + 0x70): innermost listener gets inner calls.
        let main_site = site(sga_step4::title_rva::MAIN_HEAP_CREATE);
        let wrap_site = site(sga_step4::title_rva::HEAP_WRAPPER_CREATE);
        run(main_site, &globals, &[0x10_0000, 0x200], || {
            call(dev, sga_device_tap::device_slot::DESCRIPTOR_INCREMENT, &[0]);
            run(wrap_site, &globals, &[main_wrapper as u64, 0, 0x10_0000, 0x10, sga_step4::heap_wrapper::SHADER_VISIBLE as u64], || {
                call(dev, sga_device_tap::device_slot::DESCRIPTOR_INCREMENT, &[0]);
                let hdesc = [0u32, 0x10, sga_step4::heap_wrapper::SHADER_VISIBLE, 1];
                let mut out = 0u64;
                call(
                    dev,
                    sga_device_tap::device_slot::CREATE_DESCRIPTOR_HEAP,
                    &[hdesc.as_ptr() as u64, step4.iid_heap as u64, &raw mut out as u64],
                );
                poke(main_wrapper + sga_step4::heap_wrapper::PLACED, 1u8);
                poke(main_wrapper + sga_step4::heap_wrapper::HEAP, 0x4ea9_1111u64);
                poke(main_wrapper + sga_step4::heap_wrapper::CPU_START, 0x10_0000u64);
                poke(main_wrapper + sga_step4::heap_wrapper::CPU_END, 0x10_0200u64);
                poke(main_wrapper + sga_step4::heap_wrapper::INCREMENT, 0x20u64);
                poke(main_wrapper + sga_step4::heap_wrapper::GPU_DELTA, 0x80_0000u64);
            });
        });
        assert_eq!(counts(wrap_site), tally(1, 1, 0, 0));
        assert_eq!(counts(main_site), tally(1, 1, 0, 0));

        // 4. BufferInit (0x70 then 0x78) — early return (0) expects 0 device calls.
        let init_site = site(sga_step4::title_rva::GFX_BUFFER_INIT);
        let buf = block(0x40);
        run_returning(init_site, &globals, &[buf as u64], || {
            poke(buf + sga_step4::buffer_field::TAG, 0u8);
            0
        });
        assert_eq!(counts(init_site), tally(1, 1, 0, 0));
    }

    #[test]
    fn step_5_live_checks_judge_device_list_and_state_entries() {
        let g = block(0x400);
        let step5 = sga_step5::Addresses {
            device: g,
            desc_stride: g + 0x08,
            scratch_handles: g + 0x10,
            view_pool_wrapper: g + 0x50,
            view_pool_base: g + 0x58,
            view_pool_head: g + 0x60,
            ring_seg2_base: g + 0x68,
            ring_base: g + 0x70,
            window_a: g + 0x78,
            window_size: g + 0x80,
            window_b: g + 0x88,
            fence_value: g + 0x90,
            pool_resident_count: g + 0x98,
            frame_counter_main: g + 0xa0,
            frame_counter_ptr: g + 0xa8,
        };
        let globals = Globals { step5, ..Globals::default() };

        // 1. Device-tapped 0x4e31bb0 (`TableSlotRawBuffer`): matches exact PlacedSRV + CopyDescriptors,
        //    and catches a mismatched remapped GPU address.
        let dev_tbl = table();
        let dev = block(0x40);
        poke(dev, dev_tbl as u64);
        poke(dev + 0x18, 1u8);
        poke(step5.device, dev as u64);
        poke(step5.desc_stride, 32u32);
        poke(step5.window_a, 0x1_0000_0000u64);
        poke(step5.window_size, 0x1000_0000u64);
        poke(step5.window_b, 0x2_0000_0000u64);
        let tls = block(0x1400);
        poke(tls + sga_step5::tls_field::INIT_FLAG, 1u8);
        poke(tls + sga_step5::tls_field::SCRATCH_SLOT, 1u8);
        poke(tls + sga_step5::tls_field::THREAD_FLAGS, 0u32);
        let scratch = block(0x40);
        poke(step5.scratch_handles + 8, scratch as u64);
        let tbl_obj = block(0x20);
        let tbl_mem = block(0x200);
        poke(tbl_obj + 0x10, tbl_mem as u64);
        let slot_desc = block(0x10);
        poke(slot_desc + 2, 3u16);

        let raw_site = site(sga_step5::title_rva::TABLE_SLOT_RAW_BUFFER);
        let call_dev = |slot: usize, args: &[u64]| {
            let f: unsafe extern "win64" fn(*mut usize, u64, u64, u64, u64, u64, u64, u64) -> u64 =
                unsafe { std::mem::transmute(peek(peek(dev) as usize + slot)) };
            let mut a = [0u64; 7];
            a[..args.len()].copy_from_slice(args);
            unsafe { f(dev as *mut usize, a[0], a[1], a[2], a[3], a[4], a[5], a[6]) };
        };
        unsafe {
            checked_step5_with_tls(raw_site, &globals, &[tbl_obj as u64, slot_desc as u64, 0x1_0000_0400], tls, || {
                let (rdesc, vdesc) = sga_step5::raw_buffer_descs(0x2_0000_0400);
                call_dev(sga_device_tap::device_slot::PLACED_SHADER_RESOURCE_VIEW, &[rdesc.as_ptr() as u64, vdesc.as_ptr() as u64, scratch as u64]);
                call_dev(sga_device_tap::device_slot::COPY_DESCRIPTORS, &[1, (tbl_mem + 3 * 32) as u64, scratch as u64, 0]);
                0
            });
        }
        assert_eq!(counts(raw_site), tally(1, 1, 0, 0));
        unsafe {
            checked_step5_with_tls(raw_site, &globals, &[tbl_obj as u64, slot_desc as u64, 0x1_0000_0400], tls, || {
                let (rdesc, vdesc) = sga_step5::raw_buffer_descs(0x9_9999_0000);
                call_dev(sga_device_tap::device_slot::PLACED_SHADER_RESOURCE_VIEW, &[rdesc.as_ptr() as u64, vdesc.as_ptr() as u64, scratch as u64]);
                call_dev(sga_device_tap::device_slot::COPY_DESCRIPTORS, &[1, (tbl_mem + 3 * 32) as u64, scratch as u64, 0]);
                0
            });
        }
        assert_eq!(counts(raw_site), tally(2, 1, 1, 0));

        // 2. List-tapped 0x2484ad0 (`GfxWaitValue64`) and 0x2484330 (`GfxResolveQueryData`).
        let l = list();
        let cb = block(0x100);
        poke(cb + sga_step5::cmdbuf_field::LIST, l as u64);
        let call_list = |slot: usize, args: &[u64]| {
            let f: SlotFn = unsafe { std::mem::transmute(peek(peek(l) as usize + slot)) };
            let mut a = [0u64; 6];
            a[..args.len()].copy_from_slice(args);
            unsafe { f(l as *mut usize, a[0], a[1], a[2], a[3], a[4], a[5]) };
        };
        let wait_site = site(sga_step5::title_rva::GFX_WAIT_VALUE64);
        unsafe {
            checked_step5_with_tls(wait_site, &globals, &[cb as u64, 0x5000, 0x77], 0, || {
                call_list(sga_step5::list_slot::WAIT_VALUE64, &[0x5000, 7, 0x77, 1]);
                0
            });
        }
        assert_eq!(counts(wait_site), tally(1, 1, 0, 0));
        unsafe {
            checked_step5_with_tls(wait_site, &globals, &[cb as u64, 0x5000, 0x77], 0, || {
                call_list(sga_step5::list_slot::WAIT_VALUE64, &[0x5000, 7, 0x88, 1]);
                0
            });
        }
        assert_eq!(counts(wait_site), tally(2, 1, 1, 0));

        // 3. State-verified 0x4e8aa10 (`ContextStateReset`) & 0x4fd2940 (`TexCpuAddressOf`).
        let reset_site = site(sga_step5::title_rva::CONTEXT_STATE_RESET);
        let raw_ctx = block(0xe080);
        let aligned_ctx = (raw_ctx + 63) & !63;
        unsafe {
            checked_step5_with_tls(reset_site, &globals, &[aligned_ctx as u64], 0, || {
                sga_step5::Step5Runtime::run_context_state_reset(aligned_ctx as u64);
                0
            });
        }
        assert_eq!(counts(reset_site), tally(1, 1, 0, 0));

        let cpu_addr_site = site(sga_step5::title_rva::TEX_CPU_ADDRESS_OF);
        unsafe {
            checked_step5_with_tls(cpu_addr_site, &globals, &[0x2_0000_0123, 0], 0, || 0x1_0000_0123);
            checked_step5_with_tls(cpu_addr_site, &globals, &[0x2_0000_0123, 0], 0, || 0x2_0000_0123);
        }
        assert_eq!(counts(cpu_addr_site), tally(2, 1, 1, 0));
    }

    #[test]
    fn step_5_b2_live_checks_judge_device_and_state_entries() {
        let g = block(0x400);
        let step5_b2 = sga_step5_b2::AddressesB2 {
            device: g,
            display_mode_row: g + 0x08,
            refresh_num: g + 0x10,
            refresh_den: g + 0x14,
            frame_token_ring: g + 0x20,
            frame_id_ring: g + 0x40,
            frame_token_ring_idx: g + 0x60,
            scatter_unmap_count: g + 0x68,
            ..Default::default()
        };
        let globals = Globals { step5_b2, ..Globals::default() };

        let dev_tbl = table();
        let dev = block(0x40);
        poke(dev, dev_tbl as u64);
        poke(step5_b2.device, dev as u64);
        let call_dev = |slot: usize, args: &[u64]| {
            let f: sga_device_tap::DeviceSlotFn = unsafe { std::mem::transmute(peek(peek(dev) as usize + slot)) };
            let mut a = [0u64; 7];
            a[..args.len()].copy_from_slice(args);
            unsafe { f(dev as *mut usize, a[0], a[1], a[2], a[3], a[4], a[5], a[6]) };
        };

        let fi_site = site(sga_step5_b2::title_rva::FRAME_INTERVAL_CONFIGURE);
        let cfg = block(16);
        poke(cfg + 2, 2u8);
        poke(cfg + 3, 0u8);
        poke(step5_b2.display_mode_row, 0u8);
        unsafe {
            checked_step5_b2(fi_site, &globals, &[cfg as u64], || {
                call_dev(sga_device_tap::device_slot::SET_FRAME_INTERVAL_X, &[0, 33333, 3, 0]);
                call_dev(sga_device_tap::device_slot::SCHEDULE_FRAME_EVENT_X, &[0, 0, 0, 0]);
                0
            });
            checked_step5_b2(fi_site, &globals, &[cfg as u64], || {
                call_dev(sga_device_tap::device_slot::SET_FRAME_INTERVAL_X, &[0, 16667, 3, 0]);
                call_dev(sga_device_tap::device_slot::SCHEDULE_FRAME_EVENT_X, &[0, 0, 0, 0]);
                0
            });
        }
        assert_eq!(counts(fi_site), tally(2, 1, 1, 0));

        let unmap_site = site(sga_step5_b2::title_rva::XMEM_UNMAP_SCATTER_BATCH);
        poke(step5_b2.scatter_unmap_count, 5u32);
        unsafe {
            checked_step5_b2(unmap_site, &globals, &[], || {
                poke(step5_b2.scatter_unmap_count, 0u32);
                0
            });
            checked_step5_b2(unmap_site, &globals, &[], || {
                poke(step5_b2.scatter_unmap_count, 1u32);
                0
            });
        }
        assert_eq!(counts(unmap_site), tally(2, 1, 1, 0));
    }
}
