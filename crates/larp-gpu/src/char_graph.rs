mod outcome;
mod plan;

use std::cell::UnsafeCell;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_RANGE, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, D3D12_RESOURCE_STATES,
    D3D12_SHADER_BYTECODE, ID3D12Device, ID3D12PipelineState, ID3D12Resource, ID3D12RootSignature,
};

use crate::askwhy::{Ask, Who};
use crate::barriers::{Wait, compute_uav, publish_compute_writes, wait};
use crate::host::{HostList, QueueFence, host, transition};
use crate::hostmem::Pool;
use crate::object::This;
use crate::shadow::Shadow;

pub use outcome::{Outcome, count, report};

const TRUNK_CODE: &[u8] = include_bytes!("char_graph/trunk.dxil");
const WIDE_CODE: &[u8] = include_bytes!("char_graph/wide.dxil");
const WIDE_GROUP: u32 = 64;
const MODELS: usize = 16;
const FRAMES: usize = 8;
pub const JOBS: usize = 32;
const TRUNK_STRIDE: u64 = 4096;
const RETRY_AFTER: u32 = 60;
const UNSWEPT_MOST: u64 = 16;
const PLAN_READ: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Range {
    pub address: u64,
    pub bytes: u64,
}

impl Range {
    pub fn overlaps(&self, other: &Self) -> bool {
        let end = |range: &Self| range.address.saturating_add(range.bytes);
        self.address.max(other.address) < end(self).min(end(other))
    }
}

/// A place in the title's table of weight buffers and the asset it held.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Slot {
    pub index: u32,
    pub asset: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Key {
    pub identity: u64,
    pub slots: [Slot; 2],
    pub weights: Range,
    pub table: Range,
}

pub struct Model {
    pub key: Key,
    pub features: Vec<u8>,
    pub program: Vec<u8>,
    pub scratch_halves: usize,
    pub inputs: u32,
    pub outputs: u32,
}

pub struct Job {
    pub model: Arc<Bound>,
    pub input: Range,
    pub output: Range,
}

pub enum Found {
    Ready(Arc<Bound>),
    Unknown,
    Left(Outcome),
}

struct Reading {
    fence: QueueFence,
    buffer: ID3D12Resource,
}

/// A model whose plan is made and whose buffers exist.
pub struct Bound {
    plan: ID3D12Resource,
    upload: ID3D12Resource,
    address: u64,
    bytes: u64,
    uploaded: AtomicBool,
    weights: Range,
    inputs: u32,
    outputs: u32,
}

unsafe impl Send for Reading {}
unsafe impl Sync for Reading {}
unsafe impl Send for Bound {}
unsafe impl Sync for Bound {}

struct Source {
    model: Model,
    network: plan::Network,
    reading: OnceLock<Reading>,
}

enum Stage {
    Reading(Arc<Source>),
    Building(Arc<Made>),
    Ready(Arc<Bound>),
    CopyFailed { why: Outcome, asked: u32 },
    Refused(Outcome),
}

type Made = OnceLock<Result<Arc<Bound>, Outcome>>;

struct Entry {
    key: Key,
    used: u64,
    stage: Stage,
}

struct Models {
    entries: Vec<Entry>,
    clock: u64,
    swept: u64,
}

static KNOWN: Mutex<Models> = Mutex::new(Models::new());

impl Models {
    const fn new() -> Self {
        Self { entries: Vec::new(), clock: 0, swept: 0 }
    }

    fn find(&mut self, key: &Key) -> Found {
        self.clock += 1;
        let Some(at) = self.entries.iter().position(|entry| entry.key == *key) else { return Found::Unknown };
        let entry = &mut self.entries[at];
        entry.used = self.clock;
        match &mut entry.stage {
            Stage::Ready(bound) => Found::Ready(bound.clone()),
            Stage::Refused(why) => Found::Left(*why),
            Stage::CopyFailed { asked, .. } if *asked == RETRY_AFTER => Found::Unknown,
            Stage::CopyFailed { why, asked } => {
                *asked += 1;
                Found::Left(*why)
            }
            Stage::Reading(source) => match source.reading.get() {
                Some(reading) if reading.fence.is_complete() => {
                    entry.stage = Stage::Building(build(source.clone()));
                    Found::Left(Outcome::WaitingPlan)
                }
                None if Arc::strong_count(source) == 1 => {
                    self.entries.swap_remove(at);
                    Found::Unknown
                }
                _ => Found::Left(Outcome::WaitingReadback),
            },
            Stage::Building(made) => match made.get().cloned() {
                Some(Ok(bound)) => {
                    entry.stage = Stage::Ready(bound.clone());
                    Found::Ready(bound)
                }
                Some(Err(why)) => {
                    entry.stage = Stage::Refused(why);
                    Found::Left(why)
                }
                None => Found::Left(Outcome::WaitingPlan),
            },
        }
    }

    fn add(&mut self, key: Key, stage: Stage) {
        if let Some(held) = self.entries.iter().position(|entry| entry.key == key) {
            self.entries.swap_remove(held);
        } else if self.entries.len() == MODELS
            && let Some(oldest) = (0..MODELS).min_by_key(|&at| self.entries[at].used)
        {
            self.entries.swap_remove(oldest);
        }
        self.clock += 1;
        self.entries.push(Entry { key, used: self.clock, stage });
    }

    fn copy_failed(&mut self, key: Key, why: Outcome) {
        let retried = self.entries.iter().any(|entry| entry.key == key && matches!(entry.stage, Stage::CopyFailed { .. }));
        self.add(key, if retried { Stage::Refused(why) } else { Stage::CopyFailed { why, asked: 0 } });
    }

    fn keep_live(&mut self, frame: u64, asset: impl Fn(u32) -> u64) {
        let unwatched = frame.saturating_sub(self.swept) > UNSWEPT_MOST;
        self.swept = frame;
        self.entries.retain(|entry| !unwatched && entry.key.slots.iter().all(|slot| asset(slot.index) == slot.asset));
    }
}

pub fn find(key: &Key) -> Found {
    KNOWN.try_lock().map_or(Found::Left(Outcome::ModelLockContended), |mut known| known.find(key))
}

/// Forgets every model whose weight slots no longer hold the assets it was read from.
/// `asset` gives what a slot holds now. False if the models were in use and nothing was checked.
pub fn keep_live(asset: impl Fn(u32) -> u64) -> bool {
    KNOWN.try_lock().map(|mut known| known.keep_live(crate::frame::current(), asset)).is_ok()
}

fn build(source: Arc<Source>) -> Arc<Made> {
    let made = Arc::new(OnceLock::new());
    let into = made.clone();
    std::thread::spawn(move || {
        let bound = bound(&source).map(Arc::new);
        tracing::info!(refused = ?bound.as_ref().err(), "character graph: model bound");
        let _ = into.set(bound);
    });
    made
}

fn bound(source: &Source) -> Result<Bound, Outcome> {
    pipelines().ok_or(Outcome::PipelineCreateFailed)?;
    trunk_buffer().ok_or(Outcome::GpuBufferAllocFailed)?;
    let model = &source.model;
    let split = Tables::of(&source.network, model).ok_or(Outcome::PlanValidationFailed)?;
    let reading = source.reading.get().ok_or(Outcome::ReadbackMapFailed)?;
    let tables = read_back(&reading.buffer, split.bytes()).ok_or(Outcome::ReadbackMapFailed)?;
    let plan = planned(source, &split, &tables).ok_or(Outcome::PlanValidationFailed)?;
    let bytes = plan.bytes.len() as u64;
    let host = host().ok_or(Outcome::GpuBufferAllocFailed)?;
    let (upload, mapped) = host.upload_buffer(Pool::Bind, bytes).ok_or(Outcome::GpuBufferAllocFailed)?;
    if mapped.is_null() {
        return Err(Outcome::GpuBufferAllocFailed);
    }
    unsafe { std::ptr::copy_nonoverlapping(plan.bytes.as_ptr(), mapped, plan.bytes.len()) };
    let held = host.uav_buffer(Pool::Bind, bytes).ok_or(Outcome::GpuBufferAllocFailed)?;
    let address = unsafe { held.GetGPUVirtualAddress() };
    Ok(Bound {
        plan: held,
        upload,
        address,
        bytes,
        uploaded: AtomicBool::new(false),
        weights: model.key.weights,
        inputs: model.inputs,
        outputs: model.outputs,
    })
}

fn planned(source: &Source, split: &Tables, bytes: &[u8]) -> Option<plan::Plan> {
    let (model, network) = (&source.model, &source.network);
    let (table, rest) = bytes.split_at(split.table);
    let table: Vec<u16> = table.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
    let header = plan::feature_table(&model.features)?;
    let features = plan::Features::read(&table, header, network.small as usize)?;
    let picks = |at: u32| rest.get(at as usize..);
    let plan = plan::plan(network, &features, picks(network.input_ids)?, picks(network.output_ids)?)?;
    tracing::info!(cells = plan.cells, trunk = plan.trunk_halves, outputs = plan.outputs, "character graph: plan made");
    let agreed = features.inputs == model.inputs && plan.outputs == model.outputs;
    (agreed && u64::from(plan.trunk_halves) * 2 <= TRUNK_STRIDE).then_some(plan)
}

struct Tables {
    table: usize,
    picks: usize,
}

impl Tables {
    fn of(network: &plan::Network, model: &Model) -> Option<Self> {
        let end = |at: u32, count: u32| at as usize + count as usize * 4;
        let picks = end(network.input_ids, network.gathered).max(end(network.output_ids, network.outputs));
        let table = usize::try_from(model.key.table.bytes).ok()?;
        (table <= 1 << 16 && table.is_multiple_of(4) && picks <= 1 << 20).then_some(Self { table, picks })
    }

    fn bytes(&self) -> usize {
        self.table + self.picks
    }
}

fn read_back(buffer: &ID3D12Resource, bytes: usize) -> Option<Vec<u8>> {
    let mut from = std::ptr::null_mut();
    unsafe {
        buffer.Map(0, Some(&D3D12_RANGE { Begin: 0, End: bytes }), Some(&mut from)).ok()?;
        let held = (!from.is_null()).then(|| std::slice::from_raw_parts(from.cast::<u8>(), bytes).to_vec());
        buffer.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        held
    }
}

struct Pipelines {
    root: ID3D12RootSignature,
    trunk: ID3D12PipelineState,
    wide: ID3D12PipelineState,
}
unsafe impl Send for Pipelines {}
unsafe impl Sync for Pipelines {}

impl Pipelines {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, TRUNK_CODE)? };
        let pipeline = |code: &'static [u8]| {
            let mut description = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: ManuallyDrop::new(Some(root.clone())),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            let made = unsafe { device.CreateComputePipelineState(&description) };
            unsafe { ManuallyDrop::drop(&mut description.pRootSignature) };
            made
        };
        let (trunk, wide) = (pipeline(TRUNK_CODE)?, pipeline(WIDE_CODE)?);
        Ok(Self { root, trunk, wide })
    }
}

fn pipelines() -> Option<&'static Pipelines> {
    static PIPELINES: OnceLock<Option<Pipelines>> = OnceLock::new();
    PIPELINES
        .get_or_init(|| {
            Pipelines::new(&host()?.device)
                .inspect_err(|error| tracing::warn!(%error, "character graph: no pipelines"))
                .ok()
        })
        .as_ref()
}

struct Trunk {
    _buffer: ID3D12Resource,
    address: u64,
}
unsafe impl Send for Trunk {}
unsafe impl Sync for Trunk {}

fn trunk_buffer() -> Option<&'static Trunk> {
    static TRUNK: OnceLock<Option<Trunk>> = OnceLock::new();
    TRUNK
        .get_or_init(|| {
            let buffer = host()?.uav_buffer(Pool::Bind, TRUNK_STRIDE * JOBS as u64)?;
            let address = unsafe { buffer.GetGPUVirtualAddress() };
            Some(Trunk { _buffer: buffer, address })
        })
        .as_ref()
}

fn shadow(range: Range) -> Option<Arc<Shadow>> {
    crate::shadow::find(range.address, range.bytes).filter(|held| held.left(range.address) >= range.bytes)
}

fn read_by(list: &HostList, held: &Arc<Shadow>, range: Range) -> u64 {
    held.refresh(list, range.address, range.bytes, Ask::sized(Who::RootSrvSized, range.bytes));
    held.gpu(range.address)
}

/// # Safety
/// `command` is null or a live title list.
pub unsafe fn takes(command: usize) -> bool {
    unsafe { HostList::direct_title_list(command as This) }
}

struct Copying {
    source: Arc<Source>,
    ranges: [Range; 2],
    held: [Arc<Shadow>; 2],
    buffer: ID3D12Resource,
}

unsafe impl Send for Copying {}

impl Copying {
    fn new(model: Model, network: plan::Network) -> Result<Self, Outcome> {
        let split = Tables::of(&network, &model).ok_or(Outcome::PlanValidationFailed)?;
        let Key { table, weights, .. } = model.key;
        let weights = Range { address: weights.address, bytes: split.picks as u64 };
        let held = |range| shadow(range).ok_or(Outcome::FirstSightShadowMissing);
        let held = [held(table)?, held(weights)?];
        let buffer = host()
            .and_then(|host| host.read_back_buffer(Pool::ReadBack, split.bytes() as u64))
            .ok_or(Outcome::FirstSightNoReadback)?;
        Ok(Self { source: Arc::new(Source { model, network, reading: OnceLock::new() }), ranges: [table, weights], held, buffer })
    }

    fn record(self, list: &HostList) {
        let Self { source, ranges, held, buffer } = self;
        for (held, range) in held.iter().zip(ranges) {
            read_by(list, held, range);
        }
        wait(list, Wait::BufferCopyBefore);
        let mut to = 0;
        for (held, range) in held.iter().zip(ranges) {
            unsafe {
                list.list().CopyBufferRegion(&buffer, to, &held.buffer, held.offset(range.address), range.bytes);
            }
            list.keep(&held.buffer);
            to += range.bytes;
        }
        wait(list, Wait::BufferCopyAfter);
        list.mark_work();
        list.keep(&buffer);
        list.after_signal(move |fence| {
            let _ = source.reading.set(Reading { fence, buffer });
        });
    }
}

fn first_sight(model: Model, record: impl FnOnce(Copying) -> bool) -> Outcome {
    let Ok(mut known) = KNOWN.try_lock() else { return Outcome::ModelLockContended };
    let key = model.key;
    let Some(network) = plan::recognise(&model.program, model.scratch_halves, key.weights.bytes) else {
        tracing::info!(bytes = model.program.len(), "character graph: another program, left to the title");
        known.add(key, Stage::Refused(Outcome::UnrecognisedProgram));
        return Outcome::UnrecognisedProgram;
    };
    let queued = Copying::new(model, network).and_then(|copying| {
        let source = copying.source.clone();
        if record(copying) { Ok(source) } else { Err(Outcome::FirstSightListClosed) }
    });
    match queued {
        Ok(source) => {
            known.add(key, Stage::Reading(source));
            Outcome::FirstSightQueued
        }
        Err(why) => {
            tracing::warn!(?why, "character graph: a model's tables were not copied");
            known.copy_failed(key, why);
            why
        }
    }
}

/// Queues the copy of a new model's tables, which only `FirstSightQueued` says was recorded.
///
/// # Safety
/// `command` is an open title list of this thread whose pending transitions are recorded.
pub unsafe fn bind(command: usize, model: Model) -> Outcome {
    first_sight(model, |copying| {
        let run = move |back: This| crate::list::with_state(back, |list, _| copying.record(list));
        unsafe { HostList::defer_foreign_pass(command as This, &[], run) }
    })
}

struct Work {
    job: Job,
    held: [Arc<Shadow>; 3],
}

struct Frame {
    taken: AtomicBool,
    dispatched: AtomicBool,
    count: AtomicU32,
    work: UnsafeCell<[Option<Work>; JOBS]>,
}
unsafe impl Sync for Frame {}

static WAITING: [Frame; FRAMES] = [const {
    Frame {
        taken: AtomicBool::new(false),
        dispatched: AtomicBool::new(false),
        count: AtomicU32::new(0),
        work: UnsafeCell::new([const { None }; JOBS]),
    }
}; FRAMES];

struct Ticket<const SLOT: usize>;

impl<const SLOT: usize> Drop for Ticket<SLOT> {
    fn drop(&mut self) {
        let frame = &WAITING[SLOT];
        if !frame.dispatched.load(Ordering::Relaxed) {
            outcome::DROPPED.add(frame.count.load(Ordering::Relaxed));
        }
        release(SLOT);
    }
}

fn release(slot: usize) {
    let frame = &WAITING[slot];
    unsafe { &mut *frame.work.get() }.iter_mut().for_each(|work| *work = None);
    frame.dispatched.store(false, Ordering::Relaxed);
    frame.taken.store(false, Ordering::Release);
}

unsafe fn defer<const SLOT: usize>(command: This) -> bool {
    let ticket = Ticket::<SLOT>;
    let jobs = WAITING[SLOT].count.load(Ordering::Relaxed);
    let run = move |back: This| {
        let _ticket = ticket;
        crate::list::with_state(back, |list, state| {
            dispatch(list, SLOT);
            state.after_foreign(list);
        });
    };
    const { assert!(size_of::<Ticket<SLOT>>() == 0) };
    let accepted = unsafe { HostList::defer_foreign_pass(command, &[], run) };
    if !accepted {
        outcome::DROPPED.take_back(jobs);
    }
    accepted
}

/// Jobs whose buffers are held and whose recording slot is taken.
pub struct Reserved(usize);

impl Reserved {
    pub fn new(jobs: [Option<Job>; JOBS]) -> Result<Self, Outcome> {
        let free = |frame: &Frame| frame.taken.compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed).is_ok();
        let reserved = Self(WAITING.iter().position(free).ok_or(Outcome::NoFreeSlot)?);
        let frame = &WAITING[reserved.0];
        let work = unsafe { &mut *frame.work.get() };
        let mut count = 0;
        for (job, work) in jobs.into_iter().flatten().zip(work) {
            *work = Some(prepared(job)?);
            count += 1;
        }
        frame.count.store(count, Ordering::Relaxed);
        Ok(reserved)
    }

    /// # Safety
    /// `command` is an open title list of this thread whose pending transitions are recorded.
    pub unsafe fn record(self, command: usize) -> bool {
        let slot = ManuallyDrop::new(self).0;
        let command = command as This;
        unsafe {
            match slot {
                0 => defer::<0>(command),
                1 => defer::<1>(command),
                2 => defer::<2>(command),
                3 => defer::<3>(command),
                4 => defer::<4>(command),
                5 => defer::<5>(command),
                6 => defer::<6>(command),
                _ => defer::<7>(command),
            }
        }
    }
}

impl Drop for Reserved {
    fn drop(&mut self) {
        release(self.0);
    }
}

fn prepared(mut job: Job) -> Result<Work, Outcome> {
    let (input, output) = (u64::from(job.model.inputs) * 2, u64::from(job.model.outputs) * 2);
    let weights = job.model.weights;
    let aligned = [job.input.address, job.output.address, weights.address].iter().all(|address| address.is_multiple_of(4));
    if job.input.bytes < input || job.output.bytes < output || !aligned {
        return Err(Outcome::BufferTooShortOrMisaligned);
    }
    job.input.bytes = input.next_multiple_of(4).min(job.input.bytes);
    job.output.bytes = output;
    let held = |range| shadow(range).ok_or(Outcome::ShadowLookupFailed);
    Ok(Work { held: [held(weights)?, held(job.input)?, held(job.output)?], job })
}

fn dispatch(list: &HostList, slot: usize) {
    let frame = &WAITING[slot];
    let work = unsafe { &(&*frame.work.get())[..frame.count.load(Ordering::Relaxed) as usize] };
    let (Some(pipelines), Some(trunk)) = (pipelines(), trunk_buffer()) else { return };
    let models = || {
        let model = |work: &'static Work| &work.job.model;
        let first = move |&(at, held): &(usize, &'static Work)| {
            !work[..at].iter().flatten().any(|before| Arc::ptr_eq(model(before), model(held)))
        };
        work.iter().flatten().enumerate().filter(first).map(move |(_, held)| model(held))
    };
    models().for_each(|model| open_plan(list, model));
    let mut views = [[0u64; 5]; JOBS];
    for (at, Work { job, held }) in work.iter().flatten().enumerate() {
        let [weights, input, output] = held;
        let weights = read_by(list, weights, job.model.weights);
        let input = read_by(list, input, job.input);
        let result = read_by(list, output, job.output);
        output.gpu_writes(list, job.output.address, job.output.bytes);
        views[at] = [job.model.address, weights, input, trunk.address + TRUNK_STRIDE * at as u64, result];
    }
    let bind = |[plan, weights, input, trunk, result]: [u64; 5]| {
        let commands = list.list();
        unsafe {
            commands.SetComputeRootConstantBufferView(0, plan);
            commands.SetComputeRootShaderResourceView(1, plan);
            commands.SetComputeRootShaderResourceView(2, weights);
            commands.SetComputeRootShaderResourceView(3, input);
            commands.SetComputeRootUnorderedAccessView(4, trunk);
            commands.SetComputeRootUnorderedAccessView(5, result);
        }
    };
    compute_uav(list);
    list.foreign(|| {
        unsafe {
            list.list().SetComputeRootSignature(&pipelines.root);
            list.list().SetPipelineState(&pipelines.trunk);
        }
        for &views in &views[..work.len()] {
            bind(views);
            unsafe { list.list().Dispatch(1, 1, 1) };
        }
    });
    compute_uav(list);
    list.foreign(|| {
        unsafe { list.list().SetPipelineState(&pipelines.wide) };
        for (&views, work) in views.iter().zip(work.iter().flatten()) {
            let outputs = work.job.model.outputs;
            bind(views);
            unsafe { list.list().Dispatch(outputs.div_ceil(WIDE_GROUP), 1, 1) };
        }
    });
    publish_compute_writes(list);
    models().for_each(|model| change(list, model, PLAN_READ, D3D12_RESOURCE_STATE_COMMON));
    frame.dispatched.store(true, Ordering::Relaxed);
    outcome::DISPATCHED.add(work.len() as u32);
}

fn change(list: &HostList, model: &Bound, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
    unsafe { list.list().ResourceBarrier(&[transition(&model.plan, before, after)]) };
    list.mark_work();
}

fn open_plan(list: &HostList, model: &Arc<Bound>) {
    list.keep(&model.plan);
    if model.uploaded.load(Ordering::Acquire) {
        change(list, model, D3D12_RESOURCE_STATE_COMMON, PLAN_READ);
        return;
    }
    change(list, model, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
    unsafe { list.list().CopyBufferRegion(&model.plan, 0, &model.upload, 0, model.bytes) };
    change(list, model, D3D12_RESOURCE_STATE_COPY_DEST, PLAN_READ);
    list.keep(&model.upload);
    let model = model.clone();
    list.after_signal(move |_| model.uploaded.store(true, Ordering::Release));
}

#[cfg(test)]
mod tests;
