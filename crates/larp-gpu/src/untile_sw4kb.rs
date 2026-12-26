//! Host-only streamed texture utility. This shader does not enter guest translation or the PSO catalog.
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex, OnceLock};

use larp_formats::texture::{Layout, Sw4KbAddress};
use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{Interface, Result};

use crate::host::{PooledUpload, transition};
use crate::texevents::Hosted;

const MIN_BYTES: u64 = 256 << 10;
const GROUP_WIDTH: u32 = 64;
const RING_ALIGN: u64 = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as u64;
const DEFAULT_RING_BYTES: u64 = 64 << 20;
const SMALL_CARD_RING_BYTES: u64 = 32 << 20;
const SMALL_CARD_VRAM: u64 = 8 << 30;
const MAX_MULTI_CHUNK_BYTES: u64 = 16 << 20;
const INITIAL_COMPUTE_LISTS: usize = 4;
const MAX_IN_FLIGHT: usize = 32;

static GPU_MIPS: AtomicU64 = AtomicU64::new(0);
static GPU_BYTES: AtomicU64 = AtomicU64::new(0);
static CPU_MIPS: AtomicU64 = AtomicU64::new(0);
static BG_BATCHES: AtomicU64 = AtomicU64::new(0);
static RING_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static DIRECT_GATE_SKIPS: AtomicU64 = AtomicU64::new(0);
static SUBMITTED_TICKET: AtomicU64 = AtomicU64::new(0);
static COMPLETED_TICKET: AtomicU64 = AtomicU64::new(0);
static RETIRED_TICKET: AtomicU64 = AtomicU64::new(0);
static WARM_STARTED: AtomicBool = AtomicBool::new(false);
static BG_DEAD: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Direct,
    Background,
}

pub(crate) fn parse_mode(sw4kb: Option<&str>, bg: Option<&str>) -> Mode {
    let bg_on = bg.map(str::trim).is_some_and(|s| {
        s == "1"
            || s.eq_ignore_ascii_case("true")
            || s.eq_ignore_ascii_case("on")
            || s.eq_ignore_ascii_case("yes")
    });
    match sw4kb.map(str::trim) {
        Some("2") => Mode::Background,
        Some(s) if s.eq_ignore_ascii_case("bg") || s.eq_ignore_ascii_case("v2") => Mode::Background,
        Some("1") => {
            if bg_on { Mode::Background } else { Mode::Direct }
        }
        _ => Mode::Off,
    }
}

#[inline(never)]
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = parse_mode(
            std::env::var("LARP_GPU_UNTILE_SW4KB").ok().as_deref(),
            std::env::var("LARP_GPU_UNTILE_BG").ok().as_deref(),
        );
        if m != Mode::Off {
            tracing::info!(?m, "streamed mip GPU untile mode");
        }
        m
    })
}

#[inline(never)]
pub(crate) fn enabled() -> bool {
    mode() != Mode::Off
}

#[inline]
pub(crate) fn background_enabled() -> bool {
    mode() == Mode::Background
}

/// Fast non-reentrant one-shot background warmup triggered after `Host` initialization.
/// Checks an inline `AtomicBool` first so steady-state `host()` calls pay a single byte load,
/// and initializes `BG` asynchronously so neither `host()` nor `with_mips` ever blocks or deadlocks.
#[inline]
pub(crate) fn warm(host: &'static crate::host::Host) {
    if !WARM_STARTED.load(Relaxed) {
        warm_slow(host);
    }
}

#[inline(never)]
fn warm_slow(host: &'static crate::host::Host) {
    if WARM_STARTED.swap(true, AcqRel) || mode() != Mode::Background {
        return;
    }
    if let Err(error) = std::thread::Builder::new()
        .name("larp-bg-untile-init".into())
        .spawn(move || {
            let _ = bg_handle(host);
        })
    {
        let _ = BG.set(None);
        tracing::warn!(%error, "streamed mip background untiler warmup thread spawn failed");
    }
}

/// True when background mode is configured AND `BgUntiler` is active (or still warming up on an
/// `ID3D12Device10`-capable `Host`, or before `Host` initialization in early startup / unit tests).
/// Never initializes `BgUntiler` synchronously on the caller's thread.
#[inline(never)]
pub(crate) fn background_active() -> bool {
    if mode() != Mode::Background || BG_DEAD.load(Acquire) {
        return false;
    }
    if let Some(slot) = BG.get() {
        return slot.is_some();
    }
    match crate::host::host_if_initialized() {
        Some(host) => host.device10().is_some(),
        None => true,
    }
}

pub(crate) fn cpu_mips(count: u64) {
    CPU_MIPS.fetch_add(count, Relaxed);
}

#[inline(never)]
pub(crate) fn log_counts() {
    let gpu_untiled_mips = GPU_MIPS.load(Relaxed);
    let gpu_untiled_bytes = GPU_BYTES.load(Relaxed);
    let cpu_fallback_mips = CPU_MIPS.load(Relaxed);
    let bg_batches = BG_BATCHES.load(Relaxed);
    let ring_fallbacks = RING_FALLBACKS.load(Relaxed);
    let direct_gate_skips = DIRECT_GATE_SKIPS.load(Relaxed);
    if gpu_untiled_mips != 0 || cpu_fallback_mips != 0 {
        tracing::info!(
            gpu_untiled_mips,
            gpu_untiled_bytes,
            cpu_fallback_mips,
            bg_batches,
            ring_fallbacks,
            direct_gate_skips,
            "streamed mip untile"
        );
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Constants {
    width: u32,
    height: u32,
    pitch_blocks: u32,
    element_bytes: u32,
    row_pitch: u32,
    x_shift: u32,
    y_shift: u32,
    x_mask: u32,
    y_mask: u32,
    tail_x: u32,
    tail_y: u32,
}

#[derive(Clone)]
pub(crate) struct Mip {
    pub(crate) subresource: u32,
    pub(crate) footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    pub(crate) source: std::ops::Range<usize>,
    constants: Constants,
    staged_offset: u64,
}

impl Mip {
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub(crate) fn new(
        layout: &Layout,
        level: u32,
        slice: u32,
        read_offset: u64,
        read_len: usize,
        subresource: u32,
        footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        rows: u32,
        row_bytes: u64,
    ) -> Option<Self> {
        if row_bytes.checked_mul(u64::from(rows))? < MIN_BYTES {
            return None;
        }
        Self::plan(
            layout,
            level,
            slice,
            read_offset,
            read_len,
            subresource,
            footprint,
            rows,
            row_bytes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn plan(
        layout: &Layout,
        level: u32,
        slice: u32,
        read_offset: u64,
        read_len: usize,
        subresource: u32,
        footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        rows: u32,
        row_bytes: u64,
    ) -> Option<Self> {
        let Sw4KbAddress {
            offset,
            size,
            pitch_blocks,
            x_shift,
            y_shift,
            x_mask,
            y_mask,
            tail_x,
            tail_y,
        } = layout.sw4kb_address(level, slice)?;
        let mip = layout.mips.get(level as usize)?;
        let element_bytes = layout.desc.element_bytes;
        let row_pitch = footprint.Footprint.RowPitch;
        if rows != mip.height
            || footprint.Footprint.Depth != 1
            || row_bytes != u64::from(mip.width) * u64::from(element_bytes)
            || row_bytes > u64::from(row_pitch)
            || !row_pitch.is_multiple_of(16)
            || rows.checked_mul(row_pitch).is_none()
            || size > u64::from(u32::MAX)
        {
            return None;
        }
        let start = usize::try_from(offset.checked_sub(read_offset)?).ok()?;
        let end = start.checked_add(usize::try_from(size).ok()?)?;
        if end > read_len {
            return None;
        }
        Some(Self {
            subresource,
            footprint,
            source: start..end,
            staged_offset: 0,
            constants: Constants {
                width: mip.width,
                height: mip.height,
                pitch_blocks,
                element_bytes,
                row_pitch,
                x_shift,
                y_shift,
                x_mask,
                y_mask,
                tail_x,
                tail_y,
            },
        })
    }

    fn output_len(&self) -> u64 {
        u64::from(self.constants.height) * u64::from(self.constants.row_pitch)
    }

    fn texel_bytes(&self) -> u64 {
        u64::from(self.constants.width)
            * u64::from(self.constants.height)
            * u64::from(self.constants.element_bytes)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(crate) fn plan_mip(
    layout: &Layout,
    level: u32,
    slice: u32,
    read_offset: u64,
    read_len: usize,
    subresource: u32,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    rows: u32,
    row_bytes: u64,
) -> Option<Mip> {
    Mip::plan(
        layout,
        level,
        slice,
        read_offset,
        read_len,
        subresource,
        footprint,
        rows,
        row_bytes,
    )
}

#[derive(Clone)]
struct Pipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

impl Pipeline {
    fn new(device: &ID3D12Device) -> Result<Self> {
        let cs = crate::host::compile(
            include_str!("untile_sw4kb.hlsl"),
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )?;
        let constants = D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: (size_of::<Constants>() / 4) as u32,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let descriptor = |kind| D3D12_ROOT_PARAMETER {
            ParameterType: kind,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let params = [
            constants,
            descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV),
            descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV),
        ];
        let root = crate::host::root_signature_from_params(device, &params)?;
        // SAFETY: the pipeline description borrows the live signature and bytecode.
        unsafe {
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: cs.as_ptr().cast(),
                    BytecodeLength: cs.len(),
                },
                ..Default::default()
            })?;
            Ok(Self { root, pso })
        }
    }

    unsafe fn dispatch(
        &self,
        list: &ID3D12GraphicsCommandList,
        constants: &Constants,
        source: u64,
        output: u64,
    ) {
        // SAFETY: source and output are live buffers in SRV and UAV states,
        // and the plan bounds every shader access to these bindings.
        unsafe {
            list.SetComputeRoot32BitConstants(
                0,
                (size_of::<Constants>() / 4) as u32,
                std::ptr::from_ref(constants).cast(),
                0,
            );
            list.SetComputeRootShaderResourceView(1, source);
            list.SetComputeRootUnorderedAccessView(2, output);
            list.Dispatch(
                (constants.row_pitch / 16).div_ceil(GROUP_WIDTH),
                constants.height,
                1,
            );
        }
    }

    /// Records the same dispatch and barriers for the v1 direct-list runtime and readback test.
    unsafe fn record(
        &self,
        list: &ID3D12GraphicsCommandList,
        staged: &ID3D12Resource,
        output: &ID3D12Resource,
        mips: &[Mip],
    ) {
        // SAFETY: buffers are live, their initial states match the transitions,
        // and all mip plans refer to disjoint output footprints.
        unsafe {
            list.ResourceBarrier(&[transition(
                staged,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            let source_address = staged.GetGPUVirtualAddress();
            let output_address = output.GetGPUVirtualAddress();
            for mip in mips {
                self.dispatch(
                    list,
                    &mip.constants,
                    source_address + mip.staged_offset,
                    output_address + mip.footprint.Offset,
                );
            }
            // The transition orders the disjoint footprints' UAV writes before copy.
            list.ResourceBarrier(&[transition(
                output,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
        }
    }
}

struct PackedMips {
    upload_len: u64,
    output_len: u64,
    uploads: Vec<(std::ops::Range<usize>, u64)>,
    mips: Vec<Mip>,
}

#[derive(Default)]
struct PackedMipsBuilder {
    upload_len: u64,
    output_len: u64,
    uploads: Vec<(std::ops::Range<usize>, u64)>,
    seen: crate::host::FastMap<(usize, usize), u64>,
    mips: Vec<Mip>,
}

impl PackedMipsBuilder {
    /// Appends `mip` in `O(1)` if the resulting `upload_len` and `output_len` both stay `<= cap`.
    fn try_push(&mut self, mut mip: Mip, cap: u64) -> std::result::Result<(), Mip> {
        let key = (mip.source.start, mip.source.end);
        let existing = self.seen.get(&key).copied();
        let next_upload = match existing {
            Some(_) => self.upload_len,
            None => match self.upload_len.checked_add(mip.source.len() as u64) {
                Some(n) => n,
                None => return Err(mip),
            },
        };
        let aligned_out = self
            .output_len
            .next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT));
        let Some(next_output) = aligned_out.checked_add(mip.output_len()) else {
            return Err(mip);
        };
        if next_upload > cap || next_output > cap {
            return Err(mip);
        }
        mip.staged_offset = match existing {
            Some(off) => off,
            None => {
                let off = self.upload_len;
                self.seen.insert(key, off);
                self.uploads.push((mip.source.clone(), off));
                self.upload_len = next_upload;
                off
            }
        };
        mip.footprint.Offset = aligned_out;
        self.output_len = next_output;
        self.mips.push(mip);
        Ok(())
    }

    fn finish(&mut self) -> Option<PackedMips> {
        if self.mips.is_empty() {
            return None;
        }
        self.seen.clear();
        Some(PackedMips {
            upload_len: std::mem::replace(&mut self.upload_len, 0),
            output_len: std::mem::replace(&mut self.output_len, 0),
            uploads: std::mem::take(&mut self.uploads),
            mips: std::mem::take(&mut self.mips),
        })
    }
}

impl PackedMips {
    fn new(mips: Vec<Mip>) -> Option<Self> {
        if mips.is_empty() {
            return None;
        }
        let mut builder = PackedMipsBuilder::default();
        for mip in mips {
            builder.try_push(mip, u64::MAX).ok()?;
        }
        builder.finish()
    }

    /// The mapped destination has at least upload_len writable bytes.
    unsafe fn fill_upload(&self, at: *mut u8, bytes: &[u8]) {
        for (source, staged_offset) in &self.uploads {
            let src = &bytes[source.clone()];
            // SAFETY: offsets pack disjoint mip tile ranges into the allocated upload region.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    at.add(*staged_offset as usize),
                    src.len(),
                )
            };
        }
    }

    /// Records the upload-to-scratch copy and dispatches used by both the
    /// v1 direct-list runtime and hardware proof. Buffers must survive queue completion.
    unsafe fn record(
        &self,
        pipeline: &Pipeline,
        list: &ID3D12GraphicsCommandList,
        upload: (&ID3D12Resource, u64),
        scratch: (&ID3D12Resource, &ID3D12Resource),
    ) {
        let (upload, upload_offset) = upload;
        let (staged, output) = scratch;
        // SAFETY: the caller holds the packed upload and both scratch buffers.
        unsafe {
            list.CopyBufferRegion(staged, 0, upload, upload_offset, self.upload_len);
            pipeline.record(list, staged, output, &self.mips);
        }
    }
}

/// Reserved contiguous ring window `[start, end)` mapped at `offset = start % cap`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RingSlice {
    offset: u64,
    start: u64,
    end: u64,
}

/// Monotonic virtual-offset sub-allocator over a fixed-capacity ring buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RingCursor {
    cap: u64,
    head: u64,
    tail: u64,
}

impl RingCursor {
    fn new(cap: u64) -> Self {
        debug_assert!(cap >= RING_ALIGN && cap.is_multiple_of(RING_ALIGN));
        Self { cap, head: 0, tail: 0 }
    }

    /// Reserves `len` contiguous physical bytes without mutating `self.tail`.
    fn peek(&self, len: u64) -> Option<RingSlice> {
        if len == 0 || len > self.cap {
            return None;
        }
        let pos = self.tail.next_multiple_of(RING_ALIGN);
        let phys = pos % self.cap;
        let start = if phys + len <= self.cap {
            pos
        } else {
            pos.checked_add(self.cap - phys)?
        };
        let end = start.checked_add(len)?;
        let effective_head = if self.head == self.tail { start } else { self.head };
        if end - effective_head > self.cap {
            return None;
        }
        Some(RingSlice { offset: start % self.cap, start, end })
    }

    fn commit(&mut self, slice: RingSlice) {
        if self.head == self.tail {
            self.head = slice.start;
        }
        self.tail = slice.end;
    }

    fn retire_to(&mut self, head: u64) {
        self.head = self.head.max(head);
    }
}

struct DeferredDrop {
    _texture: ID3D12Resource,
    _keep_alive: Option<Arc<Hosted>>,
}

struct BgReservation {
    res_id: u64,
    in_slice: RingSlice,
    out_slice: RingSlice,
    allocator: ID3D12CommandAllocator,
    list7: ID3D12GraphicsCommandList7,
}

type RecordedBatch = std::result::Result<
    (u64, ID3D12CommandAllocator, ID3D12GraphicsCommandList7, ID3D12CommandList),
    (u64, Option<(ID3D12CommandAllocator, ID3D12GraphicsCommandList7)>),
>;

struct InFlight {
    res_id: u64,
    submitted: bool,
    ticket: u64,
    in_start: u64,
    out_start: u64,
    list_pair: Option<(ID3D12CommandAllocator, ID3D12GraphicsCommandList7)>,
    retained: Option<DeferredDrop>,
}

struct BgUntiler {
    pipeline: Pipeline,
    queue: std::mem::ManuallyDrop<ID3D12CommandQueue>,
    fence: std::mem::ManuallyDrop<ID3D12Fence>,
    input: std::mem::ManuallyDrop<ID3D12Resource>,
    input_heap_type: D3D12_HEAP_TYPE,
    input_mapped: *mut u8,
    input_va: u64,
    input_ring: RingCursor,
    output: std::mem::ManuallyDrop<ID3D12Resource>,
    output_va: u64,
    output_ring: RingCursor,
    free_lists: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList7)>,
    in_flight: VecDeque<InFlight>,
    next_reservation: u64,
    next_ticket: u64,
    last_completed: u64,
    waited_title_compute: u64,
    poisoned: bool,
    #[cfg_attr(not(test), allow(dead_code))]
    committed_buffers: u64,
}

// SAFETY: D3D12 interfaces are free-threaded; mutable ring/queue state is protected by `Mutex<BgUntiler>`,
// while disjoint reserved `[in_slice.offset .. +upload_len)` windows are written exclusively by their reservation owner.
unsafe impl Send for BgUntiler {}

impl BgUntiler {
    fn new(device: &ID3D12Device, ring_bytes: u64) -> Result<Self> {
        let cap = ring_bytes.max(RING_ALIGN).next_multiple_of(RING_ALIGN);
        let device10: ID3D12Device10 = device.cast()?;
        let pipeline = Pipeline::new(device)?;
        // SAFETY: valid queue and fence descriptions on a live D3D12 device.
        let (queue, fence) = unsafe {
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
                Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
                NodeMask: 0,
            })?;
            let _ = crate::nvapi::notify_out_of_band_queue(&queue, crate::nvapi::OutOfBandQueue::Ignore);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            (queue, fence)
        };
        let mut committed_buffers = 0u64;
        let (input, input_heap_type, input_mapped) =
            create_input_ring(device, &device10, cap, &mut committed_buffers)?;
        let output = create_output_ring(device, &device10, cap, &mut committed_buffers)?;
        // SAFETY: live committed buffer resources.
        let (input_va, output_va) = unsafe { (input.GetGPUVirtualAddress(), output.GetGPUVirtualAddress()) };
        let mut free_lists = Vec::with_capacity(INITIAL_COMPUTE_LISTS);
        for _ in 0..INITIAL_COMPUTE_LISTS {
            free_lists.push(new_compute_list(device)?);
        }
        Ok(Self {
            pipeline,
            queue: std::mem::ManuallyDrop::new(queue),
            fence: std::mem::ManuallyDrop::new(fence),
            input: std::mem::ManuallyDrop::new(input),
            input_heap_type,
            input_mapped,
            input_va,
            input_ring: RingCursor::new(cap),
            output: std::mem::ManuallyDrop::new(output),
            output_va,
            output_ring: RingCursor::new(cap),
            free_lists,
            in_flight: VecDeque::with_capacity(MAX_IN_FLIGHT),
            next_reservation: 1,
            next_ticket: 1,
            last_completed: 0,
            waited_title_compute: 0,
            poisoned: false,
            committed_buffers,
        })
    }

    #[cfg(test)]
    fn retire(&mut self) -> u64 {
        let mut retired = Vec::new();
        self.take_retired(&mut retired).0
    }

    fn take_retired(&mut self, retired: &mut Vec<DeferredDrop>) -> (u64, bool) {
        // SAFETY: live D3D12 fence (`u64::MAX` if device is removed).
        let completed = unsafe { self.fence.GetCompletedValue() };
        self.last_completed = self.last_completed.max(completed);
        let mut popped = false;
        while self
            .in_flight
            .front()
            .is_some_and(|e| e.submitted && (e.ticket == 0 || completed >= e.ticket))
        {
            let Some(mut done) = self.in_flight.pop_front() else { break };
            popped = true;
            if completed != u64::MAX
                && !self.poisoned
                && let Some(pair) = done.list_pair.take()
            {
                self.free_lists.push(pair);
            }
            if let Some(ret) = done.retained.take() {
                retired.push(ret);
            }
        }
        if popped {
            let (in_head, out_head) = match self.in_flight.front() {
                Some(next) => (next.in_start, next.out_start),
                None => (self.input_ring.tail, self.output_ring.tail),
            };
            self.input_ring.retire_to(in_head);
            self.output_ring.retire_to(out_head);
        }
        (self.last_completed, self.in_flight.is_empty())
    }

    /// Orders this background streaming queue behind any pending asynchronous D3D12MA texture-heap
    /// `EnqueueMakeResident` paging fence so `CopyTextureRegion` never writes a non-resident heap.
    fn gate_residency(&mut self) -> bool {
        if let Err(error) = crate::residency::gate(&self.queue) {
            tracing::warn!(%error, "background mip untiler residency gate failed; disabling background queue");
            RING_FALLBACKS.fetch_add(1, Relaxed);
            self.poisoned = true;
            BG_DEAD.store(true, Release);
            return false;
        }
        true
    }

    /// Orders this background streaming queue behind any in-flight title async `COMPUTE` flight
    /// so D3D12MA heap space freed after `DIRECT` retirement cannot be overwritten while a title
    /// async-compute shader is still reading the previous resident.
    fn order_after_title_compute(&mut self, host: &crate::host::Host) -> bool {
        if let Some((title_fence, latest)) = host.in_flight_compute_fence(self.waited_title_compute) {
            // SAFETY: live queue and live title compute fence.
            if let Err(error) = unsafe { self.queue.Wait(title_fence, latest) } {
                tracing::warn!(%error, latest, "background mip untiler title-compute fence wait failed; disabling background queue");
                RING_FALLBACKS.fetch_add(1, Relaxed);
                self.poisoned = true;
                BG_DEAD.store(true, Release);
                return false;
            }
            self.waited_title_compute = latest;
        }
        true
    }

    fn reserve_inner(
        &mut self,
        device: &ID3D12Device,
        upload_len: u64,
        output_len: u64,
        texture: &ID3D12Resource,
        keep_alive: Option<Arc<Hosted>>,
        retired: &mut Vec<DeferredDrop>,
    ) -> Option<BgReservation> {
        let (completed, _) = self.take_retired(retired);
        if self.poisoned || completed == u64::MAX || self.in_flight.len() >= MAX_IN_FLIGHT {
            return None;
        }
        let in_slice = self.input_ring.peek(upload_len)?;
        let out_slice = self.output_ring.peek(output_len)?;
        let (allocator, list7) = match self.free_lists.pop() {
            Some(pair) => pair,
            None => new_compute_list(device).ok()?,
        };
        let res_id = self.next_reservation;
        self.next_reservation = res_id + 1;
        self.input_ring.commit(in_slice);
        self.output_ring.commit(out_slice);
        self.in_flight.push_back(InFlight {
            res_id,
            submitted: false,
            ticket: u64::MAX,
            in_start: in_slice.start,
            out_start: out_slice.start,
            list_pair: None,
            retained: Some(DeferredDrop {
                _texture: texture.clone(),
                _keep_alive: keep_alive,
            }),
        });
        Some(BgReservation {
            res_id,
            in_slice,
            out_slice,
            allocator,
            list7,
        })
    }

    fn finish_reservation(
        &mut self,
        host: Option<&crate::host::Host>,
        outcome: RecordedBatch,
        mip_count: u64,
        texel_bytes: u64,
        retired: &mut Vec<DeferredDrop>,
    ) -> Option<u64> {
        match outcome {
            Err((res_id, recycle)) => {
                if !self.poisoned
                    && let Some(pair) = recycle
                {
                    self.free_lists.push(pair);
                }
                if let Some(slot) = self.in_flight.iter_mut().find(|e| e.res_id == res_id) {
                    slot.ticket = 0;
                    slot.submitted = true;
                }
                let _ = self.take_retired(retired);
                None
            }
            Ok((res_id, allocator, list7, cmd)) => {
                if self.poisoned
                    || !self.gate_residency()
                    || host.is_some_and(|h| !self.order_after_title_compute(h))
                {
                    if !self.poisoned {
                        self.free_lists.push((allocator, list7));
                    }
                    if let Some(slot) = self.in_flight.iter_mut().find(|e| e.res_id == res_id) {
                        slot.ticket = 0;
                        slot.submitted = true;
                    }
                    let _ = self.take_retired(retired);
                    return None;
                }
                let Some(slot_idx) = self.in_flight.iter().position(|e| e.res_id == res_id) else {
                    if !self.poisoned {
                        self.free_lists.push((allocator, list7));
                    }
                    let _ = self.take_retired(retired);
                    return None;
                };
                let ticket = self.next_ticket;
                self.next_ticket = ticket + 1;
                self.in_flight[slot_idx].ticket = ticket;
                self.in_flight[slot_idx].submitted = true;
                self.in_flight[slot_idx].list_pair = Some((allocator, list7));
                // SAFETY: `cmd` is closed and valid for `self.queue`; `self.fence` is owned by `self`.
                unsafe {
                    self.queue.ExecuteCommandLists(&[Some(cmd)]);
                    if let Err(err) = self.queue.Signal(&*self.fence, ticket) {
                        self.poisoned = true;
                        BG_DEAD.store(true, Release);
                        crate::host::fail(format_args!("background mip untiler fence signal failed ({err})"));
                    }
                }
                GPU_MIPS.fetch_add(mip_count, Relaxed);
                GPU_BYTES.fetch_add(texel_bytes, Relaxed);
                BG_BATCHES.fetch_add(1, Relaxed);
                let _ = self.take_retired(retired);
                Some(ticket)
            }
        }
    }

    #[cfg(test)]
    fn submit(
        &mut self,
        device: &ID3D12Device,
        bytes: &[u8],
        packed: &PackedMips,
        texture: &ID3D12Resource,
        keep_alive: Option<Arc<Hosted>>,
    ) -> Option<u64> {
        let mut retired = Vec::new();
        let res = self.reserve_inner(
            device,
            packed.upload_len,
            packed.output_len,
            texture,
            keep_alive,
            &mut retired,
        )?;
        let outcome = record_compute_batch(
            &self.pipeline,
            self.input_mapped as usize,
            self.input_va,
            &self.output,
            self.output_va,
            bytes,
            packed,
            texture,
            res,
        );
        let mip_count = packed.mips.len() as u64;
        let texel_bytes = packed.mips.iter().map(Mip::texel_bytes).sum();
        self.finish_reservation(None, outcome, mip_count, texel_bytes, &mut retired)
    }
}

#[allow(clippy::too_many_arguments)]
fn record_compute_batch(
    pipeline: &Pipeline,
    input_mapped_addr: usize,
    input_va: u64,
    output: &ID3D12Resource,
    output_va: u64,
    bytes: &[u8],
    packed: &PackedMips,
    texture: &ID3D12Resource,
    res: BgReservation,
) -> RecordedBatch {
    let (in_off, out_off) = (res.in_slice.offset, res.out_slice.offset);
    let list: ID3D12GraphicsCommandList = match res.list7.cast() {
        Ok(list) => list,
        Err(_) => return Err((res.res_id, Some((res.allocator, res.list7)))),
    };
    // SAFETY: `res.allocator` and `res.list7` were retired on `fence` before entering `free_lists`.
    if unsafe { res.allocator.Reset() }.is_err() {
        return Err((res.res_id, None));
    }
    if unsafe { list.Reset(&res.allocator, Some(&pipeline.pso)) }.is_err() {
        return Err((res.res_id, None));
    }
    // SAFETY: `[in_off, in_off + upload_len)` and `[out_off, out_off + output_len)` are exclusively
    // reserved in `in_flight` for `res.res_id`; `texture` is `COMMON` and retained in `in_flight`.
    let closed = unsafe {
        packed.fill_upload((input_mapped_addr as *mut u8).add(in_off as usize), bytes);
        #[cfg(target_arch = "x86_64")]
        std::arch::x86_64::_mm_sfence();
        #[cfg(not(target_arch = "x86_64"))]
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);

        list.SetComputeRootSignature(&pipeline.root);
        let base_in_va = input_va + in_off;
        let base_out_va = output_va + out_off;
        for mip in &packed.mips {
            pipeline.dispatch(
                &list,
                &mip.constants,
                base_in_va + mip.staged_offset,
                base_out_va + mip.footprint.Offset,
            );
        }

        let buf_barrier = D3D12_BUFFER_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC_COPY,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
            pResource: std::mem::transmute_copy(output),
            Offset: 0,
            Size: u64::MAX,
        };
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: &buf_barrier },
        };
        res.list7.Barrier(&[group]);

        for mip in &packed.mips {
            let mut fp = mip.footprint;
            fp.Offset += out_off;
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: mip.subresource },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(output),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        list.Close()
    };
    if closed.is_err() {
        return Err((res.res_id, None));
    }
    match list.cast::<ID3D12CommandList>() {
        Ok(cmd) => Ok((res.res_id, res.allocator, res.list7, cmd)),
        Err(_) => Err((res.res_id, None)),
    }
}

impl Drop for BgUntiler {
    fn drop(&mut self) {
        let mut drained = self.in_flight.iter().all(|e| e.submitted);
        let last = self.next_ticket.saturating_sub(1);
        if last > 0 {
            // SAFETY: always drain submitted GPU work (even when poisoned) before releasing COM objects.
            unsafe {
                let done = self.fence.GetCompletedValue();
                if done == u64::MAX {
                    drained = false;
                } else if done < last {
                    match CreateEventW(None, false, false, None) {
                        Ok(event) => {
                            let waited = self.fence.SetEventOnCompletion(last, event).is_ok()
                                && WaitForSingleObject(event, 10_000) == WAIT_OBJECT_0;
                            let _ = CloseHandle(event);
                            if !waited {
                                drained = false;
                            }
                        }
                        Err(_) => drained = false,
                    }
                }
            }
        }
        if !drained {
            while let Some(item) = self.in_flight.pop_front() {
                std::mem::forget(item);
            }
            while let Some(pair) = self.free_lists.pop() {
                std::mem::forget(pair);
            }
            return;
        }
        self.in_flight.clear();
        self.free_lists.clear();
        // SAFETY: `self.input` was mapped once in `create_input_ring` and all GPU work has drained.
        unsafe {
            self.input.Unmap(0, None);
            std::mem::ManuallyDrop::drop(&mut self.input);
            std::mem::ManuallyDrop::drop(&mut self.output);
            std::mem::ManuallyDrop::drop(&mut self.queue);
            std::mem::ManuallyDrop::drop(&mut self.fence);
        }
    }
}

fn new_compute_list(device: &ID3D12Device) -> Result<(ID3D12CommandAllocator, ID3D12GraphicsCommandList7)> {
    // SAFETY: valid compute allocator and command list creation on a live device.
    unsafe {
        let allocator: ID3D12CommandAllocator =
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, None)?;
        list.Close()?;
        let list7: ID3D12GraphicsCommandList7 = list.cast()?;
        Ok((allocator, list7))
    }
}

fn gpu_upload_supported(device: &ID3D12Device) -> bool {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
    // SAFETY: writes `options` of exact `size_of_val`.
    let ok = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS16,
            (&raw mut options).cast(),
            size_of_val(&options) as u32,
        )
    };
    ok.is_ok() && options.GPUUploadHeapSupported.as_bool()
}

fn create_committed_buffer3(
    device: &ID3D12Device,
    device10: &ID3D12Device10,
    size: u64,
    kind: D3D12_HEAP_TYPE,
    fallback_state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
    committed_buffers: &mut u64,
) -> Result<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: kind,
        ..Default::default()
    };
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut resource: Option<ID3D12Resource> = None;
    // SAFETY: valid buffer description and output pointer.
    let made = unsafe {
        device10.CreateCommittedResource3(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc1,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            None,
            None,
            None,
            &mut resource,
        )
    };
    if made.is_ok()
        && let Some(resource) = resource
    {
        *committed_buffers += 1;
        return Ok(resource);
    }
    let res = committed_buffer(device, size, kind, fallback_state, flags)?.1;
    *committed_buffers += 1;
    Ok(res)
}

fn create_input_ring(
    device: &ID3D12Device,
    device10: &ID3D12Device10,
    size: u64,
    committed_buffers: &mut u64,
) -> Result<(ID3D12Resource, D3D12_HEAP_TYPE, *mut u8)> {
    let empty = D3D12_RANGE { Begin: 0, End: 0 };
    if gpu_upload_supported(device)
        && let Ok(buf) = create_committed_buffer3(
            device,
            device10,
            size,
            D3D12_HEAP_TYPE_GPU_UPLOAD,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_NONE,
            committed_buffers,
        )
    {
        let mut ptr = std::ptr::null_mut();
        // SAFETY: CPU-visible `GPU_UPLOAD` buffer; empty read range indicates write-only CPU mapping.
        if unsafe { buf.Map(0, Some(&empty), Some(&mut ptr)) }.is_ok() && !ptr.is_null() {
            return Ok((buf, D3D12_HEAP_TYPE_GPU_UPLOAD, ptr.cast()));
        }
        *committed_buffers -= 1;
    }
    let buf = create_committed_buffer3(
        device,
        device10,
        size,
        D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_STATE_GENERIC_READ,
        D3D12_RESOURCE_FLAG_NONE,
        committed_buffers,
    )?;
    let mut ptr = std::ptr::null_mut();
    // SAFETY: CPU-visible `UPLOAD` buffer; empty read range indicates write-only CPU mapping.
    unsafe { buf.Map(0, Some(&empty), Some(&mut ptr)) }?;
    if ptr.is_null() {
        return Err(windows::core::Error::empty());
    }
    Ok((buf, D3D12_HEAP_TYPE_UPLOAD, ptr.cast()))
}

fn create_output_ring(
    device: &ID3D12Device,
    device10: &ID3D12Device10,
    size: u64,
    committed_buffers: &mut u64,
) -> Result<ID3D12Resource> {
    create_committed_buffer3(
        device,
        device10,
        size,
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        committed_buffers,
    )
}

struct BgHandle {
    pipeline: Pipeline,
    input_mapped_addr: usize,
    input_va: u64,
    output: ID3D12Resource,
    output_va: u64,
    fence: ID3D12Fence,
    ring_cap: u64,
    inner: Mutex<BgUntiler>,
}

static BG: OnceLock<Option<BgHandle>> = OnceLock::new();

fn default_ring_bytes() -> u64 {
    let dedicated = crate::heaps::host_vram().unwrap_or(0);
    if dedicated != 0 && dedicated < SMALL_CARD_VRAM {
        SMALL_CARD_RING_BYTES
    } else {
        DEFAULT_RING_BYTES
    }
}

fn bg_handle(host: &crate::host::Host) -> Option<&'static BgHandle> {
    BG.get_or_init(|| {
        let ring_bytes = default_ring_bytes();
        match BgUntiler::new(&host.device, ring_bytes) {
            Ok(bg) => {
                let pipeline = bg.pipeline.clone();
                let input_mapped_addr = bg.input_mapped as usize;
                let input_va = bg.input_va;
                let output = (*bg.output).clone();
                let output_va = bg.output_va;
                let fence = (*bg.fence).clone();
                let ring_cap = bg.input_ring.cap;
                let in_heap = D3D12_HEAP_PROPERTIES { Type: bg.input_heap_type, ..Default::default() };
                let out_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                let in_pool = if bg.input_heap_type == D3D12_HEAP_TYPE_GPU_UPLOAD {
                    crate::hostmem::Pool::Streamed
                } else {
                    crate::hostmem::Pool::Upload
                };
                crate::hostmem::committed(in_pool, &in_heap, &bg.input);
                crate::hostmem::committed(crate::hostmem::Pool::Streamed, &out_heap, &bg.output);
                let in_prio = if bg.input_heap_type == D3D12_HEAP_TYPE_GPU_UPLOAD {
                    crate::residency::Priority::Elevated
                } else {
                    crate::residency::Priority::Low
                };
                crate::residency::set_resource(&host.device, &bg.input, in_prio);
                crate::residency::set_resource(&host.device, &bg.output, crate::residency::Priority::Elevated);
                tracing::info!(
                    ring_mb = ring_bytes >> 20,
                    gpu_upload = bg.input_heap_type == D3D12_HEAP_TYPE_GPU_UPLOAD,
                    "streamed mip background COMPUTE untiler initialized"
                );
                Some(BgHandle {
                    pipeline,
                    input_mapped_addr,
                    input_va,
                    output,
                    output_va,
                    fence,
                    ring_cap,
                    inner: Mutex::new(bg),
                })
            }
            Err(error) => {
                tracing::info!(%error, "streamed mip background COMPUTE untiler unavailable");
                None
            }
        }
    })
    .as_ref()
}

/// Lock-free fence poll on the submission thread; opportunistically retires completed ring slices
/// via `try_lock` and drops retired `InFlight` references outside the mutex. Early-returns only
/// once BOTH `COMPLETED_TICKET` and `RETIRED_TICKET` have caught up to `SUBMITTED_TICKET` so a
/// `WouldBlock` on the final poll never strands `InFlight` references when streaming goes idle.
#[inline(never)]
pub(crate) fn poll_completed() -> u64 {
    let submitted = SUBMITTED_TICKET.load(Acquire);
    let completed = COMPLETED_TICKET.load(Acquire);
    if completed >= submitted && RETIRED_TICKET.load(Acquire) >= submitted {
        return completed;
    }
    let Some(handle) = BG.get().and_then(Option::as_ref) else {
        return completed;
    };
    // SAFETY: `ID3D12Fence::GetCompletedValue` is free-threaded (`u64::MAX` on device removal).
    let mut now = unsafe { handle.fence.GetCompletedValue() };
    let mut retired = Vec::new();
    let mut all_retired = false;
    match handle.inner.try_lock() {
        Ok(mut bg) => {
            let (done, empty) = bg.take_retired(&mut retired);
            now = now.max(done);
            all_retired = empty;
        }
        Err(std::sync::TryLockError::Poisoned(e)) => {
            let (done, empty) = e.into_inner().take_retired(&mut retired);
            now = now.max(done);
            all_retired = empty;
        }
        Err(std::sync::TryLockError::WouldBlock) => {}
    }
    COMPLETED_TICKET.fetch_max(now, Release);
    if all_retired {
        RETIRED_TICKET.fetch_max(now, Release);
    }
    drop(retired);
    now.max(completed)
}

/// Linear `O(n)` greedy packer splitting `mips` into `PackedMips` chunks where multi-mip bursts
/// cap at `min(cap, MAX_MULTI_CHUNK_BYTES)` (16 MiB) for pipelined CPU->GPU overlap while single
/// large mips up to `cap` (e.g. 64 MiB 4K RGBA8) still emit as 1-mip chunks. Any orphan tail
/// chunk totaling `< MIN_BYTES` after a skipped oversized mip is left to CPU detile.
fn chunk_packed_mips(mips: Vec<Mip>, cap: u64) -> Vec<PackedMips> {
    let multi_cap = cap.min(MAX_MULTI_CHUNK_BYTES);
    let mut chunks = Vec::new();
    let mut builder = PackedMipsBuilder::default();
    let push_if_worthy = |chunks: &mut Vec<PackedMips>, packed: Option<PackedMips>| {
        if let Some(p) = packed
            && p.mips.iter().map(Mip::texel_bytes).sum::<u64>() >= MIN_BYTES
        {
            chunks.push(p);
        }
    };
    for mip in mips {
        if let Err(mip) = builder.try_push(mip, multi_cap) {
            push_if_worthy(&mut chunks, builder.finish());
            if let Err(mip) = builder.try_push(mip, multi_cap) {
                // Single mip exceeds `multi_cap`; allow up to full `cap` as its own 1-mip chunk.
                if builder.try_push(mip, cap).is_ok() {
                    push_if_worthy(&mut chunks, builder.finish());
                }
            }
        }
    }
    push_if_worthy(&mut chunks, builder.finish());
    chunks
}

struct BgSubmitGuard<'a>(&'a Hosted);

impl Drop for BgSubmitGuard<'_> {
    fn drop(&mut self) {
        self.0.end_bg_submit();
    }
}

impl BgHandle {
    fn submit_chunk(
        &self,
        host: &crate::host::Host,
        bytes: &[u8],
        chunk: &PackedMips,
        texture: &ID3D12Resource,
        into: &Arc<Hosted>,
        last_completed: &mut u64,
    ) -> Option<u64> {
        let mut retired = Vec::new();
        let res = {
            let mut bg = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let r = bg.reserve_inner(
                &host.device,
                chunk.upload_len,
                chunk.output_len,
                texture,
                Some(into.clone()),
                &mut retired,
            );
            *last_completed = (*last_completed).max(bg.last_completed);
            r
        };
        drop(retired);
        let res = res?;
        // Copy upload bytes into write-combined ring memory and record the compute command list
        // completely OUTSIDE `self.inner` so worker threads pipeline in parallel and `poll_completed`
        // never blocks on `memcpy`.
        let outcome = record_compute_batch(
            &self.pipeline,
            self.input_mapped_addr,
            self.input_va,
            &self.output,
            self.output_va,
            bytes,
            chunk,
            texture,
            res,
        );
        let mip_count = chunk.mips.len() as u64;
        let texel_bytes = chunk.mips.iter().map(Mip::texel_bytes).sum();
        let mut retired = Vec::new();
        let (ticket, all_retired, completed) = {
            let mut bg = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let t = bg.finish_reservation(Some(host), outcome, mip_count, texel_bytes, &mut retired);
            *last_completed = (*last_completed).max(bg.last_completed);
            (t, bg.in_flight.is_empty(), bg.last_completed)
        };
        if all_retired {
            RETIRED_TICKET.fetch_max(completed, Release);
        }
        drop(retired);
        ticket
    }
}

/// Submits an out-of-band background `COMPUTE` untile + `CopyTextureRegion` into `into`'s
/// `D3D12_BARRIER_LAYOUT_COMMON` texture. Returns the untiled subresource indices, or `None`
/// for clean CPU fallback when below threshold, when an earlier read has an active `DIRECT`
/// write in flight, or when no sub-batch fits in the persistent ring.
#[inline(never)]
pub(crate) fn submit_background(bytes: &[u8], mips: Vec<Mip>, into: &Arc<Hosted>) -> Option<Vec<u32>> {
    if BG_DEAD.load(Relaxed) || !into.common_layout() || !mips.iter().any(|m| m.texel_bytes() >= MIN_BYTES) {
        return None;
    }
    if !into.try_begin_bg_submit() {
        DIRECT_GATE_SKIPS.fetch_add(1, Relaxed);
        return None;
    }
    let _guard = BgSubmitGuard(into);
    let host = crate::host::host()?;
    let handle = BG.get().and_then(Option::as_ref)?;
    let total_mips = mips.len();
    let chunks = chunk_packed_mips(mips, handle.ring_cap);
    if chunks.is_empty() {
        return None;
    }
    let texture = into.texture(crate::texevents::Maker::Thread)?;
    let mut submitted_subs = Vec::with_capacity(total_mips);
    let mut max_ticket = 0u64;
    let mut last_completed = 0u64;
    'chunks: for chunk in chunks {
        if let Some(ticket) = handle.submit_chunk(
            host,
            bytes,
            &chunk,
            texture,
            into,
            &mut last_completed,
        ) {
            max_ticket = max_ticket.max(ticket);
            submitted_subs.extend(chunk.mips.iter().map(|m| m.subresource));
        } else if chunk.mips.len() > 1 {
            // Combined chunk didn't fit in currently free ring space; try individual mips in order,
            // skipping `< MIN_BYTES` sub-mips to CPU detile without aborting larger mips after them.
            for single in chunk.mips {
                let Some(one) = PackedMips::new(vec![single]) else { continue };
                if one.mips.iter().map(Mip::texel_bytes).sum::<u64>() < MIN_BYTES {
                    continue;
                }
                if let Some(ticket) = handle.submit_chunk(
                    host,
                    bytes,
                    &one,
                    texture,
                    into,
                    &mut last_completed,
                ) {
                    max_ticket = max_ticket.max(ticket);
                    submitted_subs.extend(one.mips.iter().map(|m| m.subresource));
                } else {
                    RING_FALLBACKS.fetch_add(1, Relaxed);
                    break 'chunks;
                }
            }
        } else {
            RING_FALLBACKS.fetch_add(1, Relaxed);
            break 'chunks;
        }
    }
    COMPLETED_TICKET.fetch_max(last_completed, Release);
    if max_ticket == 0 {
        return None;
    }
    SUBMITTED_TICKET.fetch_max(max_ticket, Release);
    into.set_untile_ticket(max_ticket);
    Some(submitted_subs)
}

pub(crate) struct Batch {
    pipeline: &'static Pipeline,
    pub(crate) upload: Arc<PooledUpload>,
    upload_offset: u64,
    pub(crate) staged: ID3D12Resource,
    pub(crate) output: ID3D12Resource,
    packed: PackedMips,
}

impl Batch {
    #[inline(never)]
    pub(crate) fn prepare(bytes: &[u8], mips: Vec<Mip>) -> Option<Self> {
        let packed = PackedMips::new(mips)?;
        let host = crate::host::host()?;
        static PIPELINE: OnceLock<Option<Pipeline>> = OnceLock::new();
        let pipeline = PIPELINE
            .get_or_init(|| match Pipeline::new(&host.device) {
                Ok(pipeline) => Some(pipeline),
                Err(error) => {
                    tracing::info!(%error, "streamed mip GPU untile unavailable");
                    None
                }
            })
            .as_ref()?;

        let staged = scratch(
            host,
            packed.upload_len,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_FLAG_NONE,
        )?;
        let output = scratch(
            host,
            packed.output_len,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        )?;
        let (upload, upload_offset, at) = crate::texevents::upload_memory(packed.upload_len)?;
        // SAFETY: upload_memory reserved upload_len writable bytes for us.
        unsafe { packed.fill_upload(at, bytes) };
        Some(Self {
            pipeline,
            upload,
            upload_offset,
            staged,
            output,
            packed,
        })
    }

    pub(crate) fn copies(
        &self,
    ) -> impl Iterator<Item = (u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> + '_ {
        self.packed
            .mips
            .iter()
            .map(|m| (m.subresource, m.footprint))
    }

    /// Records the copy and dispatch on the direct-list that owns the subsequent texture copies.
    #[inline(never)]
    pub(crate) unsafe fn record(&self, list: &ID3D12GraphicsCommandList) {
        // SAFETY: the list is recording and all buffers remain alive through its fence.
        unsafe {
            self.packed.record(
                self.pipeline,
                list,
                (self.upload.resource(), self.upload_offset),
                (&self.staged, &self.output),
            );
        }
        GPU_MIPS.fetch_add(self.packed.mips.len() as u64, Relaxed);
        GPU_BYTES.fetch_add(self.packed.mips.iter().map(Mip::texel_bytes).sum(), Relaxed);
    }
}

fn scratch(
    host: &crate::host::Host,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    let pool = crate::hostmem::Pool::Upload;
    crate::heaps::buffer(
        &host.device,
        crate::heaps::Kind::Card,
        pool,
        size,
        state,
        flags,
    )
    .or_else(|| {
        let (heap, resource) =
            committed_buffer(&host.device, size, D3D12_HEAP_TYPE_DEFAULT, state, flags).ok()?;
        crate::hostmem::committed(pool, &heap, &resource);
        Some(resource)
    })
}

fn committed_buffer(
    device: &ID3D12Device,
    size: u64,
    kind: D3D12_HEAP_TYPE,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Result<(D3D12_HEAP_PROPERTIES, ID3D12Resource)> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: kind,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut resource = None;
    // SAFETY: the resource description is a buffer and the output pointer is live.
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            state,
            None,
            &mut resource,
        )
    }?;
    Ok((heap, resource.ok_or_else(windows::core::Error::empty)?))
}

#[cfg(test)]
mod tests;
