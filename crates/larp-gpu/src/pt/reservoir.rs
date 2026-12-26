use super::{config, gpu, lights, radiance_cache, reuse, switches};
use std::mem::ManuallyDrop;
use std::sync::{
    OnceLock,
    atomic::{AtomicU64, Ordering},
};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::*};
use windows::core::Interface;

pub const LIGHT_CELLS: u32 = 65_536;
pub const LIGHTS_PER_CELL: u32 = 16;
pub const LIGHT_BYTES: u64 = LIGHT_CELLS as u64 * LIGHTS_PER_CELL as u64 * 16 * 2;
pub const SCENE_ROOT_PARAMETER_START: u32 = 17;
pub const REUSE_REGISTER_SPACE: u32 = 2;
pub const REUSE_ROOT_UAVS: usize = 7;
pub const OFFLINE_CONSTANTS: u32 = 7;
pub const OFFLINE_SRV_START: u32 = 8;
pub const OFFLINE_COUNTS: u32 = 12;
pub const OFFLINE_OUTPUT: u32 = 13;
pub const OFFLINE_COUNTERS: usize = 9;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct LightReservoir {
    pub light: u32,
    pub stable_id: u32,
    pub weight: f32,
    pub count_flags: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct GiReservoir {
    pub position: [f32; 3],
    pub normal_oct: u32,
    pub radiance: u32,
    pub weight: f32,
    pub count_age_flags: u32,
    pub seed: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct CellLight {
    pub position: [f32; 3],
    pub stable_id: u32,
    pub emission: [f32; 3],
    pub flags: u32,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct GiSurface {
    pub position: [f32; 3],
    pub depth: f32,
    pub normal: [f32; 3],
    pub roughness: f32,
    pub previous_pixel: [i32; 2],
    pub valid: u32,
    pub padding: u32,
}

const _: () = {
    assert!(size_of::<LightReservoir>() == 16);
    assert!(size_of::<GiReservoir>() == 32);
    assert!(size_of::<CellLight>() == 32);
    assert!(size_of::<GiSurface>() == 48);
    assert!(std::mem::offset_of!(GiReservoir, normal_oct) == 12);
    assert!(std::mem::offset_of!(GiReservoir, count_age_flags) == 24);
    assert!(lights::MAX_PC_LIGHTS == 40_000);
};

pub(crate) struct Switch {
    var: &'static str,
    state: OnceLock<AtomicU64>,
}

impl Switch {
    pub(crate) const fn new(var: &'static str) -> Self {
        Self {
            var,
            state: OnceLock::new(),
        }
    }

    fn cell(&self) -> &AtomicU64 {
        self.state.get_or_init(|| {
            AtomicU64::new(u64::from(config::opted_in(
                std::env::var_os(self.var).as_deref(),
            )))
        })
    }

    pub(crate) fn get(&self) -> u64 {
        self.cell().load(Ordering::Acquire)
    }

    pub(crate) fn set(&self, enabled: bool) {
        let enabled = u64::from(enabled);
        let _ = self
            .cell()
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |old| {
                (old & 1 != enabled).then(|| old.wrapping_add(2) & !1 | enabled)
            });
    }
}

static RESERVOIRS: Switch = Switch::new("LARP_PT_RESERVOIRS");

pub fn set_pt_reservoirs_enabled(enabled: bool) {
    switches::changing(|| RESERVOIRS.set(enabled));
    reuse::release_unasked();
}

pub(super) fn switch_state() -> u64 {
    RESERVOIRS.get()
}

pub fn pt_reservoirs_enabled() -> bool {
    switch_state() & 1 != 0
}

#[derive(Debug)]
pub struct LightUpload {
    pub records: Vec<CellLight>,
    pub truncated: u32,
}

impl LightUpload {
    pub fn prepare(mut records: Vec<CellLight>) -> Result<Self, &'static str> {
        records.sort_unstable_by_key(|record| record.stable_id);
        if records
            .windows(2)
            .any(|pair| pair[0].stable_id == pair[1].stable_id)
        {
            return Err("light list contains duplicate stable IDs");
        }
        if records.iter().any(|light| {
            light.position.iter().any(|value| !value.is_finite())
                || light
                    .emission
                    .iter()
                    .any(|value| !value.is_finite() || *value < 0.0)
        }) {
            return Err("light list contains invalid positions or emission");
        }
        let truncated = u32::try_from(records.len().saturating_sub(lights::MAX_PC_LIGHTS))
            .map_err(|_| "light truncation count exceeds u32")?;
        records.truncate(lights::MAX_PC_LIGHTS);
        Ok(Self { records, truncated })
    }

    pub fn same_support(&self, previous: &Self) -> bool {
        let emitting = |light: &&CellLight| light.emission.iter().any(|value| *value > 0.0);
        self.records
            .iter()
            .filter(emitting)
            .map(|light| light.stable_id)
            .eq(previous
                .records
                .iter()
                .filter(emitting)
                .map(|light| light.stable_id))
    }
}

pub fn scene_root_uavs() -> [D3D12_ROOT_PARAMETER1; REUSE_ROOT_UAVS] {
    std::array::from_fn(|register| D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: register as u32,
                RegisterSpace: REUSE_REGISTER_SPACE,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    })
}

#[derive(Clone, Copy)]
pub enum OfflineKernel {
    LightCells,
    GiReuse,
    Cache,
}

impl OfflineKernel {
    pub fn pipeline(self, device: &ID3D12Device) -> Result<OfflinePipeline, StorageError> {
        let code = match self {
            Self::LightCells => include_bytes!("shaders/pt_light_cells.dxil").as_slice(),
            Self::GiReuse => include_bytes!("shaders/pt_gi_reservoir_reuse.dxil").as_slice(),
            Self::Cache => include_bytes!("shaders/pt_radiance_cache_resolve.dxil").as_slice(),
        };
        self.check(device)?;
        let gpu::Pass { root, pso } = gpu::make_pass(device, code)?;
        Ok(OfflinePipeline { root, pso })
    }

    fn check(self, device: &ID3D12Device) -> Result<(), StorageError> {
        let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL_6_6,
        };
        feature(device, D3D12_FEATURE_SHADER_MODEL, &mut model)?;
        if model.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
            return Err(StorageError::ShaderModel);
        }
        match self {
            Self::LightCells => Ok(()),
            Self::Cache => radiance_cache::check_int64(device),
            Self::GiReuse => {
                let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
                feature(device, D3D12_FEATURE_D3D12_OPTIONS5, &mut options)?;
                if options.RaytracingTier.0 < D3D12_RAYTRACING_TIER_1_1.0 {
                    return Err(StorageError::InlineRaytracing);
                }
                Ok(())
            }
        }
    }
}

pub struct OfflinePipeline {
    pub root: ID3D12RootSignature,
    pub pso: ID3D12PipelineState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Budget {
    Balanced,
    Quality,
}

impl Budget {
    pub const fn bytes(self) -> u64 {
        match self {
            Self::Balanced => 768 * 1024 * 1024,
            Self::Quality => 1024 * 1024 * 1024,
        }
    }
}

#[derive(Debug)]
pub enum StorageError {
    InvalidFrame,
    WrongQueue,
    ShaderModel,
    InlineRaytracing,
    Int64ShaderOps,
    Budget {
        requested: u64,
        limit: u64,
    },
    Retiring {
        resident: u64,
        requested: u64,
        limit: u64,
    },
    QueueLost,
    D3d(windows::core::Error),
}

impl From<windows::core::Error> for StorageError {
    fn from(error: windows::core::Error) -> Self {
        Self::D3d(error)
    }
}

pub(crate) fn feature<T>(
    device: &ID3D12Device,
    feature: D3D12_FEATURE,
    data: &mut T,
) -> Result<(), StorageError> {
    unsafe {
        device.CheckFeatureSupport(feature, (data as *mut T).cast(), size_of::<T>() as u32)?;
    }
    Ok(())
}

pub(crate) fn buffer_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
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
    }
}

pub(crate) fn allocate_buffer(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    heap_type: D3D12_HEAP_TYPE,
    state: D3D12_RESOURCE_STATES,
) -> Result<ID3D12Resource, StorageError> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: heap_type,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
        ..Default::default()
    };
    let mut resource = None;
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            desc,
            state,
            None,
            &mut resource,
        )?;
    }
    resource.ok_or(StorageError::QueueLost)
}

struct BufferSet<const N: usize> {
    resources: [ID3D12Resource; N],
    bytes: u64,
}

impl<const N: usize> BufferSet<N> {
    fn layout(sizes: [u64; N]) -> [D3D12_RESOURCE_DESC; N] {
        sizes.map(|size| buffer_desc(size, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
    }

    fn cost(device: &ID3D12Device, layout: &[D3D12_RESOURCE_DESC; N]) -> u64 {
        layout
            .iter()
            .map(|desc| unsafe {
                device
                    .GetResourceAllocationInfo(0, std::slice::from_ref(desc))
                    .SizeInBytes
            })
            .fold(0, u64::saturating_add)
    }

    fn allocate(
        device: &ID3D12Device,
        layout: [D3D12_RESOURCE_DESC; N],
        bytes: u64,
    ) -> Result<Self, StorageError> {
        let resources = layout
            .iter()
            .map(|desc| {
                allocate_buffer(
                    device,
                    desc,
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let resources = resources
            .try_into()
            .map_err(|_| StorageError::InvalidFrame)?;
        Ok(Self { resources, bytes })
    }
}

enum Retired {
    Reservoirs(BufferSet<4>),
    Cache(BufferSet<3>),
}

impl Retired {
    fn bytes(&self) -> u64 {
        match self {
            Self::Reservoirs(set) => set.bytes,
            Self::Cache(set) => set.bytes,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FrameState {
    pub size: [u32; 2],
    pub origin: [f64; 3],
    pub resource_epoch: u64,
    pub lighting_epoch: u64,
    pub camera_cut: bool,
}

impl FrameState {
    pub fn anchored_position(self, world: [f64; 3]) -> Option<[f32; 3]> {
        let position = std::array::from_fn(|axis| (world[axis] - self.origin[axis]) as f32);
        position
            .iter()
            .all(|component| component.is_finite())
            .then_some(position)
    }
}

#[derive(Clone, Copy)]
struct History {
    frame: FrameState,
    switch: [u64; 2],
}

impl History {
    fn matches(self, next: Self, index: usize) -> bool {
        !next.frame.camera_cut
            && self.frame.resource_epoch == next.frame.resource_epoch
            && self.frame.origin == next.frame.origin
            && self.frame.size == next.frame.size
            && self.switch[index] == next.switch[index]
            && (index != 0 || self.frame.lighting_epoch == next.frame.lighting_epoch)
    }
}

pub struct Storage {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    fence_value: u64,
    budget: Budget,
    reservoirs: Option<(u64, BufferSet<4>)>,
    cache: Option<BufferSet<3>>,
    retired: Vec<(u64, Retired)>,
    history: Option<History>,
    parity: usize,
    queue_signal_failed: bool,
}

impl Storage {
    pub fn new(queue: ID3D12CommandQueue, budget: Budget) -> Result<Self, StorageError> {
        if unsafe { queue.GetDesc().Type } != D3D12_COMMAND_LIST_TYPE_DIRECT {
            return Err(StorageError::WrongQueue);
        }
        let mut device: Option<ID3D12Device> = None;
        unsafe { queue.GetDevice(&mut device)? };
        let device = device.ok_or(StorageError::QueueLost)?;
        let fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        Ok(Self {
            device,
            queue,
            fence,
            fence_value: 0,
            budget,
            reservoirs: None,
            cache: None,
            retired: Vec::new(),
            history: None,
            parity: 0,
            queue_signal_failed: false,
        })
    }

    pub fn resident_bytes(&self) -> u64 {
        self.reservoirs
            .as_ref()
            .map_or(0, |(_, buffers)| buffers.bytes)
            + self.cache.as_ref().map_or(0, |buffers| buffers.bytes)
            + self
                .retired
                .iter()
                .map(|(_, buffers)| buffers.bytes())
                .sum::<u64>()
    }

    pub fn prepare(&mut self, frame: FrameState) -> Result<PreparedFrame<'_>, StorageError> {
        if frame
            .size
            .iter()
            .any(|&extent| extent == 0 || extent > 16_384)
            || frame
                .origin
                .iter()
                .any(|coordinate| !coordinate.is_finite())
        {
            return Err(StorageError::InvalidFrame);
        }

        let completed = unsafe { self.fence.GetCompletedValue() };
        if completed == u64::MAX || self.queue_signal_failed {
            return Err(StorageError::QueueLost);
        }
        self.retired.retain(|(last_use, _)| *last_use > completed);

        let switch = [RESERVOIRS.get(), radiance_cache::switch_state()];
        let use_reservoirs = switch[0] & 1 != 0;
        let use_cache = switch[1] & 1 != 0;
        let pixels = u64::from(frame.size[0]) * u64::from(frame.size[1]);
        let reservoir_layout = BufferSet::layout([
            pixels * size_of::<GiReservoir>() as u64,
            pixels * size_of::<GiReservoir>() as u64,
            LIGHT_BYTES / 2,
            LIGHT_BYTES / 2,
        ]);
        let cache_layout = BufferSet::layout(radiance_cache::BUFFER_SIZES);

        if use_reservoirs && self.reservoirs.is_none() {
            OfflineKernel::GiReuse.check(&self.device)?;
        }
        if use_cache && self.cache.is_none() {
            OfflineKernel::Cache.check(&self.device)?;
        }

        let reuse_reservoirs = use_reservoirs
            && self
                .reservoirs
                .as_ref()
                .is_some_and(|(capacity, _)| *capacity == pixels);
        let reservoir_cost = if !use_reservoirs {
            0
        } else if let Some((_, buffers)) = self.reservoirs.as_ref().filter(|_| reuse_reservoirs) {
            buffers.bytes
        } else {
            BufferSet::cost(&self.device, &reservoir_layout)
        };
        let cache_cost = if !use_cache {
            0
        } else if let Some(buffers) = &self.cache {
            buffers.bytes
        } else {
            BufferSet::cost(&self.device, &cache_layout)
        };
        let requested = reservoir_cost.saturating_add(cache_cost);
        let limit = self.budget.bytes();
        if requested > limit {
            return Err(StorageError::Budget { requested, limit });
        }

        if !reuse_reservoirs && let Some((_, old)) = self.reservoirs.take() {
            if self.fence_value > completed {
                self.retired
                    .push((self.fence_value, Retired::Reservoirs(old)));
            }
        }
        if !use_cache && let Some(old) = self.cache.take() {
            if self.fence_value > completed {
                self.retired.push((self.fence_value, Retired::Cache(old)));
            }
        }

        let new_reservoir_cost = if self.reservoirs.is_none() {
            reservoir_cost
        } else {
            0
        };
        let new_cache_cost = if self.cache.is_none() { cache_cost } else { 0 };
        let new_cost = new_reservoir_cost + new_cache_cost;
        let resident = self.resident_bytes();
        if resident + new_cost > limit {
            return Err(StorageError::Retiring {
                resident,
                requested: new_cost,
                limit,
            });
        }

        let new_reservoirs = (new_reservoir_cost != 0)
            .then(|| BufferSet::allocate(&self.device, reservoir_layout, new_reservoir_cost))
            .transpose()?;
        let new_cache = (new_cache_cost != 0)
            .then(|| BufferSet::allocate(&self.device, cache_layout, new_cache_cost))
            .transpose()?;
        if let Some(buffers) = new_reservoirs {
            self.reservoirs = Some((pixels, buffers));
        }
        if let Some(buffers) = new_cache {
            self.cache = Some(buffers);
        }

        let new_history = History { frame, switch };
        let reuse_history = use_reservoirs
            && reuse_reservoirs
            && self.history.is_some_and(|old| old.matches(new_history, 0));
        let clear_cache = use_cache
            && (new_cache_cost != 0
                || !self.history.is_some_and(|old| old.matches(new_history, 1)));

        Ok(PreparedFrame {
            storage: self,
            new_history,
            reuse_history,
            clear_cache,
        })
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        if self.reservoirs.is_none() && self.cache.is_none() && self.retired.is_empty() {
            return;
        }
        let last = if self.queue_signal_failed {
            let retry = self.fence_value.saturating_add(1);
            if unsafe { self.queue.Signal(&self.fence, retry) }.is_err() {
                return;
            }
            retry
        } else {
            self.fence_value
        };
        if unsafe { self.fence.GetCompletedValue() } < last {
            let _ = unsafe { self.fence.SetEventOnCompletion(last, HANDLE::default()) };
        }
    }
}

pub struct PreparedFrame<'a> {
    storage: &'a mut Storage,
    new_history: History,
    pub reuse_history: bool,
    pub clear_cache: bool,
}

impl PreparedFrame<'_> {
    pub fn buffers(&self) -> [Option<&ID3D12Resource>; REUSE_ROOT_UAVS] {
        let parity = self.storage.parity;
        let reservoirs = self
            .storage
            .reservoirs
            .as_ref()
            .map(|(_, buffers)| &buffers.resources);
        let cache = self
            .storage
            .cache
            .as_ref()
            .map(|buffers| &buffers.resources);
        [
            reservoirs.map(|r| &r[parity]),
            reservoirs.map(|r| &r[1 - parity]),
            reservoirs.map(|r| &r[2 + parity]),
            reservoirs.map(|r| &r[3 - parity]),
            cache.map(|r| &r[0]),
            cache.map(|r| &r[1]),
            cache.map(|r| &r[2]),
        ]
    }

    pub unsafe fn bind_uavs(&self, list: &ID3D12GraphicsCommandList, root_start: u32) {
        for (offset, buffer) in self.buffers().into_iter().enumerate() {
            if let Some(buffer) = buffer {
                unsafe {
                    list.SetComputeRootUnorderedAccessView(
                        root_start + offset as u32,
                        buffer.GetGPUVirtualAddress(),
                    )
                };
            }
        }
    }

    pub unsafe fn submit(self, list: &ID3D12GraphicsCommandList) -> Result<u64, StorageError> {
        let storage = self.storage;
        let signal = storage
            .fence_value
            .checked_add(1)
            .ok_or(StorageError::QueueLost)?;
        let list: ID3D12CommandList = list.cast()?;
        unsafe {
            storage.queue.ExecuteCommandLists(&[Some(list)]);
            if let Err(error) = storage.queue.Signal(&storage.fence, signal) {
                storage.queue_signal_failed = true;
                return Err(error.into());
            }
        }
        storage.fence_value = signal;
        storage.history = Some(self.new_history);
        storage.parity ^= 1;
        Ok(signal)
    }
}

pub unsafe fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: ManuallyDrop::new(None),
            }),
        },
        ..Default::default()
    };
    unsafe { list.ResourceBarrier(&[barrier]) };
}

#[cfg(test)]
mod offline_gpu {
    use super::*;
    use crate::host::transition;
    use radiance_cache::{self as cache, CacheVertex};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;

    const UAV: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    const COPY: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COPY_SOURCE;
    const DEST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COPY_DEST;
    const AS_STATE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
    const FRAMES: usize = 4096;

    struct Gpu {
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        signal: u64,
        counts: ID3D12Resource,
        zero: ID3D12Resource,
    }

    impl Gpu {
        fn new() -> Self {
            unsafe {
                let mut device = None;
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
                let device: ID3D12Device = device.unwrap();
                let queue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
                    .unwrap();
                let allocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .unwrap();
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                    .unwrap();
                list.Close().unwrap();
                let fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                let counts =
                    Self::buffer(&device, OFFLINE_COUNTERS * 4, D3D12_HEAP_TYPE_DEFAULT, UAV);
                let zero = Self::upload_on(&device, &[0u32; OFFLINE_COUNTERS]);
                Self {
                    device,
                    queue,
                    allocator,
                    list,
                    fence,
                    signal: 0,
                    counts,
                    zero,
                }
            }
        }

        fn buffer(
            device: &ID3D12Device,
            bytes: usize,
            heap: D3D12_HEAP_TYPE,
            state: D3D12_RESOURCE_STATES,
        ) -> ID3D12Resource {
            let flags = if heap == D3D12_HEAP_TYPE_DEFAULT {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            };
            allocate_buffer(device, &buffer_desc(bytes as u64, flags), heap, state).unwrap()
        }

        fn upload_on<T: Copy>(device: &ID3D12Device, values: &[T]) -> ID3D12Resource {
            assert!(!values.is_empty());
            let buffer = Self::buffer(
                device,
                size_of_val(values),
                D3D12_HEAP_TYPE_UPLOAD,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            let mut pointer = std::ptr::null_mut();
            unsafe {
                buffer
                    .Map(0, Some(&D3D12_RANGE::default()), Some(&mut pointer))
                    .unwrap();
                std::ptr::copy_nonoverlapping(values.as_ptr(), pointer.cast(), values.len());
                buffer.Unmap(0, None);
            }
            buffer
        }

        fn upload<T: Copy>(&self, values: &[T]) -> ID3D12Resource {
            Self::upload_on(&self.device, values)
        }

        fn uav(&self, bytes: usize) -> ID3D12Resource {
            Self::buffer(&self.device, bytes, D3D12_HEAP_TYPE_DEFAULT, UAV)
        }

        fn readback(&self, bytes: usize) -> ID3D12Resource {
            Self::buffer(&self.device, bytes, D3D12_HEAP_TYPE_READBACK, DEST)
        }

        fn read<T: Copy>(&self, buffer: &ID3D12Resource, count: usize) -> Vec<T> {
            let mut pointer = std::ptr::null_mut();
            let range = D3D12_RANGE {
                Begin: 0,
                End: count * size_of::<T>(),
            };
            unsafe {
                buffer.Map(0, Some(&range), Some(&mut pointer)).unwrap();
                let values = std::slice::from_raw_parts(pointer.cast::<T>(), count).to_vec();
                buffer.Unmap(0, Some(&D3D12_RANGE::default()));
                values
            }
        }

        fn begin(&self) {
            unsafe {
                self.allocator.Reset().unwrap();
                self.list.Reset(&self.allocator, None).unwrap();
                self.list
                    .ResourceBarrier(&[transition(&self.counts, UAV, DEST)]);
                self.list.CopyBufferRegion(
                    &self.counts,
                    0,
                    &self.zero,
                    0,
                    OFFLINE_COUNTERS as u64 * 4,
                );
                self.list
                    .ResourceBarrier(&[transition(&self.counts, DEST, UAV)]);
            }
        }

        fn finish(&mut self) {
            unsafe {
                self.list.Close().unwrap();
                self.queue
                    .ExecuteCommandLists(&[Some(self.list.cast().unwrap())]);
            }
            self.wait();
        }

        fn wait(&mut self) {
            self.signal += 1;
            unsafe {
                self.queue.Signal(&self.fence, self.signal).unwrap();
                self.fence
                    .SetEventOnCompletion(self.signal, HANDLE::default())
                    .unwrap();
                self.device.GetDeviceRemovedReason().unwrap();
            }
        }

        fn copy_out(
            &self,
            dest: &ID3D12Resource,
            offset: usize,
            source: &ID3D12Resource,
            bytes: usize,
        ) {
            unsafe {
                self.list.ResourceBarrier(&[transition(source, UAV, COPY)]);
                self.list
                    .CopyBufferRegion(dest, offset as u64, source, 0, bytes as u64);
                self.list.ResourceBarrier(&[transition(source, COPY, UAV)]);
            }
        }

        fn dispatch(
            &self,
            pipeline: &OfflinePipeline,
            uavs: &[(u32, &ID3D12Resource)],
            srvs: &[u64],
            parameters: &[u32],
            grid: [u32; 3],
        ) {
            let mut words = [0u32; 16];
            words[..parameters.len()].copy_from_slice(parameters);
            unsafe {
                self.list.SetComputeRootSignature(&pipeline.root);
                self.list.SetPipelineState(&pipeline.pso);
                self.list.SetComputeRoot32BitConstants(
                    OFFLINE_CONSTANTS,
                    16,
                    words.as_ptr().cast(),
                    0,
                );
                for &(root, buffer) in uavs {
                    self.list
                        .SetComputeRootUnorderedAccessView(root, address(buffer));
                }
                self.list
                    .SetComputeRootUnorderedAccessView(OFFLINE_COUNTS, address(&self.counts));
                for (index, &srv) in srvs.iter().enumerate() {
                    self.list
                        .SetComputeRootShaderResourceView(OFFLINE_SRV_START + index as u32, srv);
                }
                self.list.Dispatch(grid[0], grid[1], grid[2]);
                uav_barrier(&self.list);
            }
        }

        fn acceleration_structure(
            &self,
            inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
            held: &mut Vec<ID3D12Resource>,
        ) -> ID3D12Resource {
            let device: ID3D12Device5 = self.device.cast().unwrap();
            let mut sizes = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut sizes) };
            assert!(sizes.ResultDataMaxSizeInBytes > 0);
            let made = Self::buffer(
                &self.device,
                sizes.ResultDataMaxSizeInBytes as usize,
                D3D12_HEAP_TYPE_DEFAULT,
                AS_STATE,
            );
            let scratch = self.uav(sizes.ScratchDataSizeInBytes as usize);
            let list: ID3D12GraphicsCommandList4 = self.list.cast().unwrap();
            unsafe {
                list.BuildRaytracingAccelerationStructure(
                    &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: address(&made),
                        Inputs: inputs,
                        ScratchAccelerationStructureData: address(&scratch),
                        ..Default::default()
                    },
                    None,
                );
                uav_barrier(&self.list);
            }
            held.push(scratch);
            made
        }

        fn scenes(&mut self) -> ([ID3D12Resource; 2], ID3D12Resource) {
            self.begin();
            let vertices = self.upload(&[
                [-10.0f32, -10.0, 0.6],
                [30.0, -10.0, 0.6],
                [-10.0, 30.0, 0.6],
            ]);
            let geometry = D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        VertexCount: 3,
                        VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: address(&vertices),
                            StrideInBytes: 12,
                        },
                        ..Default::default()
                    },
                },
            };
            let mut held = vec![vertices];
            let blas = self.acceleration_structure(
                D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                    Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                    NumDescs: 1,
                    DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                    Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                        pGeometryDescs: &geometry,
                    },
                    ..Default::default()
                },
                &mut held,
            );
            let scenes = [100.0f32, 0.0].map(|x| {
                let instance = self.upload(&[D3D12_RAYTRACING_INSTANCE_DESC {
                    Transform: [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    _bitfield1: 255 << 24,
                    _bitfield2: 0,
                    AccelerationStructure: address(&blas),
                }]);
                let made = self.acceleration_structure(
                    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                        NumDescs: 1,
                        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                            InstanceDescs: address(&instance),
                        },
                        ..Default::default()
                    },
                    &mut held,
                );
                held.push(instance);
                made
            });
            self.finish();
            (scenes, blas)
        }
    }

    fn address(resource: &ID3D12Resource) -> u64 {
        unsafe { resource.GetGPUVirtualAddress() }
    }

    fn light(stable_id: u32, emission: f32) -> CellLight {
        CellLight {
            position: [0.5; 3],
            stable_id,
            emission: [emission; 3],
            flags: 0,
        }
    }

    fn light_frame(
        gpu: &Gpu,
        pipeline: &OfflinePipeline,
        buffers: [&ID3D12Resource; 2],
        lights: &ID3D12Resource,
        count: u32,
        truncated: u32,
        frame: u32,
        history: bool,
    ) {
        gpu.dispatch(
            pipeline,
            &[(2, buffers[0]), (3, buffers[1])],
            &[address(lights)],
            &[
                1,
                count,
                frame,
                u32::from(history),
                0,
                0,
                0,
                1.0f32.to_bits(),
                1,
                1,
                16,
                truncated,
            ],
            [1, 1, 1],
        );
    }

    const LIGHT_FRAME_BYTES: usize = 16 * size_of::<LightReservoir>();

    #[test]
    #[ignore = "requires an offline D3D12 device"]
    fn one_light_direct() {
        let mut gpu = Gpu::new();
        let pipeline = OfflineKernel::LightCells.pipeline(&gpu.device).unwrap();
        let current = gpu.uav(LIGHT_FRAME_BYTES);
        let previous = gpu.uav(LIGHT_FRAME_BYTES);
        let readback = gpu.readback(LIGHT_FRAME_BYTES);
        let lights = gpu.upload(&[light(41, 3.5)]);
        gpu.begin();
        light_frame(
            &gpu,
            &pipeline,
            [&current, &previous],
            &lights,
            1,
            0,
            0,
            false,
        );
        gpu.copy_out(&readback, 0, &current, LIGHT_FRAME_BYTES);
        gpu.finish();
        let found = gpu.read::<LightReservoir>(&readback, 16);
        assert!(found.iter().all(|r| r.stable_id == 41
            && r.count_flags == 16
            && (r.weight * 3.5 - 3.5).abs() < 0.035));
        println!(
            "one-light direct weights: {:?}",
            found.iter().map(|r| r.weight).collect::<Vec<_>>()
        );
    }

    #[test]
    #[ignore = "requires an offline D3D12 device"]
    fn thousand_lights_bright_mean() {
        let mut gpu = Gpu::new();
        let pipeline = OfflineKernel::LightCells.pipeline(&gpu.device).unwrap();
        let current = gpu.uav(LIGHT_FRAME_BYTES);
        let previous = gpu.uav(LIGHT_FRAME_BYTES);
        let lights: Vec<_> = (0..1000)
            .map(|index| light(index, if index == 777 { 512.0 } else { 1.0 }))
            .collect();
        let upload = gpu.upload(&lights);
        let readback = gpu.readback(FRAMES * LIGHT_FRAME_BYTES);
        for batch in (0..FRAMES).step_by(256) {
            gpu.begin();
            for frame in batch..batch + 256 {
                light_frame(
                    &gpu,
                    &pipeline,
                    [&current, &previous],
                    &upload,
                    1000,
                    0,
                    frame as u32,
                    false,
                );
                gpu.copy_out(
                    &readback,
                    frame * LIGHT_FRAME_BYTES,
                    &current,
                    LIGHT_FRAME_BYTES,
                );
            }
            gpu.finish();
        }
        let found = gpu.read::<LightReservoir>(&readback, FRAMES * 16);
        let estimate = found
            .iter()
            .map(|r| f64::from(r.weight * lights[r.light as usize].emission[0]))
            .sum::<f64>()
            / found.len() as f64;
        println!("4096 frames, mean={estimate:.4}, exact=1511");
        assert!((estimate / 1511.0 - 1.0).abs() < 0.02);
    }

    #[test]
    #[ignore = "requires an offline D3D12 device"]
    fn lights_are_bounded_and_counted() {
        const SOURCE: u32 = 50_000;
        const KEPT: u32 = lights::MAX_PC_LIGHTS as u32;
        let mut gpu = Gpu::new();
        let pipeline = OfflineKernel::LightCells.pipeline(&gpu.device).unwrap();
        let current = gpu.uav(LIGHT_FRAME_BYTES);
        let previous = gpu.uav(LIGHT_FRAME_BYTES);
        let lights =
            LightUpload::prepare((0..SOURCE).rev().map(|index| light(index, 1.0)).collect())
                .unwrap();
        let upload = gpu.upload(&lights.records);
        let readback = gpu.readback(2 * LIGHT_FRAME_BYTES);
        let counts = gpu.readback(OFFLINE_COUNTERS * 4);
        gpu.begin();
        light_frame(
            &gpu,
            &pipeline,
            [&current, &previous],
            &upload,
            lights.records.len() as u32,
            lights.truncated,
            0,
            false,
        );
        gpu.copy_out(&readback, 0, &current, LIGHT_FRAME_BYTES);
        light_frame(
            &gpu,
            &pipeline,
            [&previous, &current],
            &upload,
            0,
            0,
            1,
            true,
        );
        gpu.copy_out(&readback, LIGHT_FRAME_BYTES, &previous, LIGHT_FRAME_BYTES);
        gpu.copy_out(&counts, 0, &gpu.counts, OFFLINE_COUNTERS * 4);
        gpu.finish();
        let samples = gpu.read::<LightReservoir>(&readback, 32);
        assert!(
            samples[..16]
                .iter()
                .all(|value| value.light < KEPT && (value.weight / KEPT as f32 - 1.0).abs() < 1e-6)
        );
        assert!(samples[..16].iter().any(|value| value.light >= 16_384));
        assert!(
            samples[16..]
                .iter()
                .all(|value| *value == LightReservoir::default())
        );
        let dropped = gpu.read::<u32>(&counts, OFFLINE_COUNTERS)[0];
        println!(
            "{SOURCE} source lights, {dropped} truncated, empty list writes 16 cleared reservoirs"
        );
        assert_eq!(dropped, SOURCE - KEPT);
    }

    fn cache_vertex(position: [f32; 3], normal: [f32; 3], radiance: f32) -> CacheVertex {
        CacheVertex {
            position,
            normal,
            radiance: [radiance; 3],
            distance_to_eye: 2.0,
            roughness: 0.8,
            footprint: 0.5,
            maximum_cell_width: 0.0625,
            flags: 1,
            padding: [0; 2],
        }
    }

    struct CacheTest {
        pipeline: OfflinePipeline,
        buffers: [ID3D12Resource; 3],
        output: ID3D12Resource,
        entries: u32,
    }

    impl CacheTest {
        fn new(gpu: &Gpu, entries: u32, queries: usize) -> Self {
            Self {
                pipeline: OfflineKernel::Cache.pipeline(&gpu.device).unwrap(),
                buffers: [8, 16, 16].map(|stride| gpu.uav(entries as usize * stride)),
                output: gpu.uav(16 * queries),
                entries,
            }
        }

        fn stage(
            &self,
            gpu: &Gpu,
            stage: u32,
            frame: u32,
            vertices: &ID3D12Resource,
            count: u32,
            offset: u64,
        ) {
            let work = if matches!(stage, cache::STAGE_CLEAR | cache::STAGE_RESOLVE) {
                self.entries
            } else {
                count
            };
            if let Some(grid) = cache::dispatch_grid(work) {
                gpu.dispatch(
                    &self.pipeline,
                    &[
                        (4, &self.buffers[0]),
                        (5, &self.buffers[1]),
                        (6, &self.buffers[2]),
                        (OFFLINE_OUTPUT, &self.output),
                    ],
                    &[address(vertices) + offset],
                    &[self.entries, count, frame, stage],
                    grid,
                );
            }
        }

        fn train(&self, gpu: &Gpu, frame: u32, vertices: &ID3D12Resource, count: u32, offset: u64) {
            for stage in [
                cache::STAGE_CLAIM,
                cache::STAGE_ACCUMULATE,
                cache::STAGE_RESOLVE,
            ] {
                self.stage(gpu, stage, frame, vertices, count, offset);
            }
        }
    }

    #[test]
    #[ignore = "requires an offline D3D12 device"]
    fn light_switch_off_reservoir_and_cache() {
        let mut gpu = Gpu::new();
        let pipeline = OfflineKernel::LightCells.pipeline(&gpu.device).unwrap();
        let current = gpu.uav(LIGHT_FRAME_BYTES);
        let previous = gpu.uav(LIGHT_FRAME_BYTES);
        let light_readback = gpu.readback(2 * LIGHT_FRAME_BYTES);
        let cache_readback = gpu.readback(32);
        let lights = gpu.upload(&[light(2, 0.0), light(7, 4.0), light(12, 0.0)]);
        let moved = gpu.upload(&[light(7, 4.0), light(13, 0.0)]);
        let removed = gpu.upload(&[light(13, 0.0)]);
        let vertices = gpu.upload(&[cache_vertex([0.0; 3], [0.0, 0.0, 1.0], 4.0)]);
        let cache = CacheTest::new(&gpu, 16, 1);
        let counts = gpu.readback(OFFLINE_COUNTERS * 4);
        gpu.begin();
        light_frame(
            &gpu,
            &pipeline,
            [&current, &previous],
            &lights,
            3,
            0,
            0,
            false,
        );
        light_frame(
            &gpu,
            &pipeline,
            [&previous, &current],
            &moved,
            2,
            0,
            1,
            true,
        );
        gpu.copy_out(&light_readback, 0, &previous, LIGHT_FRAME_BYTES);
        light_frame(
            &gpu,
            &pipeline,
            [&current, &previous],
            &removed,
            1,
            0,
            2,
            true,
        );
        gpu.copy_out(
            &light_readback,
            LIGHT_FRAME_BYTES,
            &current,
            LIGHT_FRAME_BYTES,
        );
        gpu.copy_out(&counts, 0, &gpu.counts, OFFLINE_COUNTERS * 4);

        cache.stage(&gpu, cache::STAGE_CLEAR, 0, &vertices, 0, 0);
        cache.train(&gpu, 0, &vertices, 1, 0);
        cache.stage(&gpu, cache::STAGE_QUERY, 0, &vertices, 1, 0);
        gpu.copy_out(&cache_readback, 0, &cache.output, 16);
        for frame in 1..=8 {
            cache.stage(&gpu, cache::STAGE_RESOLVE, frame, &vertices, 0, 0);
        }
        cache.stage(&gpu, cache::STAGE_QUERY, 8, &vertices, 1, 0);
        gpu.copy_out(&cache_readback, 16, &cache.output, 16);
        gpu.finish();

        let lights = gpu.read::<LightReservoir>(&light_readback, 32);
        let samples = gpu.read::<[f32; 4]>(&cache_readback, 2);
        assert!(
            lights[..16]
                .iter()
                .all(|r| r.stable_id == 7 && r.light == 0 && r.count_flags == 32)
        );
        assert!(
            lights[16..]
                .iter()
                .all(|r| r.weight == 0.0 && r.count_flags == 16)
        );
        assert_eq!(gpu.read::<u32>(&counts, OFFLINE_COUNTERS)[1], 16);
        let residual = samples[1][0] / samples[0][0];
        println!("expired stable IDs=16, cache residual after eight frames={residual:.6}");
        assert_eq!(samples[0][0], 4.0);
        assert!(residual > 0.0 && residual < 0.05);
    }

    #[test]
    #[ignore = "requires an offline D3D12 device"]
    fn adjacent_rooms_and_glossy_queries() {
        let mut gpu = Gpu::new();
        let facing = [1.0, 0.0, 0.0];
        let lit = cache_vertex([0.0; 3], facing, 8.0);
        let dark = cache_vertex([0.001, 0.0, 0.0], [-1.0, 0.0, 0.0], 0.0);
        let narrow = CacheVertex {
            maximum_cell_width: 0.001,
            ..lit
        };
        let glossy = CacheVertex {
            roughness: 0.29,
            ..lit
        };
        let short = CacheVertex {
            footprint: 0.0625,
            ..lit
        };
        let upload = gpu.upload(&[lit, dark, narrow, glossy, short]);
        let cache = CacheTest::new(&gpu, 32, 5);
        let readback = gpu.readback(5 * 16);
        gpu.begin();
        cache.stage(&gpu, cache::STAGE_CLEAR, 0, &upload, 0, 0);
        cache.train(&gpu, 0, &upload, 1, 0);
        cache.stage(&gpu, cache::STAGE_QUERY, 0, &upload, 5, 0);
        gpu.copy_out(&readback, 0, &cache.output, 5 * 16);
        gpu.finish();
        let found = gpu.read::<[f32; 4]>(&readback, 5);
        println!(
            "thin-wall leak={:.6}, glossy and footprint gates={:?}",
            found[1][0] / found[0][0],
            &found[2..]
        );
        assert_eq!(found[0], [8.0, 8.0, 8.0, 1.0]);
        assert!(found[1][0] <= found[0][0] * 0.01);
        assert_eq!(&found[2..], &[[0.0; 4]; 3]);
    }

    #[test]
    #[ignore = "requires an offline D3D12 device"]
    fn cache_full_is_bounded_and_replaces_oldest() {
        let mut gpu = Gpu::new();
        let vertices: Vec<_> = (0..9)
            .map(|i| cache_vertex([i as f32, 0.0, 0.0], [0.0, 1.0, 0.0], 1.0 + i as f32))
            .collect();
        let upload = gpu.upload(&vertices);
        let cache = CacheTest::new(&gpu, 8, 9);
        let readback = gpu.readback(2 * 9 * 16);
        let counters = gpu.readback(OFFLINE_COUNTERS * 4);
        gpu.begin();
        cache.stage(&gpu, cache::STAGE_CLEAR, 0, &upload, 0, 0);
        for index in 0..9 {
            cache.train(&gpu, 0, &upload, 1, index * 64);
        }
        cache.stage(&gpu, cache::STAGE_QUERY, 0, &upload, 9, 0);
        gpu.copy_out(&readback, 0, &cache.output, 9 * 16);

        for index in 1..8 {
            cache.train(&gpu, 1, &upload, 1, index * 64);
        }
        cache.train(&gpu, 1, &upload, 1, 8 * 64);
        cache.stage(&gpu, cache::STAGE_QUERY, 1, &upload, 9, 0);
        gpu.copy_out(&readback, 9 * 16, &cache.output, 9 * 16);
        gpu.copy_out(&counters, 0, &gpu.counts, OFFLINE_COUNTERS * 4);
        gpu.finish();
        let found = gpu.read::<[f32; 4]>(&readback, 18);
        let counts = gpu.read::<u32>(&counters, OFFLINE_COUNTERS);
        println!(
            "full={}, evictions={}, rejected writes={}",
            counts[5], counts[4], counts[7]
        );
        assert_eq!(counts[5], 1);
        assert_eq!(counts[4], 1);
        assert_eq!(counts[7], 1);
        assert_eq!(
            found[..9].iter().map(|v| v[3]).collect::<Vec<_>>(),
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]
        );
        assert_eq!(found[9][3], 0.0);
        assert_eq!(found[17], [9.0, 9.0, 9.0, 1.0]);
    }

    const SIDE: usize = 4;
    const PIXELS: usize = SIDE * SIDE;
    const GI_BYTES: usize = PIXELS * size_of::<GiReservoir>();
    const RESULT_BYTES: usize = PIXELS * 16;

    struct GiTest {
        pipeline: OfflinePipeline,
        history: [ID3D12Resource; 2],
        output: ID3D12Resource,
        surfaces: ID3D12Resource,
        scenes: [ID3D12Resource; 2],
        _geometry: ID3D12Resource,
    }

    impl GiTest {
        fn new(gpu: &mut Gpu, inputs: &[GiSurface; PIXELS]) -> Self {
            let pipeline = if let Some(mutant) = std::env::var_os("LARP_PT_REUSE_MUTANT_DXIL") {
                let code = std::fs::read(mutant).unwrap();
                let gpu::Pass { root, pso } = gpu::make_pass(&gpu.device, &code).unwrap();
                OfflinePipeline { root, pso }
            } else {
                OfflineKernel::GiReuse.pipeline(&gpu.device).unwrap()
            };
            let (scenes, geometry) = gpu.scenes();
            Self {
                history: [gpu.uav(GI_BYTES), gpu.uav(GI_BYTES)],
                output: gpu.uav(RESULT_BYTES),
                surfaces: gpu.upload(inputs),
                pipeline,
                scenes,
                _geometry: geometry,
            }
        }

        fn frame(&self, gpu: &Gpu, initial: u64, frame: u32, flags: u32, occluded: bool) {
            self.frame_with_history(
                gpu,
                [&self.history[0], &self.history[1]],
                [SIDE as u32; 2],
                initial,
                frame,
                flags,
                occluded,
            );
        }

        fn frame_with_history(
            &self,
            gpu: &Gpu,
            history: [&ID3D12Resource; 2],
            size: [u32; 2],
            initial: u64,
            frame: u32,
            flags: u32,
            occluded: bool,
        ) {
            let parity = frame as usize & 1;
            let uavs = [
                (0, history[parity]),
                (1, history[1 - parity]),
                (OFFLINE_OUTPUT, &self.output),
            ];
            let srvs = [
                initial,
                address(&self.surfaces),
                address(&self.surfaces),
                address(&self.scenes[usize::from(occluded)]),
            ];
            for stage in 0..=1 {
                gpu.dispatch(
                    &self.pipeline,
                    &uavs,
                    &srvs,
                    &[size[0], size[1], frame, flags, stage, 255, 3],
                    [1, 1, 1],
                );
            }
        }
    }

    fn surfaces() -> [GiSurface; PIXELS] {
        std::array::from_fn(|index| {
            let x = index % SIDE;
            let y = index / SIDE;
            GiSurface {
                position: [if (x + y) % 2 == 0 { 0.0 } else { 0.8 }, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                depth: 3.5,
                roughness: 0.8,
                valid: 1,
                previous_pixel: [x as i32, y as i32],
                padding: 0,
            }
        })
    }

    fn rgb9e5_constant(value: u32) -> u32 {
        let exponent = value.ilog2() + 16;
        let mantissa = value << (24 - exponent);
        (exponent << 27) | (mantissa << 18) | (mantissa << 9) | mantissa
    }

    const ENDPOINTS: [[f32; 3]; 2] = [[-0.65, 0.0, 1.0], [0.8, 0.0, 1.0]];
    const RADIANCE: [u32; 2] = [1, 12];

    fn squared_distance(from: [f32; 3], to: [f32; 3]) -> f32 {
        from.iter().zip(to).map(|(a, b)| (a - b).powi(2)).sum()
    }

    fn solid_angle_term(from: [f32; 3], to: [f32; 3]) -> f32 {
        let squared = squared_distance(from, to);
        (to[2] - from[2]) / (squared * squared.sqrt())
    }

    fn exact(surface: GiSurface) -> f64 {
        ENDPOINTS
            .iter()
            .enumerate()
            .map(|(index, &hit)| {
                let cosine =
                    (hit[2] - surface.position[2]) / squared_distance(surface.position, hit).sqrt();
                f64::from(
                    RADIANCE[index] as f32 * cosine / std::f32::consts::PI
                        * solid_angle_term(surface.position, hit),
                )
            })
            .sum()
    }

    fn fixture_paths(inputs: &[GiSurface; PIXELS], frames: usize) -> Vec<GiReservoir> {
        fixture_paths_with_repeated_draws(inputs, frames, false)
    }

    fn fixture_paths_with_repeated_draws(
        inputs: &[GiSurface; PIXELS],
        frames: usize,
        repeated_draws: bool,
    ) -> Vec<GiReservoir> {
        let mut rng = 0x863ea74646fbd1b5u64;
        let mut previous = [0.0; PIXELS];
        let mut paths = Vec::with_capacity(frames * PIXELS);
        for frame in 0..frames {
            for (index, surface) in inputs.iter().enumerate() {
                let first = solid_angle_term(surface.position, ENDPOINTS[0]);
                let second = solid_angle_term(surface.position, ENDPOINTS[1]);
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let repeat = repeated_draws && frame != 0 && ((rng >> 26) & 7 == 0);
                if !repeat {
                    previous[index] = (rng >> 40) as f32 / 16777216.0;
                }
                let endpoint = usize::from(previous[index] > first / (first + second));
                paths.push(GiReservoir {
                    position: ENDPOINTS[endpoint],
                    normal_oct: u32::MAX,
                    radiance: rgb9e5_constant(RADIANCE[endpoint]),
                    weight: first + second,
                    count_age_flags: 1,
                    seed: rng as u32,
                });
            }
        }
        paths
    }

    fn measure_gi_reuse(repeated_draws: bool) -> ReuseStats {
        const FRAMES: usize = 16_384;
        let mut gpu = Gpu::new();
        let inputs = surfaces();
        let reuse = GiTest::new(&mut gpu, &inputs);
        let paths = gpu.upload(&fixture_paths_with_repeated_draws(
            &inputs,
            FRAMES,
            repeated_draws,
        ));
        let baseline = gpu.readback(FRAMES * RESULT_BYTES);
        let resampled = gpu.readback(FRAMES * RESULT_BYTES);

        for (flags, readback) in [(0, &baseline), (3, &resampled)] {
            for batch in (0..FRAMES).step_by(128) {
                gpu.begin();
                for frame in batch..batch + 128 {
                    let enabled = if frame != 0 { flags } else { flags & !1 };
                    reuse.frame(
                        &gpu,
                        address(&paths) + (frame * GI_BYTES) as u64,
                        frame as u32,
                        enabled,
                        false,
                    );
                    gpu.copy_out(readback, frame * RESULT_BYTES, &reuse.output, RESULT_BYTES);
                }
                gpu.finish();
            }
        }

        let baseline = gpu.read::<[f32; 4]>(&baseline, FRAMES * PIXELS);
        let resampled = gpu.read::<[f32; 4]>(&resampled, FRAMES * PIXELS);
        assert!(resampled.iter().all(|value| value[3] <= 20.0));
        assert!(
            resampled
                .iter()
                .skip(64 * PIXELS)
                .any(|value| value[3] == 20.0)
        );
        let mut means = [0.0; 2];
        let mut variances = [0.0; 2];
        let mut lag = [0.0; 2];
        for (pixel, &surface) in inputs.iter().enumerate() {
            let reference = exact(surface);
            for (mode, data) in [&baseline, &resampled].into_iter().enumerate() {
                let samples: Vec<_> = data
                    .chunks_exact(PIXELS)
                    .map(|row| f64::from(row[pixel][0]))
                    .collect();
                let mean = samples.iter().sum::<f64>() / FRAMES as f64;
                let variance = samples
                    .iter()
                    .map(|value| (value - mean).powi(2))
                    .sum::<f64>()
                    / FRAMES as f64;
                let covariance = samples
                    .windows(2)
                    .map(|pair| (pair[0] - mean) * (pair[1] - mean))
                    .sum::<f64>()
                    / (FRAMES - 1) as f64;
                means[mode] += mean / reference;
                variances[mode] += variance / reference.powi(2);
                lag[mode] += covariance / variance;
            }
        }
        let means = means.map(|value| value / PIXELS as f64);
        let variances = variances.map(|value| value / PIXELS as f64);
        let lag = lag.map(|value| value / PIXELS as f64);
        println!(
            "repeated_draws={repeated_draws}: mean/exact={means:?}, normalized variance={variances:?}, lag-1={lag:?}"
        );
        ReuseStats {
            means,
            variances,
            lag,
        }
    }

    struct ReuseStats {
        means: [f64; 2],
        variances: [f64; 2],
        lag: [f64; 2],
    }

    fn reuse_stats() -> &'static ReuseStats {
        static STATS: OnceLock<ReuseStats> = OnceLock::new();
        STATS.get_or_init(|| measure_gi_reuse(false))
    }

    #[test]
    #[ignore = "requires offline D3D12 inline raytracing"]
    fn spatial_mean() {
        let [direct, reused] = reuse_stats().means;
        assert!((direct - 1.0).abs() < 0.02);
        assert!((reused / direct - 1.0).abs() < 0.02, "spatial mean gate");
        assert!((reused - 1.0).abs() < 0.02, "spatial analytic mean gate");
    }

    #[test]
    #[ignore = "requires offline D3D12 inline raytracing"]
    fn temporal_spatial_variance_and_lag() {
        let stats = reuse_stats();
        assert!(stats.variances[1] < stats.variances[0]);
        assert!(stats.lag.iter().all(|lag| lag.abs() < 0.01));
        let repeated = measure_gi_reuse(true);
        assert!(repeated.lag[0] >= 0.10);
        assert!(repeated.lag[1] <= repeated.lag[0], "lag-1 correlation gate");
    }

    #[test]
    #[ignore = "requires offline D3D12 inline raytracing"]
    fn temporal_permutation_is_diagonal_and_self_inverse() {
        let mut gpu = Gpu::new();
        let inputs = surfaces();
        let reuse = GiTest::new(&mut gpu, &inputs);
        let mut paths = fixture_paths(&inputs, 1);
        for (index, path) in paths.iter_mut().enumerate() {
            path.seed = index as u32;
        }
        let initial = gpu.upload(&paths);
        let empty = gpu.upload(&[GiReservoir::default(); PIXELS]);
        let readback = gpu.readback(GI_BYTES);

        gpu.begin();
        reuse.frame(&gpu, address(&initial), 0, 0, false);
        reuse.frame(&gpu, address(&empty), 1, 1, false);
        gpu.copy_out(&readback, 0, &reuse.history[1], GI_BYTES);
        gpu.finish();

        let permutation = gpu.read::<GiReservoir>(&readback, PIXELS);
        for (pixel, source) in permutation.iter().enumerate() {
            let other = source.seed as usize;
            assert!(source.weight > 0.0);
            assert_ne!(pixel % SIDE, other % SIDE);
            assert_ne!(pixel / SIDE, other / SIDE);
            assert_eq!(permutation[other].seed as usize, pixel);
        }
    }

    #[test]
    #[ignore = "requires offline D3D12 inline raytracing"]
    fn moving_occluder_blocks_all_reused_paths() {
        let mut gpu = Gpu::new();
        let inputs = surfaces();
        let reuse = GiTest::new(&mut gpu, &inputs);
        let upload = gpu.upload(&fixture_paths(&inputs, 1));
        let readback = gpu.readback(2 * RESULT_BYTES);
        let counts = gpu.readback(OFFLINE_COUNTERS * 4);

        gpu.begin();
        reuse.frame(&gpu, address(&upload), 0, 0, false);
        gpu.copy_out(&readback, 0, &reuse.output, RESULT_BYTES);
        reuse.frame(&gpu, address(&upload), 1, 3, true);
        gpu.copy_out(&readback, RESULT_BYTES, &reuse.output, RESULT_BYTES);
        gpu.copy_out(&counts, 0, &gpu.counts, OFFLINE_COUNTERS * 4);
        gpu.finish();
        let found = gpu.read::<[f32; 4]>(&readback, 2 * PIXELS);
        let blocked = gpu.read::<u32>(&counts, OFFLINE_COUNTERS)[2];
        println!("moving occluder: {blocked} shadow rays blocked");
        assert!(found[..PIXELS].iter().all(|value| value[0] > 0.0));
        assert!(
            found[PIXELS..]
                .iter()
                .all(|value| value[0] == 0.0 && value[3] >= 2.0)
        );
        assert!(blocked >= PIXELS as u32);
    }

    #[test]
    #[ignore = "requires offline D3D12 inline raytracing"]
    fn reset_rebase_and_same_address_epoch_ignore_stale_samples() {
        let mut gpu = Gpu::new();
        let inputs = surfaces();
        let reuse = GiTest::new(&mut gpu, &inputs);
        let bright = gpu.upload(&fixture_paths(&inputs, 1));
        let black = gpu.upload(
            &[GiReservoir {
                count_age_flags: 1,
                ..Default::default()
            }; PIXELS],
        );
        let readback = gpu.readback(6 * RESULT_BYTES);
        let cache_pipeline = OfflineKernel::Cache.pipeline(&gpu.device).unwrap();
        let cache_output = gpu.uav(16);
        let cache_readback = gpu.readback(6 * 16);
        let cache_vertex = gpu.upload(&[cache_vertex([0.0; 3], [0.0, 0.0, 1.0], 8.0)]);
        set_pt_reservoirs_enabled(true);
        cache::set_pt_radiance_cache_enabled(true);
        let mut storage = Storage::new(gpu.queue.clone(), Budget::Balanced).unwrap();
        let mut frame = FrameState {
            size: [4, 4],
            origin: [0.0; 3],
            resource_epoch: 1,
            lighting_epoch: 1,
            camera_cut: false,
        };
        let mut original_addresses = [0; 2];
        let mut original_cache_addresses = [0; 3];
        for index in 0..6usize {
            if index == 1 {
                frame.size = [8, 2];
                frame.resource_epoch += 1;
            }
            if index == 3 {
                frame.origin[0] = 4096.0;
            }
            frame.camera_cut = index == 5;
            let prepared = storage.prepare(frame).unwrap();
            let buffers = prepared.buffers();
            let pair = [
                buffers[index & 1].unwrap(),
                buffers[1 - (index & 1)].unwrap(),
            ];
            let cache_buffers = [
                buffers[4].unwrap(),
                buffers[5].unwrap(),
                buffers[6].unwrap(),
            ];
            if index == 0 {
                original_addresses = pair.map(address);
                original_cache_addresses = cache_buffers.map(address);
            }
            assert_eq!(pair.map(address), original_addresses);
            assert_eq!(cache_buffers.map(address), original_cache_addresses);
            assert_eq!(prepared.clear_cache, !matches!(index, 2 | 4));
            assert_eq!(prepared.reuse_history, index == 2 || index == 4);
            let source = if index & 1 == 0 { &bright } else { &black };
            gpu.begin();
            reuse.frame_with_history(
                &gpu,
                pair,
                frame.size,
                address(source),
                index as u32,
                u32::from(prepared.reuse_history),
                false,
            );
            gpu.copy_out(&readback, index * RESULT_BYTES, &reuse.output, RESULT_BYTES);
            let cache_dispatch = |stage, count| {
                let work = if matches!(stage, cache::STAGE_CLEAR | cache::STAGE_RESOLVE) {
                    cache::ENTRIES
                } else {
                    count
                };
                gpu.dispatch(
                    &cache_pipeline,
                    &[
                        (4, cache_buffers[0]),
                        (5, cache_buffers[1]),
                        (6, cache_buffers[2]),
                        (OFFLINE_OUTPUT, &cache_output),
                    ],
                    &[address(&cache_vertex)],
                    &[cache::ENTRIES, count, index as u32, stage],
                    cache::dispatch_grid(work).unwrap(),
                );
            };
            if prepared.clear_cache {
                cache_dispatch(cache::STAGE_CLEAR, 0);
            }
            if index & 1 == 0 {
                for stage in [
                    cache::STAGE_CLAIM,
                    cache::STAGE_ACCUMULATE,
                    cache::STAGE_RESOLVE,
                ] {
                    cache_dispatch(stage, 1);
                }
            }
            cache_dispatch(cache::STAGE_QUERY, 1);
            gpu.copy_out(&cache_readback, index * 16, &cache_output, 16);
            unsafe {
                gpu.list.Close().unwrap();
                prepared.submit(&gpu.list).unwrap();
            }
            gpu.wait();
        }
        set_pt_reservoirs_enabled(false);
        cache::set_pt_radiance_cache_enabled(false);
        storage.prepare(frame).unwrap();
        assert_eq!(storage.resident_bytes(), 0);
        let found = gpu.read::<[f32; 4]>(&readback, 6 * PIXELS);
        for output in found.chunks_exact(PIXELS).skip(1).step_by(2) {
            assert!(
                output
                    .iter()
                    .all(|value| value[0] == 0.0 && value[3] == 1.0)
            );
        }
        let cached = gpu.read::<[f32; 4]>(&cache_readback, 6);
        assert!(
            cached
                .iter()
                .step_by(2)
                .all(|value| value[0] == 8.0 && value[3] == 1.0)
        );
        assert!(
            cached
                .iter()
                .skip(1)
                .step_by(2)
                .all(|value| *value == [0.0; 4])
        );
        println!("same-VA resize, rebase and camera cut each cleared GI and the full cache");
    }
}
