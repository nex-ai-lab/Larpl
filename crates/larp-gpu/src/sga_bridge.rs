use std::ffi::c_void;

/// Consume the calling thread's one-shot note before another title fill.
pub fn take_layout(handle: u64) -> Option<u64> {
    crate::tablefill::noted(handle)
}

/// Apply tables, SRVs, UAVs and constants synchronously in title order.
///
/// # Safety
/// The list is an open layer list owned by the caller. Each nonempty run
/// supplies (first slot, address, count) with live u64 views or u32 words.
/// Layouts must come from the corresponding fills on this thread.
pub unsafe fn apply_roots(
    list: *mut c_void,
    compute: bool,
    tables: &[(u32, u64, Option<u64>)],
    runs: &[(u32, usize, usize); 3],
) {
    unsafe { crate::list::direct(list.cast(), compute, tables, runs) }
}

/// Whether root flushes hand their tables and roots to [`emit_flush`].
pub fn emits() -> bool {
    crate::pc_bindless::native_emit()
}

/// Takes one root flush whole: 0 refuses it, 1 has bound its tables and roots with no table written, 2 has staged it
/// for a check and leaves the fills and binds to the caller.
///
/// # Safety
/// The list is an open layer list owned by the caller. The words are those of `larp_recomp::sga_record::NATIVE_FLUSH_WORDS`
/// and every object, layout and table address in them is live through the call.
pub unsafe fn emit_flush(list: *mut c_void, words: &[usize; crate::draw::NATIVE_FLUSH_WORDS]) -> u8 {
    unsafe { crate::list::native_flush(list.cast(), words) }
}

pub mod slot {
    pub const CLOSE: usize = 0x48;
    pub const DRAW_INSTANCED: usize = 0x60;
    pub const DRAW_INDEXED_INSTANCED: usize = 0x68;
    pub const DISPATCH: usize = 0x70;
    pub const IA_SET_PRIMITIVE_TOPOLOGY: usize = 0xa0;
    pub const OM_SET_STENCIL_REF: usize = 0xc0;
    pub const SET_PIPELINE_STATE: usize = 0xc8;
    pub const RESOURCE_BARRIER: usize = 0xd0;
    pub const BEGIN_QUERY: usize = 0xe0;
    pub const END_QUERY: usize = 0xe8;
    pub const RESOLVE_QUERY_DATA: usize = 0xf0;
    pub const SET_DESCRIPTOR_HEAPS: usize = 0x100;
    pub const SET_COMPUTE_ROOT_SIGNATURE: usize = 0x108;
    pub const SET_COMPUTE_ROOT_DESCRIPTOR_TABLE: usize = 0x118;
    pub const SET_GRAPHICS_ROOT_DESCRIPTOR_TABLE: usize = 0x120;
    pub const SET_COMPUTE_ROOT_CONSTANTS: usize = 0x138;
    pub const SET_GRAPHICS_ROOT_CONSTANTS: usize = 0x140;
    pub const SET_COMPUTE_ROOT_SRV: usize = 0x158;
    pub const SET_GRAPHICS_ROOT_SRV: usize = 0x160;
    pub const SET_COMPUTE_ROOT_UAV: usize = 0x168;
    pub const SET_GRAPHICS_ROOT_UAV: usize = 0x170;
    pub const IA_SET_INDEX_BUFFER: usize = 0x178;
    pub const IA_SET_VERTEX_BUFFERS: usize = 0x180;
    pub const EXECUTE_INDIRECT: usize = 0x1e8;
    pub const WRITE_VALUE32: usize = 0x238;
    pub const WRITE_VALUE64: usize = 0x240;
    pub const WAIT_VALUE64: usize = 0x250;
    pub const COPY_RESOURCE_X: usize = 0x2b0;
    pub const RS_SET_SHADING_RATE_IMAGE: usize = 0x3f8;
    pub const SET_PACKED_STATE: usize = 0x400;
    pub const DISPATCH_MESH: usize = 0x408;
    pub const PIPELINE_SYNC: usize = 0x418;
    pub const PIPELINE_SYNC_WAIT: usize = 0x420;
    pub const RESET_X: usize = 0x458;
    pub const BARRIER_GROUPS: usize = 0x490;
}

pub mod device_slot {
    pub const CREATE_COMMAND_ALLOCATOR: usize = 0x48;
    pub const CREATE_DESCRIPTOR_HEAP: usize = 0x70;
    pub const DESCRIPTOR_INCREMENT: usize = 0x78;
    pub const CREATE_CONSTANT_BUFFER_VIEW: usize = 0x88;
    pub const CREATE_SHADER_RESOURCE_VIEW: usize = 0x90;
    pub const CREATE_UNORDERED_ACCESS_VIEW: usize = 0x98;
    pub const CREATE_RENDER_TARGET_VIEW: usize = 0xa0;
    pub const CREATE_DEPTH_STENCIL_VIEW: usize = 0xa8;
    pub const COPY_DESCRIPTORS_SIMPLE: usize = 0xc0;
    pub const GET_RESOURCE_ALLOCATION_INFO: usize = 0xc8;
    pub const CREATE_COMMITTED_RESOURCE: usize = 0xd8;
    pub const CREATE_FENCE: usize = 0x120;
    pub const CREATE_QUERY_HEAP: usize = 0x138;
    pub const CONSOLE_190: usize = 0x190;
    pub const CREATE_SAMPLER: usize = 0x1e8;
    pub const CREATE_PIPELINE_STATE_X_218: usize = 0x218;
    pub const CREATE_PLACED_SHADER_RESOURCE_VIEW: usize = 0x230;
    pub const CREATE_PLACED_UNORDERED_ACCESS_VIEW: usize = 0x238;
    pub const SET_FRAME_INTERVAL_X: usize = 0x270;
    pub const SCHEDULE_FRAME_EVENT_X: usize = 0x278;
    pub const GET_FRAME_STATISTICS_X: usize = 0x288;
    pub const WAIT_FRAME_EVENT_X: usize = 0x280;
    pub const CREATE_PLACED_RESOURCE: usize = 0x428;
}

pub mod queue_slot {
    pub const GET_TIMESTAMP_FREQUENCY: usize = 0x90;
}

pub mod heap_slot {
    pub const CPU_START: usize = 0x48;
    pub const GPU_START: usize = 0x50;
}

pub mod allocator_slot {
    pub const REGISTER: usize = 0x48;
}

pub mod object_slot {
    pub const RELEASE: usize = 0x10;
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VertexBufferView {
    pub location: u64,
    pub size: u32,
    pub stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IndexBufferView {
    pub location: u64,
    pub size: u32,
    pub format: u32,
}

/// `D3D12_BARRIER_GROUP`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BarrierGroup {
    pub kind: u32,
    pub count: u32,
    pub barriers: u64,
}

/// The result a null command list reports for a call that returns one.
pub const E_POINTER: i32 = 0x8000_4003_u32 as i32;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootStage {
    Graphics = 0,
    Compute = 1,
}

impl RootStage {
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Graphics),
            1 => Some(Self::Compute),
            _ => None,
        }
    }

    const fn table_slot(self) -> usize {
        match self {
            Self::Graphics => slot::SET_GRAPHICS_ROOT_DESCRIPTOR_TABLE,
            Self::Compute => slot::SET_COMPUTE_ROOT_DESCRIPTOR_TABLE,
        }
    }

    const fn constants_slot(self) -> usize {
        match self {
            Self::Graphics => slot::SET_GRAPHICS_ROOT_CONSTANTS,
            Self::Compute => slot::SET_COMPUTE_ROOT_CONSTANTS,
        }
    }

    const fn view_slot(self, kind: RootViewKind) -> usize {
        match (self, kind) {
            (Self::Graphics, RootViewKind::Srv) => slot::SET_GRAPHICS_ROOT_SRV,
            (Self::Graphics, RootViewKind::Uav) => slot::SET_GRAPHICS_ROOT_UAV,
            (Self::Compute, RootViewKind::Srv) => slot::SET_COMPUTE_ROOT_SRV,
            (Self::Compute, RootViewKind::Uav) => slot::SET_COMPUTE_ROOT_UAV,
        }
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootViewKind {
    Srv = 0,
    Uav = 1,
}

impl RootViewKind {
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Srv),
            1 => Some(Self::Uav),
            _ => None,
        }
    }
}

/// Native recording of the draw, dispatch and binding commands a title context issues.
pub trait Recorder {
    /// # Safety
    /// The recorder's command list is live and owned by the calling thread.
    unsafe fn draw_instanced(
        &self,
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    );

    /// # Safety
    /// The recorder's command list is live and owned by the calling thread.
    unsafe fn draw_indexed_instanced(
        &self,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    );

    /// # Safety
    /// The recorder's command list is live and owned by the calling thread.
    unsafe fn dispatch(&self, x: u32, y: u32, z: u32);

    /// # Safety
    /// The recorder's command list is live and owned by the calling thread.
    unsafe fn dispatch_mesh(&self, x: u32, y: u32, z: u32);

    /// # Safety
    /// The command list is live and the signature and buffers are live title objects or null.
    unsafe fn execute_indirect(
        &self,
        signature: u64,
        max_count: u32,
        arguments: u64,
        arguments_offset: u64,
        count_buffer: u64,
        count_offset: u64,
    );

    /// # Safety
    /// The recorder's command list is live and owned by the calling thread.
    unsafe fn ia_set_primitive_topology(&self, topology: u32);

    /// # Safety
    /// The command list is live and `view` is null or points at one readable view.
    unsafe fn ia_set_index_buffer(&self, view: *const IndexBufferView);

    /// # Safety
    /// The command list is live and `views` points at `count` readable views.
    unsafe fn ia_set_vertex_buffers(
        &self,
        start_slot: u32,
        count: u32,
        views: *const VertexBufferView,
    );

    /// # Safety
    /// The recorder's command list is live and owned by the calling thread.
    unsafe fn om_set_stencil_ref(&self, value: u32);

    /// # Safety
    /// The command list is live and `resource` is a live title object or null.
    unsafe fn rs_set_shading_rate_image(&self, resource: u64);

    /// # Safety
    /// The command list is live and `pipeline` is a live title pipeline state.
    unsafe fn set_pipeline_state(&self, pipeline: u64);

    /// # Safety
    /// The command list is live and `signature` is a live title root signature.
    unsafe fn set_compute_root_signature(&self, signature: u64);

    /// # Safety
    /// The recorder's command list is live, open and owned by the calling thread.
    unsafe fn close(&self) -> i32;

    /// # Safety
    /// The command list is closed and `allocator` is a live allocator no open list records into.
    unsafe fn reset_x(&self, allocator: u64, pipeline: u64, flags: u32) -> i32;

    /// # Safety
    /// The command list is live and `dst` and `src` are live title resources.
    unsafe fn copy_resource_x(&self, dst: u64, src: u64, flags: u32);

    /// # Safety
    /// The command list is live and `groups` points at `count` readable barrier groups.
    unsafe fn barrier_groups(&self, count: u32, groups: *const BarrierGroup);

    /// # Safety
    /// The recorder's command list is live and owned by the calling thread.
    unsafe fn set_root_descriptor_table(&self, stage: RootStage, index: u32, base: u64);

    /// # Safety
    /// The command list is live and `values` points at `count` readable words.
    unsafe fn set_root_constants(
        &self,
        stage: RootStage,
        index: u32,
        count: u32,
        values: *const u32,
        dest_offset: u32,
    );

    /// # Safety
    /// The recorder's command list is live and owned by the calling thread.
    unsafe fn set_root_view(&self, stage: RootStage, kind: RootViewKind, index: u32, address: u64);
}

/// Records on a title command list through that list's own method table.
#[derive(Debug, Clone, Copy)]
pub struct ListRecorder {
    list: *mut c_void,
}

impl ListRecorder {
    /// # Safety
    /// `list` is a live command list object whose first word points at its method table.
    pub const unsafe fn new(list: *mut c_void) -> Self {
        Self { list }
    }

    unsafe fn method<F: Copy>(&self, slot: usize) -> F {
        unsafe { method_at(self.list, slot) }
    }
}

unsafe fn method_at<F: Copy>(object: *mut c_void, slot: usize) -> F {
    const { assert!(size_of::<F>() == size_of::<*const ()>()) };
    unsafe {
        let table = object.cast::<*const *const ()>().read();
        table.byte_add(slot).cast::<F>().read()
    }
}

type Words1 = unsafe extern "system" fn(*mut c_void, u32);
type Words3 = unsafe extern "system" fn(*mut c_void, u32, u32, u32);
type Words4 = unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32);
type DrawIndexed = unsafe extern "system" fn(*mut c_void, u32, u32, u32, i32, u32);
type Indirect = unsafe extern "system" fn(*mut c_void, u64, u32, u64, u64, u64, u64);
type Object1 = unsafe extern "system" fn(*mut c_void, u64);
type RootAddress = unsafe extern "system" fn(*mut c_void, u32, u64);
type RootConstants = unsafe extern "system" fn(*mut c_void, u32, u32, *const u32, u32);
type IndexBuffer = unsafe extern "system" fn(*mut c_void, *const IndexBufferView);
type VertexBuffers = unsafe extern "system" fn(*mut c_void, u32, u32, *const VertexBufferView);
type Close = unsafe extern "system" fn(*mut c_void) -> i32;
type ResetX = unsafe extern "system" fn(*mut c_void, u64, u64, u32) -> i32;
type CopyResourceX = unsafe extern "system" fn(*mut c_void, u64, u64, u32);
type BarrierGroups = unsafe extern "system" fn(*mut c_void, u32, *const BarrierGroup);
type DescriptorHeaps = unsafe extern "system" fn(*mut c_void, u32, *const u64);
type PackedState = unsafe extern "system" fn(*mut c_void, *const u32);
type PipelineSync = unsafe extern "system" fn(*mut c_void, u32, u32, u64, u64);
type QueryMark = unsafe extern "system" fn(*mut c_void, u64, u32, u32);
type ResolveQueryData = unsafe extern "system" fn(*mut c_void, u64, u32, u32, u32, u64, u64);
type WriteValue32 = unsafe extern "system" fn(*mut c_void, u64, u32, u32, u32);
type WriteValue64 = unsafe extern "system" fn(*mut c_void, u64, u64, u32, u32);
type WaitValue64 = unsafe extern "system" fn(*mut c_void, u64, u32, u64, u32);
type GetResourceAllocationInfo =
    unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, *const c_void) -> *mut c_void;
type DeviceConsole190 =
    unsafe extern "system" fn(*mut c_void, *const c_void, u32, *const c_void) -> i32;
type SetFrameIntervalX = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32) -> i32;
type ScheduleFrameEventX =
    unsafe extern "system" fn(*mut c_void, u32, u32, *const c_void, u32) -> i32;
type GetFrameStatisticsX =
    unsafe extern "system" fn(*mut c_void, u64, u32, *mut u32, *mut c_void) -> i32;
type QueueTimestampFrequency = unsafe extern "system" fn(*mut c_void, *mut u64) -> i32;
type ResourceBarrier = unsafe extern "system" fn(*mut c_void, u32, *const c_void);
type CreatePipelineStateX218 =
    unsafe extern "system" fn(*mut c_void, *const c_void, *const c_void, *mut *mut c_void) -> i32;
type WaitFrameEventX =
    unsafe extern "system" fn(*mut c_void, u32, u32, *const c_void, u32, *mut u64) -> i32;
type RegisterAllocator = unsafe extern "system" fn(*mut c_void, usize, *mut c_void);
type CreateAllocator =
    unsafe extern "system" fn(*mut c_void, u32, *const c_void, *mut *mut c_void) -> i32;
type CreateDescribed =
    unsafe extern "system" fn(*mut c_void, *const c_void, *const c_void, *mut *mut c_void) -> i32;
type DescriptorIncrement = unsafe extern "system" fn(*mut c_void, u32) -> u32;
type CreateFence =
    unsafe extern "system" fn(*mut c_void, u64, u32, *const c_void, *mut *mut c_void) -> i32;
type CreateCommitted = unsafe extern "system" fn(
    *mut c_void,
    *const c_void,
    u32,
    *const c_void,
    u32,
    *const c_void,
    *const c_void,
    *mut *mut c_void,
) -> i32;
type DescribedView = unsafe extern "system" fn(*mut c_void, *const c_void, u64);
type ResourceView = unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, u64);
type CountedResourceView =
    unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, *const c_void, u64);
type CopyDescriptors = unsafe extern "system" fn(*mut c_void, u32, u64, u64, u32);
type PlacedView = unsafe extern "system" fn(*mut c_void, *const c_void, *const c_void, u64);
type CreatePlaced = unsafe extern "system" fn(
    *mut c_void,
    u64,
    *const c_void,
    u32,
    *const c_void,
    *const c_void,
    *mut *mut c_void,
) -> i32;
type HeapStart = unsafe extern "system" fn(*mut c_void) -> u64;
type Release = unsafe extern "system" fn(*mut c_void) -> u32;

impl Recorder for ListRecorder {
    unsafe fn draw_instanced(
        &self,
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    ) {
        unsafe {
            self.method::<Words4>(slot::DRAW_INSTANCED)(
                self.list,
                vertex_count,
                instance_count,
                start_vertex,
                start_instance,
            );
        }
    }

    unsafe fn draw_indexed_instanced(
        &self,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    ) {
        unsafe {
            self.method::<DrawIndexed>(slot::DRAW_INDEXED_INSTANCED)(
                self.list,
                index_count,
                instance_count,
                start_index,
                base_vertex,
                start_instance,
            );
        }
    }

    unsafe fn dispatch(&self, x: u32, y: u32, z: u32) {
        unsafe { self.method::<Words3>(slot::DISPATCH)(self.list, x, y, z) }
    }

    unsafe fn dispatch_mesh(&self, x: u32, y: u32, z: u32) {
        unsafe { self.method::<Words3>(slot::DISPATCH_MESH)(self.list, x, y, z) }
    }

    unsafe fn execute_indirect(
        &self,
        signature: u64,
        max_count: u32,
        arguments: u64,
        arguments_offset: u64,
        count_buffer: u64,
        count_offset: u64,
    ) {
        unsafe {
            self.method::<Indirect>(slot::EXECUTE_INDIRECT)(
                self.list,
                signature,
                max_count,
                arguments,
                arguments_offset,
                count_buffer,
                count_offset,
            );
        }
    }

    unsafe fn ia_set_primitive_topology(&self, topology: u32) {
        unsafe { self.method::<Words1>(slot::IA_SET_PRIMITIVE_TOPOLOGY)(self.list, topology) }
    }

    unsafe fn ia_set_index_buffer(&self, view: *const IndexBufferView) {
        unsafe { self.method::<IndexBuffer>(slot::IA_SET_INDEX_BUFFER)(self.list, view) }
    }

    unsafe fn ia_set_vertex_buffers(
        &self,
        start_slot: u32,
        count: u32,
        views: *const VertexBufferView,
    ) {
        unsafe {
            self.method::<VertexBuffers>(slot::IA_SET_VERTEX_BUFFERS)(
                self.list, start_slot, count, views,
            );
        }
    }

    unsafe fn om_set_stencil_ref(&self, value: u32) {
        unsafe { self.method::<Words1>(slot::OM_SET_STENCIL_REF)(self.list, value) }
    }

    unsafe fn rs_set_shading_rate_image(&self, resource: u64) {
        unsafe { self.method::<Object1>(slot::RS_SET_SHADING_RATE_IMAGE)(self.list, resource) }
    }

    unsafe fn set_pipeline_state(&self, pipeline: u64) {
        unsafe { self.method::<Object1>(slot::SET_PIPELINE_STATE)(self.list, pipeline) }
    }

    unsafe fn set_compute_root_signature(&self, signature: u64) {
        unsafe { self.method::<Object1>(slot::SET_COMPUTE_ROOT_SIGNATURE)(self.list, signature) }
    }

    unsafe fn close(&self) -> i32 {
        unsafe { self.method::<Close>(slot::CLOSE)(self.list) }
    }

    unsafe fn reset_x(&self, allocator: u64, pipeline: u64, flags: u32) -> i32 {
        unsafe { self.method::<ResetX>(slot::RESET_X)(self.list, allocator, pipeline, flags) }
    }

    unsafe fn copy_resource_x(&self, dst: u64, src: u64, flags: u32) {
        unsafe { self.method::<CopyResourceX>(slot::COPY_RESOURCE_X)(self.list, dst, src, flags) }
    }

    unsafe fn barrier_groups(&self, count: u32, groups: *const BarrierGroup) {
        unsafe { self.method::<BarrierGroups>(slot::BARRIER_GROUPS)(self.list, count, groups) }
    }

    unsafe fn set_root_descriptor_table(&self, stage: RootStage, index: u32, base: u64) {
        unsafe { self.method::<RootAddress>(stage.table_slot())(self.list, index, base) }
    }

    unsafe fn set_root_constants(
        &self,
        stage: RootStage,
        index: u32,
        count: u32,
        values: *const u32,
        dest_offset: u32,
    ) {
        unsafe {
            self.method::<RootConstants>(stage.constants_slot())(
                self.list,
                index,
                count,
                values,
                dest_offset,
            );
        }
    }

    unsafe fn set_root_view(&self, stage: RootStage, kind: RootViewKind, index: u32, address: u64) {
        unsafe { self.method::<RootAddress>(stage.view_slot(kind))(self.list, index, address) }
    }
}

/// # Safety
/// `list` is a live command list object owned by the calling thread.
pub unsafe extern "system" fn draw_instanced(
    list: *mut c_void,
    vertex_count: u32,
    instance_count: u32,
    start_vertex: u32,
    start_instance: u32,
) {
    if list.is_null() {
        return;
    }
    unsafe {
        ListRecorder::new(list).draw_instanced(
            vertex_count,
            instance_count,
            start_vertex,
            start_instance,
        );
    }
}

/// # Safety
/// `list` is a live command list object owned by the calling thread.
pub unsafe extern "system" fn draw_indexed_instanced(
    list: *mut c_void,
    index_count: u32,
    instance_count: u32,
    start_index: u32,
    base_vertex: i32,
    start_instance: u32,
) {
    if list.is_null() {
        return;
    }
    unsafe {
        ListRecorder::new(list).draw_indexed_instanced(
            index_count,
            instance_count,
            start_index,
            base_vertex,
            start_instance,
        );
    }
}

/// # Safety
/// `list` is a live command list object owned by the calling thread.
pub unsafe extern "system" fn dispatch(list: *mut c_void, x: u32, y: u32, z: u32) {
    if list.is_null() {
        return;
    }
    unsafe { ListRecorder::new(list).dispatch(x, y, z) }
}

/// # Safety
/// `list` is a live command list object owned by the calling thread.
pub unsafe extern "system" fn dispatch_mesh(list: *mut c_void, x: u32, y: u32, z: u32) {
    if list.is_null() {
        return;
    }
    unsafe { ListRecorder::new(list).dispatch_mesh(x, y, z) }
}

/// # Safety
/// `list` is a live command list object and the signature and buffers are live or null.
pub unsafe extern "system" fn execute_indirect(
    list: *mut c_void,
    signature: u64,
    max_count: u32,
    arguments: u64,
    arguments_offset: u64,
    count_buffer: u64,
    count_offset: u64,
) {
    if list.is_null() {
        return;
    }
    unsafe {
        ListRecorder::new(list).execute_indirect(
            signature,
            max_count,
            arguments,
            arguments_offset,
            count_buffer,
            count_offset,
        );
    }
}

/// # Safety
/// `list` is a live command list object owned by the calling thread.
pub unsafe extern "system" fn ia_set_primitive_topology(list: *mut c_void, topology: u32) {
    if list.is_null() {
        return;
    }
    unsafe { ListRecorder::new(list).ia_set_primitive_topology(topology) }
}

/// # Safety
/// `list` is a live command list object and `view` is null or one readable view.
pub unsafe extern "system" fn ia_set_index_buffer(list: *mut c_void, view: *const IndexBufferView) {
    if list.is_null() {
        return;
    }
    unsafe { ListRecorder::new(list).ia_set_index_buffer(view) }
}

/// # Safety
/// `list` is a live command list object and `views` points at `count` readable views.
pub unsafe extern "system" fn ia_set_vertex_buffers(
    list: *mut c_void,
    start_slot: u32,
    count: u32,
    views: *const VertexBufferView,
) {
    if list.is_null() {
        return;
    }
    unsafe { ListRecorder::new(list).ia_set_vertex_buffers(start_slot, count, views) }
}

/// # Safety
/// `list` is a live command list object owned by the calling thread.
pub unsafe extern "system" fn om_set_stencil_ref(list: *mut c_void, value: u32) {
    if list.is_null() {
        return;
    }
    unsafe { ListRecorder::new(list).om_set_stencil_ref(value) }
}

/// # Safety
/// `list` is a live command list object and `resource` is a live title object or null.
pub unsafe extern "system" fn rs_set_shading_rate_image(list: *mut c_void, resource: u64) {
    if list.is_null() {
        return;
    }
    unsafe { ListRecorder::new(list).rs_set_shading_rate_image(resource) }
}

/// # Safety
/// `list` is a live command list object and `pipeline` is a live title pipeline state.
pub unsafe extern "system" fn set_pipeline_state(list: *mut c_void, pipeline: u64) {
    if list.is_null() {
        return;
    }
    unsafe { ListRecorder::new(list).set_pipeline_state(pipeline) }
}

/// # Safety
/// `list` is a live command list object and `signature` is a live title root signature.
pub unsafe extern "system" fn set_compute_root_signature(list: *mut c_void, signature: u64) {
    if list.is_null() {
        return;
    }
    unsafe { ListRecorder::new(list).set_compute_root_signature(signature) }
}

/// # Safety
/// `list` is null or a live, open command list object owned by the calling thread.
pub unsafe extern "system" fn close(list: *mut c_void) -> i32 {
    if list.is_null() {
        return E_POINTER;
    }
    unsafe { ListRecorder::new(list).close() }
}

/// # Safety
/// `list` is null or a closed command list object and `allocator` is a live allocator.
pub unsafe extern "system" fn reset_x(
    list: *mut c_void,
    allocator: u64,
    pipeline: u64,
    flags: u32,
) -> i32 {
    if list.is_null() {
        return E_POINTER;
    }
    unsafe { ListRecorder::new(list).reset_x(allocator, pipeline, flags) }
}

/// # Safety
/// `list` is a live command list object and `dst` and `src` are live title resources.
pub unsafe extern "system" fn copy_resource_x(list: *mut c_void, dst: u64, src: u64, flags: u32) {
    if list.is_null() {
        return;
    }
    unsafe { ListRecorder::new(list).copy_resource_x(dst, src, flags) }
}

/// # Safety
/// `list` is a live command list object and `groups` points at `count` readable barrier groups.
pub unsafe extern "system" fn barrier_groups(
    list: *mut c_void,
    count: u32,
    groups: *const BarrierGroup,
) {
    if list.is_null() {
        return;
    }
    unsafe { ListRecorder::new(list).barrier_groups(count, groups) }
}

/// # Safety
/// `list` is a live command list object owned by the calling thread.
pub unsafe extern "system" fn set_root_descriptor_table(
    list: *mut c_void,
    stage: u32,
    index: u32,
    base: u64,
) {
    if list.is_null() {
        return;
    }
    let Some(stage) = RootStage::from_raw(stage) else { return };
    unsafe { ListRecorder::new(list).set_root_descriptor_table(stage, index, base) }
}

/// # Safety
/// `list` is a live command list object and `values` points at `count` readable words.
pub unsafe extern "system" fn set_root_constants(
    list: *mut c_void,
    stage: u32,
    index: u32,
    count: u32,
    values: *const u32,
    dest_offset: u32,
) {
    if list.is_null() {
        return;
    }
    let Some(stage) = RootStage::from_raw(stage) else { return };
    unsafe { ListRecorder::new(list).set_root_constants(stage, index, count, values, dest_offset) }
}

/// # Safety
/// `list` is a live command list object owned by the calling thread.
pub unsafe extern "system" fn set_root_view(
    list: *mut c_void,
    stage: u32,
    kind: u32,
    index: u32,
    address: u64,
) {
    if list.is_null() {
        return;
    }
    let (Some(stage), Some(kind)) = (RootStage::from_raw(stage), RootViewKind::from_raw(kind))
    else {
        return;
    };
    unsafe { ListRecorder::new(list).set_root_view(stage, kind, index, address) }
}

/// # Safety
/// `list` is null or a live, open command list object and `heaps` points at `count` heap pointers.
pub unsafe extern "system" fn set_descriptor_heaps(
    list: *mut c_void,
    count: u32,
    heaps: *const u64,
) {
    if list.is_null() {
        return;
    }
    unsafe { method_at::<DescriptorHeaps>(list, slot::SET_DESCRIPTOR_HEAPS)(list, count, heaps) }
}

/// # Safety
/// `list` is null or a live, open command list object and `words` points at the two state words.
pub unsafe extern "system" fn set_packed_state(list: *mut c_void, words: *const u32) {
    if list.is_null() {
        return;
    }
    unsafe { method_at::<PackedState>(list, slot::SET_PACKED_STATE)(list, words) }
}

/// # Safety
/// `list` is null or a live, open command list object owned by the calling thread.
pub unsafe extern "system" fn pipeline_sync(
    list: *mut c_void,
    action: u32,
    scope: u32,
    object: u64,
    mask: u64,
) {
    if list.is_null() {
        return;
    }
    unsafe {
        method_at::<PipelineSync>(list, slot::PIPELINE_SYNC)(list, action, scope, object, mask);
    }
}

/// # Safety
/// `list` is null or a live, open command list object owned by the calling thread.
pub unsafe extern "system" fn begin_query(list: *mut c_void, heap: u64, kind: u32, index: u32) {
    if list.is_null() {
        return;
    }
    unsafe { method_at::<QueryMark>(list, slot::BEGIN_QUERY)(list, heap, kind, index) }
}

/// # Safety
/// `list` is null or a live, open command list object owned by the calling thread.
pub unsafe extern "system" fn end_query(list: *mut c_void, heap: u64, kind: u32, index: u32) {
    if list.is_null() {
        return;
    }
    unsafe { method_at::<QueryMark>(list, slot::END_QUERY)(list, heap, kind, index) }
}

/// # Safety
/// `list` is null or a live, open command list object owned by the calling thread.
pub unsafe extern "system" fn resolve_query_data(
    list: *mut c_void,
    heap: u64,
    kind: u32,
    start: u32,
    count: u32,
    dst_buffer: u64,
    dst_offset: u64,
) {
    if list.is_null() {
        return;
    }
    unsafe {
        method_at::<ResolveQueryData>(list, slot::RESOLVE_QUERY_DATA)(
            list, heap, kind, start, count, dst_buffer, dst_offset,
        );
    }
}

/// # Safety
/// `list` is null or a live, open command list object owned by the calling thread.
pub unsafe extern "system" fn write_value32(
    list: *mut c_void,
    address: u64,
    value: u32,
    flags: u32,
    extra: u32,
) {
    if list.is_null() {
        return;
    }
    unsafe { method_at::<WriteValue32>(list, slot::WRITE_VALUE32)(list, address, value, flags, extra) }
}

/// # Safety
/// `list` is null or a live, open command list object owned by the calling thread.
pub unsafe extern "system" fn write_value64(
    list: *mut c_void,
    address: u64,
    value: u64,
    flags: u32,
    extra: u32,
) {
    if list.is_null() {
        return;
    }
    unsafe { method_at::<WriteValue64>(list, slot::WRITE_VALUE64)(list, address, value, flags, extra) }
}

/// # Safety
/// `list` is null or a live, open command list object owned by the calling thread.
pub unsafe extern "system" fn wait_value64(
    list: *mut c_void,
    address: u64,
    op: u32,
    value: u64,
    flags: u32,
) {
    if list.is_null() {
        return;
    }
    unsafe { method_at::<WaitValue64>(list, slot::WAIT_VALUE64)(list, address, op, value, flags) }
}

/// # Safety
/// `list` is null or a live, open command list object owned by the calling thread, and
/// `barriers` points to `count` valid legacy `D3D12_RESOURCE_BARRIER` descriptors.
pub unsafe extern "system" fn resource_barrier(
    list: *mut c_void,
    count: u32,
    barriers: *const c_void,
) {
    if list.is_null() {
        return;
    }
    unsafe { method_at::<ResourceBarrier>(list, slot::RESOURCE_BARRIER)(list, count, barriers) }
}

/// # Safety
/// `device` is null or a live device object, `out` is a valid writable 16-byte
/// `D3D12_RESOURCE_ALLOCATION_INFO`, and `descs` points to `count` valid resource descriptors.
pub unsafe extern "system" fn get_resource_allocation_info(
    out: *mut c_void,
    device: *mut c_void,
    visible_mask: u32,
    count: u32,
    descs: *const c_void,
) -> *mut c_void {
    if device.is_null() {
        return out;
    }
    unsafe {
        method_at::<GetResourceAllocationInfo>(device, device_slot::GET_RESOURCE_ALLOCATION_INFO)(
            out,
            device,
            visible_mask,
            count,
            descs,
        )
    }
}

/// # Safety
/// `device` is null or a live device object, `desc` and `iid` are valid pointers, and `out` is
/// writable.
pub unsafe extern "system" fn create_pipeline_state_x_218(
    device: *mut c_void,
    desc: *const c_void,
    iid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if device.is_null() {
        return E_POINTER;
    }
    unsafe {
        method_at::<CreatePipelineStateX218>(device, device_slot::CREATE_PIPELINE_STATE_X_218)(
            device, desc, iid, out,
        )
    }
}

/// # Safety
/// `device` is null or a live device object, `list` is null or a valid list pointer, and `token`
/// is a valid writable `u64` out pointer.
pub unsafe extern "system" fn wait_frame_event_x(
    device: *mut c_void,
    kind: u32,
    timeout_ms: u32,
    list: *const c_void,
    flags: u32,
    token: *mut u64,
) -> i32 {
    if device.is_null() {
        return E_POINTER;
    }
    unsafe {
        method_at::<WaitFrameEventX>(device, device_slot::WAIT_FRAME_EVENT_X)(
            device, kind, timeout_ms, list, flags, token,
        )
    }
}

/// # Safety
/// `allocator` is null or a live command allocator and `callback` is the title entry it calls
/// with `owner`.
pub unsafe extern "system" fn register_allocator(
    allocator: *mut c_void,
    callback: usize,
    owner: *mut c_void,
) {
    if allocator.is_null() {
        return;
    }
    unsafe {
        method_at::<RegisterAllocator>(allocator, allocator_slot::REGISTER)(
            allocator, callback, owner,
        );
    }
}

/// # Safety
/// `device` is null or the live title device, `iid` names the allocator interface and `out` is
/// writable.
pub unsafe extern "system" fn create_command_allocator(
    device: *mut c_void,
    kind: u32,
    iid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if device.is_null() {
        return E_POINTER;
    }
    unsafe {
        method_at::<CreateAllocator>(device, device_slot::CREATE_COMMAND_ALLOCATOR)(
            device, kind, iid, out,
        )
    }
}

/// # Safety
/// `device` is null or the live title device, `desc` is a readable heap description and `out` is
/// writable.
pub unsafe extern "system" fn create_descriptor_heap(
    device: *mut c_void,
    desc: *const c_void,
    iid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if device.is_null() {
        return E_POINTER;
    }
    unsafe {
        method_at::<CreateDescribed>(device, device_slot::CREATE_DESCRIPTOR_HEAP)(
            device, desc, iid, out,
        )
    }
}

/// # Safety
/// `device` is null or the live title device.
pub unsafe extern "system" fn descriptor_increment(device: *mut c_void, kind: u32) -> u32 {
    if device.is_null() {
        return 0;
    }
    unsafe {
        method_at::<DescriptorIncrement>(device, device_slot::DESCRIPTOR_INCREMENT)(device, kind)
    }
}

/// # Safety
/// `device` is null or the live title device, `iid` names the fence interface and `out` is
/// writable.
pub unsafe extern "system" fn create_fence(
    device: *mut c_void,
    initial: u64,
    flags: u32,
    iid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if device.is_null() {
        return E_POINTER;
    }
    unsafe {
        method_at::<CreateFence>(device, device_slot::CREATE_FENCE)(
            device, initial, flags, iid, out,
        )
    }
}

/// # Safety
/// `device` is null or the live title device, `desc` is a readable query heap description and
/// `out` is writable.
pub unsafe extern "system" fn create_query_heap(
    device: *mut c_void,
    desc: *const c_void,
    iid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if device.is_null() {
        return E_POINTER;
    }
    unsafe {
        method_at::<CreateDescribed>(device, device_slot::CREATE_QUERY_HEAP)(device, desc, iid, out)
    }
}

/// # Safety
/// `device` is null or the live title device, `properties` and `desc` are readable, `clear` is
/// null or readable and `out` is writable.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "system" fn create_committed_resource(
    device: *mut c_void,
    properties: *const c_void,
    heap_flags: u32,
    desc: *const c_void,
    state: u32,
    clear: *const c_void,
    iid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if device.is_null() {
        return E_POINTER;
    }
    unsafe {
        method_at::<CreateCommitted>(device, device_slot::CREATE_COMMITTED_RESOURCE)(
            device, properties, heap_flags, desc, state, clear, iid, out,
        )
    }
}

/// # Safety
/// `device` is null or the live title device, `desc` is a readable constant-buffer view
/// description and `handle` is a descriptor of its heap.
pub unsafe extern "system" fn create_constant_buffer_view(
    device: *mut c_void,
    desc: *const c_void,
    handle: u64,
) {
    if device.is_null() {
        return;
    }
    unsafe {
        method_at::<DescribedView>(device, device_slot::CREATE_CONSTANT_BUFFER_VIEW)(
            device, desc, handle,
        );
    }
}

/// # Safety
/// `device` is null or the live title device, `resource` is null or a live resource, `desc` is
/// null or a readable view description and `handle` is a descriptor of its heap.
pub unsafe extern "system" fn create_shader_resource_view(
    device: *mut c_void,
    resource: *mut c_void,
    desc: *const c_void,
    handle: u64,
) {
    if device.is_null() {
        return;
    }
    unsafe {
        method_at::<ResourceView>(device, device_slot::CREATE_SHADER_RESOURCE_VIEW)(
            device, resource, desc, handle,
        );
    }
}

/// # Safety
/// `device` is null or the live title device, `resource` and `counter` are null or live
/// resources, `desc` is null or a readable view description and `handle` is a descriptor of its
/// heap.
pub unsafe extern "system" fn create_unordered_access_view(
    device: *mut c_void,
    resource: *mut c_void,
    counter: *mut c_void,
    desc: *const c_void,
    handle: u64,
) {
    if device.is_null() {
        return;
    }
    unsafe {
        method_at::<CountedResourceView>(device, device_slot::CREATE_UNORDERED_ACCESS_VIEW)(
            device, resource, counter, desc, handle,
        );
    }
}

/// # Safety
/// `device` is null or the live title device, `resource` is null or a live resource, `desc` is
/// null or a readable view description and `handle` is a descriptor of its heap.
pub unsafe extern "system" fn create_render_target_view(
    device: *mut c_void,
    resource: *mut c_void,
    desc: *const c_void,
    handle: u64,
) {
    if device.is_null() {
        return;
    }
    unsafe {
        method_at::<ResourceView>(device, device_slot::CREATE_RENDER_TARGET_VIEW)(
            device, resource, desc, handle,
        );
    }
}

/// # Safety
/// `device` is null or the live title device, `resource` is null or a live resource, `desc` is
/// null or a readable view description and `handle` is a descriptor of its heap.
pub unsafe extern "system" fn create_depth_stencil_view(
    device: *mut c_void,
    resource: *mut c_void,
    desc: *const c_void,
    handle: u64,
) {
    if device.is_null() {
        return;
    }
    unsafe {
        method_at::<ResourceView>(device, device_slot::CREATE_DEPTH_STENCIL_VIEW)(
            device, resource, desc, handle,
        );
    }
}

/// # Safety
/// `device` is null or the live title device and `to` and `from` each start `count` descriptors
/// of heaps of `kind`.
pub unsafe extern "system" fn copy_descriptors_simple(
    device: *mut c_void,
    count: u32,
    to: u64,
    from: u64,
    kind: u32,
) {
    if device.is_null() {
        return;
    }
    unsafe {
        method_at::<CopyDescriptors>(device, device_slot::COPY_DESCRIPTORS_SIMPLE)(
            device, count, to, from, kind,
        );
    }
}

/// # Safety
/// `device` is null or the live title device, `desc` is a readable sampler description and
/// `handle` is a descriptor of its heap.
pub unsafe extern "system" fn create_sampler(
    device: *mut c_void,
    desc: *const c_void,
    handle: u64,
) {
    if device.is_null() {
        return;
    }
    unsafe {
        method_at::<DescribedView>(device, device_slot::CREATE_SAMPLER)(device, desc, handle);
    }
}

/// # Safety
/// `device` is null or the live title device, `resource` and `view` are readable descriptions of
/// a placed buffer and its shader view and `handle` is a descriptor of its heap.
pub unsafe extern "system" fn create_placed_shader_resource_view(
    device: *mut c_void,
    resource: *const c_void,
    view: *const c_void,
    handle: u64,
) {
    if device.is_null() {
        return;
    }
    unsafe {
        method_at::<PlacedView>(device, device_slot::CREATE_PLACED_SHADER_RESOURCE_VIEW)(
            device, resource, view, handle,
        );
    }
}

/// # Safety
/// `device` is null or the live title device, `resource` and `view` are readable descriptions of
/// a placed buffer and its unordered view and `handle` is a descriptor of its heap.
pub unsafe extern "system" fn create_placed_unordered_access_view(
    device: *mut c_void,
    resource: *const c_void,
    view: *const c_void,
    handle: u64,
) {
    if device.is_null() {
        return;
    }
    unsafe {
        method_at::<PlacedView>(device, device_slot::CREATE_PLACED_UNORDERED_ACCESS_VIEW)(
            device, resource, view, handle,
        );
    }
}

/// # Safety
/// `device` is null or the live title device, `address` is title memory the resource may be
/// placed at, `desc` is readable, `clear` is null or readable and `out` is writable.
pub unsafe extern "system" fn create_placed_resource(
    device: *mut c_void,
    address: u64,
    desc: *const c_void,
    state: u32,
    clear: *const c_void,
    iid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if device.is_null() {
        return E_POINTER;
    }
    unsafe {
        method_at::<CreatePlaced>(device, device_slot::CREATE_PLACED_RESOURCE)(
            device, address, desc, state, clear, iid, out,
        )
    }
}

/// # Safety
/// `heap` is null or a live descriptor heap.
pub unsafe extern "system" fn heap_cpu_start(heap: *mut c_void) -> u64 {
    if heap.is_null() {
        return 0;
    }
    unsafe { method_at::<HeapStart>(heap, heap_slot::CPU_START)(heap) }
}

/// # Safety
/// `heap` is null or a live shader-visible descriptor heap.
pub unsafe extern "system" fn heap_gpu_start(heap: *mut c_void) -> u64 {
    if heap.is_null() {
        return 0;
    }
    unsafe { method_at::<HeapStart>(heap, heap_slot::GPU_START)(heap) }
}

/// # Safety
/// `object` is null or a live object the caller holds a reference to.
pub unsafe extern "system" fn release(object: *mut c_void) -> u32 {
    if object.is_null() {
        return 0;
    }
    unsafe { method_at::<Release>(object, object_slot::RELEASE)(object) }
}

pub unsafe extern "system" fn pipeline_sync_wait_u32(list: *mut c_void, mode: u32) {
    if list.is_null() {
        return;
    }
    unsafe { method_at::<Words1>(list, slot::PIPELINE_SYNC_WAIT)(list, mode) }
}

pub unsafe extern "system" fn device_console_190(
    device: *mut c_void,
    callback: *const c_void,
    flags: u32,
    aux: *const c_void,
) -> i32 {
    if device.is_null() {
        return E_POINTER;
    }
    unsafe {
        method_at::<DeviceConsole190>(device, device_slot::CONSOLE_190)(
            device, callback, flags, aux,
        )
    }
}

pub unsafe extern "system" fn set_frame_interval_x(
    device: *mut c_void,
    output: *mut c_void,
    length: u32,
    period: u32,
    flags: u32,
) -> i32 {
    if device.is_null() {
        return E_POINTER;
    }
    unsafe {
        method_at::<SetFrameIntervalX>(device, device_slot::SET_FRAME_INTERVAL_X)(
            device, output, length, period, flags,
        )
    }
}

pub unsafe extern "system" fn schedule_frame_event_x(
    device: *mut c_void,
    kind: u32,
    offset: u32,
    list: *const c_void,
    flags: u32,
) -> i32 {
    if device.is_null() {
        return E_POINTER;
    }
    unsafe {
        method_at::<ScheduleFrameEventX>(device, device_slot::SCHEDULE_FRAME_EVENT_X)(
            device, kind, offset, list, flags,
        )
    }
}

pub unsafe extern "system" fn get_frame_statistics_x(
    device: *mut c_void,
    token: u64,
    kinds: u32,
    count: *mut u32,
    out: *mut c_void,
) -> i32 {
    if device.is_null() {
        return E_POINTER;
    }
    unsafe {
        method_at::<GetFrameStatisticsX>(device, device_slot::GET_FRAME_STATISTICS_X)(
            device, token, kinds, count, out,
        )
    }
}

pub unsafe extern "system" fn queue_get_timestamp_frequency(
    queue: *mut c_void,
    out: *mut u64,
) -> i32 {
    if queue.is_null() {
        return E_POINTER;
    }
    unsafe {
        method_at::<QueueTimestampFrequency>(queue, queue_slot::GET_TIMESTAMP_FREQUENCY)(queue, out)
    }
}

/// The title created texture `resource` with initial data already in its memory.
///
/// # Safety
/// `resource` is null or a live object of the layer.
pub unsafe extern "system" fn texture_contents_created(resource: *mut c_void) {
    let resource = resource.cast_const().cast();
    if crate::resource::is_resource(resource) {
        crate::texevents::created_with_contents(resource);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    const SLOTS: usize = 160;
    const STRAY: usize = usize::MAX;

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Call {
        slot: usize,
        args: Vec<u64>,
    }

    fn call(slot: usize, args: &[u64]) -> Call {
        Call { slot, args: args.to_vec() }
    }

    #[repr(C)]
    struct FakeList {
        functions: *const *const (),
        table: Box<[*const (); SLOTS]>,
        calls: RefCell<Vec<Call>>,
    }

    impl FakeList {
        fn new() -> Box<Self> {
            let mut table = Box::new([stray as *const (); SLOTS]);
            let mut set = |slot: usize, method: *const ()| table[slot / 8] = method;
            set(slot::DRAW_INSTANCED, words4::<{ slot::DRAW_INSTANCED }> as *const ());
            set(
                slot::DRAW_INDEXED_INSTANCED,
                draw_indexed::<{ slot::DRAW_INDEXED_INSTANCED }> as *const (),
            );
            set(slot::DISPATCH, words3::<{ slot::DISPATCH }> as *const ());
            set(slot::DISPATCH_MESH, words3::<{ slot::DISPATCH_MESH }> as *const ());
            set(slot::EXECUTE_INDIRECT, indirect::<{ slot::EXECUTE_INDIRECT }> as *const ());
            set(
                slot::IA_SET_PRIMITIVE_TOPOLOGY,
                words1::<{ slot::IA_SET_PRIMITIVE_TOPOLOGY }> as *const (),
            );
            set(slot::OM_SET_STENCIL_REF, words1::<{ slot::OM_SET_STENCIL_REF }> as *const ());
            set(slot::IA_SET_INDEX_BUFFER, index_buffer::<{ slot::IA_SET_INDEX_BUFFER }> as *const ());
            set(
                slot::IA_SET_VERTEX_BUFFERS,
                vertex_buffers::<{ slot::IA_SET_VERTEX_BUFFERS }> as *const (),
            );
            set(
                slot::RS_SET_SHADING_RATE_IMAGE,
                object1::<{ slot::RS_SET_SHADING_RATE_IMAGE }> as *const (),
            );
            set(slot::SET_PIPELINE_STATE, object1::<{ slot::SET_PIPELINE_STATE }> as *const ());
            set(
                slot::SET_COMPUTE_ROOT_SIGNATURE,
                object1::<{ slot::SET_COMPUTE_ROOT_SIGNATURE }> as *const (),
            );
            set(slot::CLOSE, closes as *const ());
            set(slot::RESET_X, resets as *const ());
            set(slot::COPY_RESOURCE_X, copies as *const ());
            set(slot::BARRIER_GROUPS, barriers as *const ());
            set(slot::SET_DESCRIPTOR_HEAPS, descriptor_heaps as *const ());
            set(slot::SET_PACKED_STATE, packed_state as *const ());
            set(slot::PIPELINE_SYNC, pipeline_syncs as *const ());
            set(slot::BEGIN_QUERY, begin_queries as *const ());
            set(slot::END_QUERY, end_queries as *const ());
            set(slot::RESOLVE_QUERY_DATA, resolve_queries as *const ());
            set(slot::WRITE_VALUE32, write_values32 as *const ());
            set(slot::WRITE_VALUE64, write_values64 as *const ());
            set(slot::WAIT_VALUE64, wait_values64 as *const ());
            set(slot::RESOURCE_BARRIER, resource_barriers as *const ());
            set(
                slot::SET_COMPUTE_ROOT_DESCRIPTOR_TABLE,
                root_address::<{ slot::SET_COMPUTE_ROOT_DESCRIPTOR_TABLE }> as *const (),
            );
            set(
                slot::SET_GRAPHICS_ROOT_DESCRIPTOR_TABLE,
                root_address::<{ slot::SET_GRAPHICS_ROOT_DESCRIPTOR_TABLE }> as *const (),
            );
            set(
                slot::SET_COMPUTE_ROOT_CONSTANTS,
                root_constants::<{ slot::SET_COMPUTE_ROOT_CONSTANTS }> as *const (),
            );
            set(
                slot::SET_GRAPHICS_ROOT_CONSTANTS,
                root_constants::<{ slot::SET_GRAPHICS_ROOT_CONSTANTS }> as *const (),
            );
            set(
                slot::SET_COMPUTE_ROOT_SRV,
                root_address::<{ slot::SET_COMPUTE_ROOT_SRV }> as *const (),
            );
            set(
                slot::SET_GRAPHICS_ROOT_SRV,
                root_address::<{ slot::SET_GRAPHICS_ROOT_SRV }> as *const (),
            );
            set(
                slot::SET_COMPUTE_ROOT_UAV,
                root_address::<{ slot::SET_COMPUTE_ROOT_UAV }> as *const (),
            );
            set(
                slot::SET_GRAPHICS_ROOT_UAV,
                root_address::<{ slot::SET_GRAPHICS_ROOT_UAV }> as *const (),
            );
            let functions = table.as_ptr();
            Box::new(Self { functions, table, calls: RefCell::new(Vec::new()) })
        }

        fn of(methods: &[(usize, *const ())]) -> Box<Self> {
            let mut table = Box::new([stray as *const (); SLOTS]);
            for &(slot, method) in methods {
                table[slot / 8] = method;
            }
            let functions = table.as_ptr();
            Box::new(Self { functions, table, calls: RefCell::new(Vec::new()) })
        }

        fn device() -> Box<Self> {
            Self::of(&[
                (device_slot::CREATE_COMMAND_ALLOCATOR, creates_allocator as *const ()),
                (
                    device_slot::CREATE_DESCRIPTOR_HEAP,
                    creates_described::<{ device_slot::CREATE_DESCRIPTOR_HEAP }> as *const (),
                ),
                (device_slot::DESCRIPTOR_INCREMENT, increments as *const ()),
                (device_slot::CREATE_COMMITTED_RESOURCE, creates_committed as *const ()),
                (device_slot::CREATE_FENCE, creates_fence as *const ()),
                (
                    device_slot::CREATE_QUERY_HEAP,
                    creates_described::<{ device_slot::CREATE_QUERY_HEAP }> as *const (),
                ),
                (
                    device_slot::CREATE_CONSTANT_BUFFER_VIEW,
                    described_view::<{ device_slot::CREATE_CONSTANT_BUFFER_VIEW }> as *const (),
                ),
                (
                    device_slot::CREATE_SHADER_RESOURCE_VIEW,
                    resource_view::<{ device_slot::CREATE_SHADER_RESOURCE_VIEW }> as *const (),
                ),
                (device_slot::CREATE_UNORDERED_ACCESS_VIEW, counted_resource_view as *const ()),
                (
                    device_slot::CREATE_RENDER_TARGET_VIEW,
                    resource_view::<{ device_slot::CREATE_RENDER_TARGET_VIEW }> as *const (),
                ),
                (
                    device_slot::CREATE_DEPTH_STENCIL_VIEW,
                    resource_view::<{ device_slot::CREATE_DEPTH_STENCIL_VIEW }> as *const (),
                ),
                (device_slot::COPY_DESCRIPTORS_SIMPLE, copies_descriptors as *const ()),
                (device_slot::GET_RESOURCE_ALLOCATION_INFO, gets_allocation_info as *const ()),
                (device_slot::CREATE_PIPELINE_STATE_X_218, creates_pipeline_x_218 as *const ()),
                (device_slot::WAIT_FRAME_EVENT_X, waits_frame_event_x as *const ()),
                (
                    device_slot::CREATE_SAMPLER,
                    described_view::<{ device_slot::CREATE_SAMPLER }> as *const (),
                ),
                (
                    device_slot::CREATE_PLACED_SHADER_RESOURCE_VIEW,
                    placed_view::<{ device_slot::CREATE_PLACED_SHADER_RESOURCE_VIEW }>
                        as *const (),
                ),
                (
                    device_slot::CREATE_PLACED_UNORDERED_ACCESS_VIEW,
                    placed_view::<{ device_slot::CREATE_PLACED_UNORDERED_ACCESS_VIEW }>
                        as *const (),
                ),
                (device_slot::CREATE_PLACED_RESOURCE, creates_placed as *const ()),
            ])
        }

        fn heap() -> Box<Self> {
            Self::of(&[
                (object_slot::RELEASE, releases as *const ()),
                (heap_slot::CPU_START, heap_start::<{ heap_slot::CPU_START }> as *const ()),
                (heap_slot::GPU_START, heap_start::<{ heap_slot::GPU_START }> as *const ()),
            ])
        }

        fn allocator() -> Box<Self> {
            Self::of(&[(allocator_slot::REGISTER, registers as *const ())])
        }

        fn this(&self) -> *mut c_void {
            std::ptr::from_ref(self).cast_mut().cast()
        }

        fn take(&self) -> Vec<Call> {
            self.calls.take()
        }
    }

    fn log(this: *mut c_void, slot: usize, args: Vec<u64>) {
        let list = unsafe { &*this.cast::<FakeList>() };
        assert_eq!(list.functions, list.table.as_ptr());
        list.calls.borrow_mut().push(Call { slot, args });
    }

    extern "system" fn stray(this: *mut c_void) {
        log(this, STRAY, Vec::new());
    }

    extern "system" fn words1<const SLOT: usize>(this: *mut c_void, a: u32) {
        log(this, SLOT, vec![a.into()]);
    }

    extern "system" fn words3<const SLOT: usize>(this: *mut c_void, a: u32, b: u32, c: u32) {
        log(this, SLOT, vec![a.into(), b.into(), c.into()]);
    }

    extern "system" fn words4<const SLOT: usize>(
        this: *mut c_void,
        a: u32,
        b: u32,
        c: u32,
        d: u32,
    ) {
        log(this, SLOT, vec![a.into(), b.into(), c.into(), d.into()]);
    }

    extern "system" fn draw_indexed<const SLOT: usize>(
        this: *mut c_void,
        a: u32,
        b: u32,
        c: u32,
        base_vertex: i32,
        e: u32,
    ) {
        log(this, SLOT, vec![a.into(), b.into(), c.into(), base_vertex as i64 as u64, e.into()]);
    }

    extern "system" fn indirect<const SLOT: usize>(
        this: *mut c_void,
        signature: u64,
        max_count: u32,
        arguments: u64,
        arguments_offset: u64,
        count_buffer: u64,
        count_offset: u64,
    ) {
        log(
            this,
            SLOT,
            vec![
                signature,
                max_count.into(),
                arguments,
                arguments_offset,
                count_buffer,
                count_offset,
            ],
        );
    }

    extern "system" fn object1<const SLOT: usize>(this: *mut c_void, object: u64) {
        log(this, SLOT, vec![object]);
    }

    const CLOSE_RESULT: i32 = 0x0abc;
    const RESET_RESULT: i32 = 0x8007_000e_u32 as i32;

    extern "system" fn closes(this: *mut c_void) -> i32 {
        log(this, slot::CLOSE, Vec::new());
        CLOSE_RESULT
    }

    extern "system" fn resets(this: *mut c_void, allocator: u64, pipeline: u64, flags: u32) -> i32 {
        log(this, slot::RESET_X, vec![allocator, pipeline, flags.into()]);
        RESET_RESULT
    }

    extern "system" fn copies(this: *mut c_void, dst: u64, src: u64, flags: u32) {
        log(this, slot::COPY_RESOURCE_X, vec![dst, src, flags.into()]);
    }

    extern "system" fn barriers(this: *mut c_void, count: u32, groups: *const BarrierGroup) {
        let groups = unsafe { std::slice::from_raw_parts(groups, count as usize) };
        let mut args = vec![count.into()];
        for group in groups {
            args.extend([group.kind.into(), group.count.into(), group.barriers]);
        }
        log(this, slot::BARRIER_GROUPS, args);
    }

    extern "system" fn descriptor_heaps(this: *mut c_void, count: u32, heaps: *const u64) {
        let heaps = unsafe { std::slice::from_raw_parts(heaps, count as usize) };
        let mut args = vec![count.into()];
        args.extend(heaps);
        log(this, slot::SET_DESCRIPTOR_HEAPS, args);
    }

    extern "system" fn packed_state(this: *mut c_void, words: *const u32) {
        let words = unsafe { std::slice::from_raw_parts(words, 2) };
        log(this, slot::SET_PACKED_STATE, words.iter().map(|&word| u64::from(word)).collect());
    }

    extern "system" fn pipeline_syncs(
        this: *mut c_void,
        action: u32,
        scope: u32,
        object: u64,
        mask: u64,
    ) {
        log(this, slot::PIPELINE_SYNC, vec![action.into(), scope.into(), object, mask]);
    }

    unsafe extern "system" fn begin_queries(this: *mut c_void, heap: u64, kind: u32, index: u32) {
        log(this, slot::BEGIN_QUERY, vec![heap, kind.into(), index.into()]);
    }

    unsafe extern "system" fn end_queries(this: *mut c_void, heap: u64, kind: u32, index: u32) {
        log(this, slot::END_QUERY, vec![heap, kind.into(), index.into()]);
    }

    unsafe extern "system" fn resolve_queries(
        this: *mut c_void,
        heap: u64,
        kind: u32,
        start: u32,
        count: u32,
        dst_buffer: u64,
        dst_offset: u64,
    ) {
        log(this, slot::RESOLVE_QUERY_DATA, vec![heap, kind.into(), start.into(), count.into(), dst_buffer, dst_offset]);
    }

    unsafe extern "system" fn write_values32(this: *mut c_void, address: u64, value: u32, flags: u32, extra: u32) {
        log(this, slot::WRITE_VALUE32, vec![address, value.into(), flags.into(), extra.into()]);
    }

    unsafe extern "system" fn write_values64(this: *mut c_void, address: u64, value: u64, flags: u32, extra: u32) {
        log(this, slot::WRITE_VALUE64, vec![address, value, flags.into(), extra.into()]);
    }

    unsafe extern "system" fn wait_values64(this: *mut c_void, address: u64, op: u32, value: u64, flags: u32) {
        log(this, slot::WAIT_VALUE64, vec![address, op.into(), value, flags.into()]);
    }

    unsafe extern "system" fn resource_barriers(this: *mut c_void, count: u32, barriers: *const c_void) {
        log(this, slot::RESOURCE_BARRIER, vec![count.into(), barriers as u64]);
    }

    unsafe extern "system" fn gets_allocation_info(
        out: *mut c_void,
        this: *mut c_void,
        visible_mask: u32,
        count: u32,
        descs: *const c_void,
    ) -> *mut c_void {
        log(
            this,
            device_slot::GET_RESOURCE_ALLOCATION_INFO,
            vec![out as u64, visible_mask.into(), count.into(), descs as u64],
        );
        if !out.is_null() {
            unsafe {
                *(out.cast::<[u64; 2]>()) = [0x4000, 0x1000];
            }
        }
        out
    }

    unsafe extern "system" fn creates_pipeline_x_218(
        this: *mut c_void,
        desc: *const c_void,
        iid: *const c_void,
        out: *mut *mut c_void,
    ) -> i32 {
        log(
            this,
            device_slot::CREATE_PIPELINE_STATE_X_218,
            vec![desc as u64, iid as u64, out as u64],
        );
        if !out.is_null() {
            unsafe { *out = made(device_slot::CREATE_PIPELINE_STATE_X_218) };
        }
        0
    }

    unsafe extern "system" fn waits_frame_event_x(
        this: *mut c_void,
        kind: u32,
        timeout_ms: u32,
        list: *const c_void,
        flags: u32,
        token: *mut u64,
    ) -> i32 {
        log(
            this,
            device_slot::WAIT_FRAME_EVENT_X,
            vec![kind.into(), timeout_ms.into(), list as u64, flags.into(), token as u64],
        );
        if !token.is_null() {
            unsafe { *token = 0xfeed_face_0000_0042 };
        }
        0
    }

    extern "system" fn described_view<const SLOT: usize>(
        this: *mut c_void,
        desc: *const c_void,
        handle: u64,
    ) {
        log(this, SLOT, vec![desc as u64, handle]);
    }

    extern "system" fn resource_view<const SLOT: usize>(
        this: *mut c_void,
        resource: *mut c_void,
        desc: *const c_void,
        handle: u64,
    ) {
        log(this, SLOT, vec![resource as u64, desc as u64, handle]);
    }

    extern "system" fn placed_view<const SLOT: usize>(
        this: *mut c_void,
        resource: *const c_void,
        view: *const c_void,
        handle: u64,
    ) {
        log(this, SLOT, vec![resource as u64, view as u64, handle]);
    }

    extern "system" fn counted_resource_view(
        this: *mut c_void,
        resource: *mut c_void,
        counter: *mut c_void,
        desc: *const c_void,
        handle: u64,
    ) {
        let args = vec![resource as u64, counter as u64, desc as u64, handle];
        log(this, device_slot::CREATE_UNORDERED_ACCESS_VIEW, args);
    }

    extern "system" fn copies_descriptors(
        this: *mut c_void,
        count: u32,
        to: u64,
        from: u64,
        kind: u32,
    ) {
        log(this, device_slot::COPY_DESCRIPTORS_SIMPLE, vec![count.into(), to, from, kind.into()]);
    }

    const MADE: usize = 0xa110_0000;
    const ALLOCATOR_RESULT: i32 = 0x0a11;
    const FENCE_RESULT: i32 = 0x8007_0057_u32 as i32;
    const COMMITTED_RESULT: i32 = 0x0c0d;
    const PLACED_RESULT: i32 = 0x91ac;
    const INCREMENT: u32 = 0x20;
    const HEAP_START: u64 = 0x10_0000;
    const REFERENCES_LEFT: u32 = 7;

    fn made(slot: usize) -> *mut c_void {
        (MADE + slot) as *mut c_void
    }

    extern "system" fn registers(this: *mut c_void, callback: usize, owner: *mut c_void) {
        log(this, allocator_slot::REGISTER, vec![callback as u64, owner as u64]);
    }

    extern "system" fn creates_allocator(
        this: *mut c_void,
        kind: u32,
        iid: *const c_void,
        out: *mut *mut c_void,
    ) -> i32 {
        unsafe { out.write(made(device_slot::CREATE_COMMAND_ALLOCATOR)) };
        log(this, device_slot::CREATE_COMMAND_ALLOCATOR, vec![kind.into(), iid as u64]);
        ALLOCATOR_RESULT
    }

    extern "system" fn creates_described<const SLOT: usize>(
        this: *mut c_void,
        desc: *const c_void,
        iid: *const c_void,
        out: *mut *mut c_void,
    ) -> i32 {
        unsafe { out.write(made(SLOT)) };
        log(this, SLOT, vec![desc as u64, iid as u64]);
        SLOT as i32
    }

    extern "system" fn increments(this: *mut c_void, kind: u32) -> u32 {
        log(this, device_slot::DESCRIPTOR_INCREMENT, vec![kind.into()]);
        INCREMENT + kind
    }

    extern "system" fn creates_fence(
        this: *mut c_void,
        initial: u64,
        flags: u32,
        iid: *const c_void,
        out: *mut *mut c_void,
    ) -> i32 {
        unsafe { out.write(made(device_slot::CREATE_FENCE)) };
        log(this, device_slot::CREATE_FENCE, vec![initial, flags.into(), iid as u64]);
        FENCE_RESULT
    }

    #[allow(clippy::too_many_arguments)]
    extern "system" fn creates_committed(
        this: *mut c_void,
        properties: *const c_void,
        heap_flags: u32,
        desc: *const c_void,
        state: u32,
        clear: *const c_void,
        iid: *const c_void,
        out: *mut *mut c_void,
    ) -> i32 {
        unsafe { out.write(made(device_slot::CREATE_COMMITTED_RESOURCE)) };
        log(
            this,
            device_slot::CREATE_COMMITTED_RESOURCE,
            vec![
                properties as u64,
                heap_flags.into(),
                desc as u64,
                state.into(),
                clear as u64,
                iid as u64,
            ],
        );
        COMMITTED_RESULT
    }

    extern "system" fn creates_placed(
        this: *mut c_void,
        address: u64,
        desc: *const c_void,
        state: u32,
        clear: *const c_void,
        iid: *const c_void,
        out: *mut *mut c_void,
    ) -> i32 {
        unsafe { out.write(made(device_slot::CREATE_PLACED_RESOURCE)) };
        log(
            this,
            device_slot::CREATE_PLACED_RESOURCE,
            vec![address, desc as u64, state.into(), clear as u64, iid as u64],
        );
        PLACED_RESULT
    }

    extern "system" fn heap_start<const SLOT: usize>(this: *mut c_void) -> u64 {
        log(this, SLOT, Vec::new());
        HEAP_START + SLOT as u64
    }

    extern "system" fn releases(this: *mut c_void) -> u32 {
        log(this, object_slot::RELEASE, Vec::new());
        REFERENCES_LEFT
    }

    extern "system" fn root_address<const SLOT: usize>(this: *mut c_void, index: u32, address: u64) {
        log(this, SLOT, vec![index.into(), address]);
    }

    extern "system" fn root_constants<const SLOT: usize>(
        this: *mut c_void,
        index: u32,
        count: u32,
        values: *const u32,
        dest_offset: u32,
    ) {
        let values = unsafe { std::slice::from_raw_parts(values, count as usize) };
        let mut args = vec![index.into(), count.into(), dest_offset.into()];
        args.extend(values.iter().map(|&value| u64::from(value)));
        log(this, SLOT, args);
    }

    extern "system" fn index_buffer<const SLOT: usize>(
        this: *mut c_void,
        view: *const IndexBufferView,
    ) {
        let args = match unsafe { view.as_ref() } {
            Some(view) => vec![1, view.location, view.size.into(), view.format.into()],
            None => vec![0],
        };
        log(this, SLOT, args);
    }

    extern "system" fn vertex_buffers<const SLOT: usize>(
        this: *mut c_void,
        start_slot: u32,
        count: u32,
        views: *const VertexBufferView,
    ) {
        let views = unsafe { std::slice::from_raw_parts(views, count as usize) };
        let mut args = vec![start_slot.into(), count.into()];
        for view in views {
            args.extend([view.location, view.size.into(), view.stride.into()]);
        }
        log(this, SLOT, args);
    }

    const GRAPHICS: u32 = RootStage::Graphics as u32;
    const COMPUTE: u32 = RootStage::Compute as u32;
    const SRV: u32 = RootViewKind::Srv as u32;
    const UAV: u32 = RootViewKind::Uav as u32;

    #[test]
    fn views_have_the_d3d12_layout() {
        assert_eq!(size_of::<VertexBufferView>(), 16);
        assert_eq!(std::mem::offset_of!(VertexBufferView, location), 0);
        assert_eq!(std::mem::offset_of!(VertexBufferView, size), 8);
        assert_eq!(std::mem::offset_of!(VertexBufferView, stride), 12);
        assert_eq!(size_of::<IndexBufferView>(), 16);
        assert_eq!(std::mem::offset_of!(IndexBufferView, location), 0);
        assert_eq!(std::mem::offset_of!(IndexBufferView, size), 8);
        assert_eq!(std::mem::offset_of!(IndexBufferView, format), 12);
        assert_eq!(size_of::<BarrierGroup>(), 16);
        assert_eq!(std::mem::offset_of!(BarrierGroup, kind), 0);
        assert_eq!(std::mem::offset_of!(BarrierGroup, count), 4);
        assert_eq!(std::mem::offset_of!(BarrierGroup, barriers), 8);
    }

    #[test]
    fn every_entry_point_calls_its_own_list_method_with_its_arguments() {
        let list = FakeList::new();
        let this = list.this();
        let index_view = IndexBufferView { location: 0x1_2000_0040, size: 0x600, format: 0x39 };
        let vertex_views = [
            VertexBufferView { location: 0x2_0000_1000, size: 0x4000, stride: 0x18 },
            VertexBufferView { location: 0x2_0000_9000, size: 0x800, stride: 0x0c },
        ];
        let constants = [0x1111_1111_u32, 0x2222_2222, 0x3333_3333];
        unsafe {
            draw_instanced(this, 36, 2, 7, 9);
            draw_indexed_instanced(this, 96, 3, 12, -5, 4);
            dispatch(this, 8, 16, 32);
            dispatch_mesh(this, 77, 1, 1);
            execute_indirect(this, 0xa000, 1, 0xb000, 0x1_0000_0040, 0xc000, 0x2_0000_0008);
            ia_set_primitive_topology(this, 4);
            ia_set_index_buffer(this, &index_view);
            ia_set_index_buffer(this, std::ptr::null());
            ia_set_vertex_buffers(this, 0, 2, vertex_views.as_ptr());
            om_set_stencil_ref(this, 0x80);
            rs_set_shading_rate_image(this, 0x7_0000_0100);
            set_pipeline_state(this, 0x7_0000_0200);
            set_compute_root_signature(this, 0x7_0000_0300);
            set_root_descriptor_table(this, GRAPHICS, 3, 0x9_0000_0200);
            set_root_descriptor_table(this, COMPUTE, 5, 0x9_0000_0400);
            set_root_constants(this, GRAPHICS, 1, 3, constants.as_ptr(), 2);
            set_root_constants(this, COMPUTE, 6, 2, constants.as_ptr(), 0);
            set_root_view(this, GRAPHICS, SRV, 10, 0x3_0000_0000);
            set_root_view(this, GRAPHICS, UAV, 11, 0x3_0000_1000);
            set_root_view(this, COMPUTE, SRV, 12, 0x3_0000_2000);
            set_root_view(this, COMPUTE, UAV, 13, 0x3_0000_3000);
        }
        assert_eq!(
            list.take(),
            vec![
                call(0x60, &[36, 2, 7, 9]),
                call(0x68, &[96, 3, 12, -5_i64 as u64, 4]),
                call(0x70, &[8, 16, 32]),
                call(0x408, &[77, 1, 1]),
                call(0x1e8, &[0xa000, 1, 0xb000, 0x1_0000_0040, 0xc000, 0x2_0000_0008]),
                call(0xa0, &[4]),
                call(0x178, &[1, 0x1_2000_0040, 0x600, 0x39]),
                call(0x178, &[0]),
                call(0x180, &[0, 2, 0x2_0000_1000, 0x4000, 0x18, 0x2_0000_9000, 0x800, 0x0c]),
                call(0xc0, &[0x80]),
                call(0x3f8, &[0x7_0000_0100]),
                call(0xc8, &[0x7_0000_0200]),
                call(0x108, &[0x7_0000_0300]),
                call(0x120, &[3, 0x9_0000_0200]),
                call(0x118, &[5, 0x9_0000_0400]),
                call(0x140, &[1, 3, 2, 0x1111_1111, 0x2222_2222, 0x3333_3333]),
                call(0x138, &[6, 2, 0, 0x1111_1111, 0x2222_2222]),
                call(0x160, &[10, 0x3_0000_0000]),
                call(0x170, &[11, 0x3_0000_1000]),
                call(0x158, &[12, 0x3_0000_2000]),
                call(0x168, &[13, 0x3_0000_3000]),
            ]
        );
    }

    #[test]
    fn the_lifecycle_entry_points_call_their_own_list_methods_and_pass_results_back() {
        let list = FakeList::new();
        let this = list.this();
        let groups = [
            BarrierGroup { kind: 1, count: 3, barriers: 0xb000 },
            BarrierGroup { kind: 0, count: 1, barriers: 0xb100 },
        ];
        unsafe {
            barrier_groups(this, 2, groups.as_ptr());
            barrier_groups(this, 0, groups.as_ptr());
            copy_resource_x(this, 0xc0_1000, 0xc0_2000, 0x10);
            assert_eq!(close(this), CLOSE_RESULT);
            assert_eq!(reset_x(this, 0xa110_c000, 0x7_0000_0200, 6), RESET_RESULT);
        }
        assert_eq!(
            list.take(),
            vec![
                call(0x490, &[2, 1, 3, 0xb000, 0, 1, 0xb100]),
                call(0x490, &[0]),
                call(0x2b0, &[0xc0_1000, 0xc0_2000, 0x10]),
                call(0x48, &[]),
                call(0x458, &[0xa110_c000, 0x7_0000_0200, 6]),
            ]
        );
    }

    #[test]
    fn an_unknown_stage_or_kind_records_nothing_and_a_known_one_records() {
        let list = FakeList::new();
        let this = list.this();
        let constants = [1_u32];
        unsafe {
            set_root_descriptor_table(this, 2, 0, 0x10);
            set_root_constants(this, 2, 0, 1, constants.as_ptr(), 0);
            set_root_view(this, 2, SRV, 0, 0x10);
            set_root_view(this, GRAPHICS, 2, 0, 0x10);
        }
        assert_eq!(list.take(), Vec::<Call>::new());
        unsafe { set_root_view(this, GRAPHICS, SRV, 0, 0x10) };
        assert_eq!(list.take(), vec![call(0x160, &[0, 0x10])]);
    }

    #[test]
    fn a_null_list_records_nothing_and_a_live_one_records() {
        let null = std::ptr::null_mut();
        let index_view = IndexBufferView { location: 0x1_2000_0040, size: 0x600, format: 0x39 };
        let vertex_view = VertexBufferView { location: 0x2_0000_1000, size: 0x4000, stride: 0x18 };
        let constants = [1_u32];
        unsafe {
            draw_instanced(null, 36, 2, 7, 9);
            draw_indexed_instanced(null, 96, 3, 12, -5, 4);
            dispatch(null, 8, 16, 32);
            dispatch_mesh(null, 77, 1, 1);
            execute_indirect(null, 0xa000, 1, 0xb000, 0x40, 0xc000, 0x8);
            ia_set_primitive_topology(null, 4);
            ia_set_index_buffer(null, &index_view);
            ia_set_vertex_buffers(null, 0, 1, &vertex_view);
            om_set_stencil_ref(null, 0x80);
            rs_set_shading_rate_image(null, 0x7_0000_0100);
            set_pipeline_state(null, 0x7_0000_0200);
            set_compute_root_signature(null, 0x7_0000_0300);
            copy_resource_x(null, 0xc0_1000, 0xc0_2000, 0x10);
            barrier_groups(null, 1, &BarrierGroup::default());
            assert_eq!(close(null), E_POINTER);
            assert_eq!(reset_x(null, 0xa110_c000, 0, 0), E_POINTER);
            set_root_descriptor_table(null, GRAPHICS, 3, 0x10);
            set_root_constants(null, COMPUTE, 6, 1, constants.as_ptr(), 0);
            set_root_view(null, GRAPHICS, SRV, 10, 0x10);
        }
        let list = FakeList::new();
        unsafe { ia_set_primitive_topology(list.this(), 5) };
        assert_eq!(list.take(), vec![call(0xa0, &[5])]);
    }

    #[test]
    fn the_step_4_list_entry_points_call_their_own_list_methods_with_their_arguments() {
        let list = FakeList::new();
        let this = list.this();
        let heaps = [0x4ea9_0001_u64, 0x4ea9_0002];
        let words = [1_u32, 0x0403_0201];
        unsafe {
            set_descriptor_heaps(this, 2, heaps.as_ptr());
            set_packed_state(this, words.as_ptr());
            pipeline_sync(this, 0xc280, 0x2_0000, 0x7_0000_0400, 0xffff_ffff_ff00);
        }
        assert_eq!(
            list.take(),
            vec![
                call(0x100, &[2, 0x4ea9_0001, 0x4ea9_0002]),
                call(0x400, &[1, 0x0403_0201]),
                call(0x418, &[0xc280, 0x2_0000, 0x7_0000_0400, 0xffff_ffff_ff00]),
            ]
        );
    }

    #[test]
    fn the_device_entry_points_call_their_own_device_methods_and_pass_results_back() {
        let device = FakeList::device();
        let this = device.this();
        let at = |address: usize| address as *const c_void;
        let mut outs = [std::ptr::null_mut::<c_void>(); 6];
        let [allocator, heap, fence, query_heap, resource, placed] = &mut outs;
        unsafe {
            assert_eq!(create_command_allocator(this, 3, at(0x1d0), allocator), ALLOCATOR_RESULT);
            assert_eq!(create_descriptor_heap(this, at(0xde5c), at(0x1d1), heap), 0x70);
            assert_eq!(descriptor_increment(this, 2), INCREMENT + 2);
            assert_eq!(create_fence(this, 9, 1, at(0x1d2), fence), FENCE_RESULT);
            assert_eq!(create_query_heap(this, at(0xde5d), at(0x1d3), query_heap), 0x138);
            assert_eq!(
                create_committed_resource(
                    this,
                    at(0x9e09),
                    4,
                    at(0xde5e),
                    0x400,
                    at(0xc1ea),
                    at(0x1d4),
                    resource,
                ),
                COMMITTED_RESULT
            );
            assert_eq!(
                create_placed_resource(
                    this,
                    0x7_0000_1000,
                    at(0xde5f),
                    0xffff_ffff,
                    at(0xc1eb),
                    at(0x1d5),
                    placed,
                ),
                PLACED_RESULT
            );
        }
        assert_eq!(
            device.take(),
            vec![
                call(0x48, &[3, 0x1d0]),
                call(0x70, &[0xde5c, 0x1d1]),
                call(0x78, &[2]),
                call(0x120, &[9, 1, 0x1d2]),
                call(0x138, &[0xde5d, 0x1d3]),
                call(0xd8, &[0x9e09, 4, 0xde5e, 0x400, 0xc1ea, 0x1d4]),
                call(0x428, &[0x7_0000_1000, 0xde5f, 0xffff_ffff, 0xc1eb, 0x1d5]),
            ]
        );
        assert_eq!(
            outs,
            [made(0x48), made(0x70), made(0x120), made(0x138), made(0xd8), made(0x428)]
        );
    }

    #[test]
    fn the_device_view_entry_points_call_their_own_device_methods_with_every_argument() {
        let device = FakeList::device();
        let this = device.this();
        let at = |address: usize| address as *const c_void;
        let object = |address: usize| address as *mut c_void;
        unsafe {
            create_constant_buffer_view(this, at(0xde50), 0x4a01);
            create_shader_resource_view(this, object(0x4e51), at(0xde51), 0x4a02);
            create_unordered_access_view(this, object(0x4e52), object(0xc042), at(0xde52), 0x4a03);
            create_render_target_view(this, object(0x4e53), at(0xde53), 0x4a04);
            create_depth_stencil_view(this, object(0x4e54), at(0xde54), 0x4a05);
            copy_descriptors_simple(this, 1, 0x4a06, 0x4a07, 2);
            create_sampler(this, at(0xde55), 0x4a08);
            create_placed_shader_resource_view(this, at(0x4e56), at(0xde56), 0x4a09);
            create_placed_unordered_access_view(this, at(0x4e57), at(0xde57), 0x4a0a);
        }
        assert_eq!(
            device.take(),
            vec![
                call(0x88, &[0xde50, 0x4a01]),
                call(0x90, &[0x4e51, 0xde51, 0x4a02]),
                call(0x98, &[0x4e52, 0xc042, 0xde52, 0x4a03]),
                call(0xa0, &[0x4e53, 0xde53, 0x4a04]),
                call(0xa8, &[0x4e54, 0xde54, 0x4a05]),
                call(0xc0, &[1, 0x4a06, 0x4a07, 2]),
                call(0x1e8, &[0xde55, 0x4a08]),
                call(0x230, &[0x4e56, 0xde56, 0x4a09]),
                call(0x238, &[0x4e57, 0xde57, 0x4a0a]),
            ]
        );
    }

    #[test]
    fn the_heap_and_allocator_entry_points_call_their_own_methods_and_pass_results_back() {
        let heap = FakeList::heap();
        let allocator = FakeList::allocator();
        unsafe {
            assert_eq!(heap_cpu_start(heap.this()), HEAP_START + 0x48);
            assert_eq!(heap_gpu_start(heap.this()), HEAP_START + 0x50);
            assert_eq!(release(heap.this()), REFERENCES_LEFT);
            register_allocator(allocator.this(), 0x1_4555_df10, 0xc0de_0000_usize as *mut c_void);
        }
        assert_eq!(heap.take(), vec![call(0x48, &[]), call(0x50, &[]), call(0x10, &[])]);
        assert_eq!(allocator.take(), vec![call(0x48, &[0x1_4555_df10, 0xc0de_0000])]);
    }

    #[test]
    fn a_null_object_calls_nothing_and_writes_no_result_and_a_live_one_does() {
        let null = std::ptr::null_mut();
        let words = [1_u32, 2];
        let heaps = [0x4ea9_0001_u64];
        let untouched = 0x5e17_1e1_usize as *mut c_void;
        let mut outs = [untouched; 6];
        let [allocator, heap, fence, query_heap, resource, placed] = &mut outs;
        let nowhere = std::ptr::null();
        unsafe {
            set_descriptor_heaps(null, 1, heaps.as_ptr());
            set_packed_state(null, words.as_ptr());
            pipeline_sync(null, 0xc280, 0x2_0000, 0, 0xffff_ffff_ff00);
            register_allocator(null, 0x1_4555_df10, null);
            assert_eq!(create_command_allocator(null, 3, nowhere, allocator), E_POINTER);
            assert_eq!(create_descriptor_heap(null, nowhere, nowhere, heap), E_POINTER);
            assert_eq!(descriptor_increment(null, 0), 0);
            assert_eq!(create_fence(null, 0, 1, nowhere, fence), E_POINTER);
            assert_eq!(create_query_heap(null, nowhere, nowhere, query_heap), E_POINTER);
            assert_eq!(
                create_committed_resource(
                    null, nowhere, 0, nowhere, 0x400, nowhere, nowhere, resource
                ),
                E_POINTER
            );
            assert_eq!(
                create_placed_resource(null, 0x1000, nowhere, 0, nowhere, nowhere, placed),
                E_POINTER
            );
            assert_eq!(heap_cpu_start(null), 0);
            assert_eq!(heap_gpu_start(null), 0);
            assert_eq!(release(null), 0);
            create_constant_buffer_view(null, nowhere, 1);
            create_shader_resource_view(null, null, nowhere, 1);
            create_unordered_access_view(null, null, null, nowhere, 1);
            create_render_target_view(null, null, nowhere, 1);
            create_depth_stencil_view(null, null, nowhere, 1);
            copy_descriptors_simple(null, 1, 2, 3, 0);
            create_sampler(null, nowhere, 1);
            create_placed_shader_resource_view(null, nowhere, nowhere, 1);
            create_placed_unordered_access_view(null, nowhere, nowhere, 1);
        }
        assert_eq!(outs, [untouched; 6]);
        let device = FakeList::device();
        assert_eq!(unsafe { create_fence(device.this(), 0, 1, nowhere, &mut outs[2]) }, FENCE_RESULT);
        assert_eq!(device.take(), vec![call(0x120, &[0, 1, 0])]);
        assert_eq!(outs[2], made(0x120));
    }

    #[test]
    fn step5_query_and_fence_entry_points_forward_every_slot_and_ignore_null() {
        let list = FakeList::new();
        let null = std::ptr::null_mut();
        unsafe {
            begin_query(null, 1, 2, 3);
            end_query(null, 1, 2, 3);
            resolve_query_data(null, 1, 2, 3, 4, 5, 6);
            write_value32(null, 1, 2, 3, 4);
            write_value64(null, 1, 2, 3, 4);
            wait_value64(null, 1, 7, 9, 1);

            begin_query(list.this(), 0x100, 1, 5);
            end_query(list.this(), 0x100, 1, 5);
            resolve_query_data(list.this(), 0x100, 1, 2, 8, 0x200, 16);
            write_value32(list.this(), 0x300, 0x42, 0, 0);
            write_value64(list.this(), 0x400, 0x55, 0x800, 0);
            wait_value64(list.this(), 0x500, 7, 0x99, 1);
        }
        assert_eq!(
            list.take(),
            vec![
                call(slot::BEGIN_QUERY, &[0x100, 1, 5]),
                call(slot::END_QUERY, &[0x100, 1, 5]),
                call(slot::RESOLVE_QUERY_DATA, &[0x100, 1, 2, 8, 0x200, 16]),
                call(slot::WRITE_VALUE32, &[0x300, 0x42, 0, 0]),
                call(slot::WRITE_VALUE64, &[0x400, 0x55, 0x800, 0]),
                call(slot::WAIT_VALUE64, &[0x500, 7, 0x99, 1]),
            ]
        );
    }

    #[test]
    fn step5_b2_device_queue_and_list_slots_forward_and_guard_null() {
        use std::sync::atomic::{AtomicU64, Ordering};

        static HIT_SLOT: AtomicU64 = AtomicU64::new(0);
        static HIT_ARG: AtomicU64 = AtomicU64::new(0);

        unsafe extern "system" fn fake_alloc_info(
            out: *mut c_void,
            _dev: *mut c_void,
            visible: u32,
            count: u32,
            descs: *const c_void,
        ) -> *mut c_void {
            HIT_SLOT.store(device_slot::GET_RESOURCE_ALLOCATION_INFO as u64, Ordering::Relaxed);
            HIT_ARG.store(
                ((visible as u64) << 32) ^ (count as u64) ^ (descs as u64),
                Ordering::Relaxed,
            );
            if !out.is_null() {
                unsafe {
                    out.cast::<u64>().write(0x2000);
                    out.cast::<u64>().add(1).write(0x1000);
                }
            }
            out
        }

        unsafe extern "system" fn fake_190(
            _dev: *mut c_void,
            cb: *const c_void,
            flags: u32,
            aux: *const c_void,
        ) -> i32 {
            HIT_SLOT.store(device_slot::CONSOLE_190 as u64, Ordering::Relaxed);
            HIT_ARG.store((cb as u64) ^ (flags as u64) ^ (aux as u64), Ordering::Relaxed);
            19
        }

        unsafe extern "system" fn fake_set_interval(
            _dev: *mut c_void,
            out: *mut c_void,
            length: u32,
            period: u32,
            flags: u32,
        ) -> i32 {
            HIT_SLOT.store(device_slot::SET_FRAME_INTERVAL_X as u64, Ordering::Relaxed);
            HIT_ARG.store(
                (out as u64) ^ ((length as u64) << 16) ^ ((period as u64) << 4) ^ (flags as u64),
                Ordering::Relaxed,
            );
            27
        }

        unsafe extern "system" fn fake_schedule(
            _dev: *mut c_void,
            kind: u32,
            offset: u32,
            list: *const c_void,
            flags: u32,
        ) -> i32 {
            HIT_SLOT.store(device_slot::SCHEDULE_FRAME_EVENT_X as u64, Ordering::Relaxed);
            HIT_ARG.store(
                ((kind as u64) << 24) ^ ((offset as u64) << 8) ^ (list as u64) ^ (flags as u64),
                Ordering::Relaxed,
            );
            28
        }

        unsafe extern "system" fn fake_stats(
            _dev: *mut c_void,
            token: u64,
            kinds: u32,
            count: *mut u32,
            out: *mut c_void,
        ) -> i32 {
            HIT_SLOT.store(device_slot::GET_FRAME_STATISTICS_X as u64, Ordering::Relaxed);
            HIT_ARG.store(token ^ (kinds as u64) ^ (out as u64), Ordering::Relaxed);
            if !count.is_null() {
                unsafe { count.write(2) };
            }
            0
        }

        unsafe extern "system" fn fake_ts_freq(_q: *mut c_void, out: *mut u64) -> i32 {
            HIT_SLOT.store(queue_slot::GET_TIMESTAMP_FREQUENCY as u64, Ordering::Relaxed);
            if !out.is_null() {
                unsafe { out.write(100_000_000) };
            }
            0
        }

        unsafe extern "system" fn fake_sync_wait(_l: *mut c_void, mode: u32) {
            HIT_SLOT.store(slot::PIPELINE_SYNC_WAIT as u64, Ordering::Relaxed);
            HIT_ARG.store(mode as u64, Ordering::Relaxed);
        }

        let mut table = [std::ptr::null::<()>(); SLOTS];
        table[device_slot::GET_RESOURCE_ALLOCATION_INFO / 8] = fake_alloc_info as *const ();
        table[device_slot::CONSOLE_190 / 8] = fake_190 as *const ();
        table[device_slot::SET_FRAME_INTERVAL_X / 8] = fake_set_interval as *const ();
        table[device_slot::SCHEDULE_FRAME_EVENT_X / 8] = fake_schedule as *const ();
        table[device_slot::GET_FRAME_STATISTICS_X / 8] = fake_stats as *const ();
        table[queue_slot::GET_TIMESTAMP_FREQUENCY / 8] = fake_ts_freq as *const ();
        table[slot::PIPELINE_SYNC_WAIT / 8] = fake_sync_wait as *const ();
        let mut obj = table.as_ptr();
        let this = (&mut obj as *mut *const *const ()).cast::<c_void>();
        let null = std::ptr::null_mut();

        let mut info = [0u64; 2];
        let mut stat_count = 6u32;
        let mut freq = 0u64;
        unsafe {
            assert_eq!(get_resource_allocation_info(info.as_mut_ptr().cast(), null, 1, 1, null), info.as_mut_ptr().cast());
            assert_eq!(device_console_190(null, null, 0, null), E_POINTER);
            assert_eq!(set_frame_interval_x(null, null, 16667, 3, 0), E_POINTER);
            assert_eq!(schedule_frame_event_x(null, 0, 0, null, 0), E_POINTER);
            assert_eq!(get_frame_statistics_x(null, 1, 0x11100, &mut stat_count, null), E_POINTER);
            assert_eq!(queue_get_timestamp_frequency(null, &mut freq), E_POINTER);
            pipeline_sync_wait_u32(null, 3);

            let ret = get_resource_allocation_info(info.as_mut_ptr().cast(), this, 1, 1, 0x44usize as *const c_void);
            assert_eq!(ret, info.as_mut_ptr().cast());
            assert_eq!(info, [0x2000, 0x1000]);
            assert_eq!(HIT_SLOT.load(Ordering::Relaxed), device_slot::GET_RESOURCE_ALLOCATION_INFO as u64);
            assert_eq!(HIT_ARG.load(Ordering::Relaxed), (1u64 << 32) ^ 1 ^ 0x44);

            assert_eq!(device_console_190(this, 0x10usize as *const c_void, 0, 0x20usize as *const c_void), 19);
            assert_eq!(HIT_SLOT.load(Ordering::Relaxed), device_slot::CONSOLE_190 as u64);
            assert_eq!(HIT_ARG.load(Ordering::Relaxed), 0x30);

            assert_eq!(set_frame_interval_x(this, null, 16667, 3, 0), 27);
            assert_eq!(HIT_SLOT.load(Ordering::Relaxed), device_slot::SET_FRAME_INTERVAL_X as u64);
            assert_eq!(HIT_ARG.load(Ordering::Relaxed), (16667u64 << 16) ^ (3u64 << 4));

            assert_eq!(schedule_frame_event_x(this, 0, 500, null, 0), 28);
            assert_eq!(HIT_SLOT.load(Ordering::Relaxed), device_slot::SCHEDULE_FRAME_EVENT_X as u64);
            assert_eq!(HIT_ARG.load(Ordering::Relaxed), 500u64 << 8);

            assert_eq!(get_frame_statistics_x(this, 0xabc, 0x11100, &mut stat_count, 0x80usize as *const c_void as *mut c_void), 0);
            assert_eq!(stat_count, 2);
            assert_eq!(HIT_SLOT.load(Ordering::Relaxed), device_slot::GET_FRAME_STATISTICS_X as u64);
            assert_eq!(HIT_ARG.load(Ordering::Relaxed), 0xabc ^ 0x11100 ^ 0x80);

            assert_eq!(queue_get_timestamp_frequency(this, &mut freq), 0);
            assert_eq!(freq, 100_000_000);
            assert_eq!(HIT_SLOT.load(Ordering::Relaxed), queue_slot::GET_TIMESTAMP_FREQUENCY as u64);

            pipeline_sync_wait_u32(this, 3);
            assert_eq!(HIT_SLOT.load(Ordering::Relaxed), slot::PIPELINE_SYNC_WAIT as u64);
            assert_eq!(HIT_ARG.load(Ordering::Relaxed), 3);
        }
    }

    #[test]
    fn step5_b3_list_and_device_slots_forward_and_handle_null() {
        let list = FakeList::new();
        let dev = FakeList::device();
        let null = std::ptr::null_mut();
        let mut alloc_info = [0u64; 2];
        let mut out_pso: *mut c_void = null;
        let mut token = 0u64;
        let barrier = [2u64, 0, 0, 0];
        let desc = [1u32; 4];
        let iid = [0x11u8; 16];
        unsafe {
            resource_barrier(null, 1, barrier.as_ptr().cast());
            assert_eq!(
                get_resource_allocation_info(alloc_info.as_mut_ptr().cast(), null, 1, 1, desc.as_ptr().cast()),
                alloc_info.as_mut_ptr().cast(),
            );
            assert_eq!(create_pipeline_state_x_218(null, desc.as_ptr().cast(), iid.as_ptr().cast(), &mut out_pso), E_POINTER);
            assert_eq!(wait_frame_event_x(null, 0, u32::MAX, std::ptr::null(), 0, &mut token), E_POINTER);

            resource_barrier(list.this(), 1, barrier.as_ptr().cast());
            assert_eq!(
                get_resource_allocation_info(alloc_info.as_mut_ptr().cast(), dev.this(), 1, 1, desc.as_ptr().cast()),
                alloc_info.as_mut_ptr().cast(),
            );
            assert_eq!(create_pipeline_state_x_218(dev.this(), desc.as_ptr().cast(), iid.as_ptr().cast(), &mut out_pso), 0);
            assert_eq!(wait_frame_event_x(dev.this(), 0, u32::MAX, std::ptr::null(), 0, &mut token), 0);
        }
        assert_eq!(alloc_info, [0x4000, 0x1000]);
        assert_eq!(out_pso, made(device_slot::CREATE_PIPELINE_STATE_X_218));
        assert_eq!(token, 0xfeed_face_0000_0042);
        assert_eq!(list.take(), vec![call(slot::RESOURCE_BARRIER, &[1, barrier.as_ptr() as u64])]);
        assert_eq!(
            dev.take(),
            vec![
                call(
                    device_slot::GET_RESOURCE_ALLOCATION_INFO,
                    &[alloc_info.as_mut_ptr() as u64, 1, 1, desc.as_ptr() as u64],
                ),
                call(
                    device_slot::CREATE_PIPELINE_STATE_X_218,
                    &[desc.as_ptr() as u64, iid.as_ptr() as u64, (&mut out_pso as *mut *mut c_void) as u64],
                ),
                call(
                    device_slot::WAIT_FRAME_EVENT_X,
                    &[0, u32::MAX as u64, 0, 0, (&mut token as *mut u64) as u64],
                ),
            ]
        );
    }

    #[test]
    fn a_method_outside_the_bridge_slots_is_reported_as_stray() {
        let list = FakeList::new();
        let stray_method: unsafe extern "system" fn(*mut c_void) =
            unsafe { ListRecorder::new(list.this()).method(0x1d8) };
        unsafe { stray_method(list.this()) };
        assert_eq!(list.take(), vec![call(STRAY, &[])]);
    }

    struct Tape(RefCell<Vec<&'static str>>);

    impl Recorder for Tape {
        unsafe fn draw_instanced(&self, _: u32, _: u32, _: u32, _: u32) {
            self.0.borrow_mut().push("draw_instanced");
        }
        unsafe fn draw_indexed_instanced(&self, _: u32, _: u32, _: u32, _: i32, _: u32) {
            self.0.borrow_mut().push("draw_indexed_instanced");
        }
        unsafe fn dispatch(&self, _: u32, _: u32, _: u32) {
            self.0.borrow_mut().push("dispatch");
        }
        unsafe fn dispatch_mesh(&self, _: u32, _: u32, _: u32) {
            self.0.borrow_mut().push("dispatch_mesh");
        }
        unsafe fn execute_indirect(&self, _: u64, _: u32, _: u64, _: u64, _: u64, _: u64) {
            self.0.borrow_mut().push("execute_indirect");
        }
        unsafe fn ia_set_primitive_topology(&self, _: u32) {
            self.0.borrow_mut().push("ia_set_primitive_topology");
        }
        unsafe fn ia_set_index_buffer(&self, _: *const IndexBufferView) {
            self.0.borrow_mut().push("ia_set_index_buffer");
        }
        unsafe fn ia_set_vertex_buffers(&self, _: u32, _: u32, _: *const VertexBufferView) {
            self.0.borrow_mut().push("ia_set_vertex_buffers");
        }
        unsafe fn om_set_stencil_ref(&self, _: u32) {
            self.0.borrow_mut().push("om_set_stencil_ref");
        }
        unsafe fn rs_set_shading_rate_image(&self, _: u64) {
            self.0.borrow_mut().push("rs_set_shading_rate_image");
        }
        unsafe fn set_pipeline_state(&self, _: u64) {
            self.0.borrow_mut().push("set_pipeline_state");
        }
        unsafe fn set_compute_root_signature(&self, _: u64) {
            self.0.borrow_mut().push("set_compute_root_signature");
        }
        unsafe fn close(&self) -> i32 {
            self.0.borrow_mut().push("close");
            0
        }
        unsafe fn reset_x(&self, _: u64, _: u64, _: u32) -> i32 {
            self.0.borrow_mut().push("reset_x");
            0
        }
        unsafe fn copy_resource_x(&self, _: u64, _: u64, _: u32) {
            self.0.borrow_mut().push("copy_resource_x");
        }
        unsafe fn barrier_groups(&self, _: u32, _: *const BarrierGroup) {
            self.0.borrow_mut().push("barrier_groups");
        }
        unsafe fn set_root_descriptor_table(&self, _: RootStage, _: u32, _: u64) {
            self.0.borrow_mut().push("set_root_descriptor_table");
        }
        unsafe fn set_root_constants(&self, _: RootStage, _: u32, _: u32, _: *const u32, _: u32) {
            self.0.borrow_mut().push("set_root_constants");
        }
        unsafe fn set_root_view(&self, _: RootStage, _: RootViewKind, _: u32, _: u64) {
            self.0.borrow_mut().push("set_root_view");
        }
    }

    #[test]
    fn the_recorder_trait_is_object_safe_and_host_implementable() {
        let tape = Tape(RefCell::new(Vec::new()));
        let recorder: &dyn Recorder = &tape;
        unsafe {
            recorder.ia_set_primitive_topology(4);
            recorder.draw_instanced(3, 1, 0, 0);
            recorder.set_root_view(RootStage::Compute, RootViewKind::Uav, 0, 0);
        }
        assert_eq!(
            tape.0.take(),
            vec!["ia_set_primitive_topology", "draw_instanced", "set_root_view"]
        );
    }
}
