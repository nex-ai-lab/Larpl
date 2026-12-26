//! Step 4 native `sga` layer, batch 1: clean-room replacements for the title's command-list
//! lifecycle (list ring and pool, list open, descriptor-heap rebind, table allocation), two cached
//! list states and the device-object creation wrappers, handing D3D12-shaped calls to a host bridge
//! instead of the object's function table. Opt-in through `LARP_SGA_STEP4=off|check|native`,
//! default `off`; `check` runs every entry as the title wrote it and compares each call live.

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::SeqCst;

use super::sga_device_tap::{DeviceCall, DeviceTap, device_slot};
use super::sga_record::{
    Baked, ContextClass, Drift, Fields, Memory, Named, PROLOGUE_LEN, ParityError, SlotCall, compare_all, scalars,
};
use super::sga_step3::{self, Deferred, load, prologue, store};

/// How the Step 4 layer is engaged; anything but `check` or `native` means `Off`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SgaStep4Mode {
    #[default]
    Off,
    Check,
    Native,
}

impl SgaStep4Mode {
    pub const ENV: &'static str = "LARP_SGA_STEP4";

    pub fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some(text) if text.eq_ignore_ascii_case("check") => Self::Check,
            Some(text) if text.eq_ignore_ascii_case("native") => Self::Native,
            _ => Self::Off,
        }
    }

    pub fn from_env() -> Self {
        Self::parse(std::env::var(Self::ENV).ok().as_deref())
    }

    pub const fn installs_detours(self) -> bool {
        matches!(self, Self::Native)
    }

    pub const fn installs_checks(self) -> bool {
        matches!(self, Self::Check)
    }
}

/// Offsets into a list's function table of the methods this layer calls.
pub mod list_slot {
    pub const SET_DESCRIPTOR_HEAPS: usize = 0x100;
    pub const PACKED_STATE: usize = 0x400;
    pub const PIPELINE_SYNC: usize = 0x418;
}

/// Fields of a context that both layouts keep at the same offset.
pub mod ctx_field {
    pub const CBV_RECORDS: usize = 0x7440;
    pub const HEAP_STATE: usize = 0x12295;
    pub const PACKED_STATE: usize = 0x4_7a30;
}

/// One of a context's constant-buffer slot records.
pub mod cbv_record {
    pub const SIZE: usize = 0x40;
    pub const COUNT: usize = 0x198;
    pub const HEADER: usize = 0xc;
    pub const RESOURCE: usize = 0x20;
    pub const HANDLE: usize = 0x38;
    pub const HEADER_KEPT: u32 = 0xffff_f000;
    pub const HEADER_RING: u32 = 0x10;
}

/// Fields of a context's command buffer, the same in the graphics and the compute layout.
pub mod buffer_field {
    pub const TAG: usize = 0x0;
    pub const ALLOCATOR: usize = 0x8;
    pub const RING_PAGE: usize = 0x10;
    pub const LIST_RING: usize = 0x20;
    pub const COMMAND_LIST: usize = 0x48;
    pub const LIST_SLOT: usize = 0x50;
    pub const HEAP_SHADOW: usize = 0x1_f9c8;
    pub const HEAP_SHADOW_LEN: usize = 16;
    pub const VIEW_HEAP: usize = 0x1_f9d8;
    pub const TABLE_SHADOW: usize = 0x1_fa00;
    pub const TABLE_SHADOW_LEN: usize = 32;
    pub const SRV_HANDLES: usize = 0x1_fa38;
    pub const SRV_HANDLE_COUNT: usize = 0x730;
    pub const UAV_HANDLES: usize = 0x2_e038;
    pub const UAV_HANDLE_COUNT: usize = 0x370;
    pub const HANDLE_STRIDE: usize = 0x20;
}

/// The four-list ring a command buffer falls back to when the shared pool is empty.
pub mod list_ring {
    pub const SLOTS: usize = 0x8;
    pub const CAPACITY: usize = 0x10;
    pub const COUNTER: usize = 0x18;
    pub const CURSOR: usize = 0x20;
}

/// The lock-free pool of command lists every context of one class shares.
pub mod list_pool {
    pub const ENTRIES: usize = 0x8;
    pub const HEAD: usize = 0x10;
    pub const CAPACITY: usize = 0x18;
    pub const ENTRY_SIZE: usize = 0x10;
    pub const ENTRY_NEXT: usize = 0x8;
}

/// One entry of the lock-free command-allocator pool.
pub mod allocator_entry {
    pub const SIZE: usize = 0x30;
    pub const ALLOCATOR: usize = 0x0;
    pub const USERS: usize = 0x8;
    pub const PENDING: usize = 0xc;
    pub const KIND: usize = 0x28;
    pub const NEXT: usize = 0x2c;
}

/// A page of the constant ring and the node a command buffer links into it.
pub mod ring_page {
    pub const SIZE: usize = 0x58;
    pub const NODES: usize = 0x48;
    pub const NODE_SIZE: u32 = 0x18;
    pub const NODE_ALIGN: u32 = 0x8;
    pub const NODE_NEXT: usize = 0x0;
    pub const NODE_ALLOCATOR: usize = 0x8;
    pub const NODE_SERIAL: usize = 0x10;
}

/// The record the title keeps for each list a command buffer opens.
pub mod list_record {
    pub const CLOSED: usize = 0x0;
    pub const LIST: usize = 0x8;
    pub const SLOT: usize = 0x10;
    pub const OWNER: usize = 0x18;
    pub const KICKED: usize = 0x28;
}

/// The title's wrapper around a descriptor heap.
pub mod heap_wrapper {
    pub const HEAP: usize = 0x18;
    pub const CPU_START: usize = 0x20;
    pub const CPU_END: usize = 0x28;
    pub const INCREMENT: usize = 0x30;
    pub const GPU_DELTA: usize = 0x38;
    pub const PLACED: usize = 0x40;
    pub const NO_GPU_DELTA: u64 = 0xbada_dd00_0000_0000;
    pub const SHADER_VISIBLE: u32 = 1;
}

/// The title's query object.
pub mod query_object {
    pub const COUNT: usize = 0x8;
    pub const STRIDE: usize = 0xc;
    pub const STRIDE_MASK: u16 = 0xfff;
    pub const KIND: usize = 0x3a;
    pub const RESULTS: usize = 0x50;
    pub const HEAP: usize = 0x58;
    pub const READBACK: usize = 0x60;
    pub const TAG: usize = 0x68;
    pub const KIND_OCCLUSION: u8 = 1;
    pub const KIND_CPU: u8 = 2;
    pub const KIND_STATISTICS: u8 = 4;
    pub const TAG_OCCLUSION: u32 = 0;
    pub const TAG_CPU: u32 = 2;
    pub const TAG_STATISTICS: u32 = 3;
    pub const HEAP_OCCLUSION: u32 = 0;
    pub const HEAP_STATISTICS: u32 = 2;
}

/// The title entries this layer replaces, the helpers its bodies still call and the data they read.
pub mod title_rva {
    pub const LIST_RING_TAKE: usize = 0x247_4c50;
    pub const LIST_POOL_POP: usize = 0x247_4be0;
    pub const ENSURE_GFX_LIST: usize = 0x18_8430;
    pub const ENSURE_COMPUTE_LIST: usize = 0x247_4a90;
    pub const GFX_SET_HEAPS: usize = 0x4e4_ca80;
    pub const COMPUTE_SET_HEAPS: usize = 0x4e8_9d80;
    pub const GFX_TABLE_ALLOC: usize = 0x248_4aa0;
    pub const COMPUTE_TABLE_ALLOC: usize = 0x248_ca60;
    pub const SET_PACKED_STATE: usize = 0x248_c1b0;
    pub const PIPELINE_SYNC: usize = 0x156_0960;
    pub const QUERY_CREATE: usize = 0x248_1aa0;
    pub const HEAP_WRAPPER_CREATE: usize = 0x1cf_3280;
    pub const MAIN_HEAP_CREATE: usize = 0x5ca_bb00;
    pub const GFX_BUFFER_INIT: usize = 0x1c7_44f0;
    pub const COMPUTE_BUFFER_INIT: usize = 0x1f7_5f60;
    pub const ALLOCATOR_CREATE: usize = 0x161_d080;
    pub const FENCE_CREATE: usize = 0x1d0_b2b0;

    pub const GFX_RING_ALLOC: usize = 0x4d9_f400;
    pub const COMPUTE_RING_ALLOC: usize = 0x4e3_2440;
    pub const ALLOCATOR_SERIAL: usize = 0x4e9_b520;
    pub const GFX_LIST_RECORD: usize = 0x4f2_02c0;
    pub const COMPUTE_LIST_RECORD: usize = 0x522_34f0;
    pub const REAPPLY_CACHED: usize = 0x5_75f0;
    pub const RESET_LIST: usize = 0x247_4cc0;
    pub const ACQUIRE_RING_COUNTER: usize = 0x247_4ca0;
    pub const INVALIDATE_GFX_SHADOW: usize = 0x4e4_cb00;
    pub const INVALIDATE_COMPUTE_SHADOW: usize = 0x4e4_cc00;
    pub const CHECK_HRESULT: usize = 0x4e9_b660;
    pub const SCOPE_OWNER: usize = 0x4de_8620;
    pub const SCOPE_ENTER: usize = 0x5c8_f990;
    pub const SCOPE_LEAVE: usize = 0x5c8_fa70;
    pub const RELEASE_SCOPE_ENTER: usize = 0x5c8_fa00;
    pub const RELEASE_SCOPE_LEAVE: usize = 0x221_a470;
    pub const HEAP_WRAPPER_READY: usize = 0x5eb_2760;
    pub const ALLOC_RESULTS: usize = 0x4f9_7130;
    pub const LIST_RING_INIT: usize = 0x1c7_4600;

    pub const DEVICE: usize = 0x875_9d00;
    pub const RING_RESOURCE: usize = 0x75d_f108;
    pub const RING_BASE: usize = 0x75d_f1b8;
    pub const RING_PAGES: usize = 0x75d_f1c0;
    pub const RING_PAGE_SIZE: usize = 0x75d_f1cc;
    pub const GFX_ALLOCATORS: usize = 0x75d_f220;
    pub const GFX_ALLOCATOR_HEAD: usize = 0x75d_f228;
    pub const COMPUTE_ALLOCATORS: usize = 0x75d_f240;
    pub const COMPUTE_ALLOCATOR_HEAD: usize = 0x75d_f248;
    pub const TABLE_INCREMENT: usize = 0x75e_7000;
    pub const GFX_LIST_POOL: usize = 0x75e_7360;
    pub const COMPUTE_LIST_POOL: usize = 0x75e_7370;
    pub const MAIN_HEAP_WRAPPER: usize = 0x75e_7378;
    pub const SAMPLER_HEAP_WRAPPER: usize = 0x75e_73c0;
    pub const BUFFER_HEAP_DESC: usize = 0x61e_cfb0;
    pub const READBACK_HEAP_PROPERTIES: usize = 0x61e_0708;
    pub const READBACK_SAMPLE: usize = 0x615_c080;
    pub const IID_ALLOCATOR: usize = 0x61e_0658;
    pub const IID_HEAP: usize = 0x61e_0628;
    pub const IID_FENCE: usize = 0x61e_0618;
    pub const IID_QUERY_HEAP: usize = 0x61e_06f8;
    pub const IID_RESOURCE: usize = 0x63f_a690;
    pub const GFX_ALLOCATOR_CALLBACK: usize = 0x555_df10;
    pub const COMPUTE_ALLOCATOR_CALLBACK: usize = 0x555_dea0;
    pub const HEAP_SCOPE: usize = 0x5eb_2730;
    pub const FENCE_SCOPE: usize = 0x588_65b0;
    pub const RELEASE_SCOPE: usize = 0x247_2fc0;
}

pub const HEAP_STATE_KEEPS_HEAPS: u8 = 3;
pub const PIPELINE_SYNC_ARGS: (u32, u32, u64, u64) = (0xc280, 0x2_0000, 0, 0xffff_ffff_ff00);
pub const FENCE_SHARED: u32 = 1;
pub const READBACK_STATE_COPY_DEST: u32 = 0x400;
pub const READBACK_BUFFER_SHAPE: u64 = 0x0001_0001_0000_0001;
const MAX_DESCRIPTOR_HEAPS: u64 = 8;

/// The word the list method at `PACKED_STATE` takes for the title's `value`.
pub const fn packed_state(value: u32) -> u32 {
    (value & 0xff00_00ff) | ((value << 8) & 0x00ff_0000) | ((value >> 8) & 0x0000_ff00)
}

/// One Step 4 list command, shaped like the call the host recorder makes for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Step4Cmd {
    DescriptorHeaps { heaps: Vec<u64> },
    PackedState { count: u32, value: u32 },
    PipelineSync { action: u32, scope: u32, object: u64, mask: u64 },
}

impl Step4Cmd {
    pub fn from_slot_call(call: &SlotCall, mem: &dyn Memory) -> Result<Self, ParityError> {
        let [a, b, c, d, ..] = call.args;
        Ok(match call.slot {
            list_slot::SET_DESCRIPTOR_HEAPS => Self::DescriptorHeaps {
                heaps: (0..(a as u32 as u64).min(MAX_DESCRIPTOR_HEAPS)).map(|index| mem.u64(b as usize + 8 * index as usize)).collect(),
            },
            list_slot::PACKED_STATE => Self::PackedState { count: mem.u32(a as usize), value: mem.u32(a as usize + 4) },
            list_slot::PIPELINE_SYNC => Self::PipelineSync { action: a as u32, scope: b as u32, object: c, mask: d },
            slot => return Err(ParityError::UnknownSlot { slot }),
        })
    }

    pub(crate) fn fields(&self) -> Named {
        match self {
            Self::DescriptorHeaps { heaps } => {
                let mut fields = scalars([("count", heaps.len() as u64)]);
                fields.extend(heaps.iter().enumerate().map(|(element, heap)| ("heap", element as u32, *heap)));
                ("DescriptorHeaps", fields)
            }
            Self::PackedState { count, value } => ("PackedState", scalars([("count", *count as u64), ("value", *value as u64)])),
            Self::PipelineSync { action, scope, object, mask } => (
                "PipelineSync",
                scalars([("action", *action as u64), ("scope", *scope as u64), ("object", *object), ("mask", *mask)]),
            ),
        }
    }
}

/// The host's Step 4 entry points; `apps/larp` fills it from `larp_gpu::sga_bridge`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Step4Bridge {
    pub set_descriptor_heaps: unsafe extern "system" fn(*mut c_void, u32, *const u64),
    pub set_packed_state: unsafe extern "system" fn(*mut c_void, *const u32),
    pub pipeline_sync: unsafe extern "system" fn(*mut c_void, u32, u32, u64, u64),
    pub register_allocator: unsafe extern "system" fn(*mut c_void, usize, *mut c_void),
    pub create_command_allocator: unsafe extern "system" fn(*mut c_void, u32, *const c_void, *mut *mut c_void) -> i32,
    pub create_descriptor_heap: unsafe extern "system" fn(*mut c_void, *const c_void, *const c_void, *mut *mut c_void) -> i32,
    pub descriptor_increment: unsafe extern "system" fn(*mut c_void, u32) -> u32,
    pub create_fence: unsafe extern "system" fn(*mut c_void, u64, u32, *const c_void, *mut *mut c_void) -> i32,
    pub create_query_heap: unsafe extern "system" fn(*mut c_void, *const c_void, *const c_void, *mut *mut c_void) -> i32,
    pub create_committed_resource: unsafe extern "system" fn(
        *mut c_void,
        *const c_void,
        u32,
        *const c_void,
        u32,
        *const c_void,
        *const c_void,
        *mut *mut c_void,
    ) -> i32,
    pub heap_cpu_start: unsafe extern "system" fn(*mut c_void) -> u64,
    pub heap_gpu_start: unsafe extern "system" fn(*mut c_void) -> u64,
    pub release: unsafe extern "system" fn(*mut c_void) -> u32,
}

pub type RingAllocFn = unsafe extern "win64" fn(*mut u8, u32, u32) -> *mut u8;
pub type SerialFn = unsafe extern "win64" fn(*mut u8) -> u32;
pub type RecordFn = unsafe extern "win64" fn(*mut u8) -> *mut u8;
pub type ContextFn = unsafe extern "win64" fn(*mut u8) -> u64;
pub type ResetFn = unsafe extern "win64" fn(u64, u64);
pub type CounterFn = unsafe extern "win64" fn(*mut u8, *mut u8, *mut u8);
pub type HresultFn = unsafe extern "win64" fn(i32);
pub type ScopeOwnerFn = unsafe extern "win64" fn() -> *mut u8;
pub type ScopeEnterFn = unsafe extern "win64" fn(*mut u8, usize, *const u64);
pub type ScopeLeaveFn = unsafe extern "win64" fn(*mut u8, usize);
pub type WrapperReadyFn = unsafe extern "win64" fn(*mut u8, *mut u8);
pub type AllocResultsFn = unsafe extern "win64" fn(u64) -> *mut u8;
pub type RingInitFn = unsafe extern "win64" fn(*mut u8, u32) -> u32;

/// The title functions the native bodies still call, and the breakpoint the title raises.
#[derive(Clone, Copy)]
pub struct Step4Title {
    pub gfx_ring_alloc: RingAllocFn,
    pub compute_ring_alloc: RingAllocFn,
    pub allocator_serial: SerialFn,
    pub gfx_list_record: RecordFn,
    pub compute_list_record: RecordFn,
    pub reapply_cached: ContextFn,
    pub reset_list: ResetFn,
    pub acquire_ring_counter: CounterFn,
    pub invalidate_gfx_shadow: ContextFn,
    pub invalidate_compute_shadow: ContextFn,
    pub check_hresult: HresultFn,
    pub scope_owner: ScopeOwnerFn,
    pub scope_enter: ScopeEnterFn,
    pub scope_leave: ScopeLeaveFn,
    pub release_scope_enter: ScopeEnterFn,
    pub release_scope_leave: ScopeLeaveFn,
    pub heap_wrapper_ready: WrapperReadyFn,
    pub alloc_results: AllocResultsFn,
    pub list_ring_init: RingInitFn,
    pub trap: fn(),
}

impl Step4Title {
    /// # Safety
    /// `base` must be the mapped image of the title build the Step 4 targets were cut from.
    pub unsafe fn from_image(base: usize) -> Self {
        unsafe fn at<F: Copy>(address: usize) -> F {
            const { assert!(size_of::<F>() == size_of::<usize>()) };
            unsafe { std::mem::transmute_copy::<usize, F>(&address) }
        }
        unsafe {
            Self {
                gfx_ring_alloc: at(base + title_rva::GFX_RING_ALLOC),
                compute_ring_alloc: at(base + title_rva::COMPUTE_RING_ALLOC),
                allocator_serial: at(base + title_rva::ALLOCATOR_SERIAL),
                gfx_list_record: at(base + title_rva::GFX_LIST_RECORD),
                compute_list_record: at(base + title_rva::COMPUTE_LIST_RECORD),
                reapply_cached: at(base + title_rva::REAPPLY_CACHED),
                reset_list: at(base + title_rva::RESET_LIST),
                acquire_ring_counter: at(base + title_rva::ACQUIRE_RING_COUNTER),
                invalidate_gfx_shadow: at(base + title_rva::INVALIDATE_GFX_SHADOW),
                invalidate_compute_shadow: at(base + title_rva::INVALIDATE_COMPUTE_SHADOW),
                check_hresult: at(base + title_rva::CHECK_HRESULT),
                scope_owner: at(base + title_rva::SCOPE_OWNER),
                scope_enter: at(base + title_rva::SCOPE_ENTER),
                scope_leave: at(base + title_rva::SCOPE_LEAVE),
                release_scope_enter: at(base + title_rva::RELEASE_SCOPE_ENTER),
                release_scope_leave: at(base + title_rva::RELEASE_SCOPE_LEAVE),
                heap_wrapper_ready: at(base + title_rva::HEAP_WRAPPER_READY),
                alloc_results: at(base + title_rva::ALLOC_RESULTS),
                list_ring_init: at(base + title_rva::LIST_RING_INIT),
                trap: sga_step3::breakpoint,
            }
        }
    }
}

/// Where the title keeps the globals, constants and labels the Step 4 bodies read or pass on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Addresses {
    pub device: usize,
    pub ring_resource: usize,
    pub ring_base: usize,
    pub ring_pages: usize,
    pub ring_page_size: usize,
    pub gfx_allocators: usize,
    pub gfx_allocator_head: usize,
    pub compute_allocators: usize,
    pub compute_allocator_head: usize,
    pub table_increment: usize,
    pub gfx_list_pool: usize,
    pub compute_list_pool: usize,
    pub main_heap_wrapper: usize,
    pub sampler_heap_wrapper: usize,
    pub buffer_heap_desc: usize,
    pub readback_heap_properties: usize,
    pub readback_sample: usize,
    pub iid_allocator: usize,
    pub iid_heap: usize,
    pub iid_fence: usize,
    pub iid_query_heap: usize,
    pub iid_resource: usize,
    pub gfx_allocator_callback: usize,
    pub compute_allocator_callback: usize,
    pub heap_scope: usize,
    pub fence_scope: usize,
    pub release_scope: usize,
}

impl Addresses {
    pub const fn from_image(base: usize) -> Self {
        Self {
            device: base + title_rva::DEVICE,
            ring_resource: base + title_rva::RING_RESOURCE,
            ring_base: base + title_rva::RING_BASE,
            ring_pages: base + title_rva::RING_PAGES,
            ring_page_size: base + title_rva::RING_PAGE_SIZE,
            gfx_allocators: base + title_rva::GFX_ALLOCATORS,
            gfx_allocator_head: base + title_rva::GFX_ALLOCATOR_HEAD,
            compute_allocators: base + title_rva::COMPUTE_ALLOCATORS,
            compute_allocator_head: base + title_rva::COMPUTE_ALLOCATOR_HEAD,
            table_increment: base + title_rva::TABLE_INCREMENT,
            gfx_list_pool: base + title_rva::GFX_LIST_POOL,
            compute_list_pool: base + title_rva::COMPUTE_LIST_POOL,
            main_heap_wrapper: base + title_rva::MAIN_HEAP_WRAPPER,
            sampler_heap_wrapper: base + title_rva::SAMPLER_HEAP_WRAPPER,
            buffer_heap_desc: base + title_rva::BUFFER_HEAP_DESC,
            readback_heap_properties: base + title_rva::READBACK_HEAP_PROPERTIES,
            readback_sample: base + title_rva::READBACK_SAMPLE,
            iid_allocator: base + title_rva::IID_ALLOCATOR,
            iid_heap: base + title_rva::IID_HEAP,
            iid_fence: base + title_rva::IID_FENCE,
            iid_query_heap: base + title_rva::IID_QUERY_HEAP,
            iid_resource: base + title_rva::IID_RESOURCE,
            gfx_allocator_callback: base + title_rva::GFX_ALLOCATOR_CALLBACK,
            compute_allocator_callback: base + title_rva::COMPUTE_ALLOCATOR_CALLBACK,
            heap_scope: base + title_rva::HEAP_SCOPE,
            fence_scope: base + title_rva::FENCE_SCOPE,
            release_scope: base + title_rva::RELEASE_SCOPE,
        }
    }

    const fn heap_of(wrapper: usize) -> usize {
        wrapper + heap_wrapper::HEAP
    }

    const fn list_pool(&self, class: ContextClass) -> usize {
        match class {
            ContextClass::Gfx => self.gfx_list_pool,
            ContextClass::Compute => self.compute_list_pool,
        }
    }

    const fn allocators(&self, class: ContextClass) -> (usize, usize, usize) {
        match class {
            ContextClass::Gfx => (self.gfx_allocators, self.gfx_allocator_head, self.gfx_allocator_callback),
            ContextClass::Compute => (self.compute_allocators, self.compute_allocator_head, self.compute_allocator_callback),
        }
    }
}

#[derive(Clone, Copy)]
pub struct Step4Runtime {
    pub title: Step4Title,
    pub at: Addresses,
    pub bridge: Step4Bridge,
}

static RUNTIME: OnceLock<Step4Runtime> = OnceLock::new();

unsafe fn read_at<T: Copy>(address: usize) -> T {
    unsafe { (address as *const T).read_unaligned() }
}

const POOL_INDEX: u64 = 0xffff_ffff;
const POOL_GENERATION: u64 = 1 << 32;

const fn pool_head_after(head: u64, next: u32) -> u64 {
    ((next as u64) | (head & !POOL_INDEX)).wrapping_add(POOL_GENERATION)
}

/// The native bodies, one per replaced title entry, on the object each is handed.
pub mod native {
    use super::*;

    unsafe fn ring_alloc(rt: &Step4Runtime, ctx: *mut u8, class: ContextClass, size: u32, align: u32) -> *mut u8 {
        unsafe {
            match class {
                ContextClass::Gfx => (rt.title.gfx_ring_alloc)(ctx, size, align),
                ContextClass::Compute => (rt.title.compute_ring_alloc)(ctx, size, align),
            }
        }
    }

    fn divided(rt: &Step4Runtime, value: u64, by: u64) -> u64 {
        value.checked_div(by).unwrap_or_else(|| {
            (rt.title.trap)();
            0
        })
    }

    pub unsafe fn ring_take(rt: &Step4Runtime, ring: *mut u8, ctx: *mut u8, allocator: *mut u8) -> *mut u8 {
        unsafe {
            let cursor: u32 = load(ring, list_ring::CURSOR);
            let slot = load::<*mut u8>(ring, list_ring::SLOTS).add(8 * cursor as usize);
            (rt.title.acquire_ring_counter)(ring.add(list_ring::COUNTER), ctx, allocator);
            (rt.title.reset_list)(load(slot, 0), load(allocator, allocator_entry::ALLOCATOR));
            let next = cursor.wrapping_add(1);
            let capacity: u32 = load(ring, list_ring::CAPACITY);
            store(ring, list_ring::CURSOR, if next < capacity { next } else { 0 });
            slot
        }
    }

    pub unsafe fn pool_pop(rt: &Step4Runtime, pool: *mut u8, allocator: *mut u8) -> *mut u8 {
        unsafe {
            let head = &*pool.add(list_pool::HEAD).cast::<AtomicU64>();
            let mut seen = head.load(SeqCst);
            loop {
                if load::<u32>(pool, list_pool::CAPACITY) <= seen as u32 {
                    return std::ptr::null_mut();
                }
                let entry = load::<*mut u8>(pool, list_pool::ENTRIES).add(list_pool::ENTRY_SIZE * (seen as u32 as usize));
                let after = pool_head_after(seen, load(entry, list_pool::ENTRY_NEXT));
                match head.compare_exchange(seen, after, SeqCst, SeqCst) {
                    Ok(_) => {
                        (rt.title.reset_list)(load(entry, 0), load(allocator, allocator_entry::ALLOCATOR));
                        return entry;
                    }
                    Err(now) => seen = now,
                }
            }
        }
    }

    unsafe fn pop_allocator(entries_at: usize, head_at: usize) -> *mut u8 {
        unsafe {
            let head = &*(head_at as *const AtomicU64);
            let mut seen = head.load(SeqCst);
            loop {
                let entry = read_at::<*mut u8>(entries_at).add(allocator_entry::SIZE * (seen as u32 as usize));
                let after = pool_head_after(seen, load(entry, allocator_entry::NEXT));
                match head.compare_exchange(seen, after, SeqCst, SeqCst) {
                    Ok(_) => return entry,
                    Err(now) => seen = now,
                }
            }
        }
    }

    unsafe fn adopt_allocator(rt: &Step4Runtime, buffer: *mut u8, ctx: *mut u8, class: ContextClass) -> *mut u8 {
        unsafe {
            let node = ring_alloc(rt, ctx, class, ring_page::NODE_SIZE, ring_page::NODE_ALIGN);
            let offset = (node as u64).wrapping_sub(read_at(rt.at.ring_base));
            let index = divided(rt, offset, read_at::<u32>(rt.at.ring_page_size) as u64) as u32;
            let page = read_at::<*mut u8>(rt.at.ring_pages).add(ring_page::SIZE * index as usize);
            store(buffer, buffer_field::RING_PAGE, page);
            store(node, ring_page::NODE_NEXT, load::<u64>(page, ring_page::NODES));
            store(page, ring_page::NODES, node);
            let (entries_at, head_at, callback) = rt.at.allocators(class);
            let allocator = pop_allocator(entries_at, head_at);
            (rt.bridge.register_allocator)(load(allocator, allocator_entry::ALLOCATOR), callback, ctx.cast());
            store(node, ring_page::NODE_ALLOCATOR, allocator);
            store(node, ring_page::NODE_SERIAL, (rt.title.allocator_serial)(allocator));
            store(buffer, buffer_field::ALLOCATOR, allocator);
            allocator
        }
    }

    pub unsafe fn set_heaps(rt: &Step4Runtime, buffer: *mut u8, class: ContextClass) {
        unsafe {
            let ctx = buffer.sub(class.command_buffer());
            let list: *mut c_void = load(buffer, buffer_field::COMMAND_LIST);
            if !list.is_null() && load::<u8>(ctx, ctx_field::HEAP_STATE) != HEAP_STATE_KEEPS_HEAPS {
                let heaps: [u64; 2] = [
                    read_at(Addresses::heap_of(rt.at.main_heap_wrapper)),
                    read_at(Addresses::heap_of(rt.at.sampler_heap_wrapper)),
                ];
                (rt.bridge.set_descriptor_heaps)(list, heaps.len() as u32, heaps.as_ptr());
            }
            buffer.add(buffer_field::TABLE_SHADOW).write_bytes(0, buffer_field::TABLE_SHADOW_LEN);
            buffer.add(buffer_field::HEAP_SHADOW).write_bytes(0, buffer_field::HEAP_SHADOW_LEN);
            match class {
                ContextClass::Gfx => (rt.title.invalidate_gfx_shadow)(ctx),
                ContextClass::Compute => (rt.title.invalidate_compute_shadow)(ctx),
            };
        }
    }

    pub unsafe fn ensure_list(rt: &Step4Runtime, buffer: *mut u8, class: ContextClass) -> u64 {
        unsafe {
            let ctx = buffer.sub(class.command_buffer());
            let mut allocator: *mut u8 = load(buffer, buffer_field::ALLOCATOR);
            if allocator.is_null() {
                allocator = adopt_allocator(rt, buffer, ctx, class);
            }
            let pool_at = rt.at.list_pool(class);
            let mut slot = pool_pop(rt, read_at(pool_at), allocator);
            let owner: *mut u8 = if slot.is_null() {
                let ring = buffer.add(buffer_field::LIST_RING);
                slot = ring_take(rt, ring, ctx, allocator);
                ring
            } else {
                read_at(pool_at)
            };
            let list: u64 = load(slot, 0);
            store(buffer, buffer_field::LIST_SLOT, slot);
            store(buffer, buffer_field::COMMAND_LIST, list);
            let record = match class {
                ContextClass::Gfx => (rt.title.gfx_list_record)(buffer),
                ContextClass::Compute => (rt.title.compute_list_record)(buffer),
            };
            store(record, list_record::CLOSED, 0u8);
            store(record, list_record::LIST, list);
            store(record, list_record::OWNER, owner);
            store(record, list_record::SLOT, slot);
            store(record, list_record::KICKED, 0u8);
            match class {
                ContextClass::Gfx => (rt.title.reapply_cached)(ctx),
                ContextClass::Compute => {
                    set_heaps(rt, buffer, ContextClass::Compute);
                    0
                }
            }
        }
    }

    pub unsafe fn table_alloc(rt: &Step4Runtime, buffer: *mut u8, out: *mut u8, count: u32, class: ContextClass) -> *mut u8 {
        unsafe {
            let increment: u32 = read_at(rt.at.table_increment);
            let table = ring_alloc(rt, buffer.sub(class.command_buffer()), class, count.wrapping_mul(increment), increment);
            store(out, 0, table);
            table
        }
    }

    unsafe fn gfx_list(rt: &Step4Runtime, ctx: *mut u8) -> *mut c_void {
        unsafe {
            let list: *mut c_void = load(ctx, ContextClass::Gfx.command_list());
            if !list.is_null() {
                return list;
            }
            ensure_list(rt, ctx.add(ContextClass::Gfx.command_buffer()), ContextClass::Gfx);
            load(ctx, ContextClass::Gfx.command_list())
        }
    }

    pub unsafe fn set_packed_state(rt: &Step4Runtime, ctx: *mut u8, value: u32) {
        unsafe {
            if load::<u32>(ctx, ctx_field::PACKED_STATE) == value {
                return;
            }
            let words = [1u32, packed_state(value)];
            (rt.bridge.set_packed_state)(gfx_list(rt, ctx), words.as_ptr());
            store(ctx, ctx_field::PACKED_STATE, value);
        }
    }

    pub unsafe fn pipeline_sync(rt: &Step4Runtime, ctx: *mut u8) {
        unsafe {
            let (action, scope, object, mask) = PIPELINE_SYNC_ARGS;
            (rt.bridge.pipeline_sync)(gfx_list(rt, ctx), action, scope, object, mask);
        }
    }

    pub unsafe fn allocator_create(rt: &Step4Runtime, entry: *mut u8, device: *mut c_void, kind: u32) -> *mut c_void {
        unsafe {
            let mut allocator = std::ptr::null_mut();
            if (rt.bridge.create_command_allocator)(device, kind, rt.at.iid_allocator as *const c_void, &mut allocator) < 0 {
                return std::ptr::null_mut();
            }
            store(entry, allocator_entry::ALLOCATOR, allocator);
            store(entry, allocator_entry::USERS, 1u32);
            store(entry, allocator_entry::PENDING, 0u32);
            store(entry, allocator_entry::KIND, kind);
            store(entry, allocator_entry::NEXT, 0u32);
            allocator
        }
    }

    // CreateDescriptorHeap reads the placement address and size directly after the heap words.
    #[repr(C)]
    struct HeapCreateDesc {
        words: [u32; 4],
        placement: [u64; 2],
    }

    pub unsafe fn heap_wrapper_create(rt: &Step4Runtime, wrapper: *mut u8, kind: u32, expected: u64, count: u64, flags: u32) {
        unsafe {
            let increment = (rt.bridge.descriptor_increment)(read_at(rt.at.device), kind) as u64;
            let scope = (rt.title.scope_owner)();
            let bytes = count.wrapping_mul(increment);
            let desc = HeapCreateDesc { words: [kind, count as u32, flags, 1], placement: [expected, bytes] };
            if expected != 0 {
                (rt.title.scope_enter)(scope, rt.at.heap_scope, desc.placement.as_ptr());
            }
            let mut heap = std::ptr::null_mut();
            let hr = (rt.bridge.create_descriptor_heap)(
                read_at(rt.at.device),
                (&raw const desc).cast(),
                rt.at.iid_heap as *const c_void,
                &mut heap,
            );
            if expected != 0 {
                (rt.title.scope_leave)(scope, rt.at.heap_scope);
            }
            store(wrapper, heap_wrapper::PLACED, (expected != 0) as u8);
            (rt.title.check_hresult)(hr);
            if hr < 0 {
                return;
            }
            store(wrapper, heap_wrapper::HEAP, heap);
            let start = (rt.bridge.heap_cpu_start)(heap);
            store(wrapper, heap_wrapper::CPU_START, start);
            if expected != 0 && start != expected {
                (rt.title.trap)();
            }
            store(wrapper, heap_wrapper::CPU_END, bytes.wrapping_add(start));
            store(wrapper, heap_wrapper::INCREMENT, increment);
            let delta = if flags & heap_wrapper::SHADER_VISIBLE != 0 {
                (rt.bridge.heap_gpu_start)(heap).wrapping_sub(start)
            } else {
                heap_wrapper::NO_GPU_DELTA
            };
            store(wrapper, heap_wrapper::GPU_DELTA, delta);
            (rt.title.heap_wrapper_ready)(wrapper, wrapper);
        }
    }

    pub unsafe fn main_heap_create(rt: &Step4Runtime, cpu_start: u64, byte_len: u64) {
        unsafe {
            let increment = (rt.bridge.descriptor_increment)(read_at(rt.at.device), 0) as u64;
            let count = divided(rt, byte_len, increment);
            heap_wrapper_create(rt, rt.at.main_heap_wrapper as *mut u8, 0, cpu_start, count, heap_wrapper::SHADER_VISIBLE);
        }
    }

    pub unsafe fn fence_create(rt: &Step4Runtime) -> *mut c_void {
        unsafe {
            let mut fence = std::ptr::null_mut();
            let scope = (rt.title.scope_owner)();
            (rt.title.scope_enter)(scope, rt.at.fence_scope, std::ptr::null());
            let hr = (rt.bridge.create_fence)(read_at(rt.at.device), 0, FENCE_SHARED, rt.at.iid_fence as *const c_void, &mut fence);
            (rt.title.check_hresult)(hr);
            if hr < 0 && !fence.is_null() {
                (rt.title.release_scope_enter)(scope, rt.at.release_scope, std::ptr::null());
                (rt.bridge.release)(fence);
                (rt.title.release_scope_leave)(scope, rt.at.release_scope);
                fence = std::ptr::null_mut();
            }
            (rt.title.scope_leave)(scope, rt.at.fence_scope);
            fence
        }
    }

    pub unsafe fn query_create(rt: &Step4Runtime, object: *mut u8) -> u8 {
        unsafe {
            let count: u32 = load(object, query_object::COUNT);
            let (heap_kind, tag) = match load::<u8>(object, query_object::KIND) {
                query_object::KIND_CPU => {
                    store(object, query_object::TAG, query_object::TAG_CPU);
                    let results = (rt.title.alloc_results)((count as u64) << 3);
                    store(object, query_object::HEAP, results);
                    store(object, query_object::RESULTS, results);
                    store(object, query_object::READBACK, 0u64);
                    return 1;
                }
                query_object::KIND_OCCLUSION => (query_object::HEAP_OCCLUSION, query_object::TAG_OCCLUSION),
                query_object::KIND_STATISTICS => (query_object::HEAP_STATISTICS, query_object::TAG_STATISTICS),
                _ => return 0,
            };
            store(object, query_object::TAG, tag);
            let heap_at = object.add(query_object::HEAP).cast::<*mut c_void>();
            let heap_desc = [heap_kind, count, 1];
            let hr = (rt.bridge.create_query_heap)(
                read_at(rt.at.device),
                heap_desc.as_ptr().cast(),
                rt.at.iid_query_heap as *const c_void,
                heap_at,
            );
            (rt.title.check_hresult)(hr);
            if hr < 0 {
                return 0;
            }
            let [kind, page, pool, creation]: [u32; 4] = read_at(rt.at.readback_heap_properties);
            let properties = [kind, page, pool, creation, 1];
            let stride = (load::<u16>(object, query_object::STRIDE) & query_object::STRIDE_MASK) as u32;
            let sample: u64 = read_at(rt.at.readback_sample);
            let buffer_desc = [1u64, 0, stride.wrapping_mul(count) as u64, READBACK_BUFFER_SHAPE, sample, sample, 0];
            let hr = (rt.bridge.create_committed_resource)(
                read_at(rt.at.device),
                properties.as_ptr().cast(),
                0,
                buffer_desc.as_ptr().cast(),
                READBACK_STATE_COPY_DEST,
                std::ptr::null(),
                rt.at.iid_resource as *const c_void,
                object.add(query_object::READBACK).cast(),
            );
            (rt.title.check_hresult)(hr);
            if hr < 0 {
                (rt.bridge.release)(heap_at.read_unaligned());
                return 0;
            }
            1
        }
    }

    pub unsafe fn buffer_init(rt: &Step4Runtime, buffer: *mut u8, class: ContextClass, tag: u8) -> u32 {
        unsafe {
            let ring_kind = match class {
                ContextClass::Gfx => 0,
                ContextClass::Compute => 2,
            };
            store(buffer, buffer_field::TAG, tag);
            let ready = (rt.title.list_ring_init)(buffer.add(buffer_field::LIST_RING), ring_kind);
            if ready as u8 == 0 {
                return ready;
            }
            let desc = HeapCreateDesc { words: read_at(rt.at.buffer_heap_desc), placement: [0; 2] };
            let heap_at = buffer.add(buffer_field::VIEW_HEAP).cast::<*mut c_void>();
            let hr = (rt.bridge.create_descriptor_heap)(
                read_at(rt.at.device),
                (&raw const desc).cast(),
                rt.at.iid_heap as *const c_void,
                heap_at,
            );
            (rt.title.check_hresult)(hr);
            if hr < 0 {
                (rt.title.trap)();
            }
            let mut handle = (rt.bridge.heap_cpu_start)(heap_at.read_unaligned());
            let increment = (rt.bridge.descriptor_increment)(read_at(rt.at.device), 0) as u64;
            let ring: u64 = read_at(rt.at.ring_resource);
            let records = buffer.sub(class.command_buffer()).add(ctx_field::CBV_RECORDS);
            for index in 0..cbv_record::COUNT {
                let record = records.add(cbv_record::SIZE * index);
                let header: u32 = load(record, cbv_record::HEADER);
                store(record, cbv_record::HEADER, ((header & cbv_record::HEADER_KEPT) | cbv_record::HEADER_RING) as u16);
                store(record, cbv_record::RESOURCE, ring);
                store(record, cbv_record::HANDLE, handle);
                handle = handle.wrapping_add(increment);
            }
            for (handles, count) in [
                (buffer_field::SRV_HANDLES, buffer_field::SRV_HANDLE_COUNT),
                (buffer_field::UAV_HANDLES, buffer_field::UAV_HANDLE_COUNT),
            ] {
                for index in 0..count {
                    store(buffer, handles + buffer_field::HANDLE_STRIDE * index, handle);
                    handle = handle.wrapping_add(increment);
                }
            }
            ready
        }
    }
}

/// The `extern "win64"` entries the detours jump to, named after the native body each runs.
pub mod entry {
    use super::{ContextClass, RUNTIME, c_void, native};

    pub extern "win64" fn list_ring_take(ring: *mut u8, ctx: *mut u8, allocator: *mut u8) -> *mut u8 {
        match RUNTIME.get() {
            Some(rt) => unsafe { native::ring_take(rt, ring, ctx, allocator) },
            None => std::ptr::null_mut(),
        }
    }

    pub extern "win64" fn list_pool_pop(pool: *mut u8, allocator: *mut u8) -> *mut u8 {
        match RUNTIME.get() {
            Some(rt) => unsafe { native::pool_pop(rt, pool, allocator) },
            None => std::ptr::null_mut(),
        }
    }

    pub extern "win64" fn ensure_gfx_list(buffer: *mut u8) -> u64 {
        match RUNTIME.get() {
            Some(rt) => unsafe { native::ensure_list(rt, buffer, ContextClass::Gfx) },
            None => 0,
        }
    }

    pub extern "win64" fn ensure_compute_list(buffer: *mut u8) {
        if let Some(rt) = RUNTIME.get() {
            unsafe { native::ensure_list(rt, buffer, ContextClass::Compute) };
        }
    }

    pub extern "win64" fn gfx_set_heaps(buffer: *mut u8) {
        if let Some(rt) = RUNTIME.get() {
            unsafe { native::set_heaps(rt, buffer, ContextClass::Gfx) }
        }
    }

    pub extern "win64" fn compute_set_heaps(buffer: *mut u8) {
        if let Some(rt) = RUNTIME.get() {
            unsafe { native::set_heaps(rt, buffer, ContextClass::Compute) }
        }
    }

    pub extern "win64" fn gfx_table_alloc(buffer: *mut u8, out: *mut u8, count: u32) -> *mut u8 {
        match RUNTIME.get() {
            Some(rt) => unsafe { native::table_alloc(rt, buffer, out, count, ContextClass::Gfx) },
            None => std::ptr::null_mut(),
        }
    }

    pub extern "win64" fn compute_table_alloc(buffer: *mut u8, out: *mut u8, count: u32) -> *mut u8 {
        match RUNTIME.get() {
            Some(rt) => unsafe { native::table_alloc(rt, buffer, out, count, ContextClass::Compute) },
            None => std::ptr::null_mut(),
        }
    }

    pub extern "win64" fn set_packed_state(ctx: *mut u8, value: u32) {
        if let Some(rt) = RUNTIME.get() {
            unsafe { native::set_packed_state(rt, ctx, value) }
        }
    }

    pub extern "win64" fn pipeline_sync(ctx: *mut u8) {
        if let Some(rt) = RUNTIME.get() {
            unsafe { native::pipeline_sync(rt, ctx) }
        }
    }

    pub extern "win64" fn query_create(object: *mut u8) -> u8 {
        match RUNTIME.get() {
            Some(rt) => unsafe { native::query_create(rt, object) },
            None => 0,
        }
    }

    pub extern "win64" fn heap_wrapper_create(wrapper: *mut u8, kind: u32, expected: u64, count: u64, flags: u32) {
        if let Some(rt) = RUNTIME.get() {
            unsafe { native::heap_wrapper_create(rt, wrapper, kind, expected, count, flags) }
        }
    }

    pub extern "win64" fn main_heap_create(cpu_start: u64, byte_len: u64) {
        if let Some(rt) = RUNTIME.get() {
            unsafe { native::main_heap_create(rt, cpu_start, byte_len) }
        }
    }

    pub extern "win64" fn gfx_buffer_init(buffer: *mut u8) -> u32 {
        match RUNTIME.get() {
            Some(rt) => unsafe { native::buffer_init(rt, buffer, ContextClass::Gfx, 0) },
            None => 0,
        }
    }

    pub extern "win64" fn compute_buffer_init(buffer: *mut u8, tag: u8) -> u32 {
        match RUNTIME.get() {
            Some(rt) => unsafe { native::buffer_init(rt, buffer, ContextClass::Compute, tag) },
            None => 0,
        }
    }

    pub extern "win64" fn allocator_create(entry: *mut u8, device: *mut c_void, kind: u32) -> *mut c_void {
        match RUNTIME.get() {
            Some(rt) => unsafe { native::allocator_create(rt, entry, device, kind) },
            None => std::ptr::null_mut(),
        }
    }

    pub extern "win64" fn fence_create() -> *mut c_void {
        match RUNTIME.get() {
            Some(rt) => unsafe { native::fence_create(rt) },
            None => std::ptr::null_mut(),
        }
    }
}

/// What a Step 4 entry does, which decides its native body and what the live check compares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step4Kind {
    RingTake,
    PoolPop,
    EnsureList(ContextClass),
    SetHeaps(ContextClass),
    TableAlloc(ContextClass),
    PackedState,
    PipelineSync,
    QueryCreate,
    HeapWrapperCreate,
    MainHeapCreate,
    BufferInit(ContextClass),
    AllocatorCreate,
    FenceCreate,
}

impl Step4Kind {
    /// The list methods the entry itself calls; methods its callees call belong to their own entries.
    pub const fn slots(self) -> &'static [usize] {
        match self {
            Self::SetHeaps(_) => &[list_slot::SET_DESCRIPTOR_HEAPS],
            Self::PackedState => &[list_slot::PACKED_STATE],
            Self::PipelineSync => &[list_slot::PIPELINE_SYNC],
            _ => &[],
        }
    }

    /// The device vtable slots the entry calls itself; those its callees call belong to their own entries.
    pub const fn device_slots(self) -> &'static [usize] {
        match self {
            Self::QueryCreate => &[device_slot::CREATE_QUERY_HEAP, device_slot::CREATE_COMMITTED_RESOURCE],
            Self::HeapWrapperCreate => &[device_slot::DESCRIPTOR_INCREMENT, device_slot::CREATE_DESCRIPTOR_HEAP],
            Self::MainHeapCreate => &[device_slot::DESCRIPTOR_INCREMENT],
            Self::BufferInit(_) => &[device_slot::CREATE_DESCRIPTOR_HEAP, device_slot::DESCRIPTOR_INCREMENT],
            Self::AllocatorCreate => &[device_slot::CREATE_COMMAND_ALLOCATOR],
            Self::FenceCreate => &[device_slot::CREATE_FENCE],
            _ => &[],
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::RingTake => "RingTake",
            Self::PoolPop => "PoolPop",
            Self::EnsureList(_) => "EnsureList",
            Self::SetHeaps(_) => "SetHeaps",
            Self::TableAlloc(_) => "TableAlloc",
            Self::PackedState => "PackedState",
            Self::PipelineSync => "PipelineSync",
            Self::QueryCreate => "QueryCreate",
            Self::HeapWrapperCreate => "HeapWrapperCreate",
            Self::MainHeapCreate => "MainHeapCreate",
            Self::BufferInit(_) => "BufferInit",
            Self::AllocatorCreate => "AllocatorCreate",
            Self::FenceCreate => "FenceCreate",
        }
    }
}

/// One Step 4 entry this layer replaces: its baked detour and what it does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step4Target {
    pub baked: Baked,
    pub kind: Step4Kind,
}

const fn target(rva: usize, export: &'static str, hex: &str, kind: Step4Kind) -> Step4Target {
    Step4Target { baked: Baked { rva, export, prologue: prologue(hex) }, kind }
}

pub static NATIVE_TARGETS: [Step4Target; 17] = [
    target(
        title_rva::LIST_RING_TAKE,
        "nvi_sga_list_ring_take_2474c50",
        "41565657534883ec28448b7120488b41084889cf4883c118",
        Step4Kind::RingTake,
    ),
    target(
        title_rva::LIST_POOL_POP,
        "nvi_sga_list_pool_pop_2474be0",
        "5657534883ec204c8b49104531c049ba00000000ffffffff",
        Step4Kind::PoolPop,
    ),
    target(
        title_rva::ENSURE_GFX_LIST,
        "nvi_sga_ensure_gfx_list_188430",
        "41565657534883ec284c8b71084889cf488db180d8feff4d",
        Step4Kind::EnsureList(ContextClass::Gfx),
    ),
    target(
        title_rva::ENSURE_COMPUTE_LIST,
        "nvi_sga_ensure_cmp_list_2474a90",
        "41565657534883ec284c8b71084889cf488db100ddfeff4d",
        Step4Kind::EnsureList(ContextClass::Compute),
    ),
    target(
        title_rva::GFX_SET_HEAPS,
        "nvi_sga_gfx_set_heaps_4e4ca80",
        "564883ec30488b41484885c0743e80b915fbffff03743548",
        Step4Kind::SetHeaps(ContextClass::Gfx),
    ),
    target(
        title_rva::COMPUTE_SET_HEAPS,
        "nvi_sga_cmp_set_heaps_4e89d80",
        "564883ec30488b41484885c0752ec5f857c0c5fc118100fa",
        Step4Kind::SetHeaps(ContextClass::Compute),
    ),
    target(
        title_rva::GFX_TABLE_ALLOC,
        "nvi_sga_gfx_table_alloc_2484aa0",
        "564883ec204489c0448b05512516054889d64881c180d8fe",
        Step4Kind::TableAlloc(ContextClass::Gfx),
    ),
    target(
        title_rva::COMPUTE_TABLE_ALLOC,
        "nvi_sga_cmp_table_alloc_248ca60",
        "564883ec204489c0448b0591a515054889d64881c100ddfe",
        Step4Kind::TableAlloc(ContextClass::Compute),
    ),
    target(
        title_rva::SET_PACKED_STATE,
        "nvi_sga_set_packed_state_248c1b0",
        "56574883ec383991307a0400746389d04889cf89d189d681",
        Step4Kind::PackedState,
    ),
    target(
        title_rva::PIPELINE_SYNC,
        "nvi_sga_pipeline_sync_1560960",
        "564883ec304889ce488b89c82701004885c9742d488b0148",
        Step4Kind::PipelineSync,
    ),
    target(
        title_rva::QUERY_CREATE,
        "nvi_sga_query_create_2481aa0",
        "5657534881eca00000004889ce0fb6493a83f9027528c746",
        Step4Kind::QueryCreate,
    ),
    target(
        title_rva::HEAP_WRAPPER_CREATE,
        "nvi_sga_heap_wrapper_create_1cf3280",
        "415741564154565755534883ec50448bbc24b00000004889",
        Step4Kind::HeapWrapperCreate,
    ),
    target(
        title_rva::MAIN_HEAP_CREATE,
        "nvi_sga_main_heap_create_5cabb00",
        "56574883ec284889cf488b0df0e1aa024889d631d2488b01",
        Step4Kind::MainHeapCreate,
    ),
    target(
        title_rva::GFX_BUFFER_INIT,
        "nvi_sga_gfx_buffer_init_1c744f0",
        "565755534883ec384889cec601004883c12031d2e8f70000",
        Step4Kind::BufferInit(ContextClass::Gfx),
    ),
    target(
        title_rva::COMPUTE_BUFFER_INIT,
        "nvi_sga_cmp_buffer_init_1f75f60",
        "565755534883ec3888114889ce4883c120ba02000000e885",
        Step4Kind::BufferInit(ContextClass::Compute),
    ),
    target(
        title_rva::ALLOCATOR_CREATE,
        "nvi_sga_allocator_create_161d080",
        "56574883ec28488b024489c64889cf4889d14c8d05bf35bc",
        Step4Kind::AllocatorCreate,
    ),
    target(
        title_rva::FENCE_CREATE,
        "nvi_sga_fence_create_1d0b2b0",
        "56574883ec38488d7c243048c70700000000e859d30d0348",
        Step4Kind::FenceCreate,
    ),
];

/// The batch 1 entries of the Step 4 spec that stay with the title, on top of the Step 3 ones Step 4 leaves there.
pub static DEFERRED: [Deferred; 2] = [
    Deferred {
        rva: 0x1e8_6440,
        name: "desc_region_init",
        size: 1200,
        prologue: prologue("5541574156415541545657534881ec98000000488dac2480"),
        d3d12: "the device's placed-memory method (0x428) behind the descriptor regions",
        why: "places the regions in 32-bit addressed title memory; that placement belongs to the reverse-address owner",
    },
    Deferred {
        rva: 0x247_ac20,
        name: "ring_page_table_init",
        size: 232,
        prologue: prologue("5657534883ec204489c048890d8745160589159145160544"),
        d3d12: "none",
        why: "fills the title's own page table and calls no object; the spec keeps the title body",
    },
];

/// Every specified entry Step 4 leaves to the title: the Step 3 ones it does not take over, then its own.
pub fn deferred() -> impl Iterator<Item = &'static Deferred> {
    sga_step3::DEFERRED.iter().filter(|entry| !is_native_rva(entry.rva)).chain(&DEFERRED)
}

pub fn native_target(rva: usize) -> Option<&'static Step4Target> {
    NATIVE_TARGETS.iter().find(|target| target.baked.rva == rva)
}

pub fn is_native_rva(rva: usize) -> bool {
    native_target(rva).is_some()
}

pub fn native_entry(rva: usize) -> Option<usize> {
    let entry = match rva {
        title_rva::LIST_RING_TAKE => entry::list_ring_take as *const (),
        title_rva::LIST_POOL_POP => entry::list_pool_pop as *const (),
        title_rva::ENSURE_GFX_LIST => entry::ensure_gfx_list as *const (),
        title_rva::ENSURE_COMPUTE_LIST => entry::ensure_compute_list as *const (),
        title_rva::GFX_SET_HEAPS => entry::gfx_set_heaps as *const (),
        title_rva::COMPUTE_SET_HEAPS => entry::compute_set_heaps as *const (),
        title_rva::GFX_TABLE_ALLOC => entry::gfx_table_alloc as *const (),
        title_rva::COMPUTE_TABLE_ALLOC => entry::compute_table_alloc as *const (),
        title_rva::SET_PACKED_STATE => entry::set_packed_state as *const (),
        title_rva::PIPELINE_SYNC => entry::pipeline_sync as *const (),
        title_rva::QUERY_CREATE => entry::query_create as *const (),
        title_rva::HEAP_WRAPPER_CREATE => entry::heap_wrapper_create as *const (),
        title_rva::MAIN_HEAP_CREATE => entry::main_heap_create as *const (),
        title_rva::GFX_BUFFER_INIT => entry::gfx_buffer_init as *const (),
        title_rva::COMPUTE_BUFFER_INIT => entry::compute_buffer_init as *const (),
        title_rva::ALLOCATOR_CREATE => entry::allocator_create as *const (),
        title_rva::FENCE_CREATE => entry::fence_create as *const (),
        _ => return None,
    };
    Some(entry as usize)
}

/// The list whose function table shows the entry's own list calls, or zero when it makes none.
pub(crate) fn watched_list(mem: &dyn Memory, target: &Step4Target, first: u64) -> usize {
    let first = first as usize;
    match target.kind {
        Step4Kind::SetHeaps(_) => mem.u64(first + buffer_field::COMMAND_LIST) as usize,
        Step4Kind::PackedState | Step4Kind::PipelineSync => mem.u64(first + ContextClass::Gfx.command_list()) as usize,
        _ => 0,
    }
}

/// The list calls the title entry makes itself when called with `args`, read without changing anything.
pub(crate) fn forecast(mem: &dyn Memory, at: &Addresses, target: &Step4Target, args: [u64; 2]) -> Vec<Step4Cmd> {
    let first = args[0] as usize;
    match target.kind {
        Step4Kind::SetHeaps(class) => {
            let keeps = mem.u8(first - class.command_buffer() + ctx_field::HEAP_STATE) == HEAP_STATE_KEEPS_HEAPS;
            if mem.u64(first + buffer_field::COMMAND_LIST) == 0 || keeps {
                return Vec::new();
            }
            let heaps = [at.main_heap_wrapper, at.sampler_heap_wrapper].map(|wrapper| mem.u64(Addresses::heap_of(wrapper)));
            vec![Step4Cmd::DescriptorHeaps { heaps: heaps.to_vec() }]
        }
        Step4Kind::PackedState if mem.u32(first + ctx_field::PACKED_STATE) == args[1] as u32 => Vec::new(),
        Step4Kind::PackedState => vec![Step4Cmd::PackedState { count: 1, value: packed_state(args[1] as u32) }],
        Step4Kind::PipelineSync => {
            let (action, scope, object, mask) = PIPELINE_SYNC_ARGS;
            vec![Step4Cmd::PipelineSync { action, scope, object, mask }]
        }
        _ => Vec::new(),
    }
}

/// What an entry's arguments point at before the title body runs, for the fields that body overwrites.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Before {
    words: [u64; 6],
}

pub(crate) fn snapshot(mem: &dyn Memory, at: &Addresses, target: &Step4Target, args: [u64; 5]) -> Before {
    let first = args[0] as usize;
    let words = match target.kind {
        Step4Kind::HeapWrapperCreate => [mem.u64(Addresses::heap_of(first)), 0, 0, 0, 0, 0],
        Step4Kind::MainHeapCreate => [mem.u64(Addresses::heap_of(at.main_heap_wrapper)), 0, 0, 0, 0, 0],
        Step4Kind::RingTake => [
            mem.u32(first + list_ring::CURSOR) as u64,
            mem.u64(first + list_ring::SLOTS),
            mem.u32(first + list_ring::CAPACITY) as u64,
            0,
            0,
            0,
        ],
        Step4Kind::EnsureList(_) => [mem.u64(first + buffer_field::ALLOCATOR), 0, 0, 0, 0, 0],
        Step4Kind::AllocatorCreate => std::array::from_fn(|word| mem.u64(first + 8 * word)),
        Step4Kind::QueryCreate => [mem.u32(first + query_object::TAG) as u64, 0, 0, 0, 0, 0],
        _ => [0; 6],
    };
    Before { words }
}

fn heap_wrapper_state(mem: &dyn Memory, wrapper: usize, before: &Before, expected: u64, count: u64, flags: u32) -> (Fields, Fields) {
    let placed = (expected != 0) as u64;
    let mut native = scalars([("placed", placed)]);
    let mut xbox = scalars([("placed", mem.u8(wrapper + heap_wrapper::PLACED) as u64)]);
    if mem.u64(wrapper + heap_wrapper::HEAP) == before.words[0] {
        return (native, xbox);
    }
    let start = mem.u64(wrapper + heap_wrapper::CPU_START);
    let delta = mem.u64(wrapper + heap_wrapper::GPU_DELTA);
    let end = count.wrapping_mul(mem.u64(wrapper + heap_wrapper::INCREMENT)).wrapping_add(start);
    let visible = flags & heap_wrapper::SHADER_VISIBLE != 0;
    native.extend(scalars([
        ("cpu_start", if expected != 0 { expected } else { start }),
        ("cpu_end", end),
        ("gpu_delta", if visible { delta } else { heap_wrapper::NO_GPU_DELTA }),
    ]));
    xbox.extend(scalars([("cpu_start", start), ("cpu_end", mem.u64(wrapper + heap_wrapper::CPU_END)), ("gpu_delta", delta)]));
    (native, xbox)
}

fn buffer_init_state(mem: &dyn Memory, at: &Addresses, class: ContextClass, args: [u64; 5], result: u64) -> (Fields, Fields) {
    let buffer = args[0] as usize;
    let tag = match class {
        ContextClass::Gfx => 0,
        ContextClass::Compute => args[1] as u8,
    };
    let mut native = scalars([("tag", tag as u64)]);
    let mut xbox = scalars([("tag", mem.u8(buffer + buffer_field::TAG) as u64)]);
    if result as u8 == 0 {
        return (native, xbox);
    }
    native.push(("view_heap", 0, 1));
    xbox.push(("view_heap", 0, (mem.u64(buffer + buffer_field::VIEW_HEAP) != 0) as u64));
    let record = |index: usize| buffer - class.command_buffer() + ctx_field::CBV_RECORDS + cbv_record::SIZE * index;
    let ring = mem.u64(at.ring_resource);
    let mut handle = mem.u64(record(0) + cbv_record::HANDLE);
    let step = mem.u64(record(1) + cbv_record::HANDLE).wrapping_sub(handle);
    for index in 0..cbv_record::COUNT {
        let (element, here) = (index as u32, record(index));
        native.extend([("cbv_header", element, cbv_record::HEADER_RING as u64), ("cbv_resource", element, ring), ("cbv_handle", element, handle)]);
        xbox.extend([
            ("cbv_header", element, (mem.u32(here + cbv_record::HEADER) & !cbv_record::HEADER_KEPT) as u64),
            ("cbv_resource", element, mem.u64(here + cbv_record::RESOURCE)),
            ("cbv_handle", element, mem.u64(here + cbv_record::HANDLE)),
        ]);
        handle = handle.wrapping_add(step);
    }
    for (name, handles, count) in [
        ("srv_handle", buffer_field::SRV_HANDLES, buffer_field::SRV_HANDLE_COUNT),
        ("uav_handle", buffer_field::UAV_HANDLES, buffer_field::UAV_HANDLE_COUNT),
    ] {
        for index in 0..count {
            native.push((name, index as u32, handle));
            xbox.push((name, index as u32, mem.u64(buffer + handles + buffer_field::HANDLE_STRIDE * index)));
            handle = handle.wrapping_add(step);
        }
    }
    (native, xbox)
}

fn query_create_state(mem: &dyn Memory, object: usize, before: &Before, result: u64) -> (Fields, Fields) {
    let done = (result as u8 != 0) as u64;
    let set = |field: usize| (mem.u64(object + field) != 0) as u64;
    let tag = mem.u32(object + query_object::TAG) as u64;
    let gpu = |wanted: u32| {
        let made = scalars([("tag", wanted as u64), ("heap", done), ("readback", done)]);
        let seen = scalars([("tag", tag), ("heap", done & set(query_object::HEAP)), ("readback", done & set(query_object::READBACK))]);
        (made, seen)
    };
    match mem.u8(object + query_object::KIND) {
        query_object::KIND_CPU => (
            scalars([("done", 1), ("tag", query_object::TAG_CPU as u64), ("results", mem.u64(object + query_object::HEAP)), ("readback", 0)]),
            scalars([
                ("done", done),
                ("tag", tag),
                ("results", mem.u64(object + query_object::RESULTS)),
                ("readback", mem.u64(object + query_object::READBACK)),
            ]),
        ),
        query_object::KIND_OCCLUSION => gpu(query_object::TAG_OCCLUSION),
        query_object::KIND_STATISTICS => gpu(query_object::TAG_STATISTICS),
        _ => (scalars([("done", 0), ("tag", before.words[0])]), scalars([("done", done), ("tag", tag)])),
    }
}

fn state(mem: &dyn Memory, at: &Addresses, target: &Step4Target, args: [u64; 5], before: &Before, result: u64) -> (Fields, Fields) {
    let [a, b, c, d, e] = args;
    let first = a as usize;
    match target.kind {
        Step4Kind::RingTake => {
            let [cursor, slots, capacity, ..] = before.words;
            let next = cursor + 1;
            (
                scalars([("slot", slots.wrapping_add(8 * cursor)), ("cursor", if next < capacity { next } else { 0 })]),
                scalars([("slot", result), ("cursor", mem.u32(first + list_ring::CURSOR) as u64)]),
            )
        }
        Step4Kind::PoolPop => {
            let offset = result.wrapping_sub(mem.u64(first + list_pool::ENTRIES));
            let stride = list_pool::ENTRY_SIZE as u64;
            let pooled = offset % stride == 0 && offset / stride < mem.u32(first + list_pool::CAPACITY) as u64;
            (scalars([("empty_or_pooled", 1)]), scalars([("empty_or_pooled", (result == 0 || pooled) as u64)]))
        }
        Step4Kind::EnsureList(_) => {
            let slot = mem.u64(first + buffer_field::LIST_SLOT) as usize;
            let allocator = mem.u64(first + buffer_field::ALLOCATOR);
            let kept = allocator != 0 && (before.words[0] == 0 || before.words[0] == allocator);
            (
                scalars([("list", if slot == 0 { 0 } else { mem.u64(slot) }), ("allocator_kept", 1)]),
                scalars([("list", mem.u64(first + buffer_field::COMMAND_LIST)), ("allocator_kept", kept as u64)]),
            )
        }
        Step4Kind::SetHeaps(_) => {
            let table = (0..buffer_field::TABLE_SHADOW_LEN / 8).map(|word| ("table_shadow", word, buffer_field::TABLE_SHADOW + 8 * word));
            let heap = (0..buffer_field::HEAP_SHADOW_LEN / 8).map(|word| ("heap_shadow", word, buffer_field::HEAP_SHADOW + 8 * word));
            let words: Vec<(&'static str, usize, usize)> = table.chain(heap).collect();
            (
                words.iter().map(|(name, word, _)| (*name, *word as u32, 0)).collect(),
                words.iter().map(|(name, word, offset)| (*name, *word as u32, mem.u64(first + offset))).collect(),
            )
        }
        Step4Kind::TableAlloc(_) => (scalars([("table", result)]), scalars([("table", mem.u64(b as usize))])),
        Step4Kind::PackedState => {
            (scalars([("applied", b as u32 as u64)]), scalars([("applied", mem.u32(first + ctx_field::PACKED_STATE) as u64)]))
        }
        Step4Kind::PipelineSync | Step4Kind::FenceCreate => (Fields::new(), Fields::new()),
        Step4Kind::QueryCreate => query_create_state(mem, first, before, result),
        Step4Kind::HeapWrapperCreate => heap_wrapper_state(mem, first, before, c, d, e as u32),
        Step4Kind::MainHeapCreate => {
            let wrapper = at.main_heap_wrapper;
            let count = b.checked_div(mem.u64(wrapper + heap_wrapper::INCREMENT)).unwrap_or(0);
            heap_wrapper_state(mem, wrapper, before, a, count, heap_wrapper::SHADER_VISIBLE)
        }
        Step4Kind::BufferInit(class) => buffer_init_state(mem, at, class, args, result),
        Step4Kind::AllocatorCreate if result == 0 => (
            before.words.iter().enumerate().map(|(word, value)| ("entry", word as u32, *value)).collect(),
            (0..before.words.len()).map(|word| ("entry", word as u32, mem.u64(first + 8 * word))).collect(),
        ),
        Step4Kind::AllocatorCreate => {
            let word = |field: usize| mem.u32(first + field) as u64;
            (
                scalars([("allocator", result), ("users", 1), ("pending", 0), ("kind", c as u32 as u64), ("next", 0)]),
                scalars([
                    ("allocator", mem.u64(first + allocator_entry::ALLOCATOR)),
                    ("users", word(allocator_entry::USERS)),
                    ("pending", word(allocator_entry::PENDING)),
                    ("kind", word(allocator_entry::KIND)),
                    ("next", word(allocator_entry::NEXT)),
                ]),
            )
        }
    }
}

/// Taps the function table of the device a B1 creator calls, and tells whether its calls are heard.
///
/// # Safety
/// The device pointer for `kind` must be null or point at a live title device.
pub(crate) unsafe fn tap_device(mem: &dyn Memory, at: &Addresses, kind: Step4Kind, args: [u64; 5]) -> bool {
    let device = match kind {
        Step4Kind::AllocatorCreate => args[1] as usize,
        _ if !kind.device_slots().is_empty() && at.device != 0 => mem.u64(at.device) as usize,
        _ => 0,
    };
    let table = if device == 0 { 0 } else { mem.u64(device) as usize };
    table != 0 && unsafe { DeviceTap::install(table) }
}

fn committed_resource_fields(props: [u64; 5], heap_flags: u32, desc: [u64; 7], state: u32, clear: u64, iid: u64) -> Named {
    let mut fields = scalars([("heap_flags", heap_flags as u64), ("state", state as u64), ("clear", clear), ("iid", iid)]);
    fields.extend(props.into_iter().enumerate().map(|(i, v)| ("props", i as u32, v)));
    fields.extend(desc.into_iter().enumerate().map(|(i, v)| ("desc", i as u32, v)));
    ("CreateCommittedResource", fields)
}

/// Decodes one tapped Step 4 B1 device call into comparable named fields (masking u32 args and struct padding).
pub(crate) fn decode_device_call(call: &DeviceCall, mem: &dyn Memory) -> Named {
    let [a, b, c, d, e, f, _] = call.args;
    let dwords = |ptr: u64, count: usize| -> Vec<u64> {
        if ptr == 0 { vec![0; count] } else { (0..count).map(|i| mem.u32(ptr as usize + 4 * i) as u64).collect() }
    };
    match call.slot {
        device_slot::CREATE_COMMAND_ALLOCATOR => {
            ("CreateCommandAllocator", scalars([("kind", a as u32 as u64), ("iid", b)]))
        }
        device_slot::CREATE_DESCRIPTOR_HEAP => {
            let desc = dwords(a, 4);
            (
                "CreateDescriptorHeap",
                scalars([("kind", desc[0]), ("count", desc[1]), ("flags", desc[2]), ("node_mask", desc[3]), ("iid", b)]),
            )
        }
        device_slot::DESCRIPTOR_INCREMENT => ("DescriptorIncrement", scalars([("kind", a as u32 as u64)])),
        device_slot::CREATE_COMMITTED_RESOURCE => {
            let props: [u64; 5] = if a == 0 { [0; 5] } else { std::array::from_fn(|i| mem.u32(a as usize + 4 * i) as u64) };
            let mut desc: [u64; 7] = if c == 0 { [0; 7] } else { std::array::from_fn(|i| mem.u64(c as usize + 8 * i)) };
            desc[0] &= u32::MAX as u64;
            desc[6] &= u32::MAX as u64;
            committed_resource_fields(props, b as u32, desc, d as u32, e, f)
        }
        device_slot::CREATE_FENCE => ("CreateFence", scalars([("initial", a), ("flags", b as u32 as u64), ("iid", c)])),
        device_slot::CREATE_QUERY_HEAP => {
            let desc = dwords(a, 3);
            ("CreateQueryHeap", scalars([("kind", desc[0]), ("count", desc[1]), ("node_mask", desc[2]), ("iid", b)]))
        }
        _ => ("UnknownDevice", scalars([("slot", call.slot as u64)])),
    }
}

/// The device calls a Step 4 B1 creator makes itself, or `None` when a failed GPU creation stops
/// early and cannot be compared without knowing which step failed.
pub(crate) fn device_forecast(
    mem: &dyn Memory,
    at: &Addresses,
    target: &Step4Target,
    args: [u64; 5],
    result: u64,
) -> Option<Vec<Named>> {
    let [a, b, c, d, e] = args;
    let first = a as usize;
    let inc = |kind: u32| ("DescriptorIncrement", scalars([("kind", kind as u64)]));
    let desc_heap = |desc: [u32; 4]| {
        (
            "CreateDescriptorHeap",
            scalars([
                ("kind", desc[0] as u64),
                ("count", desc[1] as u64),
                ("flags", desc[2] as u64),
                ("node_mask", desc[3] as u64),
                ("iid", at.iid_heap as u64),
            ]),
        )
    };
    Some(match target.kind {
        Step4Kind::QueryCreate => {
            let count = mem.u32(first + query_object::COUNT);
            let heap_kind = match mem.u8(first + query_object::KIND) {
                query_object::KIND_OCCLUSION => query_object::HEAP_OCCLUSION,
                query_object::KIND_STATISTICS => query_object::HEAP_STATISTICS,
                _ => return Some(Vec::new()),
            };
            if result as u8 == 0 {
                return None;
            }
            let props = [
                mem.u32(at.readback_heap_properties) as u64,
                mem.u32(at.readback_heap_properties + 4) as u64,
                mem.u32(at.readback_heap_properties + 8) as u64,
                mem.u32(at.readback_heap_properties + 12) as u64,
                1,
            ];
            let stride = (mem.u16(first + query_object::STRIDE) & query_object::STRIDE_MASK) as u32;
            let sample = mem.u64(at.readback_sample);
            let desc = [1u64, 0, stride.wrapping_mul(count) as u64, READBACK_BUFFER_SHAPE, sample, sample, 0];
            vec![
                (
                    "CreateQueryHeap",
                    scalars([
                        ("kind", heap_kind as u64),
                        ("count", count as u64),
                        ("node_mask", 1),
                        ("iid", at.iid_query_heap as u64),
                    ]),
                ),
                committed_resource_fields(props, 0, desc, READBACK_STATE_COPY_DEST, 0, at.iid_resource as u64),
            ]
        }
        Step4Kind::HeapWrapperCreate => vec![inc(b as u32), desc_heap([b as u32, d as u32, e as u32, 1])],
        Step4Kind::MainHeapCreate => vec![inc(0)],
        Step4Kind::BufferInit(_) if result as u8 == 0 => Vec::new(),
        Step4Kind::BufferInit(_) => {
            let desc = [
                mem.u32(at.buffer_heap_desc),
                mem.u32(at.buffer_heap_desc + 4),
                mem.u32(at.buffer_heap_desc + 8),
                mem.u32(at.buffer_heap_desc + 12),
            ];
            vec![desc_heap(desc), inc(0)]
        }
        Step4Kind::AllocatorCreate => {
            vec![("CreateCommandAllocator", scalars([("kind", c as u32 as u64), ("iid", at.iid_allocator as u64)]))]
        }
        Step4Kind::FenceCreate => {
            vec![("CreateFence", scalars([("initial", 0), ("flags", FENCE_SHARED as u64), ("iid", at.iid_fence as u64)]))]
        }
        _ => Vec::new(),
    })
}

/// The fields the title body left that the native body would have left differently.
pub(crate) fn state_drift(
    mem: &dyn Memory,
    at: &Addresses,
    target: &Step4Target,
    args: [u64; 5],
    before: &Before,
    result: u64,
) -> Vec<Drift> {
    let (native, xbox) = state(mem, at, target, args, before, result);
    let name = target.kind.name();
    compare_all(vec![(name, native)], vec![(name, xbox)]).err().unwrap_or_default()
}

/// What `apply` did: prologues that matched or differed in the live image, and detours installed or refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Report {
    pub mode: SgaStep4Mode,
    pub verified: usize,
    pub mismatched: usize,
    pub deferred_verified: usize,
    pub deferred_mismatched: usize,
    pub installed: usize,
    pub refused: usize,
}

/// Applies the mode read from `LARP_SGA_STEP4`.
///
/// # Safety
/// The title image of `size` bytes must be mapped at `base` with no title thread running yet.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize, bridge: Option<Step4Bridge>) -> Report {
    unsafe { apply(SgaStep4Mode::from_env(), base, size, bridge) }
}

#[cfg(windows)]
pub(crate) unsafe fn init_baked_state(base: usize, bridge: Step4Bridge) -> Result<(), &'static str> {
    RUNTIME.set(Step4Runtime { title: unsafe { Step4Title::from_image(base) }, at: Addresses::from_image(base), bridge })
        .map_err(|_| "step4 runtime already initialized")
}

/// `Off` touches nothing. `Check` verifies every prologue and wraps each of the seventeen entries in
/// the live per-call comparison of `sga_live`, which always runs the title's own body. `Native`
/// detours the seventeen entries onto the bridge, and refuses all of them when one is not the code
/// it was cut from.
///
/// # Safety
/// The title image of `size` bytes must be mapped at `base` with no title thread running yet.
#[cfg(windows)]
pub unsafe fn apply(mode: SgaStep4Mode, base: usize, size: usize, bridge: Option<Step4Bridge>) -> Report {
    use super::{FunctionTarget, RecompStatus};

    let mut report = Report { mode, ..Report::default() };
    if mode == SgaStep4Mode::Off {
        return report;
    }
    let function = |name, offset, prologue: &'static [u8; PROLOGUE_LEN], replacement| FunctionTarget {
        name,
        offset,
        prologue: prologue.as_slice(),
        replacement,
    };
    for target in &NATIVE_TARGETS {
        let baked = &target.baked;
        match unsafe { super::verify_target(base, size, &function(baked.export, baked.rva, &baked.prologue, 0)) } {
            RecompStatus::Done => report.verified += 1,
            status => {
                report.mismatched += 1;
                tracing::warn!(rva = baked.rva, name = baked.export, ?status, "sga step 4: prologue differs");
            }
        }
    }
    for deferred in &DEFERRED {
        match unsafe { super::verify_target(base, size, &function(deferred.name, deferred.rva, &deferred.prologue, 0)) } {
            RecompStatus::Done => report.deferred_verified += 1,
            status => {
                report.deferred_mismatched += 1;
                tracing::warn!(rva = deferred.rva, name = deferred.name, ?status, "sga step 4: deferred prologue differs");
            }
        }
    }
    tracing::info!(
        ?mode,
        verified = report.verified,
        mismatched = report.mismatched,
        deferred_verified = report.deferred_verified,
        deferred_mismatched = report.deferred_mismatched,
        "sga step 4: prologues checked"
    );
    if mode.installs_checks() {
        let sites = super::sga_live::STEP4_SITES;
        report.installed = unsafe { super::sga_live::install(base, size, sites.clone()) };
        report.refused = sites.len() - report.installed;
        tracing::info!(installed = report.installed, refused = report.refused, "sga step 4: live per-call checks installed");
        return report;
    }
    if report.mismatched != 0 {
        tracing::warn!(mismatched = report.mismatched, "sga step 4: native refused, an entry is not the code the targets were cut from");
        return report;
    }
    let Some(bridge) = bridge else {
        tracing::warn!("sga step 4: native refused, no host bridge");
        return report;
    };
    let Some(mut pool) = super::DetourPool::new(base) else {
        tracing::warn!("sga step 4: native refused, no stub memory near the image");
        return report;
    };
    if unsafe { init_baked_state(base, bridge) }.is_err() {
        tracing::warn!("sga step 4: native refused, already applied");
        return report;
    }
    for target in &NATIVE_TARGETS {
        let baked = &target.baked;
        let Some(replacement) = native_entry(baked.rva) else {
            report.refused += 1;
            continue;
        };
        let function = function(baked.export, baked.rva, &baked.prologue, replacement);
        match unsafe { super::install_detour(base, size, &mut pool, &function) } {
            RecompStatus::Done => report.installed += 1,
            status => {
                report.refused += 1;
                tracing::warn!(rva = baked.rva, name = baked.export, ?status, "sga step 4: detour refused");
            }
        }
    }
    tracing::info!(installed = report.installed, refused = report.refused, "sga step 4: native entries installed");
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sga_record::{ProcessMemory, baked_targets};
    use std::cell::{Cell, RefCell};
    use std::collections::BTreeSet;

    const MANIFEST: &str = include_str!("../testdata/sga_step1_to_step4_detours.json");
    const DEVICE: usize = 0xd0d0_0000;
    const MADE: usize = 0xa110_0000;
    const READBACK: usize = 0xa110_0100;
    const RESULTS: usize = 0xa110_c000;
    const SCOPE: usize = 0x5c09_e000;
    const RING_RESOURCE: u64 = 0x7171_0000;
    const REAPPLIED: u64 = 0x4ea9_91ed;
    const SERIAL: u32 = 0x5e12;
    const MAIN_HEAP: u64 = 0x4ea9_0001;
    const SAMPLER_HEAP: u64 = 0x4ea9_0002;
    const INCREMENT: u32 = 0x20;
    const CPU_START: u64 = 0x10_0000;
    const GPU_START: u64 = 0x90_0000;
    const LIST: usize = 0x5151_0000;
    const HELD_ALLOCATOR: u64 = 0xa11c_4e1d;
    const EARLIER_NODE: u64 = 0x0dd_ba11;
    const RING_PAGE_BYTES: u32 = 0x1000;
    const SENTINEL: u64 = 0xeeee_eeee_eeee_eeee;
    const CTX_BYTES: usize = 0x4_8000;

    mod spot {
        pub const DEVICE: usize = 0x0;
        pub const RING_RESOURCE: usize = 0x8;
        pub const RING_BASE: usize = 0x10;
        pub const RING_PAGES: usize = 0x18;
        pub const RING_PAGE_SIZE: usize = 0x20;
        pub const GFX_ALLOCATORS: usize = 0x28;
        pub const GFX_ALLOCATOR_HEAD: usize = 0x30;
        pub const COMPUTE_ALLOCATORS: usize = 0x38;
        pub const COMPUTE_ALLOCATOR_HEAD: usize = 0x40;
        pub const TABLE_INCREMENT: usize = 0x48;
        pub const GFX_LIST_POOL: usize = 0x50;
        pub const COMPUTE_LIST_POOL: usize = 0x58;
        pub const MAIN_HEAP_WRAPPER: usize = 0x60;
        pub const SAMPLER_HEAP_WRAPPER: usize = 0xa8;
        pub const BUFFER_HEAP_DESC: usize = 0xf0;
        pub const READBACK_HEAP_PROPERTIES: usize = 0x100;
        pub const READBACK_SAMPLE: usize = 0x110;
        pub const GFX_POOL: usize = 0x200;
        pub const GFX_POOL_ENTRIES: usize = 0x240;
        pub const COMPUTE_POOL: usize = 0x280;
        pub const COMPUTE_POOL_ENTRIES: usize = 0x2c0;
        pub const GFX_ALLOCATOR_ENTRIES: usize = 0x300;
        pub const COMPUTE_ALLOCATOR_ENTRIES: usize = 0x400;
        pub const PAGES: usize = 0x500;
        pub const NODE: usize = 0x700;
        pub const RECORD: usize = 0x740;
        pub const RING_SLOTS: usize = 0x780;
        pub const HELD: usize = 0x7c0;
        pub const SCRATCH: usize = 0x800;
        pub const BYTES: usize = 0x1000;
    }

    const IID_ALLOCATOR: usize = 0x11d_0001;
    const IID_HEAP: usize = 0x11d_0002;
    const IID_FENCE: usize = 0x11d_0003;
    const IID_QUERY_HEAP: usize = 0x11d_0004;
    const IID_RESOURCE: usize = 0x11d_0005;
    const GFX_CALLBACK: usize = 0xca11_0001;
    const COMPUTE_CALLBACK: usize = 0xca11_0002;
    const HEAP_SCOPE: usize = 0x5c0_0001;
    const FENCE_SCOPE: usize = 0x5c0_0002;
    const RELEASE_SCOPE: usize = 0x5c0_0003;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Event {
        RingAlloc { class: ContextClass, ctx: usize, size: u32, align: u32 },
        Serial { entry: usize },
        Record { class: ContextClass, buffer: usize },
        Reapply { ctx: usize },
        Reset { list: u64, allocator: u64 },
        Acquire { counter: usize, ctx: usize, entry: usize },
        Invalidate { class: ContextClass, ctx: usize },
        Check(i32),
        Scope { call: &'static str, scope: usize, label: usize, span: Option<[u64; 2]> },
        Ready { wrapper: usize, source: usize },
        AllocResults { bytes: u64 },
        RingInit { ring: usize, kind: u32 },
        Trap,
        Heaps { list: usize, heaps: Vec<u64> },
        Packed { list: usize, words: [u32; 2] },
        Sync { list: usize, action: u32, scope: u32, object: u64, mask: u64 },
        Register { allocator: usize, callback: usize, ctx: usize },
        CreateAllocator { device: usize, kind: u32, iid: usize },
        CreateHeap { device: usize, desc: [u32; 4], placement: [u64; 2], iid: usize, out: Option<usize> },
        Increment { device: usize, kind: u32 },
        CreateFence { device: usize, initial: u64, flags: u32, iid: usize },
        CreateQueryHeap { device: usize, desc: [u32; 3], iid: usize, out: Option<usize> },
        CreateResource {
            device: usize,
            properties: [u32; 5],
            heap_flags: u32,
            desc: [u64; 7],
            state: u32,
            clear: usize,
            iid: usize,
            out: Option<usize>,
        },
        CpuStart { heap: usize },
        GpuStart { heap: usize },
        Release { object: usize },
    }

    #[derive(Clone, Copy)]
    struct Knobs {
        hr: i32,
        readback_hr: i32,
        increment: u32,
        cpu_start: u64,
        gpu_start: u64,
        ring_alloc: usize,
        record: usize,
        ring_ready: u32,
        made: usize,
        watched: (usize, usize),
    }

    const QUIET: Knobs = Knobs {
        hr: 0,
        readback_hr: 0,
        increment: INCREMENT,
        cpu_start: CPU_START,
        gpu_start: GPU_START,
        ring_alloc: 0,
        record: 0,
        ring_ready: 1,
        made: MADE,
        watched: (0, 0),
    };

    thread_local! {
        static EVENTS: RefCell<Vec<Event>> = const { RefCell::new(Vec::new()) };
        static KNOBS: Cell<Knobs> = const { Cell::new(QUIET) };
    }

    fn push(event: Event) {
        EVENTS.with(|events| events.borrow_mut().push(event));
    }

    fn events() -> Vec<Event> {
        EVENTS.with(|events| std::mem::take(&mut *events.borrow_mut()))
    }

    fn knobs() -> Knobs {
        KNOBS.with(Cell::get)
    }

    fn turn(change: impl FnOnce(&mut Knobs)) {
        let mut knobs = knobs();
        change(&mut knobs);
        KNOBS.with(|cell| cell.set(knobs));
    }

    fn watched<T>(out: *mut T) -> Option<usize> {
        let (start, len) = knobs().watched;
        (out as usize).checked_sub(start).filter(|offset| *offset < len)
    }

    unsafe fn hand_back<T>(out: *mut *mut T, hr: i32, object: usize) -> i32 {
        if hr >= 0 {
            unsafe { out.write_unaligned(object as *mut T) };
        }
        hr
    }

    unsafe extern "win64" fn gfx_ring_alloc(ctx: *mut u8, size: u32, align: u32) -> *mut u8 {
        push(Event::RingAlloc { class: ContextClass::Gfx, ctx: ctx as usize, size, align });
        knobs().ring_alloc as *mut u8
    }

    unsafe extern "win64" fn compute_ring_alloc(ctx: *mut u8, size: u32, align: u32) -> *mut u8 {
        push(Event::RingAlloc { class: ContextClass::Compute, ctx: ctx as usize, size, align });
        knobs().ring_alloc as *mut u8
    }

    unsafe extern "win64" fn allocator_serial(entry: *mut u8) -> u32 {
        push(Event::Serial { entry: entry as usize });
        SERIAL
    }

    unsafe extern "win64" fn gfx_list_record(buffer: *mut u8) -> *mut u8 {
        push(Event::Record { class: ContextClass::Gfx, buffer: buffer as usize });
        knobs().record as *mut u8
    }

    unsafe extern "win64" fn compute_list_record(buffer: *mut u8) -> *mut u8 {
        push(Event::Record { class: ContextClass::Compute, buffer: buffer as usize });
        knobs().record as *mut u8
    }

    unsafe extern "win64" fn reapply_cached(ctx: *mut u8) -> u64 {
        push(Event::Reapply { ctx: ctx as usize });
        REAPPLIED
    }

    unsafe extern "win64" fn reset_list(list: u64, allocator: u64) {
        push(Event::Reset { list, allocator });
    }

    unsafe extern "win64" fn acquire_ring_counter(counter: *mut u8, ctx: *mut u8, entry: *mut u8) {
        push(Event::Acquire { counter: counter as usize, ctx: ctx as usize, entry: entry as usize });
    }

    unsafe extern "win64" fn invalidate_gfx_shadow(ctx: *mut u8) -> u64 {
        push(Event::Invalidate { class: ContextClass::Gfx, ctx: ctx as usize });
        0
    }

    unsafe extern "win64" fn invalidate_compute_shadow(ctx: *mut u8) -> u64 {
        push(Event::Invalidate { class: ContextClass::Compute, ctx: ctx as usize });
        0
    }

    unsafe extern "win64" fn check_hresult(hr: i32) {
        push(Event::Check(hr));
    }

    unsafe extern "win64" fn scope_owner() -> *mut u8 {
        SCOPE as *mut u8
    }

    unsafe extern "win64" fn scope_enter(scope: *mut u8, label: usize, span: *const u64) {
        let span = (!span.is_null()).then(|| unsafe { [span.read_unaligned(), span.add(1).read_unaligned()] });
        push(Event::Scope { call: "enter", scope: scope as usize, label, span });
    }

    unsafe extern "win64" fn scope_leave(scope: *mut u8, label: usize) {
        push(Event::Scope { call: "leave", scope: scope as usize, label, span: None });
    }

    unsafe extern "win64" fn release_scope_enter(scope: *mut u8, label: usize, span: *const u64) {
        let span = (!span.is_null()).then_some([0; 2]);
        push(Event::Scope { call: "release enter", scope: scope as usize, label, span });
    }

    unsafe extern "win64" fn release_scope_leave(scope: *mut u8, label: usize) {
        push(Event::Scope { call: "release leave", scope: scope as usize, label, span: None });
    }

    unsafe extern "win64" fn heap_wrapper_ready(wrapper: *mut u8, source: *mut u8) {
        push(Event::Ready { wrapper: wrapper as usize, source: source as usize });
    }

    unsafe extern "win64" fn alloc_results(bytes: u64) -> *mut u8 {
        push(Event::AllocResults { bytes });
        RESULTS as *mut u8
    }

    unsafe extern "win64" fn list_ring_init(ring: *mut u8, kind: u32) -> u32 {
        push(Event::RingInit { ring: ring as usize, kind });
        knobs().ring_ready
    }

    fn trap() {
        push(Event::Trap);
    }

    unsafe extern "system" fn on_set_descriptor_heaps(list: *mut c_void, count: u32, heaps: *const u64) {
        let heaps = unsafe { std::slice::from_raw_parts(heaps, count as usize) }.to_vec();
        push(Event::Heaps { list: list as usize, heaps });
    }

    unsafe extern "system" fn on_set_packed_state(list: *mut c_void, words: *const u32) {
        push(Event::Packed { list: list as usize, words: unsafe { words.cast::<[u32; 2]>().read_unaligned() } });
    }

    unsafe extern "system" fn on_pipeline_sync(list: *mut c_void, action: u32, scope: u32, object: u64, mask: u64) {
        push(Event::Sync { list: list as usize, action, scope, object, mask });
    }

    unsafe extern "system" fn on_register_allocator(allocator: *mut c_void, callback: usize, ctx: *mut c_void) {
        push(Event::Register { allocator: allocator as usize, callback, ctx: ctx as usize });
    }

    unsafe extern "system" fn on_create_command_allocator(
        device: *mut c_void,
        kind: u32,
        iid: *const c_void,
        out: *mut *mut c_void,
    ) -> i32 {
        push(Event::CreateAllocator { device: device as usize, kind, iid: iid as usize });
        unsafe { hand_back(out, knobs().hr, knobs().made) }
    }

    unsafe extern "system" fn on_create_descriptor_heap(
        device: *mut c_void,
        desc: *const c_void,
        iid: *const c_void,
        out: *mut *mut c_void,
    ) -> i32 {
        let desc = desc.cast::<[u32; 4]>();
        let placement = unsafe { desc.add(1).cast::<[u64; 2]>().read_unaligned() };
        let desc = unsafe { desc.read_unaligned() };
        push(Event::CreateHeap { device: device as usize, desc, placement, iid: iid as usize, out: watched(out) });
        unsafe { hand_back(out, knobs().hr, knobs().made) }
    }

    unsafe extern "system" fn on_descriptor_increment(device: *mut c_void, kind: u32) -> u32 {
        push(Event::Increment { device: device as usize, kind });
        knobs().increment
    }

    unsafe extern "system" fn on_create_fence(
        device: *mut c_void,
        initial: u64,
        flags: u32,
        iid: *const c_void,
        out: *mut *mut c_void,
    ) -> i32 {
        push(Event::CreateFence { device: device as usize, initial, flags, iid: iid as usize });
        unsafe { hand_back(out, 0, knobs().made) };
        knobs().hr
    }

    unsafe extern "system" fn on_create_query_heap(
        device: *mut c_void,
        desc: *const c_void,
        iid: *const c_void,
        out: *mut *mut c_void,
    ) -> i32 {
        let desc = unsafe { desc.cast::<[u32; 3]>().read_unaligned() };
        push(Event::CreateQueryHeap { device: device as usize, desc, iid: iid as usize, out: watched(out) });
        unsafe { hand_back(out, knobs().hr, knobs().made) }
    }

    unsafe extern "system" fn on_create_committed_resource(
        device: *mut c_void,
        properties: *const c_void,
        heap_flags: u32,
        desc: *const c_void,
        state: u32,
        clear: *const c_void,
        iid: *const c_void,
        out: *mut *mut c_void,
    ) -> i32 {
        push(Event::CreateResource {
            device: device as usize,
            properties: unsafe { properties.cast::<[u32; 5]>().read_unaligned() },
            heap_flags,
            desc: unsafe { desc.cast::<[u64; 7]>().read_unaligned() },
            state,
            clear: clear as usize,
            iid: iid as usize,
            out: watched(out),
        });
        unsafe { hand_back(out, knobs().readback_hr, READBACK) }
    }

    unsafe extern "system" fn on_heap_cpu_start(heap: *mut c_void) -> u64 {
        push(Event::CpuStart { heap: heap as usize });
        knobs().cpu_start
    }

    unsafe extern "system" fn on_heap_gpu_start(heap: *mut c_void) -> u64 {
        push(Event::GpuStart { heap: heap as usize });
        knobs().gpu_start
    }

    unsafe extern "system" fn on_release(object: *mut c_void) -> u32 {
        push(Event::Release { object: object as usize });
        0
    }

    const TITLE: Step4Title = Step4Title {
        gfx_ring_alloc,
        compute_ring_alloc,
        allocator_serial,
        gfx_list_record,
        compute_list_record,
        reapply_cached,
        reset_list,
        acquire_ring_counter,
        invalidate_gfx_shadow,
        invalidate_compute_shadow,
        check_hresult,
        scope_owner,
        scope_enter,
        scope_leave,
        release_scope_enter,
        release_scope_leave,
        heap_wrapper_ready,
        alloc_results,
        list_ring_init,
        trap,
    };

    const BRIDGE: Step4Bridge = Step4Bridge {
        set_descriptor_heaps: on_set_descriptor_heaps,
        set_packed_state: on_set_packed_state,
        pipeline_sync: on_pipeline_sync,
        register_allocator: on_register_allocator,
        create_command_allocator: on_create_command_allocator,
        create_descriptor_heap: on_create_descriptor_heap,
        descriptor_increment: on_descriptor_increment,
        create_fence: on_create_fence,
        create_query_heap: on_create_query_heap,
        create_committed_resource: on_create_committed_resource,
        heap_cpu_start: on_heap_cpu_start,
        heap_gpu_start: on_heap_gpu_start,
        release: on_release,
    };

    #[derive(Clone, Copy)]
    struct Arena {
        base: *mut u8,
    }

    impl Arena {
        fn new(bytes: usize) -> Self {
            Self { base: Box::leak(vec![0u64; bytes.div_ceil(8)].into_boxed_slice()).as_mut_ptr().cast() }
        }

        fn at(self, offset: usize) -> *mut u8 {
            unsafe { self.base.add(offset) }
        }

        fn addr(self, offset: usize) -> usize {
            self.at(offset) as usize
        }

        fn set<T>(self, offset: usize, value: T) {
            unsafe { store(self.base, offset, value) }
        }

        fn get<T: Copy>(self, offset: usize) -> T {
            unsafe { load(self.base, offset) }
        }
    }

    struct Fixture {
        ctx: Arena,
        globals: Arena,
        class: ContextClass,
        rt: Step4Runtime,
    }

    const fn pooled_list(class: ContextClass, index: usize) -> u64 {
        match class {
            ContextClass::Gfx => 0x1157_0000 + index as u64,
            ContextClass::Compute => 0x1157_c000 + index as u64,
        }
    }

    const fn pooled_allocator(class: ContextClass, index: usize) -> u64 {
        match class {
            ContextClass::Gfx => 0xa11c_0000 + index as u64,
            ContextClass::Compute => 0xa11c_c000 + index as u64,
        }
    }

    const fn ring_list(index: usize) -> u64 {
        0x1157_1000 + index as u64
    }

    const CLASSES: [ContextClass; 2] = [ContextClass::Gfx, ContextClass::Compute];

    impl Fixture {
        fn new(class: ContextClass) -> Self {
            let ctx = Arena::new(CTX_BYTES);
            let globals = Arena::new(spot::BYTES);
            let at = Addresses {
                device: globals.addr(spot::DEVICE),
                ring_resource: globals.addr(spot::RING_RESOURCE),
                ring_base: globals.addr(spot::RING_BASE),
                ring_pages: globals.addr(spot::RING_PAGES),
                ring_page_size: globals.addr(spot::RING_PAGE_SIZE),
                gfx_allocators: globals.addr(spot::GFX_ALLOCATORS),
                gfx_allocator_head: globals.addr(spot::GFX_ALLOCATOR_HEAD),
                compute_allocators: globals.addr(spot::COMPUTE_ALLOCATORS),
                compute_allocator_head: globals.addr(spot::COMPUTE_ALLOCATOR_HEAD),
                table_increment: globals.addr(spot::TABLE_INCREMENT),
                gfx_list_pool: globals.addr(spot::GFX_LIST_POOL),
                compute_list_pool: globals.addr(spot::COMPUTE_LIST_POOL),
                main_heap_wrapper: globals.addr(spot::MAIN_HEAP_WRAPPER),
                sampler_heap_wrapper: globals.addr(spot::SAMPLER_HEAP_WRAPPER),
                buffer_heap_desc: globals.addr(spot::BUFFER_HEAP_DESC),
                readback_heap_properties: globals.addr(spot::READBACK_HEAP_PROPERTIES),
                readback_sample: globals.addr(spot::READBACK_SAMPLE),
                iid_allocator: IID_ALLOCATOR,
                iid_heap: IID_HEAP,
                iid_fence: IID_FENCE,
                iid_query_heap: IID_QUERY_HEAP,
                iid_resource: IID_RESOURCE,
                gfx_allocator_callback: GFX_CALLBACK,
                compute_allocator_callback: COMPUTE_CALLBACK,
                heap_scope: HEAP_SCOPE,
                fence_scope: FENCE_SCOPE,
                release_scope: RELEASE_SCOPE,
            };
            globals.set(spot::DEVICE, DEVICE);
            globals.set(spot::RING_RESOURCE, RING_RESOURCE);
            globals.set(spot::RING_BASE, globals.addr(spot::NODE) - 2 * RING_PAGE_BYTES as usize - 0x40);
            globals.set(spot::RING_PAGES, globals.addr(spot::PAGES));
            globals.set(spot::RING_PAGE_SIZE, RING_PAGE_BYTES);
            globals.set(spot::PAGES + 2 * ring_page::SIZE + ring_page::NODES, EARLIER_NODE);
            globals.set(spot::TABLE_INCREMENT, INCREMENT);
            globals.set(spot::MAIN_HEAP_WRAPPER + heap_wrapper::HEAP, MAIN_HEAP);
            globals.set(spot::SAMPLER_HEAP_WRAPPER + heap_wrapper::HEAP, SAMPLER_HEAP);
            globals.set(spot::BUFFER_HEAP_DESC, [0u32, 0xc38, 0, 1]);
            globals.set(spot::READBACK_HEAP_PROPERTIES, [3u32, 0, 0, 1]);
            globals.set(spot::READBACK_SAMPLE, [0u32, 1]);
            globals.set(spot::HELD + allocator_entry::ALLOCATOR, HELD_ALLOCATOR);
            let pools = [
                (spot::GFX_LIST_POOL, spot::GFX_POOL, spot::GFX_POOL_ENTRIES),
                (spot::COMPUTE_LIST_POOL, spot::COMPUTE_POOL, spot::COMPUTE_POOL_ENTRIES),
            ];
            for (class, (global, pool, entries)) in CLASSES.into_iter().zip(pools) {
                globals.set(global, globals.addr(pool));
                globals.set(pool + list_pool::ENTRIES, globals.addr(entries));
                globals.set(pool + list_pool::HEAD, (5u64 << 32) | 2);
                globals.set(pool + list_pool::CAPACITY, 4u32);
                for index in 0..4 {
                    let entry = entries + list_pool::ENTRY_SIZE * index;
                    globals.set(entry, pooled_list(class, index));
                    globals.set(entry + list_pool::ENTRY_NEXT, index as u32 + 1);
                }
            }
            let allocators = [
                (spot::GFX_ALLOCATORS, spot::GFX_ALLOCATOR_HEAD, spot::GFX_ALLOCATOR_ENTRIES),
                (spot::COMPUTE_ALLOCATORS, spot::COMPUTE_ALLOCATOR_HEAD, spot::COMPUTE_ALLOCATOR_ENTRIES),
            ];
            for (class, (global, head, entries)) in CLASSES.into_iter().zip(allocators) {
                globals.set(global, globals.addr(entries));
                globals.set(head, (7u64 << 32) | 1);
                for index in 0..3 {
                    let entry = entries + allocator_entry::SIZE * index;
                    globals.set(entry + allocator_entry::ALLOCATOR, pooled_allocator(class, index));
                    globals.set(entry + allocator_entry::NEXT, index as u32 + 1);
                }
            }
            for index in 0..4 {
                globals.set(spot::RING_SLOTS + 8 * index, ring_list(index));
            }
            let fixture = Self { ctx, globals, class, rt: Step4Runtime { title: TITLE, at, bridge: BRIDGE } };
            fixture.set(buffer_field::COMMAND_LIST, LIST);
            fixture.set(buffer_field::ALLOCATOR, globals.addr(spot::HELD));
            fixture.set(buffer_field::LIST_RING + list_ring::SLOTS, globals.addr(spot::RING_SLOTS));
            fixture.set(buffer_field::LIST_RING + list_ring::CAPACITY, 4u32);
            KNOBS.with(|knobs| {
                knobs.set(Knobs {
                    ring_alloc: globals.addr(spot::NODE),
                    record: globals.addr(spot::RECORD),
                    watched: (ctx.addr(0), CTX_BYTES),
                    ..QUIET
                })
            });
            events();
            fixture
        }

        fn ctx(&self) -> *mut u8 {
            self.ctx.at(0)
        }

        fn buffer(&self) -> *mut u8 {
            self.ctx.at(self.class.command_buffer())
        }

        fn ring(&self) -> *mut u8 {
            self.ctx.at(self.class.command_buffer() + buffer_field::LIST_RING)
        }

        fn set<T>(&self, offset: usize, value: T) {
            self.ctx.set(self.class.command_buffer() + offset, value)
        }

        fn get<T: Copy>(&self, offset: usize) -> T {
            self.ctx.get(self.class.command_buffer() + offset)
        }

        fn held(&self) -> *mut u8 {
            self.globals.at(spot::HELD)
        }

        fn pool(&self) -> (usize, usize) {
            match self.class {
                ContextClass::Gfx => (spot::GFX_POOL, spot::GFX_POOL_ENTRIES),
                ContextClass::Compute => (spot::COMPUTE_POOL, spot::COMPUTE_POOL_ENTRIES),
            }
        }

        fn drain_pool(&self) {
            self.globals.set(self.pool().0 + list_pool::HEAD, (5u64 << 32) | 4);
        }

        fn drift(&self, rva: usize, args: [u64; 5], title: impl FnOnce() -> u64) -> Vec<Drift> {
            let mem = unsafe { ProcessMemory::new() };
            let target = native_target(rva).unwrap();
            let before = snapshot(&mem, &self.rt.at, target, args);
            let result = title();
            state_drift(&mem, &self.rt.at, target, args, &before, result)
        }
    }

    const fn drift(field: &'static str, element: u32, native: u64, xbox: u64) -> Drift {
        Drift { command: 0, field, element, native, xbox }
    }

    fn scope(call: &'static str, label: usize, span: Option<[u64; 2]>) -> Event {
        Event::Scope { call, scope: SCOPE, label, span }
    }

    #[test]
    fn b1_device_forecast_matches_decoded_device_calls_for_buffer_init_and_queries() {
        let mem = unsafe { ProcessMemory::new() };
        let desc = [0u32, 0x100, 1, 1];
        let props_base = [3u32, 0, 0, 1];
        let props_full = [3u32, 0, 0, 1, 1];
        let sample = 0x1u64;
        let at = Addresses {
            buffer_heap_desc: desc.as_ptr() as usize,
            readback_heap_properties: props_base.as_ptr() as usize,
            readback_sample: &raw const sample as usize,
            iid_heap: 0x11d0,
            iid_query_heap: 0x11d1,
            iid_resource: 0x11d2,
            ..Default::default()
        };
        let buf_target = native_target(title_rva::COMPUTE_BUFFER_INIT).unwrap();
        let expected_init = device_forecast(&mem, &at, buf_target, [0; 5], 1).unwrap();
        assert_eq!(
            expected_init,
            vec![
                decode_device_call(
                    &DeviceCall { slot: device_slot::CREATE_DESCRIPTOR_HEAP, args: [desc.as_ptr() as u64, 0x11d0, 0, 0, 0, 0, 0] },
                    &mem,
                ),
                decode_device_call(
                    &DeviceCall { slot: device_slot::DESCRIPTOR_INCREMENT, args: [0, 0, 0, 0, 0, 0, 0] },
                    &mem,
                ),
            ]
        );
        assert_eq!(device_forecast(&mem, &at, buf_target, [0; 5], 0), Some(Vec::new()));

        let query_target = native_target(title_rva::QUERY_CREATE).unwrap();
        let mut obj = [0u8; 0x80];
        obj[query_object::COUNT..query_object::COUNT + 4].copy_from_slice(&8u32.to_le_bytes());
        obj[query_object::STRIDE..query_object::STRIDE + 2].copy_from_slice(&16u16.to_le_bytes());
        obj[query_object::KIND] = query_object::KIND_CPU;
        assert_eq!(device_forecast(&mem, &at, query_target, [obj.as_ptr() as u64, 0, 0, 0, 0], 1), Some(Vec::new()));
        obj[query_object::KIND] = query_object::KIND_STATISTICS;
        let qdesc = [query_object::HEAP_STATISTICS, 8, 1];
        let rdesc = [0xaaaa_0000_0000_0001u64, 0, 128, READBACK_BUFFER_SHAPE, sample, sample, 0xbbbb_0000_0000_0000u64];
        assert_eq!(
            device_forecast(&mem, &at, query_target, [obj.as_ptr() as u64, 0, 0, 0, 0], 1).unwrap(),
            vec![
                decode_device_call(
                    &DeviceCall { slot: device_slot::CREATE_QUERY_HEAP, args: [qdesc.as_ptr() as u64, 0x11d1, 0, 0, 0, 0, 0] },
                    &mem,
                ),
                decode_device_call(
                    &DeviceCall {
                        slot: device_slot::CREATE_COMMITTED_RESOURCE,
                        args: [
                            props_full.as_ptr() as u64,
                            0,
                            rdesc.as_ptr() as u64,
                            READBACK_STATE_COPY_DEST as u64,
                            0,
                            0x11d2,
                            0x9999,
                        ],
                    },
                    &mem,
                ),
            ]
        );
    }

    #[test]
    fn the_mode_defaults_to_off_and_only_native_installs_detours() {
        use SgaStep4Mode::{Check, Native, Off};

        assert_eq!(SgaStep4Mode::ENV, "LARP_SGA_STEP4");
        assert_eq!(SgaStep4Mode::default(), Off);
        for (text, mode) in [
            (None, Off),
            (Some(""), Off),
            (Some("off"), Off),
            (Some("1"), Off),
            (Some("on"), Off),
            (Some("check"), Check),
            (Some(" CHECK "), Check),
            (Some("native"), Native),
            (Some("Native"), Native),
            (Some("natively"), Off),
        ] {
            assert_eq!(SgaStep4Mode::parse(text), mode, "{text:?}");
        }
        assert_eq!([Off, Check, Native].map(SgaStep4Mode::installs_detours), [false, false, true]);
        assert_eq!([Off, Check, Native].map(SgaStep4Mode::installs_checks), [false, true, false]);
    }

    #[test]
    fn the_manifest_lists_every_step_1_to_4_detour_with_its_prologue_and_export() {
        let strings = |key: &str| -> Vec<&'static str> {
            let needle = format!("\"{key}\": \"");
            MANIFEST.match_indices(&needle).map(|(at, _)| MANIFEST[at + needle.len()..].split('"').next().unwrap()).collect()
        };
        let unhex = |text: &str| -> Vec<u8> {
            (0..text.len()).step_by(2).map(|at| u8::from_str_radix(&text[at..at + 2], 16).unwrap()).collect()
        };
        let rvas: Vec<usize> =
            strings("rva").into_iter().map(|text| usize::from_str_radix(text.trim_start_matches("0x"), 16).unwrap()).collect();
        let prologues: Vec<Vec<u8>> = strings("expected_prologue_hex").into_iter().map(unhex).collect();
        let exports = strings("hal_export_name");
        let manifest: Vec<(usize, &[u8], &str)> =
            rvas.iter().zip(&prologues).zip(&exports).map(|((rva, prologue), export)| (*rva, prologue.as_slice(), *export)).collect();
        let ours: Vec<(usize, &[u8], &str)> = baked_targets()
            .chain(sga_step3::NATIVE_TARGETS.iter().map(|target| &target.baked))
            .chain(NATIVE_TARGETS.iter().map(|target| &target.baked))
            .map(|baked| (baked.rva, &baked.prologue[..], baked.export))
            .collect();
        assert_eq!(ours.len(), 53);
        assert_eq!(ours, manifest);
        assert_eq!(MANIFEST.matches('{').count(), 53);
        for target in &NATIVE_TARGETS {
            let baked = &target.baked;
            assert!(baked.export.starts_with("nvi_sga_") && baked.export.ends_with(&format!("_{:x}", baked.rva)), "{}", baked.export);
        }
    }

    #[test]
    fn every_batch_entry_is_native_or_left_to_the_title_exactly_once() {
        let native: BTreeSet<usize> = NATIVE_TARGETS.iter().map(|target| target.baked.rva).collect();
        let left: BTreeSet<usize> = deferred().map(|entry| entry.rva).collect();
        let earlier: BTreeSet<usize> =
            baked_targets().map(|baked| baked.rva).chain(sga_step3::NATIVE_TARGETS.iter().map(|target| target.baked.rva)).collect();
        assert_eq!(native.len(), 17);
        assert_eq!(deferred().count(), 7);
        assert_eq!(left.len(), 7);
        assert!(native.is_disjoint(&left));
        assert!(native.is_disjoint(&earlier));
        assert!(left.is_disjoint(&earlier));
        assert_eq!(
            native,
            BTreeSet::from([
                0x18_8430, 0x156_0960, 0x161_d080, 0x1c7_44f0, 0x1cf_3280, 0x1d0_b2b0, 0x1f7_5f60, 0x247_4a90, 0x247_4be0,
                0x247_4c50, 0x248_1aa0, 0x248_4aa0, 0x248_c1b0, 0x248_ca60, 0x4e4_ca80, 0x4e8_9d80, 0x5ca_bb00,
            ])
        );
        assert_eq!(left, BTreeSet::from([0x4f_4210, 0x1e8_6440, 0x247_8440, 0x247_4ca0, 0x247_ac20, 0x4da_61a0, 0x4e3_4020]));
        for entry in &sga_step3::DEFERRED {
            assert!(native.contains(&entry.rva) != left.contains(&entry.rva), "{:#x}", entry.rva);
        }
        for target in &NATIVE_TARGETS {
            assert!(is_native_rva(target.baked.rva));
            assert_eq!(native_target(target.baked.rva), Some(target));
        }
        let entries: BTreeSet<usize> = native.iter().map(|rva| native_entry(*rva).unwrap()).collect();
        assert_eq!(entries.len(), 17);
        for entry in deferred() {
            assert!(!is_native_rva(entry.rva));
            assert_eq!(native_entry(entry.rva), None);
            assert!(!entry.why.is_empty() && entry.size != 0, "{:#x}", entry.rva);
        }
        let host_hooked_region_sizes = 0x5c5_ff00;
        assert!(!native.contains(&host_hooked_region_sizes) && !left.contains(&host_hooked_region_sizes));
        assert_eq!(native_entry(host_hooked_region_sizes), None);
    }

    #[test]
    fn slot_calls_decode_to_the_command_the_slot_records() {
        let heaps = [MAIN_HEAP, SAMPLER_HEAP];
        let words = [1u32, 0x1133_2244];
        let mem = unsafe { ProcessMemory::new() };
        let call = |slot, args: [u64; 4]| SlotCall { slot, args: [args[0], args[1], args[2], args[3], 0, 0] };
        assert_eq!(
            Step4Cmd::from_slot_call(&call(0x100, [2, heaps.as_ptr() as u64, 0, 0]), &mem),
            Ok(Step4Cmd::DescriptorHeaps { heaps: heaps.to_vec() })
        );
        assert_eq!(
            Step4Cmd::from_slot_call(&call(0x400, [words.as_ptr() as u64, 0, 0, 0]), &mem),
            Ok(Step4Cmd::PackedState { count: 1, value: 0x1133_2244 })
        );
        assert_eq!(
            Step4Cmd::from_slot_call(&call(0x418, [0xc280, 0x2_0000, 7, 0xffff_ffff_ff00]), &mem),
            Ok(Step4Cmd::PipelineSync { action: 0xc280, scope: 0x2_0000, object: 7, mask: 0xffff_ffff_ff00 })
        );
        assert_eq!(Step4Cmd::from_slot_call(&call(0x48, [0; 4]), &mem), Err(ParityError::UnknownSlot { slot: 0x48 }));
    }

    #[test]
    fn every_field_of_a_command_is_named_for_the_live_comparison() {
        assert_eq!(
            Step4Cmd::DescriptorHeaps { heaps: vec![5, 6] }.fields(),
            ("DescriptorHeaps", vec![("count", 0, 2), ("heap", 0, 5), ("heap", 1, 6)])
        );
        assert_eq!(Step4Cmd::PackedState { count: 1, value: 9 }.fields(), ("PackedState", vec![("count", 0, 1), ("value", 0, 9)]));
        assert_eq!(
            Step4Cmd::PipelineSync { action: 1, scope: 2, object: 3, mask: 4 }.fields(),
            ("PipelineSync", vec![("action", 0, 1), ("scope", 0, 2), ("object", 0, 3), ("mask", 0, 4)])
        );
    }

    #[test]
    fn the_packed_state_word_swaps_the_two_middle_bytes() {
        assert_eq!(packed_state(0x1122_3344), 0x1133_2244);
        assert_eq!(packed_state(0xff00_00ff), 0xff00_00ff);
        assert_eq!(packed_state(0x0000_ff00), 0x00ff_0000);
    }

    #[test]
    fn the_title_addresses_are_the_image_base_plus_each_rva() {
        let at = Addresses::from_image(0x1_4000_0000);
        assert_eq!(at.device, 0x1_4875_9d00);
        assert_eq!(at.main_heap_wrapper, 0x1_475e_7378);
        assert_eq!(Addresses::heap_of(at.main_heap_wrapper), 0x1_475e_7390);
        assert_eq!(Addresses::heap_of(at.sampler_heap_wrapper), 0x1_475e_73d8);
        assert_eq!(at.list_pool(ContextClass::Gfx), 0x1_475e_7360);
        assert_eq!(at.list_pool(ContextClass::Compute), 0x1_475e_7370);
        assert_eq!(at.allocators(ContextClass::Gfx), (0x1_475d_f220, 0x1_475d_f228, 0x1_4555_df10));
        assert_eq!(at.allocators(ContextClass::Compute), (0x1_475d_f240, 0x1_475d_f248, 0x1_4555_dea0));
    }

    #[test]
    fn a_ring_take_resets_the_list_at_the_cursor_and_wraps_at_the_capacity() {
        let fixture = Fixture::new(ContextClass::Gfx);
        let (ring, ctx, held) = (fixture.ring(), fixture.ctx(), fixture.held());
        let slots = fixture.globals.addr(spot::RING_SLOTS);
        let acquired = Event::Acquire { counter: ring as usize + list_ring::COUNTER, ctx: ctx as usize, entry: held as usize };
        fixture.set(buffer_field::LIST_RING + list_ring::CURSOR, 3u32);

        assert_eq!(unsafe { native::ring_take(&fixture.rt, ring, ctx, held) } as usize, slots + 24);
        assert_eq!(events(), [acquired.clone(), Event::Reset { list: ring_list(3), allocator: HELD_ALLOCATOR }]);
        assert_eq!(fixture.get::<u32>(buffer_field::LIST_RING + list_ring::CURSOR), 0);

        assert_eq!(unsafe { native::ring_take(&fixture.rt, ring, ctx, held) } as usize, slots);
        assert_eq!(events(), [acquired, Event::Reset { list: ring_list(0), allocator: HELD_ALLOCATOR }]);
        assert_eq!(fixture.get::<u32>(buffer_field::LIST_RING + list_ring::CURSOR), 1);
    }

    #[test]
    fn a_pool_pop_unlinks_the_head_entry_and_resets_its_list_until_the_pool_is_empty() {
        let fixture = Fixture::new(ContextClass::Gfx);
        let (pool, entries) = (fixture.globals.at(spot::GFX_POOL), fixture.globals.addr(spot::GFX_POOL_ENTRIES));
        let head = || fixture.globals.get::<u64>(spot::GFX_POOL + list_pool::HEAD);
        let pop = || unsafe { native::pool_pop(&fixture.rt, pool, fixture.held()) } as usize;

        assert_eq!(pop(), entries + 0x20);
        assert_eq!(head(), (6 << 32) | 3);
        assert_eq!(events(), [Event::Reset { list: pooled_list(ContextClass::Gfx, 2), allocator: HELD_ALLOCATOR }]);
        assert_eq!(pop(), entries + 0x30);
        assert_eq!(head(), (7 << 32) | 4);
        assert_eq!(events(), [Event::Reset { list: pooled_list(ContextClass::Gfx, 3), allocator: HELD_ALLOCATOR }]);
        assert_eq!(pop(), 0);
        assert_eq!(head(), (7 << 32) | 4);
        assert_eq!(events(), []);
    }

    #[test]
    fn opening_a_list_takes_a_pooled_one_and_records_it_before_the_cached_state_is_reapplied() {
        let fixture = Fixture::new(ContextClass::Gfx);
        let buffer = fixture.buffer();
        let entry = fixture.globals.addr(spot::GFX_POOL_ENTRIES) + 0x20;
        let list = pooled_list(ContextClass::Gfx, 2);
        fixture.set(buffer_field::COMMAND_LIST, 0u64);
        fixture.globals.set(spot::RECORD + list_record::CLOSED, 0xffu8);
        fixture.globals.set(spot::RECORD + list_record::KICKED, 0xffu8);

        assert_eq!(unsafe { native::ensure_list(&fixture.rt, buffer, ContextClass::Gfx) }, REAPPLIED);
        assert_eq!(
            events(),
            [
                Event::Reset { list, allocator: HELD_ALLOCATOR },
                Event::Record { class: ContextClass::Gfx, buffer: buffer as usize },
                Event::Reapply { ctx: fixture.ctx() as usize },
            ]
        );
        assert_eq!(fixture.get::<u64>(buffer_field::COMMAND_LIST), list);
        assert_eq!(fixture.get::<usize>(buffer_field::LIST_SLOT), entry);
        assert_eq!(fixture.get::<usize>(buffer_field::ALLOCATOR), fixture.held() as usize);
        assert_eq!(fixture.get::<u64>(buffer_field::RING_PAGE), 0);
        let recorded = |field: usize| fixture.globals.get::<u64>(spot::RECORD + field);
        assert_eq!([list_record::CLOSED, list_record::KICKED].map(|field| fixture.globals.get::<u8>(spot::RECORD + field)), [0, 0]);
        assert_eq!(recorded(list_record::LIST), list);
        assert_eq!(recorded(list_record::SLOT), entry as u64);
        assert_eq!(recorded(list_record::OWNER), fixture.globals.addr(spot::GFX_POOL) as u64);
        assert_eq!(fixture.globals.get::<u64>(spot::COMPUTE_POOL + list_pool::HEAD), (5 << 32) | 2);
    }

    #[test]
    fn opening_a_list_without_an_allocator_adopts_one_and_falls_back_to_the_ring_when_the_pool_is_empty() {
        let fixture = Fixture::new(ContextClass::Gfx);
        let (buffer, ctx, ring) = (fixture.buffer(), fixture.ctx() as usize, fixture.ring() as usize);
        let adopted = fixture.globals.addr(spot::GFX_ALLOCATOR_ENTRIES) + allocator_entry::SIZE;
        let page = spot::PAGES + 2 * ring_page::SIZE;
        fixture.set(buffer_field::COMMAND_LIST, 0u64);
        fixture.set(buffer_field::ALLOCATOR, 0u64);
        fixture.drain_pool();

        assert_eq!(unsafe { native::ensure_list(&fixture.rt, buffer, ContextClass::Gfx) }, REAPPLIED);
        let allocator = pooled_allocator(ContextClass::Gfx, 1);
        assert_eq!(
            events(),
            [
                Event::RingAlloc { class: ContextClass::Gfx, ctx, size: 0x18, align: 8 },
                Event::Register { allocator: allocator as usize, callback: GFX_CALLBACK, ctx },
                Event::Serial { entry: adopted },
                Event::Acquire { counter: ring + list_ring::COUNTER, ctx, entry: adopted },
                Event::Reset { list: ring_list(0), allocator },
                Event::Record { class: ContextClass::Gfx, buffer: buffer as usize },
                Event::Reapply { ctx },
            ]
        );
        let node = |field: usize| fixture.globals.get::<u64>(spot::NODE + field);
        assert_eq!(fixture.get::<usize>(buffer_field::RING_PAGE), fixture.globals.addr(page));
        assert_eq!(node(ring_page::NODE_NEXT), EARLIER_NODE);
        assert_eq!(fixture.globals.get::<usize>(page + ring_page::NODES), fixture.globals.addr(spot::NODE));
        assert_eq!(node(ring_page::NODE_ALLOCATOR), adopted as u64);
        assert_eq!(fixture.globals.get::<u32>(spot::NODE + ring_page::NODE_SERIAL), SERIAL);
        assert_eq!(fixture.globals.get::<u64>(spot::GFX_ALLOCATOR_HEAD), (8 << 32) | 2);
        assert_eq!(fixture.globals.get::<u64>(spot::COMPUTE_ALLOCATOR_HEAD), (7 << 32) | 1);
        assert_eq!(fixture.get::<usize>(buffer_field::ALLOCATOR), adopted);
        assert_eq!(fixture.get::<u64>(buffer_field::COMMAND_LIST), ring_list(0));
        assert_eq!(fixture.get::<usize>(buffer_field::LIST_SLOT), fixture.globals.addr(spot::RING_SLOTS));
        assert_eq!(fixture.get::<u32>(buffer_field::LIST_RING + list_ring::CURSOR), 1);
        assert_eq!(fixture.globals.get::<usize>(spot::RECORD + list_record::OWNER), ring);
        assert_eq!(fixture.globals.get::<u64>(spot::GFX_POOL + list_pool::HEAD), (5 << 32) | 4);
    }

    #[test]
    fn opening_a_compute_list_uses_the_compute_pools_and_binds_the_heaps_last() {
        let fixture = Fixture::new(ContextClass::Compute);
        let (buffer, ctx) = (fixture.buffer(), fixture.ctx() as usize);
        let list = pooled_list(ContextClass::Compute, 2);
        let adopted = fixture.globals.addr(spot::COMPUTE_ALLOCATOR_ENTRIES) + allocator_entry::SIZE;
        let allocator = pooled_allocator(ContextClass::Compute, 1);
        fixture.set(buffer_field::COMMAND_LIST, 0u64);
        fixture.set(buffer_field::ALLOCATOR, 0u64);

        assert_eq!(unsafe { native::ensure_list(&fixture.rt, buffer, ContextClass::Compute) }, 0);
        assert_eq!(
            events(),
            [
                Event::RingAlloc { class: ContextClass::Compute, ctx, size: 0x18, align: 8 },
                Event::Register { allocator: allocator as usize, callback: COMPUTE_CALLBACK, ctx },
                Event::Serial { entry: adopted },
                Event::Reset { list, allocator },
                Event::Record { class: ContextClass::Compute, buffer: buffer as usize },
                Event::Heaps { list: list as usize, heaps: vec![MAIN_HEAP, SAMPLER_HEAP] },
                Event::Invalidate { class: ContextClass::Compute, ctx },
            ]
        );
        assert_eq!(fixture.get::<u64>(buffer_field::COMMAND_LIST), list);
        assert_eq!(fixture.globals.get::<u64>(spot::COMPUTE_ALLOCATOR_HEAD), (8 << 32) | 2);
        assert_eq!(fixture.globals.get::<u64>(spot::COMPUTE_POOL + list_pool::HEAD), (6 << 32) | 3);
        assert_eq!(fixture.globals.get::<u64>(spot::GFX_ALLOCATOR_HEAD), (7 << 32) | 1);
        assert_eq!(fixture.globals.get::<u64>(spot::GFX_POOL + list_pool::HEAD), (5 << 32) | 2);
        assert_eq!(fixture.globals.get::<usize>(spot::RECORD + list_record::OWNER), fixture.globals.addr(spot::COMPUTE_POOL));
    }

    fn dirty_shadows(fixture: &Fixture) {
        for offset in (buffer_field::HEAP_SHADOW - 8..buffer_field::TABLE_SHADOW + buffer_field::TABLE_SHADOW_LEN + 8).step_by(8) {
            fixture.set(offset, SENTINEL);
        }
    }

    fn shadows(fixture: &Fixture) -> Vec<u64> {
        (buffer_field::HEAP_SHADOW - 8..buffer_field::TABLE_SHADOW + buffer_field::TABLE_SHADOW_LEN + 8)
            .step_by(8)
            .map(|offset| fixture.get(offset))
            .collect()
    }

    fn cleared_shadows() -> Vec<u64> {
        let mut words = vec![SENTINEL; 13];
        words[1..3].fill(0);
        words[8..12].fill(0);
        words
    }

    #[test]
    fn binding_the_heaps_hands_both_to_the_bridge_and_clears_the_two_shadows() {
        for class in CLASSES {
            let fixture = Fixture::new(class);
            let invalidated = Event::Invalidate { class, ctx: fixture.ctx() as usize };
            dirty_shadows(&fixture);
            unsafe { native::set_heaps(&fixture.rt, fixture.buffer(), class) };
            assert_eq!(events(), [Event::Heaps { list: LIST, heaps: vec![MAIN_HEAP, SAMPLER_HEAP] }, invalidated.clone()]);
            assert_eq!(shadows(&fixture), cleared_shadows());

            dirty_shadows(&fixture);
            fixture.ctx.set(ctx_field::HEAP_STATE, HEAP_STATE_KEEPS_HEAPS);
            unsafe { native::set_heaps(&fixture.rt, fixture.buffer(), class) };
            assert_eq!(events(), [invalidated.clone()]);
            assert_eq!(shadows(&fixture), cleared_shadows());

            fixture.ctx.set(ctx_field::HEAP_STATE, 0u8);
            fixture.set(buffer_field::COMMAND_LIST, 0u64);
            unsafe { native::set_heaps(&fixture.rt, fixture.buffer(), class) };
            assert_eq!(events(), [invalidated]);
        }
    }

    #[test]
    fn a_table_allocation_asks_the_ring_of_its_class_for_count_increments() {
        for class in CLASSES {
            let fixture = Fixture::new(class);
            let out = fixture.globals.at(spot::SCRATCH);
            let table = unsafe { native::table_alloc(&fixture.rt, fixture.buffer(), out, 3, class) };
            assert_eq!(table as usize, knobs().ring_alloc);
            assert_eq!(fixture.globals.get::<usize>(spot::SCRATCH), knobs().ring_alloc);
            assert_eq!(events(), [Event::RingAlloc { class, ctx: fixture.ctx() as usize, size: 3 * INCREMENT, align: INCREMENT }]);
        }
    }

    #[test]
    fn a_packed_state_is_sent_once_per_change_and_opens_a_list_when_none_is() {
        let fixture = Fixture::new(ContextClass::Gfx);
        let ctx = fixture.ctx();
        let cached = || fixture.ctx.get::<u32>(ctx_field::PACKED_STATE);
        fixture.ctx.set(ctx_field::PACKED_STATE, 0x1122_3344u32);

        unsafe { native::set_packed_state(&fixture.rt, ctx, 0x1122_3344) };
        assert_eq!(events(), []);

        unsafe { native::set_packed_state(&fixture.rt, ctx, 0xaabb_ccdd) };
        assert_eq!(events(), [Event::Packed { list: LIST, words: [1, 0xaacc_bbdd] }]);
        assert_eq!(cached(), 0xaabb_ccdd);

        fixture.set(buffer_field::COMMAND_LIST, 0u64);
        unsafe { native::set_packed_state(&fixture.rt, ctx, 7) };
        let list = pooled_list(ContextClass::Gfx, 2);
        assert_eq!(
            events(),
            [
                Event::Reset { list, allocator: HELD_ALLOCATOR },
                Event::Record { class: ContextClass::Gfx, buffer: fixture.buffer() as usize },
                Event::Reapply { ctx: ctx as usize },
                Event::Packed { list: list as usize, words: [1, 7] },
            ]
        );
        assert_eq!(cached(), 7);
    }

    #[test]
    fn a_pipeline_sync_sends_the_fixed_cache_action_to_the_open_list() {
        let fixture = Fixture::new(ContextClass::Gfx);
        unsafe { native::pipeline_sync(&fixture.rt, fixture.ctx()) };
        assert_eq!(events(), [Event::Sync { list: LIST, action: 0xc280, scope: 0x2_0000, object: 0, mask: 0xffff_ffff_ff00 }]);

        fixture.set(buffer_field::COMMAND_LIST, 0u64);
        unsafe { native::pipeline_sync(&fixture.rt, fixture.ctx()) };
        let list = pooled_list(ContextClass::Gfx, 2) as usize;
        assert_eq!(events().last(), Some(&Event::Sync { list, action: 0xc280, scope: 0x2_0000, object: 0, mask: 0xffff_ffff_ff00 }));
    }

    fn allocator_entry_words(fixture: &Fixture) -> [u64; 6] {
        std::array::from_fn(|word| fixture.globals.get(spot::SCRATCH + 8 * word))
    }

    #[test]
    fn a_created_allocator_fills_its_pool_entry_and_a_refused_one_leaves_it_alone() {
        let fixture = Fixture::new(ContextClass::Gfx);
        let entry = fixture.globals.at(spot::SCRATCH);
        let device = 0xd0d0_1111usize;
        let created = Event::CreateAllocator { device, kind: 3, iid: IID_ALLOCATOR };
        for word in 0..6 {
            fixture.globals.set(spot::SCRATCH + 8 * word, SENTINEL);
        }

        turn(|knobs| knobs.hr = -5);
        assert!(unsafe { native::allocator_create(&fixture.rt, entry, device as *mut c_void, 3) }.is_null());
        assert_eq!(events(), [created.clone()]);
        assert_eq!(allocator_entry_words(&fixture), [SENTINEL; 6]);

        turn(|knobs| knobs.hr = 0);
        assert_eq!(unsafe { native::allocator_create(&fixture.rt, entry, device as *mut c_void, 3) } as usize, MADE);
        assert_eq!(events(), [created]);
        assert_eq!(allocator_entry_words(&fixture), [MADE as u64, 1, SENTINEL, SENTINEL, SENTINEL, 3]);
    }

    fn wrapper_fields(fixture: &Fixture, wrapper: usize) -> [u64; 5] {
        [heap_wrapper::HEAP, heap_wrapper::CPU_START, heap_wrapper::CPU_END, heap_wrapper::INCREMENT, heap_wrapper::GPU_DELTA]
            .map(|field| fixture.globals.get(wrapper + field))
    }

    #[test]
    fn an_unplaced_heap_wrapper_is_created_and_measured_without_a_scope() {
        let fixture = Fixture::new(ContextClass::Gfx);
        let wrapper = fixture.globals.at(spot::SCRATCH);
        fixture.globals.set(spot::SCRATCH + heap_wrapper::PLACED, 0xffu8);
        unsafe { native::heap_wrapper_create(&fixture.rt, wrapper, 1, 0, 5, 0) };
        assert_eq!(
            events(),
            [
                Event::Increment { device: DEVICE, kind: 1 },
                Event::CreateHeap { device: DEVICE, desc: [1, 5, 0, 1], placement: [0, 5 * u64::from(INCREMENT)], iid: IID_HEAP, out: None },
                Event::Check(0),
                Event::CpuStart { heap: MADE },
                Event::Ready { wrapper: wrapper as usize, source: wrapper as usize },
            ]
        );
        let end = CPU_START + 5 * INCREMENT as u64;
        assert_eq!(wrapper_fields(&fixture, spot::SCRATCH), [MADE as u64, CPU_START, end, INCREMENT as u64, heap_wrapper::NO_GPU_DELTA]);
        assert_eq!(fixture.globals.get::<u8>(spot::SCRATCH + heap_wrapper::PLACED), 0);
    }

    #[test]
    fn a_placed_shader_visible_heap_wrapper_is_scoped_and_trapped_when_it_lands_elsewhere() {
        let fixture = Fixture::new(ContextClass::Gfx);
        let wrapper = fixture.globals.at(spot::SCRATCH);
        let bytes = 5 * INCREMENT as u64;
        let placed = |expected: u64| {
            unsafe { native::heap_wrapper_create(&fixture.rt, wrapper, 0, expected, 5, heap_wrapper::SHADER_VISIBLE) };
            events()
        };
        let before_start = [
            Event::Increment { device: DEVICE, kind: 0 },
            scope("enter", HEAP_SCOPE, Some([CPU_START, bytes])),
            Event::CreateHeap { device: DEVICE, desc: [0, 5, 1, 1], placement: [CPU_START, bytes], iid: IID_HEAP, out: None },
            scope("leave", HEAP_SCOPE, None),
            Event::Check(0),
            Event::CpuStart { heap: MADE },
        ];
        let after_start = [Event::GpuStart { heap: MADE }, Event::Ready { wrapper: wrapper as usize, source: wrapper as usize }];

        assert_eq!(placed(CPU_START), [&before_start[..], &after_start[..]].concat());
        let delta = GPU_START - CPU_START;
        assert_eq!(wrapper_fields(&fixture, spot::SCRATCH), [MADE as u64, CPU_START, CPU_START + bytes, INCREMENT as u64, delta]);
        assert_eq!(fixture.globals.get::<u8>(spot::SCRATCH + heap_wrapper::PLACED), 1);

        turn(|knobs| knobs.cpu_start = CPU_START + 0x1000);
        assert_eq!(placed(CPU_START), [&before_start[..], &[Event::Trap][..], &after_start[..]].concat());
        assert_eq!(fixture.globals.get::<u64>(spot::SCRATCH + heap_wrapper::CPU_START), CPU_START + 0x1000);
    }

    #[test]
    fn a_refused_heap_leaves_the_wrapper_fields_alone_after_marking_the_placement() {
        let fixture = Fixture::new(ContextClass::Gfx);
        let wrapper = fixture.globals.at(spot::SCRATCH);
        for field in [heap_wrapper::HEAP, heap_wrapper::CPU_START, heap_wrapper::CPU_END, heap_wrapper::INCREMENT, heap_wrapper::GPU_DELTA] {
            fixture.globals.set(spot::SCRATCH + field, SENTINEL);
        }
        fixture.globals.set(spot::SCRATCH + heap_wrapper::PLACED, 0xffu8);
        turn(|knobs| knobs.hr = -9);
        unsafe { native::heap_wrapper_create(&fixture.rt, wrapper, 1, 0, 5, 0) };
        assert_eq!(
            events(),
            [
                Event::Increment { device: DEVICE, kind: 1 },
                Event::CreateHeap { device: DEVICE, desc: [1, 5, 0, 1], placement: [0, 5 * u64::from(INCREMENT)], iid: IID_HEAP, out: None },
                Event::Check(-9),
            ]
        );
        assert_eq!(wrapper_fields(&fixture, spot::SCRATCH), [SENTINEL; 5]);
        assert_eq!(fixture.globals.get::<u8>(spot::SCRATCH + heap_wrapper::PLACED), 0);
    }

    #[test]
    fn the_main_heap_is_placed_at_the_given_start_with_one_descriptor_per_increment() {
        let fixture = Fixture::new(ContextClass::Gfx);
        let wrapper = fixture.globals.addr(spot::MAIN_HEAP_WRAPPER);
        unsafe { native::main_heap_create(&fixture.rt, CPU_START, 0x200) };
        assert_eq!(
            events(),
            [
                Event::Increment { device: DEVICE, kind: 0 },
                Event::Increment { device: DEVICE, kind: 0 },
                scope("enter", HEAP_SCOPE, Some([CPU_START, 0x200])),
                Event::CreateHeap { device: DEVICE, desc: [0, 0x10, 1, 1], placement: [CPU_START, 0x200], iid: IID_HEAP, out: None },
                scope("leave", HEAP_SCOPE, None),
                Event::Check(0),
                Event::CpuStart { heap: MADE },
                Event::GpuStart { heap: MADE },
                Event::Ready { wrapper, source: wrapper },
            ]
        );
        let fields = wrapper_fields(&fixture, spot::MAIN_HEAP_WRAPPER);
        assert_eq!(fields, [MADE as u64, CPU_START, CPU_START + 0x200, INCREMENT as u64, GPU_START - CPU_START]);

        turn(|knobs| knobs.increment = 0);
        unsafe { native::main_heap_create(&fixture.rt, CPU_START, 0x200) };
        assert_eq!(events()[..2], [Event::Increment { device: DEVICE, kind: 0 }, Event::Trap]);
    }

    #[test]
    fn a_fence_is_created_shared_inside_its_scope_and_released_when_the_device_refuses_it() {
        let fixture = Fixture::new(ContextClass::Gfx);
        let create = || unsafe { native::fence_create(&fixture.rt) } as usize;
        let created = Event::CreateFence { device: DEVICE, initial: 0, flags: 1, iid: IID_FENCE };
        let (enter, leave) = (scope("enter", FENCE_SCOPE, None), scope("leave", FENCE_SCOPE, None));

        assert_eq!(create(), MADE);
        assert_eq!(events(), [enter.clone(), created.clone(), Event::Check(0), leave.clone()]);

        turn(|knobs| knobs.hr = -3);
        assert_eq!(create(), 0);
        assert_eq!(
            events(),
            [
                enter.clone(),
                created.clone(),
                Event::Check(-3),
                scope("release enter", RELEASE_SCOPE, None),
                Event::Release { object: MADE },
                scope("release leave", RELEASE_SCOPE, None),
                leave.clone(),
            ]
        );

        turn(|knobs| knobs.made = 0);
        assert_eq!(create(), 0);
        assert_eq!(events(), [enter, created, Event::Check(-3), leave]);
    }

    struct Query {
        fixture: Fixture,
    }

    impl Query {
        fn new(kind: u8) -> Self {
            let fixture = Fixture::new(ContextClass::Gfx);
            fixture.globals.set(spot::SCRATCH + query_object::COUNT, 0x40u32);
            fixture.globals.set(spot::SCRATCH + query_object::STRIDE, 0xf008u16);
            fixture.globals.set(spot::SCRATCH + query_object::KIND, kind);
            fixture.globals.set(spot::SCRATCH + query_object::TAG, 0x7777_7777u32);
            for field in [query_object::RESULTS, query_object::HEAP, query_object::READBACK] {
                fixture.globals.set(spot::SCRATCH + field, SENTINEL);
            }
            turn(|knobs| knobs.watched = (fixture.globals.addr(spot::SCRATCH), 0x70));
            Self { fixture }
        }

        fn create(&self) -> (u8, Vec<Event>) {
            let done = unsafe { native::query_create(&self.fixture.rt, self.fixture.globals.at(spot::SCRATCH)) };
            (done, events())
        }

        fn fields(&self) -> (u32, [u64; 3]) {
            let globals = self.fixture.globals;
            let words = [query_object::RESULTS, query_object::HEAP, query_object::READBACK].map(|field| globals.get(spot::SCRATCH + field));
            (globals.get(spot::SCRATCH + query_object::TAG), words)
        }
    }

    fn query_heap(kind: u32) -> Event {
        Event::CreateQueryHeap { device: DEVICE, desc: [kind, 0x40, 1], iid: IID_QUERY_HEAP, out: Some(query_object::HEAP) }
    }

    fn readback() -> Event {
        Event::CreateResource {
            device: DEVICE,
            properties: [3, 0, 0, 1, 1],
            heap_flags: 0,
            desc: [1, 0, 0x200, 0x0001_0001_0000_0001, 1 << 32, 1 << 32, 0],
            state: 0x400,
            clear: 0,
            iid: IID_RESOURCE,
            out: Some(query_object::READBACK),
        }
    }

    #[test]
    fn a_cpu_query_only_allocates_its_results() {
        let query = Query::new(query_object::KIND_CPU);
        assert_eq!(query.create(), (1, vec![Event::AllocResults { bytes: 0x200 }]));
        assert_eq!(query.fields(), (2, [RESULTS as u64, RESULTS as u64, 0]));
    }

    #[test]
    fn a_gpu_query_creates_its_heap_then_a_readback_buffer_of_count_strides() {
        for (kind, heap_kind, tag) in [(query_object::KIND_OCCLUSION, 0, 0), (query_object::KIND_STATISTICS, 2, 3)] {
            let query = Query::new(kind);
            assert_eq!(query.create(), (1, vec![query_heap(heap_kind), Event::Check(0), readback(), Event::Check(0)]));
            assert_eq!(query.fields(), (tag, [SENTINEL, MADE as u64, READBACK as u64]));
        }
    }

    #[test]
    fn a_query_of_an_unknown_kind_is_refused_untouched() {
        let query = Query::new(9);
        assert_eq!(query.create(), (0, vec![]));
        assert_eq!(query.fields(), (0x7777_7777, [SENTINEL; 3]));
    }

    #[test]
    fn a_gpu_query_whose_heap_or_readback_is_refused_reports_failure_and_releases_the_heap() {
        let query = Query::new(query_object::KIND_OCCLUSION);
        turn(|knobs| knobs.hr = -5);
        assert_eq!(query.create(), (0, vec![query_heap(0), Event::Check(-5)]));
        assert_eq!(query.fields(), (0, [SENTINEL; 3]));

        turn(|knobs| (knobs.hr, knobs.readback_hr) = (0, -7));
        let released = Event::Release { object: MADE };
        assert_eq!(query.create(), (0, vec![query_heap(0), Event::Check(0), readback(), Event::Check(-7), released]));
        assert_eq!(query.fields(), (0, [SENTINEL, MADE as u64, SENTINEL]));
    }

    const DIRTY_HEADER: u32 = 0xabcd_e123;

    fn dirty_records(fixture: &Fixture) {
        for index in 0..cbv_record::COUNT {
            fixture.ctx.set(ctx_field::CBV_RECORDS + cbv_record::SIZE * index + cbv_record::HEADER, DIRTY_HEADER);
        }
    }

    fn handles(fixture: &Fixture) -> Vec<(u32, u64, u64)> {
        let record = |index: usize| ctx_field::CBV_RECORDS + cbv_record::SIZE * index;
        let records = (0..cbv_record::COUNT).map(|index| {
            let at = record(index);
            (fixture.ctx.get(at + cbv_record::HEADER), fixture.ctx.get(at + cbv_record::RESOURCE), fixture.ctx.get(at + cbv_record::HANDLE))
        });
        let views = [
            (buffer_field::SRV_HANDLES, buffer_field::SRV_HANDLE_COUNT),
            (buffer_field::UAV_HANDLES, buffer_field::UAV_HANDLE_COUNT),
        ]
        .into_iter()
        .flat_map(|(handles, count)| (0..count).map(move |index| handles + buffer_field::HANDLE_STRIDE * index))
        .map(|offset| (0, 0, fixture.get(offset)));
        records.chain(views).collect()
    }

    fn laid_out_handles() -> Vec<(u32, u64, u64)> {
        let handle = |index: usize| CPU_START + INCREMENT as u64 * index as u64;
        let views = buffer_field::SRV_HANDLE_COUNT + buffer_field::UAV_HANDLE_COUNT;
        let records = (0..cbv_record::COUNT).map(|index| (0xabcd_e010, RING_RESOURCE, handle(index)));
        records.chain((0..views).map(|index| (0, 0, handle(cbv_record::COUNT + index)))).collect()
    }

    #[test]
    fn a_buffer_init_lays_out_one_view_handle_per_slot_across_the_three_tables() {
        for (class, ring_kind, tag) in [(ContextClass::Gfx, 0, 0u8), (ContextClass::Compute, 2, 7)] {
            let fixture = Fixture::new(class);
            let buffer = fixture.buffer();
            dirty_records(&fixture);
            fixture.set(buffer_field::TAG, 0xffu8);
            turn(|knobs| knobs.ring_ready = 0x0201);
            assert_eq!(unsafe { native::buffer_init(&fixture.rt, buffer, class, tag) }, 0x0201);
            let view_heap = class.command_buffer() + buffer_field::VIEW_HEAP;
            assert_eq!(
                events(),
                [
                    Event::RingInit { ring: fixture.ring() as usize, kind: ring_kind },
                    Event::CreateHeap { device: DEVICE, desc: [0, 0xc38, 0, 1], placement: [0; 2], iid: IID_HEAP, out: Some(view_heap) },
                    Event::Check(0),
                    Event::CpuStart { heap: MADE },
                    Event::Increment { device: DEVICE, kind: 0 },
                ]
            );
            assert_eq!(fixture.get::<u8>(buffer_field::TAG), tag);
            assert_eq!(fixture.get::<usize>(buffer_field::VIEW_HEAP), MADE);
            assert_eq!(laid_out_handles().len(), 0xc38);
            assert!(handles(&fixture) == laid_out_handles());
        }
    }

    #[test]
    fn a_buffer_init_stops_when_the_list_ring_is_refused_and_traps_on_a_refused_heap() {
        let fixture = Fixture::new(ContextClass::Gfx);
        let ring = Event::RingInit { ring: fixture.ring() as usize, kind: 0 };
        dirty_records(&fixture);
        fixture.set(buffer_field::TAG, 0xffu8);
        turn(|knobs| knobs.ring_ready = 0x0100);
        assert_eq!(unsafe { native::buffer_init(&fixture.rt, fixture.buffer(), ContextClass::Gfx, 0) }, 0x0100);
        assert_eq!(events(), [ring.clone()]);
        assert_eq!(fixture.get::<u8>(buffer_field::TAG), 0);
        assert_eq!(fixture.ctx.get::<u32>(ctx_field::CBV_RECORDS + cbv_record::HEADER), DIRTY_HEADER);

        turn(|knobs| (knobs.ring_ready, knobs.hr) = (1, -2));
        assert_eq!(unsafe { native::buffer_init(&fixture.rt, fixture.buffer(), ContextClass::Gfx, 0) }, 1);
        let view_heap = ContextClass::Gfx.command_buffer() + buffer_field::VIEW_HEAP;
        assert_eq!(
            events(),
            [
                ring,
                Event::CreateHeap { device: DEVICE, desc: [0, 0xc38, 0, 1], placement: [0; 2], iid: IID_HEAP, out: Some(view_heap) },
                Event::Check(-2),
                Event::Trap,
                Event::CpuStart { heap: 0 },
                Event::Increment { device: DEVICE, kind: 0 },
            ]
        );
    }

    #[test]
    fn the_forecast_of_each_entry_is_the_list_call_its_native_body_makes() {
        let mem = unsafe { ProcessMemory::new() };
        let told = |fixture: &Fixture, rva: usize, second: u64, first: u64| {
            let target = native_target(rva).unwrap();
            (forecast(&mem, &fixture.rt.at, target, [first, second]), watched_list(&mem, target, first))
        };
        for (class, rva) in [(ContextClass::Gfx, title_rva::GFX_SET_HEAPS), (ContextClass::Compute, title_rva::COMPUTE_SET_HEAPS)] {
            let fixture = Fixture::new(class);
            let buffer = fixture.buffer() as u64;
            let bound = vec![Step4Cmd::DescriptorHeaps { heaps: vec![MAIN_HEAP, SAMPLER_HEAP] }];
            assert_eq!(told(&fixture, rva, 0, buffer), (bound, LIST));
            fixture.ctx.set(ctx_field::HEAP_STATE, HEAP_STATE_KEEPS_HEAPS);
            assert_eq!(told(&fixture, rva, 0, buffer), (vec![], LIST));
            fixture.ctx.set(ctx_field::HEAP_STATE, 0u8);
            fixture.set(buffer_field::COMMAND_LIST, 0u64);
            assert_eq!(told(&fixture, rva, 0, buffer), (vec![], 0));
        }
        let fixture = Fixture::new(ContextClass::Gfx);
        let (ctx, buffer) = (fixture.ctx() as u64, fixture.buffer() as u64);
        fixture.ctx.set(ctx_field::PACKED_STATE, 0x1122_3344u32);
        assert_eq!(told(&fixture, title_rva::SET_PACKED_STATE, 0x1122_3344, ctx), (vec![], LIST));
        let packed = vec![Step4Cmd::PackedState { count: 1, value: 0xaacc_bbdd }];
        assert_eq!(told(&fixture, title_rva::SET_PACKED_STATE, 0xaabb_ccdd, ctx), (packed, LIST));
        let synced = vec![Step4Cmd::PipelineSync { action: 0xc280, scope: 0x2_0000, object: 0, mask: 0xffff_ffff_ff00 }];
        assert_eq!(told(&fixture, title_rva::PIPELINE_SYNC, 0, ctx), (synced, LIST));
        for target in NATIVE_TARGETS.iter().filter(|target| target.kind.slots().is_empty()) {
            assert_eq!(told(&fixture, target.baked.rva, 0, buffer), (vec![], 0), "{:#x}", target.baked.rva);
        }
        let with_slots: Vec<usize> = NATIVE_TARGETS.iter().filter(|target| !target.kind.slots().is_empty()).map(|target| target.baked.rva).collect();
        assert_eq!(with_slots, [0x4e4_ca80, 0x4e8_9d80, 0x248_c1b0, 0x156_0960]);
    }

    #[test]
    fn a_ring_take_is_checked_on_the_slot_it_returns_and_the_cursor_it_leaves() {
        let fixture = Fixture::new(ContextClass::Gfx);
        let (ring, ctx, held) = (fixture.ring(), fixture.ctx(), fixture.held());
        let args = [ring as u64, ctx as u64, held as u64, 0, 0];
        let take = || unsafe { native::ring_take(&fixture.rt, ring, ctx, held) } as u64;
        fixture.set(buffer_field::LIST_RING + list_ring::CURSOR, 3u32);
        assert_eq!(fixture.drift(title_rva::LIST_RING_TAKE, args, take), []);
        let slots = fixture.globals.addr(spot::RING_SLOTS) as u64;
        let unwrapped = || {
            fixture.set(buffer_field::LIST_RING + list_ring::CURSOR, 4u32);
            slots + 8
        };
        fixture.set(buffer_field::LIST_RING + list_ring::CURSOR, 3u32);
        assert_eq!(
            fixture.drift(title_rva::LIST_RING_TAKE, args, unwrapped),
            [drift("slot", 0, slots + 24, slots + 8), drift("cursor", 0, 0, 4)]
        );
    }

    #[test]
    fn a_pool_pop_is_checked_to_return_nothing_or_an_entry_of_the_pool() {
        let fixture = Fixture::new(ContextClass::Gfx);
        let pool = fixture.globals.at(spot::GFX_POOL);
        let args = [pool as u64, fixture.held() as u64, 0, 0, 0];
        let pop = || unsafe { native::pool_pop(&fixture.rt, pool, fixture.held()) } as u64;
        assert_eq!(fixture.drift(title_rva::LIST_POOL_POP, args, pop), []);
        fixture.drain_pool();
        assert_eq!(fixture.drift(title_rva::LIST_POOL_POP, args, pop), []);
        let entries = fixture.globals.addr(spot::GFX_POOL_ENTRIES) as u64;
        for stray in [entries + 8, entries + 0x40, entries - 0x10] {
            assert_eq!(fixture.drift(title_rva::LIST_POOL_POP, args, || stray), [drift("empty_or_pooled", 0, 1, 0)]);
        }
    }

    #[test]
    fn an_opened_list_is_checked_against_its_slot_and_the_allocator_it_keeps() {
        for (class, rva) in [(ContextClass::Gfx, title_rva::ENSURE_GFX_LIST), (ContextClass::Compute, title_rva::ENSURE_COMPUTE_LIST)] {
            let fixture = Fixture::new(class);
            let args = [fixture.buffer() as u64, 0, 0, 0, 0];
            let open = || unsafe { native::ensure_list(&fixture.rt, fixture.buffer(), class) };
            fixture.set(buffer_field::COMMAND_LIST, 0u64);
            assert_eq!(fixture.drift(rva, args, open), []);
            fixture.set(buffer_field::ALLOCATOR, 0u64);
            assert_eq!(fixture.drift(rva, args, open), []);

            let wrong_list = || {
                fixture.set(buffer_field::COMMAND_LIST, 0xbad_1157u64);
                0
            };
            assert_eq!(fixture.drift(rva, args, wrong_list), [drift("list", 0, pooled_list(class, 3), 0xbad_1157)]);
            let swapped_allocator = || {
                open();
                fixture.set(buffer_field::ALLOCATOR, fixture.held() as u64);
                0
            };
            fixture.drain_pool();
            assert_eq!(fixture.drift(rva, args, swapped_allocator), [drift("allocator_kept", 0, 1, 0)]);
            events();
        }
    }

    #[test]
    fn a_heap_rebind_is_checked_to_leave_both_shadows_clear() {
        let fixture = Fixture::new(ContextClass::Gfx);
        let args = [fixture.buffer() as u64, 0, 0, 0, 0];
        dirty_shadows(&fixture);
        let bind = || {
            unsafe { native::set_heaps(&fixture.rt, fixture.buffer(), ContextClass::Gfx) };
            0
        };
        assert_eq!(fixture.drift(title_rva::GFX_SET_HEAPS, args, bind), []);
        let leaves_a_word = || {
            fixture.set(buffer_field::TABLE_SHADOW + 24, 5u64);
            fixture.set(buffer_field::HEAP_SHADOW + 8, 6u64);
            0
        };
        assert_eq!(
            fixture.drift(title_rva::GFX_SET_HEAPS, args, leaves_a_word),
            [drift("table_shadow", 3, 0, 5), drift("heap_shadow", 1, 0, 6)]
        );
    }

    #[test]
    fn a_table_allocation_and_a_packed_state_are_checked_on_the_word_they_store() {
        let fixture = Fixture::new(ContextClass::Gfx);
        let out = fixture.globals.at(spot::SCRATCH);
        let args = [fixture.buffer() as u64, out as u64, 3, 0, 0];
        let allocate = || unsafe { native::table_alloc(&fixture.rt, fixture.buffer(), out, 3, ContextClass::Gfx) } as u64;
        assert_eq!(fixture.drift(title_rva::GFX_TABLE_ALLOC, args, allocate), []);
        let table = knobs().ring_alloc as u64;
        assert_eq!(fixture.drift(title_rva::GFX_TABLE_ALLOC, args, || table + 0x20), [drift("table", 0, table + 0x20, table)]);

        let args = [fixture.ctx() as u64, 0x1_0000_0009, 0, 0, 0];
        let apply = || {
            unsafe { native::set_packed_state(&fixture.rt, fixture.ctx(), 9) };
            0
        };
        assert_eq!(fixture.drift(title_rva::SET_PACKED_STATE, args, apply), []);
        let forgets = || {
            fixture.ctx.set(ctx_field::PACKED_STATE, 8u32);
            0
        };
        assert_eq!(fixture.drift(title_rva::SET_PACKED_STATE, args, forgets), [drift("applied", 0, 9, 8)]);
        for rva in [title_rva::PIPELINE_SYNC, title_rva::FENCE_CREATE] {
            assert_eq!(fixture.drift(rva, [0x1, 0x3, 0x5, 0x7, 0x9], || 0xdead), []);
        }
    }

    #[test]
    fn a_created_allocator_is_checked_on_every_field_of_its_entry() {
        let fixture = Fixture::new(ContextClass::Gfx);
        let entry = fixture.globals.at(spot::SCRATCH);
        let args = [entry as u64, DEVICE as u64, 0x1_0000_0003, 0, 0];
        let create = || unsafe { native::allocator_create(&fixture.rt, entry, DEVICE as *mut c_void, 3) } as u64;
        fixture.globals.set(spot::SCRATCH + allocator_entry::NEXT, 0x55u32);
        assert_eq!(fixture.drift(title_rva::ALLOCATOR_CREATE, args, create), []);
        let miscounted = || {
            let made = create();
            fixture.globals.set(spot::SCRATCH + allocator_entry::USERS, 2u32);
            fixture.globals.set(spot::SCRATCH + allocator_entry::NEXT, 0x55u32);
            made
        };
        assert_eq!(fixture.drift(title_rva::ALLOCATOR_CREATE, args, miscounted), [drift("users", 0, 1, 2), drift("next", 0, 0, 0x55)]);

        turn(|knobs| knobs.hr = -5);
        assert_eq!(fixture.drift(title_rva::ALLOCATOR_CREATE, args, create), []);
        let scribbles = || {
            fixture.globals.set(spot::SCRATCH + 0x18, 0x99u64);
            0
        };
        let kept: u64 = fixture.globals.get(spot::SCRATCH + 0x18);
        assert_eq!(fixture.drift(title_rva::ALLOCATOR_CREATE, args, scribbles), [drift("entry", 3, kept, 0x99)]);
    }

    #[test]
    fn a_heap_wrapper_is_checked_on_its_placement_span_and_gpu_delta() {
        let fixture = Fixture::new(ContextClass::Gfx);
        let wrapper = fixture.globals.at(spot::SCRATCH);
        let create = |expected: u64, flags: u32| {
            unsafe { native::heap_wrapper_create(&fixture.rt, wrapper, 0, expected, 5, flags) };
            0
        };
        let args = |expected: u64, flags: u32| [wrapper as u64, 0, expected, 5, flags as u64];
        let rva = title_rva::HEAP_WRAPPER_CREATE;
        assert_eq!(fixture.drift(rva, args(0, 0), || create(0, 0)), []);
        turn(|knobs| knobs.made = MADE + 0x10);
        assert_eq!(fixture.drift(rva, args(CPU_START, 1), || create(CPU_START, 1)), []);

        turn(|knobs| (knobs.made, knobs.cpu_start) = (MADE + 0x20, CPU_START + 0x1000));
        assert_eq!(
            fixture.drift(rva, args(CPU_START, 1), || create(CPU_START, 1)),
            [drift("cpu_start", 0, CPU_START, CPU_START + 0x1000)]
        );
        turn(|knobs| (knobs.made, knobs.cpu_start) = (MADE + 0x30, CPU_START));
        let short_and_visible = || {
            create(0, 0);
            fixture.globals.set(spot::SCRATCH + heap_wrapper::CPU_END, CPU_START + 0x80);
            fixture.globals.set(spot::SCRATCH + heap_wrapper::GPU_DELTA, 0x1234u64);
            fixture.globals.set(spot::SCRATCH + heap_wrapper::PLACED, 1u8);
            0
        };
        assert_eq!(
            fixture.drift(rva, args(0, 0), short_and_visible),
            [
                drift("placed", 0, 0, 1),
                drift("cpu_end", 0, CPU_START + 0xa0, CPU_START + 0x80),
                drift("gpu_delta", 0, heap_wrapper::NO_GPU_DELTA, 0x1234)
            ]
        );
        turn(|knobs| knobs.hr = -1);
        assert_eq!(fixture.drift(rva, args(0, 0), || create(0, 0)), []);
        events();
    }

    #[test]
    fn the_main_heap_is_checked_as_a_placed_wrapper_of_the_given_bytes() {
        let fixture = Fixture::new(ContextClass::Gfx);
        let args = [CPU_START, 0x200, 0, 0, 0];
        let create = || {
            unsafe { native::main_heap_create(&fixture.rt, CPU_START, 0x200) };
            0
        };
        assert_eq!(fixture.drift(title_rva::MAIN_HEAP_CREATE, args, create), []);
        turn(|knobs| knobs.made = MADE + 0x10);
        let half = || {
            create();
            fixture.globals.set(spot::MAIN_HEAP_WRAPPER + heap_wrapper::CPU_END, CPU_START + 0x100);
            0
        };
        assert_eq!(
            fixture.drift(title_rva::MAIN_HEAP_CREATE, args, half),
            [drift("cpu_end", 0, CPU_START + 0x200, CPU_START + 0x100)]
        );
        events();
    }

    #[test]
    fn a_created_query_is_checked_on_its_tag_and_the_objects_of_its_kind() {
        let rva = title_rva::QUERY_CREATE;
        for kind in [query_object::KIND_CPU, query_object::KIND_OCCLUSION, query_object::KIND_STATISTICS, 9] {
            let query = Query::new(kind);
            let args = [query.fixture.globals.addr(spot::SCRATCH) as u64, 0, 0, 0, 0];
            assert_eq!(query.fixture.drift(rva, args, || query.create().0 as u64), [], "{kind}");
            if kind != 9 {
                turn(|knobs| knobs.hr = -5);
                assert_eq!(query.fixture.drift(rva, args, || query.create().0 as u64), [], "{kind}");
            }
        }
        let query = Query::new(query_object::KIND_STATISTICS);
        let args = [query.fixture.globals.addr(spot::SCRATCH) as u64, 0, 0, 0, 0];
        let mistagged = || {
            query.create();
            query.fixture.globals.set(spot::SCRATCH + query_object::TAG, 0u32);
            query.fixture.globals.set(spot::SCRATCH + query_object::READBACK, 0u64);
            0x101
        };
        assert_eq!(query.fixture.drift(rva, args, mistagged), [drift("tag", 0, 3, 0), drift("readback", 0, 1, 0)]);

        let query = Query::new(9);
        let args = [query.fixture.globals.addr(spot::SCRATCH) as u64, 0, 0, 0, 0];
        let retagged = || {
            query.fixture.globals.set(spot::SCRATCH + query_object::TAG, 1u32);
            1
        };
        assert_eq!(query.fixture.drift(rva, args, retagged), [drift("done", 0, 0, 1), drift("tag", 0, 0x7777_7777, 1)]);

        let query = Query::new(query_object::KIND_CPU);
        let args = [query.fixture.globals.addr(spot::SCRATCH) as u64, 0, 0, 0, 0];
        let split = || {
            query.create();
            query.fixture.globals.set(spot::SCRATCH + query_object::RESULTS, 0x1u64);
            1
        };
        assert_eq!(query.fixture.drift(rva, args, split), [drift("results", 0, RESULTS as u64, 1)]);
    }

    #[test]
    fn a_buffer_init_is_checked_on_every_record_and_every_view_handle() {
        for (class, rva, tag) in [(ContextClass::Gfx, title_rva::GFX_BUFFER_INIT, 0u8), (ContextClass::Compute, title_rva::COMPUTE_BUFFER_INIT, 7)] {
            let fixture = Fixture::new(class);
            let args = [fixture.buffer() as u64, 0x100 + tag as u64, 0, 0, 0];
            let init = || unsafe { native::buffer_init(&fixture.rt, fixture.buffer(), class, tag) } as u64;
            dirty_records(&fixture);
            assert_eq!(fixture.drift(rva, args, init), []);

            let last_uav = buffer_field::UAV_HANDLES + buffer_field::HANDLE_STRIDE * (buffer_field::UAV_HANDLE_COUNT - 1);
            let last_record = ctx_field::CBV_RECORDS + cbv_record::SIZE * (cbv_record::COUNT - 1);
            let first_srv: u64 = fixture.get(buffer_field::SRV_HANDLES);
            let expected_uav: u64 = fixture.get(last_uav);
            let one_off = || {
                let ready = init();
                fixture.set(last_uav, expected_uav + 1);
                fixture.set(buffer_field::SRV_HANDLES, first_srv - 1);
                fixture.ctx.set(last_record + cbv_record::RESOURCE, 0x1u64);
                fixture.ctx.set(last_record + cbv_record::HEADER, 0xabcd_e011u32);
                fixture.set(buffer_field::TAG, tag + 1);
                ready
            };
            assert_eq!(
                fixture.drift(rva, args, one_off),
                [
                    drift("tag", 0, tag as u64, tag as u64 + 1),
                    drift("cbv_header", 0x197, 0x10, 0x11),
                    drift("cbv_resource", 0x197, RING_RESOURCE, 1),
                    drift("srv_handle", 0, first_srv, first_srv - 1),
                    drift("uav_handle", 0x36f, expected_uav, expected_uav + 1),
                ]
            );

            turn(|knobs| knobs.ring_ready = 0x100);
            fixture.set(buffer_field::VIEW_HEAP, 0u64);
            assert_eq!(fixture.drift(rva, args, init), []);
            let never_made = || {
                fixture.set(buffer_field::TAG, tag);
                1
            };
            assert_eq!(fixture.drift(rva, args, never_made).first(), Some(&drift("view_heap", 0, 1, 0)));
            events();
        }
    }

    #[cfg(windows)]
    const LONGEST_DISPLACED: usize = 10;

    #[cfg(windows)]
    fn with_function_table(image: &[u8]) -> Vec<u8> {
        const PE_AT: usize = 0x80;
        const PE64_AT: usize = PE_AT + 24;
        const EXCEPTION_DIRECTORY_AT: usize = PE64_AT + 112 + 8 * 3;
        const TABLE_AT: usize = 0x1000;
        const ROW: usize = 12;

        let mut image = image.to_vec();
        let mut put = |at: usize, bytes: &[u8]| image[at..at + bytes.len()].copy_from_slice(bytes);
        put(0, b"MZ");
        put(0x3c, &(PE_AT as u32).to_le_bytes());
        put(PE_AT, b"PE\0\0");
        put(PE64_AT, &0x20bu16.to_le_bytes());
        put(EXCEPTION_DIRECTORY_AT, &(TABLE_AT as u32).to_le_bytes());
        put(EXCEPTION_DIRECTORY_AT + 4, &((ROW * NATIVE_TARGETS.len()) as u32).to_le_bytes());
        for (index, target) in NATIVE_TARGETS.iter().enumerate() {
            let begin = target.baked.rva as u32;
            put(TABLE_AT + ROW * index, &begin.to_le_bytes());
            put(TABLE_AT + ROW * index + 4, &(begin + PROLOGUE_LEN as u32).to_le_bytes());
        }
        image
    }

    #[cfg(windows)]
    #[test]
    fn apply_detours_the_seventeen_entries_only_in_native_mode_with_a_bridge_and_matching_prologues() {
        use SgaStep4Mode::{Check, Native, Off};

        let end = NATIVE_TARGETS.iter().map(|target| target.baked.rva).chain(DEFERRED.iter().map(|entry| entry.rva)).max().unwrap();
        let mut pristine = vec![0u8; end + PROLOGUE_LEN];
        for (rva, prologue) in NATIVE_TARGETS
            .iter()
            .map(|target| (target.baked.rva, target.baked.prologue))
            .chain(DEFERRED.iter().map(|entry| (entry.rva, entry.prologue)))
        {
            pristine[rva..rva + PROLOGUE_LEN].copy_from_slice(&prologue);
        }
        let mut image = pristine.clone();
        let (base, size) = (image.as_mut_ptr() as usize, image.len());
        let run = |mode, bridge| unsafe { apply(mode, base, size, bridge) };
        let bridge = Some(BRIDGE);
        let checked = Report { verified: 17, deferred_verified: 2, ..Report::default() };

        assert_eq!(run(Off, bridge), Report { mode: Off, ..Report::default() });
        assert_eq!(run(Check, bridge), Report { mode: Check, refused: 17, ..checked });
        assert_eq!(run(Native, None), Report { mode: Native, ..checked });
        assert!(image == pristine);

        let mut tabled = with_function_table(&pristine);
        let wrapped = unsafe { apply(Check, tabled.as_mut_ptr() as usize, tabled.len(), bridge) };
        assert_eq!(wrapped, Report { mode: Check, installed: 17, ..checked });
        for target in &NATIVE_TARGETS {
            let at = target.baked.rva;
            assert_eq!(tabled[at], 0xe9);
            assert_eq!(tabled[at + LONGEST_DISPLACED..at + PROLOGUE_LEN], pristine[at + LONGEST_DISPLACED..at + PROLOGUE_LEN]);
        }
        for entry in &DEFERRED {
            assert_eq!(tabled[entry.rva..entry.rva + PROLOGUE_LEN], entry.prologue);
        }

        image[DEFERRED[0].rva] ^= 0xff;
        assert_eq!(run(Native, None), Report { mode: Native, deferred_verified: 1, deferred_mismatched: 1, ..checked });
        image[DEFERRED[0].rva] ^= 0xff;
        image[title_rva::FENCE_CREATE + 7] ^= 0xff;
        assert_eq!(run(Native, bridge), Report { mode: Native, verified: 16, mismatched: 1, ..checked });
        image[title_rva::FENCE_CREATE + 7] ^= 0xff;
        assert!(image == pristine);

        assert_eq!(run(Native, bridge), Report { mode: Native, installed: 17, ..checked });
        let mut expected = pristine.clone();
        for target in &NATIVE_TARGETS {
            let at = target.baked.rva;
            assert_eq!(image[at], 0xe9);
            let rel = i32::from_le_bytes(image[at + 1..at + 5].try_into().unwrap());
            let stub = (base + at + 5).wrapping_add_signed(rel as isize);
            let live_stub = unsafe { std::slice::from_raw_parts(stub as *const u8, 14) };
            assert_eq!(live_stub, crate::tail_jump_stub(native_entry(at).unwrap()));
            expected[at..at + 5].copy_from_slice(&image[at..at + 5]);
        }
        assert!(image == expected);

        let after_install = Report { verified: 0, mismatched: 17, ..checked };
        assert_eq!(run(Native, bridge), Report { mode: Native, ..after_install });
        assert!(image == expected);
    }
}
