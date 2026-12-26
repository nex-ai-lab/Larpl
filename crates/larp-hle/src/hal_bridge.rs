//! Live in-process host bridge for `native_vi_hal.dll` (`Native-VI-baketls.exe`).
//!
//! Defines the exact `#[repr(C)]` `NviHalVtable` (`664` bytes, `82` slots, ABI v1)
//! matching `native-vi-hal/src/abi.rs` and `include/native_vi_hal.h`, populates every
//! required title slot (`49/49`, `0` NULL) from `larp_hle` / `larp_gpu`, loads
//! `native_vi_hal.dll` via `LoadLibraryW`, registers the backend via
//! `nvi_hal_register_backend(&vtable)`, and resolves `native_vi_hal.dll` IAT imports
//! directly to the DLL exports with `0` Xbox DLLs bound.

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use larp_pe::{ImageInfo, ImportSymbol};
use windows_sys::Win32::Foundation::HMODULE;
use windows_sys::Win32::System::LibraryLoader::GetProcAddress;

pub type HResult = i32;
pub type WinBool = i32;

pub const S_OK: HResult = 0;
/// ABI version checked by `nvi_hal_register_backend`.
pub const NVI_HAL_ABI_VERSION: u32 = 1;
/// Total dispatchable slots in `NviHalVtable`.
pub const NVI_HAL_SLOT_COUNT: usize = 82;
/// Required title base import slots (`Native-VI-baketls.exe` imports all 49).
pub const NVI_HAL_REQUIRED_TITLE_SLOTS: usize = 49;
const SGA157_SLOTS: usize = 157;
const SGA157_ABI_VERSION: u32 = 1;

#[repr(C)]
struct Sga157Binding {
    title_rva: u32,
    reserved: u32,
    entry: *const c_void,
}

#[repr(C)]
struct Sga157Registration {
    abi_version: u32,
    struct_size: u32,
    slots: [Sga157Binding; SGA157_SLOTS],
}

type RegisterSga157 = unsafe extern "system" fn(*const Sga157Registration) -> HResult;

fn register_sga157(
    register: RegisterSga157,
    entries: [(u32, usize); SGA157_SLOTS],
) -> Result<(), String> {
    if entries.iter().any(|&(rva, address)| rva == 0 || address == 0)
        || entries.windows(2).any(|pair| pair[0].0 >= pair[1].0)
    {
        return Err("baked SGA HAL entries must be non-null and strictly ordered by RVA".into());
    }
    let table = Sga157Registration {
        abi_version: SGA157_ABI_VERSION,
        struct_size: core::mem::size_of::<Sga157Registration>() as u32,
        slots: entries.map(|(title_rva, address)| Sga157Binding {
            title_rva,
            reserved: 0,
            entry: address as *const c_void,
        }),
    };
    // SAFETY: the complete repr(C) v1 table is readable for the call.
    let status = unsafe { register(&table) };
    if status != S_OK {
        return Err(format!("nvi_hal_register_sga157_v1 failed with HRESULT {status:#010x}"));
    }
    Ok(())
}
#[repr(C)]
struct TableRegistration<const N: usize> {
    abi_version: u32,
    struct_size: u32,
    slots: [usize; N],
}

type RegisterTable<const N: usize> = unsafe extern "system" fn(*const TableRegistration<N>) -> HResult;

/// Expected byte size of `NviHalVtable` (`8`-byte header + `82 * 8` pointers).
pub const NVI_HAL_VTABLE_BYTES: usize = 664;
/// DLL name referenced by `scarlett-gut` patched executables.
pub const NVI_HAL_DLLS: [&str; 2] = ["larp_hal.dll", "native_vi_hal.dll"];

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct XSystemVersion {
    pub major: u16,
    pub minor: u16,
    pub build: u16,
    pub revision: u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XSystemAnalyticsInfo {
    pub os: XSystemVersion,
    pub hosting_os: XSystemVersion,
    pub family: [u8; 64],
    pub form: [u8; 64],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct XMemWorkingSetStatistics {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

pub type StubLogCallback = unsafe extern "system" fn(name: *const c_char, hit_count: u64);

// --- Exact Win64 ABI function-pointer typedefs for all 82 slots ---

// XboxBvhBuilder (7)
pub type FnBvhCtor = unsafe extern "system" fn(*mut c_void, *mut c_void, u8) -> *mut c_void;
pub type FnBvhDtor = unsafe extern "system" fn(*mut c_void);
pub type FnBvhBuildBatched2X =
    unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const c_void);
pub type FnBvhCopy = unsafe extern "system" fn(*mut c_void, *mut c_void, u64, u64, u32);
pub type FnBvhPrebuildInfo =
    unsafe extern "system" fn(*mut c_void, *const c_void, *const c_void, *mut c_void);
pub type FnBvhRehydrateBatched2X =
    unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const c_void, *const u64) -> HResult;
pub type FnBvhSet64BitMortonCodes = unsafe extern "system" fn(*mut c_void, u8);

// AcpHal / Apu (9)
pub type FnAcpHalAllocateShapeContexts = unsafe extern "system" fn(*mut c_void) -> HResult;
pub type FnAcpHalCreate = unsafe extern "system" fn(*mut *mut c_void) -> HResult;
pub type FnAcpHalReleaseShapeContexts = unsafe extern "system" fn() -> HResult;
pub type FnApuAlloc =
    unsafe extern "system" fn(*mut *mut c_void, *mut u32, u32, u32, u32) -> HResult;
pub type FnApuCreateHeap = unsafe extern "system" fn(u32, u32) -> HResult;
pub type FnApuFree = unsafe extern "system" fn(*mut c_void);
pub type FnApuIsVirtualAddressValid = unsafe extern "system" fn(*const c_void, u32) -> u8;
pub type FnApuMapApuAddress = unsafe extern "system" fn(u32) -> *mut c_void;
pub type FnApuMapVirtualAddress = unsafe extern "system" fn(*const c_void) -> u32;

// d3d12_xs (3)
pub type FnD3D12ConfigureVirtualMemoryX = unsafe extern "system" fn(*mut c_void) -> HResult;
pub type FnD3D12SerializeVersionedRootSignature =
    unsafe extern "system" fn(*const c_void, *mut *mut c_void, *mut *mut c_void) -> HResult;
pub type FnD3D12XboxCreateDevice =
    unsafe extern "system" fn(*const c_void, *const c_void, *const c_void, *mut *mut c_void) -> HResult;

// XCRDAPI (1)
pub type FnDStorageGetFactory =
    unsafe extern "system" fn(*const c_void, *mut *mut c_void) -> HResult;

// GameInput (1, ordinal @1)
pub type FnGameInputCreate = unsafe extern "system" fn(*mut *mut c_void) -> HResult;

// xapu (5)
pub type FnXApuConnect =
    unsafe extern "system" fn(*const c_void, *mut c_void, *mut *mut c_void) -> HResult;
pub type FnXApuDequeueResult = unsafe extern "system" fn(*mut c_void, *mut c_void) -> HResult;
pub type FnXApuDisconnect = unsafe extern "system" fn(*mut c_void) -> HResult;
pub type FnXApuEnqueueCommand =
    unsafe extern "system" fn(*mut c_void, *const c_void, *mut u32) -> HResult;
pub type FnXApuGetResultCount = unsafe extern "system" fn(*mut c_void, *mut u32) -> u32;

// chad / XDsp (5)
pub type FnXDspActivate = unsafe extern "system" fn(
    *mut c_void,
    *const c_void,
    *mut *const c_void,
    *mut *mut c_void,
) -> HResult;
pub type FnXDspConnectWithMaxStreamLimit =
    unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32, *mut *mut c_void) -> HResult;
pub type FnXDspDeactivate = unsafe extern "system" fn(*mut c_void) -> HResult;
pub type FnXDspDisconnect = unsafe extern "system" fn(*mut c_void) -> HResult;
pub type FnXDspSubmitCommand =
    unsafe extern "system" fn(*mut c_void, *const c_void, *mut u32) -> HResult;

// xg_xs (2)
pub type FnXGCreateTextureComputer =
    unsafe extern "system" fn(*const c_void, *mut *mut c_void) -> HResult;
pub type FnXGSuggestSwizzleMode =
    unsafe extern "system" fn(*const c_void, u32, *mut u32) -> HResult;

// xmem (12)
pub type FnXMemAlloc = unsafe extern "system" fn(usize, u64) -> *mut c_void;
pub type FnXMemAllocatePhysicalPages =
    unsafe extern "system" fn(u64, *mut usize, *mut usize) -> WinBool;
pub type FnXMemFree = unsafe extern "system" fn(*mut c_void, u64);
pub type FnXMemFreePhysicalPages = unsafe extern "system" fn(usize, *const usize) -> WinBool;
pub type FnXMemGetWorkingSetStatistics =
    unsafe extern "system" fn(u32, *mut XMemWorkingSetStatistics) -> WinBool;
pub type FnXMemIsToolsMemAvailable = unsafe extern "system" fn() -> WinBool;
pub type FnXMemMapPhysicalPages =
    unsafe extern "system" fn(*mut c_void, usize, *const usize) -> *mut c_void;
pub type FnXMemMapPhysicalPagesScatter =
    unsafe extern "system" fn(*const *mut c_void, usize, *const usize) -> WinBool;
pub type FnXMemTransferMemory = unsafe extern "system" fn(u32, usize) -> WinBool;
pub type FnXMemVirtualAlloc =
    unsafe extern "system" fn(*mut c_void, usize, u32, u64, u32) -> *mut c_void;

// amd_fidelityfx_loader_xbox (4)
pub type FnFfxCreateContext =
    unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void) -> u32;
pub type FnFfxDestroyContext = unsafe extern "system" fn(*mut c_void, *const c_void) -> u32;
pub type FnFfxDispatch = unsafe extern "system" fn(*mut c_void, *const c_void) -> u32;
pub type FnFfxQuery = unsafe extern "system" fn(*mut c_void, *mut c_void) -> u32;

// XSystem PC primitives (2)
pub type FnXSystemGetDeviceType = unsafe extern "system" fn() -> u32;
pub type FnXSystemGetAnalyticsInfo =
    unsafe extern "system" fn(*mut XSystemAnalyticsInfo) -> *mut XSystemAnalyticsInfo;

// CLWB publish hook (1)
pub type FnOnClwbRange = unsafe extern "system" fn(u64, u64);

// Step 1 + Step 2 SGA baked detours (30)
pub type FnSgaBindDrawVertexStreams = unsafe extern "system" fn(*const u8, *const u32) -> u32;
pub type FnSgaCtxPtrPtr = unsafe extern "system" fn(*mut u8, *const u8, *mut u8);
pub type FnSgaMatCtxBc = unsafe extern "system" fn(*const u8, *mut u8, *const u8);
pub type FnSgaCtxOnly = unsafe extern "system" fn(*mut u8);
pub type FnSgaCopySrvUavGated = unsafe extern "system" fn(*mut u8, *const u32, *const u8);
pub type FnSgaCopyCbvGated = unsafe extern "system" fn(*mut u8, u32, *const u8);
pub type FnSgaDispatch3 = unsafe extern "system" fn(*mut u8, u32, u32, u32);
pub type FnSgaDispatchMesh = unsafe extern "system" fn(*mut u8, u32);
pub type FnSgaDrawIndexed5 = unsafe extern "system" fn(*mut u8, u32, u32, u32, i32);
pub type FnSgaDrawIndexedSingle = unsafe extern "system" fn(*mut u8, u32, u32, i32);
pub type FnSgaCtxDirty = unsafe extern "system" fn(*mut u8, u64);
pub type FnSgaIndirectItem = unsafe extern "system" fn(*mut u8, *const u8, u32);
pub type FnSgaIndirectHeapOff = unsafe extern "system" fn(*mut u8, u64, u32);
pub type FnSgaIndirectHeap = unsafe extern "system" fn(*mut u8, u64);
pub type FnSgaSetCachedResource = unsafe extern "system" fn(*mut u8, usize);

/// Exact C-ABI dispatch table passed to `nvi_hal_register_backend`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NviHalVtable {
    pub abi_version: u32,
    pub struct_size: u32,

    // --- XboxBvhBuilder (7) ---
    pub bvh_ctor: Option<FnBvhCtor>,
    pub bvh_dtor: Option<FnBvhDtor>,
    pub bvh_build_batched_2x: Option<FnBvhBuildBatched2X>,
    pub bvh_copy: Option<FnBvhCopy>,
    pub bvh_prebuild_info: Option<FnBvhPrebuildInfo>,
    pub bvh_rehydrate_batched_2x: Option<FnBvhRehydrateBatched2X>,
    pub bvh_set_64bit_morton_codes: Option<FnBvhSet64BitMortonCodes>,

    // --- AcpHal / Apu (9) ---
    pub acp_hal_allocate_shape_contexts: Option<FnAcpHalAllocateShapeContexts>,
    pub acp_hal_create: Option<FnAcpHalCreate>,
    pub acp_hal_release_shape_contexts: Option<FnAcpHalReleaseShapeContexts>,
    pub apu_alloc: Option<FnApuAlloc>,
    pub apu_create_heap: Option<FnApuCreateHeap>,
    pub apu_free: Option<FnApuFree>,
    pub apu_is_virtual_address_valid: Option<FnApuIsVirtualAddressValid>,
    pub apu_map_apu_address: Option<FnApuMapApuAddress>,
    pub apu_map_virtual_address: Option<FnApuMapVirtualAddress>,

    // --- d3d12_xs (3) ---
    pub d3d12_configure_virtual_memory_x: Option<FnD3D12ConfigureVirtualMemoryX>,
    pub d3d12_serialize_versioned_root_signature: Option<FnD3D12SerializeVersionedRootSignature>,
    pub d3d12_xbox_create_device: Option<FnD3D12XboxCreateDevice>,

    // --- XCRDAPI (1) ---
    pub dstorage_get_factory: Option<FnDStorageGetFactory>,

    // --- GameInput (1, ordinal @1) ---
    pub game_input_create: Option<FnGameInputCreate>,

    // --- xapu (5) ---
    pub xapu_connect: Option<FnXApuConnect>,
    pub xapu_dequeue_result: Option<FnXApuDequeueResult>,
    pub xapu_disconnect: Option<FnXApuDisconnect>,
    pub xapu_enqueue_command: Option<FnXApuEnqueueCommand>,
    pub xapu_get_result_count: Option<FnXApuGetResultCount>,

    // --- chad / XDsp (5) ---
    pub xdsp_activate: Option<FnXDspActivate>,
    pub xdsp_connect_with_max_stream_limit: Option<FnXDspConnectWithMaxStreamLimit>,
    pub xdsp_deactivate: Option<FnXDspDeactivate>,
    pub xdsp_disconnect: Option<FnXDspDisconnect>,
    pub xdsp_submit_command: Option<FnXDspSubmitCommand>,

    // --- xg_xs (2) ---
    pub xg_create_texture_computer: Option<FnXGCreateTextureComputer>,
    pub xg_suggest_swizzle_mode: Option<FnXGSuggestSwizzleMode>,

    // --- xmem (12) ---
    pub xmem_alloc: Option<FnXMemAlloc>,
    pub xmem_alloc_default: Option<FnXMemAlloc>,
    pub xmem_allocate_physical_pages: Option<FnXMemAllocatePhysicalPages>,
    pub xmem_free: Option<FnXMemFree>,
    pub xmem_free_default: Option<FnXMemFree>,
    pub xmem_free_physical_pages: Option<FnXMemFreePhysicalPages>,
    pub xmem_get_working_set_statistics: Option<FnXMemGetWorkingSetStatistics>,
    pub xmem_is_tools_mem_available: Option<FnXMemIsToolsMemAvailable>,
    pub xmem_map_physical_pages: Option<FnXMemMapPhysicalPages>,
    pub xmem_map_physical_pages_scatter: Option<FnXMemMapPhysicalPagesScatter>,
    pub xmem_transfer_memory: Option<FnXMemTransferMemory>,
    pub xmem_virtual_alloc: Option<FnXMemVirtualAlloc>,

    // --- amd_fidelityfx_loader_xbox (4) ---
    pub ffx_create_context: Option<FnFfxCreateContext>,
    pub ffx_destroy_context: Option<FnFfxDestroyContext>,
    pub ffx_dispatch: Option<FnFfxDispatch>,
    pub ffx_query: Option<FnFfxQuery>,

    // --- XSystem PC primitives (2) ---
    pub xsystem_get_device_type: Option<FnXSystemGetDeviceType>,
    pub xsystem_get_analytics_info: Option<FnXSystemGetAnalyticsInfo>,

    // --- CLWB publish hook (1) ---
    pub on_clwb_range: Option<FnOnClwbRange>,

    // --- Step 1 + Step 2 SGA baked detours (30) ---
    pub sga_bind_draw_vertex_streams_33cc0: Option<FnSgaBindDrawVertexStreams>,
    pub sga_bind_shader_params_4da8bd0: Option<FnSgaMatCtxBc>,
    pub sga_clear_bound_slots_4da9ec0: Option<FnSgaCtxOnly>,
    pub sga_copy_cbv_gated_4fd2bf0: Option<FnSgaCopyCbvGated>,
    pub sga_copy_srv_gated_4fd2b50: Option<FnSgaCopySrvUavGated>,
    pub sga_copy_uav_gated_4fd2c60: Option<FnSgaCopySrvUavGated>,
    pub sga_dispatch_cmp_list_13e340: Option<FnSgaDispatch3>,
    pub sga_dispatch_gfx_list_56a20: Option<FnSgaDispatch3>,
    pub sga_dispatch_mesh_555e640: Option<FnSgaDispatchMesh>,
    pub sga_draw_bfa70: Option<FnSgaDispatch3>,
    pub sga_draw_indexed_248ce00: Option<FnSgaDrawIndexed5>,
    pub sga_draw_indexed_single_274750: Option<FnSgaDrawIndexedSingle>,
    pub sga_fill_cmp_tables_4eec8e0: Option<FnSgaCtxPtrPtr>,
    pub sga_fill_gfx_tables_4d9efd0: Option<FnSgaCtxPtrPtr>,
    pub sga_flush_cmp_state_cmp_list_248c6b0: Option<FnSgaCtxOnly>,
    pub sga_flush_cmp_state_gfx_list_248c2a0: Option<FnSgaCtxOnly>,
    pub sga_flush_gfx_root_args_32130: Option<FnSgaCtxDirty>,
    pub sga_flush_gfx_state_32520: Option<FnSgaCtxDirty>,
    pub sga_indirect_dispatch_cmp_heap_248cd20: Option<FnSgaIndirectHeap>,
    pub sga_indirect_dispatch_cmp_item_94360: Option<FnSgaIndirectItem>,
    pub sga_indirect_dispatch_heap_248cbe0: Option<FnSgaIndirectHeapOff>,
    pub sga_indirect_dispatch_item_248ca90: Option<FnSgaIndirectItem>,
    pub sga_indirect_draw_heap_248d1b0: Option<FnSgaIndirectHeap>,
    pub sga_indirect_draw_indexed_heap_248d500: Option<FnSgaIndirectHeap>,
    pub sga_indirect_draw_indexed_item_248d350: Option<FnSgaIndirectItem>,
    pub sga_indirect_draw_item_248d000: Option<FnSgaIndirectItem>,
    pub sga_indirect_mesh_heap_555e800: Option<FnSgaIndirectHeap>,
    pub sga_indirect_mesh_item_4e33e10: Option<FnSgaIndirectItem>,
    pub sga_reapply_cached_state_575f0: Option<FnSgaCtxOnly>,
    pub sga_set_cached_resource_248c140: Option<FnSgaSetCachedResource>,
}

const _: () = {
    assert!(core::mem::size_of::<NviHalVtable>() == NVI_HAL_VTABLE_BYTES);
    assert!(core::mem::size_of::<NviHalVtable>() == 8 + NVI_HAL_SLOT_COUNT * core::mem::size_of::<usize>());
    assert!(core::mem::offset_of!(NviHalVtable, bvh_ctor) == 8);
    assert!(core::mem::offset_of!(NviHalVtable, acp_hal_allocate_shape_contexts) == 8 + 7 * 8);
    assert!(core::mem::offset_of!(NviHalVtable, d3d12_configure_virtual_memory_x) == 8 + 16 * 8);
    assert!(core::mem::offset_of!(NviHalVtable, d3d12_xbox_create_device) == 8 + 18 * 8);
    assert!(core::mem::offset_of!(NviHalVtable, dstorage_get_factory) == 8 + 19 * 8);
    assert!(core::mem::offset_of!(NviHalVtable, game_input_create) == 8 + 20 * 8);
    assert!(core::mem::offset_of!(NviHalVtable, xapu_connect) == 8 + 21 * 8);
    assert!(core::mem::offset_of!(NviHalVtable, xdsp_activate) == 8 + 26 * 8);
    assert!(core::mem::offset_of!(NviHalVtable, xg_create_texture_computer) == 8 + 31 * 8);
    assert!(core::mem::offset_of!(NviHalVtable, xmem_alloc) == 8 + 33 * 8);
    assert!(core::mem::offset_of!(NviHalVtable, ffx_create_context) == 8 + 45 * 8);
    assert!(core::mem::offset_of!(NviHalVtable, xsystem_get_device_type) == 8 + 49 * 8);
    assert!(core::mem::offset_of!(NviHalVtable, on_clwb_range) == 8 + 51 * 8);
    assert!(core::mem::offset_of!(NviHalVtable, sga_bind_draw_vertex_streams_33cc0) == 8 + 52 * 8);
    assert!(core::mem::offset_of!(NviHalVtable, sga_set_cached_resource_248c140) == 8 + 81 * 8);
};

// --- Typed Win64 forwarding adapters for host GPU BVH, DLSS/FFX, XSystem & CLWB ---

pub(crate) unsafe extern "system" fn host_bvh_ctor(
    this: *mut c_void,
    _device: *mut c_void,
    _flag: u8,
) -> *mut c_void {
    this
}

pub(crate) unsafe extern "system" fn host_bvh_dtor(_this: *mut c_void) {}

pub(crate) unsafe extern "system" fn host_bvh_set_64bit_morton_codes(_this: *mut c_void, _enable: u8) {}

pub(crate) unsafe extern "system" fn host_bvh_build_batched_2x(
    this: *mut c_void,
    list: *mut c_void,
    count: u32,
    descs: *const c_void,
) {
    larp_gpu::bvh::build(this as usize, list as usize, count, descs.cast());
}

pub(crate) unsafe extern "system" fn host_bvh_copy(
    this: *mut c_void,
    list: *mut c_void,
    dest: u64,
    source: u64,
    mode: u32,
) {
    larp_gpu::bvh::copy(this as usize, list as usize, dest, source, mode);
}

pub(crate) unsafe extern "system" fn host_bvh_prebuild_info(
    this: *mut c_void,
    inputs: *const c_void,
    stream: *const c_void,
    info: *mut c_void,
) {
    larp_gpu::bvh::prebuild(this as usize, inputs.cast(), stream.cast(), info.cast());
}

pub(crate) unsafe extern "system" fn host_bvh_rehydrate_batched_2x(
    this: *mut c_void,
    list: *mut c_void,
    count: u32,
    descs: *const c_void,
    cpu: *const u64,
) -> HResult {
    larp_gpu::bvh::rehydrate(this as usize, list as usize, count, descs.cast(), cpu)
}

unsafe extern "system" fn host_ffx_create_context(
    ctx: *mut c_void,
    desc: *mut c_void,
    allocator: *const c_void,
) -> u32 {
    larp_gpu::dlss::create_context(ctx.cast(), desc.cast(), allocator)
}

unsafe extern "system" fn host_ffx_destroy_context(
    ctx: *mut c_void,
    allocator: *const c_void,
) -> u32 {
    larp_gpu::dlss::destroy_context(ctx.cast(), allocator)
}

unsafe extern "system" fn host_ffx_dispatch(ctx: *mut c_void, desc: *const c_void) -> u32 {
    larp_gpu::dlss::dispatch(ctx.cast(), desc.cast())
}

unsafe extern "system" fn host_ffx_query(ctx: *mut c_void, desc: *mut c_void) -> u32 {
    larp_gpu::dlss::query(ctx.cast(), desc.cast())
}

/// GDK device types decoded by the title from xsystem's ConsoleMode values.
fn xsystem_device_type(console: larp_gpu::console::Console) -> u32 {
    match console {
        larp_gpu::console::Console::SeriesX => 7, // 0x64, XboxScarlettAnaconda
        larp_gpu::console::Console::SeriesS => 6, // 0x60, XboxScarlettLockhart
    }
}

unsafe extern "system" fn host_xsystem_get_device_type() -> u32 {
    xsystem_device_type(larp_gpu::console::current())
}

unsafe extern "system" fn host_xsystem_get_analytics_info(
    out: *mut XSystemAnalyticsInfo,
) -> *mut XSystemAnalyticsInfo {
    if !out.is_null() {
        let copy_cstr = |src: &str| -> [u8; 64] {
            let mut buf = [0u8; 64];
            let n = src.len().min(63);
            buf[..n].copy_from_slice(&src.as_bytes()[..n]);
            buf
        };
        let os = XSystemVersion {
            major: 10,
            minor: 0,
            build: 22000,
            revision: 0,
        };
        let info = XSystemAnalyticsInfo {
            os,
            hosting_os: os,
            family: copy_cstr("Xbox"),
            form: copy_cstr(larp_gpu::console::current().name()),
        };
        // SAFETY: caller provides valid writable storage for `XSystemAnalyticsInfo`.
        unsafe { out.write(info) };
    }
    out
}

/// On coherent x86-64 PC memory, console `clwb` cache-writeback ranges are a no-op.
unsafe extern "system" fn host_on_clwb_range(_base: u64, _limit: u64) {}

/// Converts a non-zero HLE export address from `crate::registry::lookup` into a typed fn pointer.
///
/// # Safety
/// Caller must ensure `F` matches the exact `extern "system"` ABI of the registered HLE export.
unsafe fn lookup_fn<F: Copy>(dll: &str, name: &str) -> Option<F> {
    debug_assert_eq!(core::mem::size_of::<F>(), core::mem::size_of::<usize>());
    let addr = crate::registry::lookup(dll, name)?;
    if addr == 0 {
        return None;
    }
    // SAFETY: `addr` is a verified function pointer from `larp_hle::registry()` matching `F`.
    Some(unsafe { core::mem::transmute_copy::<usize, F>(&addr) })
}

impl NviHalVtable {
    pub const fn zeroed() -> Self {
        Self {
            abi_version: NVI_HAL_ABI_VERSION,
            struct_size: NVI_HAL_VTABLE_BYTES as u32,
            bvh_ctor: None,
            bvh_dtor: None,
            bvh_build_batched_2x: None,
            bvh_copy: None,
            bvh_prebuild_info: None,
            bvh_rehydrate_batched_2x: None,
            bvh_set_64bit_morton_codes: None,
            acp_hal_allocate_shape_contexts: None,
            acp_hal_create: None,
            acp_hal_release_shape_contexts: None,
            apu_alloc: None,
            apu_create_heap: None,
            apu_free: None,
            apu_is_virtual_address_valid: None,
            apu_map_apu_address: None,
            apu_map_virtual_address: None,
            d3d12_configure_virtual_memory_x: None,
            d3d12_serialize_versioned_root_signature: None,
            d3d12_xbox_create_device: None,
            dstorage_get_factory: None,
            game_input_create: None,
            xapu_connect: None,
            xapu_dequeue_result: None,
            xapu_disconnect: None,
            xapu_enqueue_command: None,
            xapu_get_result_count: None,
            xdsp_activate: None,
            xdsp_connect_with_max_stream_limit: None,
            xdsp_deactivate: None,
            xdsp_disconnect: None,
            xdsp_submit_command: None,
            xg_create_texture_computer: None,
            xg_suggest_swizzle_mode: None,
            xmem_alloc: None,
            xmem_alloc_default: None,
            xmem_allocate_physical_pages: None,
            xmem_free: None,
            xmem_free_default: None,
            xmem_free_physical_pages: None,
            xmem_get_working_set_statistics: None,
            xmem_is_tools_mem_available: None,
            xmem_map_physical_pages: None,
            xmem_map_physical_pages_scatter: None,
            xmem_transfer_memory: None,
            xmem_virtual_alloc: None,
            ffx_create_context: None,
            ffx_destroy_context: None,
            ffx_dispatch: None,
            ffx_query: None,
            xsystem_get_device_type: None,
            xsystem_get_analytics_info: None,
            on_clwb_range: None,
            sga_bind_draw_vertex_streams_33cc0: None,
            sga_bind_shader_params_4da8bd0: None,
            sga_clear_bound_slots_4da9ec0: None,
            sga_copy_cbv_gated_4fd2bf0: None,
            sga_copy_srv_gated_4fd2b50: None,
            sga_copy_uav_gated_4fd2c60: None,
            sga_dispatch_cmp_list_13e340: None,
            sga_dispatch_gfx_list_56a20: None,
            sga_dispatch_mesh_555e640: None,
            sga_draw_bfa70: None,
            sga_draw_indexed_248ce00: None,
            sga_draw_indexed_single_274750: None,
            sga_fill_cmp_tables_4eec8e0: None,
            sga_fill_gfx_tables_4d9efd0: None,
            sga_flush_cmp_state_cmp_list_248c6b0: None,
            sga_flush_cmp_state_gfx_list_248c2a0: None,
            sga_flush_gfx_root_args_32130: None,
            sga_flush_gfx_state_32520: None,
            sga_indirect_dispatch_cmp_heap_248cd20: None,
            sga_indirect_dispatch_cmp_item_94360: None,
            sga_indirect_dispatch_heap_248cbe0: None,
            sga_indirect_dispatch_item_248ca90: None,
            sga_indirect_draw_heap_248d1b0: None,
            sga_indirect_draw_indexed_heap_248d500: None,
            sga_indirect_draw_indexed_item_248d350: None,
            sga_indirect_draw_item_248d000: None,
            sga_indirect_mesh_heap_555e800: None,
            sga_indirect_mesh_item_4e33e10: None,
            sga_reapply_cached_state_575f0: None,
            sga_set_cached_resource_248c140: None,
        }
    }

    /// Populates `NviHalVtable` from the live `larp_hle` registry and `larp_gpu`
    /// backend functions. Fails if any of the 49 required title slots is missing.
    pub fn from_hle_backend() -> Result<Self, String> {
        let mut vt = Self::zeroed();

        // XboxBvhBuilder (7)
        vt.bvh_ctor = Some(host_bvh_ctor);
        vt.bvh_dtor = Some(host_bvh_dtor);
        vt.bvh_build_batched_2x = Some(host_bvh_build_batched_2x);
        vt.bvh_copy = Some(host_bvh_copy);
        vt.bvh_prebuild_info = Some(host_bvh_prebuild_info);
        vt.bvh_rehydrate_batched_2x = Some(host_bvh_rehydrate_batched_2x);
        vt.bvh_set_64bit_morton_codes = Some(host_bvh_set_64bit_morton_codes);

        // SAFETY: Every HLE export signature in `modules::{audio,d3d12x,dstorage,gameinput,apu,dsp,xg,xmem}`
        // matches the corresponding `Fn*` typedef 1-to-1 on Win64 `extern "system"`.
        unsafe {
            // AcpHal / Apu (9)
            vt.acp_hal_allocate_shape_contexts = lookup_fn("acphal.dll", "AcpHalAllocateShapeContexts");
            vt.acp_hal_create = lookup_fn("acphal.dll", "AcpHalCreate");
            vt.acp_hal_release_shape_contexts = lookup_fn("acphal.dll", "AcpHalReleaseShapeContexts");
            vt.apu_alloc = lookup_fn("acphal.dll", "ApuAlloc");
            vt.apu_create_heap = lookup_fn("acphal.dll", "ApuCreateHeap");
            vt.apu_free = lookup_fn("acphal.dll", "ApuFree");
            vt.apu_is_virtual_address_valid = lookup_fn("acphal.dll", "ApuIsVirtualAddressValid");
            vt.apu_map_apu_address = lookup_fn("acphal.dll", "ApuMapApuAddress");
            vt.apu_map_virtual_address = lookup_fn("acphal.dll", "ApuMapVirtualAddress");

            // d3d12_xs (3)
            vt.d3d12_configure_virtual_memory_x = lookup_fn("d3d12_xs.dll", "D3D12ConfigureVirtualMemoryX");
            vt.d3d12_serialize_versioned_root_signature =
                lookup_fn("d3d12_xs.dll", "D3D12SerializeVersionedRootSignature");
            vt.d3d12_xbox_create_device = lookup_fn("d3d12_xs.dll", "D3D12XboxCreateDevice");

            // XCRDAPI (1)
            vt.dstorage_get_factory = lookup_fn("xcrdapi.dll", "DStorageGetFactory");

            // GameInput (1, ordinal @1)
            vt.game_input_create = lookup_fn("gameinput.dll", "#1");

            // xapu (5)
            vt.xapu_connect = lookup_fn("xapu.dll", "XApuConnect");
            vt.xapu_dequeue_result = lookup_fn("xapu.dll", "XApuDequeueResult");
            vt.xapu_disconnect = lookup_fn("xapu.dll", "XApuDisconnect");
            vt.xapu_enqueue_command = lookup_fn("xapu.dll", "XApuEnqueueCommand");
            vt.xapu_get_result_count = lookup_fn("xapu.dll", "XApuGetResultCount");

            // chad / XDsp (5)
            vt.xdsp_activate = lookup_fn("chad.dll", "XDspActivate");
            vt.xdsp_connect_with_max_stream_limit =
                lookup_fn("chad.dll", "XDspConnectWithMaximumStreamLimit");
            vt.xdsp_deactivate = lookup_fn("chad.dll", "XDspDeactivate");
            vt.xdsp_disconnect = lookup_fn("chad.dll", "XDspDisconnect");
            vt.xdsp_submit_command = lookup_fn("chad.dll", "XDspSubmitCommand");

            // xg_xs (2)
            vt.xg_create_texture_computer = lookup_fn("xg_xs.dll", "XGCreateTextureComputer");
            vt.xg_suggest_swizzle_mode = lookup_fn("xg_xs.dll", "XGSuggestSwizzleMode");

            // xmem (12)
            vt.xmem_alloc = lookup_fn("xmem.dll", "XMemAlloc");
            vt.xmem_alloc_default = lookup_fn("xmem.dll", "XMemAllocDefault");
            vt.xmem_allocate_physical_pages = lookup_fn("xmem.dll", "XMemAllocatePhysicalPages");
            vt.xmem_free = lookup_fn("xmem.dll", "XMemFree");
            vt.xmem_free_default = lookup_fn("xmem.dll", "XMemFreeDefault");
            vt.xmem_free_physical_pages = lookup_fn("xmem.dll", "XMemFreePhysicalPages");
            vt.xmem_get_working_set_statistics =
                lookup_fn("xmem.dll", "XMemGetWorkingSetStatistics");
            vt.xmem_is_tools_mem_available = lookup_fn("xmem.dll", "XMemIsToolsMemAvailable");
            vt.xmem_map_physical_pages = lookup_fn("xmem.dll", "XMemMapPhysicalPages");
            vt.xmem_map_physical_pages_scatter =
                lookup_fn("xmem.dll", "XMemMapPhysicalPagesScatter");
            vt.xmem_transfer_memory = lookup_fn("xmem.dll", "XMemTransferMemory");
            vt.xmem_virtual_alloc = lookup_fn("xmem.dll", "XMemVirtualAlloc");
        }

        // amd_fidelityfx_loader_xbox (4)
        vt.ffx_create_context = Some(host_ffx_create_context);
        vt.ffx_destroy_context = Some(host_ffx_destroy_context);
        vt.ffx_dispatch = Some(host_ffx_dispatch);
        vt.ffx_query = Some(host_ffx_query);

        // XSystem PC primitives (2)
        vt.xsystem_get_device_type = Some(host_xsystem_get_device_type);
        vt.xsystem_get_analytics_info = Some(host_xsystem_get_analytics_info);

        // CLWB publish hook (1)
        vt.on_clwb_range = Some(host_on_clwb_range);

        let missing = vt.missing_required_slots();
        if !missing.is_empty() {
            return Err(format!(
                "NviHalVtable missing {} required title slot(s): {}",
                missing.len(),
                missing.join(", ")
            ));
        }

        Ok(vt)
    }

    /// Raw slice view of all 82 function-pointer slots as `usize` (`0` = NULL).
    pub fn raw_slots(&self) -> [usize; NVI_HAL_SLOT_COUNT] {
        // SAFETY: `NviHalVtable` is `#[repr(C)]` with an 8-byte header followed by
        // `NVI_HAL_SLOT_COUNT` nullable function pointers, each 8 bytes.
        let base = (self as *const Self).cast::<u8>();
        let slots_ptr = unsafe { base.add(8).cast::<[usize; NVI_HAL_SLOT_COUNT]>() };
        unsafe { slots_ptr.read_unaligned() }
    }

    /// Number of non-NULL slots across all 82 entries.
    pub fn populated_slot_count(&self) -> usize {
        self.raw_slots().into_iter().filter(|&p| p != 0).count()
    }

    /// Number of non-NULL slots among the 49 required title base imports.
    pub fn required_populated_count(&self) -> usize {
        self.raw_slots()[..NVI_HAL_REQUIRED_TITLE_SLOTS]
            .iter()
            .filter(|&&p| p != 0)
            .count()
    }

    /// Names of any NULL slots among the 49 required title base imports.
    pub fn missing_required_slots(&self) -> Vec<&'static str> {
        const NAMES: [&str; NVI_HAL_REQUIRED_TITLE_SLOTS] = [
            "bvh_ctor",
            "bvh_dtor",
            "bvh_build_batched_2x",
            "bvh_copy",
            "bvh_prebuild_info",
            "bvh_rehydrate_batched_2x",
            "bvh_set_64bit_morton_codes",
            "acp_hal_allocate_shape_contexts",
            "acp_hal_create",
            "acp_hal_release_shape_contexts",
            "apu_alloc",
            "apu_create_heap",
            "apu_free",
            "apu_is_virtual_address_valid",
            "apu_map_apu_address",
            "apu_map_virtual_address",
            "d3d12_configure_virtual_memory_x",
            "d3d12_serialize_versioned_root_signature",
            "d3d12_xbox_create_device",
            "dstorage_get_factory",
            "game_input_create",
            "xapu_connect",
            "xapu_dequeue_result",
            "xapu_disconnect",
            "xapu_enqueue_command",
            "xapu_get_result_count",
            "xdsp_activate",
            "xdsp_connect_with_max_stream_limit",
            "xdsp_deactivate",
            "xdsp_disconnect",
            "xdsp_submit_command",
            "xg_create_texture_computer",
            "xg_suggest_swizzle_mode",
            "xmem_alloc",
            "xmem_alloc_default",
            "xmem_allocate_physical_pages",
            "xmem_free",
            "xmem_free_default",
            "xmem_free_physical_pages",
            "xmem_get_working_set_statistics",
            "xmem_is_tools_mem_available",
            "xmem_map_physical_pages",
            "xmem_map_physical_pages_scatter",
            "xmem_transfer_memory",
            "xmem_virtual_alloc",
            "ffx_create_context",
            "ffx_destroy_context",
            "ffx_dispatch",
            "ffx_query",
        ];
        let slots = self.raw_slots();
        NAMES
            .iter()
            .enumerate()
            .filter_map(|(i, &name)| (slots[i] == 0).then_some(name))
            .collect()
    }
}

/// Returns `true` if `info` imports any symbol from `native_vi_hal.dll`.
pub fn imports_hal(info: &ImageInfo) -> bool {
    info.imports
        .iter()
        .chain(&info.delay_imports)
        .any(|m| is_hal_dll(&m.dll))
}

/// Returns `true` if `dll` is `native_vi_hal.dll` (case-insensitive).
pub fn is_hal_dll(dll: &str) -> bool {
    NVI_HAL_DLLS.iter().any(|name| dll.eq_ignore_ascii_case(name))
}

type FnHalAbiVersion = unsafe extern "system" fn() -> u32;
type FnHalRegisterBackend = unsafe extern "system" fn(*const NviHalVtable) -> HResult;
type FnHalIsRegistered = unsafe extern "system" fn() -> i32;
type FnHalExportCount = unsafe extern "system" fn() -> u32;
type FnHalExportName = unsafe extern "system" fn(u32) -> *const c_char;
type FnHalCounter = unsafe extern "system" fn(u32) -> u64;
type FnHalSetStubLogCb = unsafe extern "system" fn(Option<StubLogCallback>);

#[derive(Clone, Copy)]
struct TelemetryApi {
    export_count: Option<FnHalExportCount>,
    export_name: Option<FnHalExportName>,
    stub_hit_count: Option<FnHalCounter>,
    total_call_count: Option<FnHalCounter>,
}

static ACTIVE_TELEMETRY: OnceLock<TelemetryApi> = OnceLock::new();
static EXIT_SUMMARY_LOGGED: AtomicBool = AtomicBool::new(false);

unsafe extern "system" fn on_unbacked_stub_hit(name: *const c_char, hit_count: u64) {
    if hit_count <= 3 || hit_count.is_power_of_two() {
        let sym = if name.is_null() {
            "<null>"
        } else {
            // SAFETY: `native_vi_hal.dll` passes a static NUL-terminated ASCII export name.
            unsafe { CStr::from_ptr(name) }.to_str().unwrap_or("<utf8>")
        };
        tracing::warn!(symbol = sym, hit_count, "larp: unbacked HAL stub hit");
    }
}

/// Loaded `native_vi_hal.dll` handle with registered `larp_hle` / `larp_gpu` backend.
pub struct HalSession {
    module: HMODULE,
    loaded_from: PathBuf,
    populated_slots: usize,
    required_slots: usize,
    register_sga157: Option<RegisterSga157>,
}

// SAFETY: Windows `HMODULE` is process-global and thread-safe for `GetProcAddress`.
unsafe impl Send for HalSession {}
unsafe impl Sync for HalSession {}

impl HalSession {
    /// Register on the exact HAL instance selected by the native Windows loader.
    ///
    /// # Safety
    /// `module` must be the full HAL module and remain loaded until process exit.
    pub unsafe fn register_loaded(module: HMODULE, loaded_from: PathBuf) -> Result<Self, String> {
        Self::register_on_module(module, loaded_from)
    }

    fn register_on_module(module: HMODULE, loaded_from: PathBuf) -> Result<Self, String> {
        let proc = |name: &str| -> Option<usize> {
            let c = CString::new(name).ok()?;
            // SAFETY: valid `HMODULE` and NUL-terminated export name.
            unsafe { GetProcAddress(module, c.as_ptr().cast()) }.map(|f| f as *const () as usize)
        };

        if let Some(addr) = proc("nvi_hal_abi_version") {
            // SAFETY: `nvi_hal_abi_version` has exact signature `extern "system" fn() -> u32`.
            let abi_fn: FnHalAbiVersion = unsafe { core::mem::transmute(addr) };
            let abi = unsafe { abi_fn() };
            if abi != NVI_HAL_ABI_VERSION {
                return Err(format!(
                    "{} ABI version mismatch: got {abi}, expected {NVI_HAL_ABI_VERSION}",
                    loaded_from.display()
                ));
            }
        }

        let register_addr = proc("nvi_hal_register_backend").ok_or_else(|| {
            format!(
                "{} missing required export nvi_hal_register_backend",
                loaded_from.display()
            )
        })?;
        // SAFETY: `nvi_hal_register_backend` matches `FnHalRegisterBackend`.
        let register_fn: FnHalRegisterBackend = unsafe { core::mem::transmute(register_addr) };

        let vtable = NviHalVtable::from_hle_backend()?;
        let populated_slots = vtable.populated_slot_count();
        let required_slots = vtable.required_populated_count();

        // SAFETY: `vtable` is initialized with `abi_version=1` and `struct_size=664`.
        let hr = unsafe { register_fn(&vtable) };
        if hr != S_OK {
            return Err(format!(
                "nvi_hal_register_backend failed with HRESULT {hr:#010x}"
            ));
        }

        if let Some(addr) = proc("nvi_hal_is_backend_registered") {
            // SAFETY: matches `FnHalIsRegistered`.
            let is_reg: FnHalIsRegistered = unsafe { core::mem::transmute(addr) };
            if unsafe { is_reg() } == 0 {
                return Err("nvi_hal_is_backend_registered returned 0 after S_OK".into());
            }
        }

        if let Some(addr) = proc("nvi_hal_set_stub_log_callback") {
            // SAFETY: matches `FnHalSetStubLogCb`.
            let set_cb: FnHalSetStubLogCb = unsafe { core::mem::transmute(addr) };
            unsafe { set_cb(Some(on_unbacked_stub_hit)) };
        }

        let telemetry = TelemetryApi {
            export_count: proc("nvi_hal_export_count").map(|a| unsafe { core::mem::transmute(a) }),
            export_name: proc("nvi_hal_export_name").map(|a| unsafe { core::mem::transmute(a) }),
            stub_hit_count: proc("nvi_hal_stub_hit_count")
                .map(|a| unsafe { core::mem::transmute(a) }),
            total_call_count: proc("nvi_hal_total_call_count")
                .map(|a| unsafe { core::mem::transmute(a) }),
        };
        let _ = ACTIVE_TELEMETRY.set(telemetry);

        tracing::info!(
            path = %loaded_from.display(),
            populated_slots,
            total_slots = NVI_HAL_SLOT_COUNT,
            required_slots,
            "larp: registered the HLE/GPU backend in the HAL"
        );

        Ok(Self {
            module,
            loaded_from,
            populated_slots,
            required_slots,
            register_sga157: proc("nvi_hal_register_sga157_v1")
                .map(|addr| unsafe { core::mem::transmute::<usize, RegisterSga157>(addr) }),
        })
    }

    pub fn loaded_from(&self) -> &Path {
        &self.loaded_from
    }

    pub fn populated_slots(&self) -> usize {
        self.populated_slots
    }

    pub fn required_slots(&self) -> usize {
        self.required_slots
    }

    pub fn supports_baked_sga(&self) -> bool {
        self.register_sga157.is_some()
    }

    /// # Safety
    /// The native addresses match the full HAL's Win64 signatures in ascending
    /// title RVA order and stay live until process exit.
    pub unsafe fn register_baked_sga(&self, entries: [(u32, usize); SGA157_SLOTS]) -> Result<(), String> {
        let register = self.register_sga157
            .ok_or_else(|| "HAL lacks nvi_hal_register_sga157_v1".to_owned())?;
        register_sga157(register, entries)
    }

    fn register_table<const N: usize>(&self, export: &core::ffi::CStr, slots: [usize; N]) -> Result<bool, String> {
        let Some(entry) = (unsafe { GetProcAddress(self.module, export.as_ptr().cast()) }) else {
            return Ok(false);
        };
        // SAFETY: the export identifies the version of the common repr(C) ABI.
        let register: RegisterTable<N> = unsafe { core::mem::transmute(entry) };
        let table = TableRegistration {
            abi_version: 1,
            struct_size: core::mem::size_of::<TableRegistration<N>>() as u32,
            slots,
        };
        let status = unsafe { register(&table) };
        if status != S_OK {
            return Err(format!("{} failed with HRESULT {status:#010x}", export.to_string_lossy()));
        }
        Ok(true)
    }

    /// Installs the optional HC v1 table before entering a rehosted title.
    pub fn register_http(&self) -> Result<bool, String> {
        self.register_table(c"nvi_hal_register_hc_v1", crate::modules::hc::hal_table())
    }

    /// Installs the optional Bink v1 table before entering a title whose Bink imports are rehosted.
    pub fn register_bink(&self) -> Result<bool, String> {
        self.register_table(c"nvi_hal_register_bink_v1", crate::modules::bink_native::hal_table())
    }

    /// Resolves a `native_vi_hal.dll` export by exact name or ordinal.
    pub fn resolve_symbol(&self, symbol: &ImportSymbol) -> Option<usize> {
        let proc = match symbol {
            ImportSymbol::Name { name, .. } => {
                let c = CString::new(name.as_str()).ok()?;
                // SAFETY: valid `HMODULE` and NUL-terminated symbol name.
                unsafe { GetProcAddress(self.module, c.as_ptr().cast()) }
            }
            ImportSymbol::Ordinal(ord) => {
                // SAFETY: MAKEINTRESOURCE ordinal lookup on valid `HMODULE`.
                unsafe { GetProcAddress(self.module, *ord as usize as *const u8) }
            }
        };
        proc.map(|f| f as *const () as usize)
    }
}

/// Logs `nvi_hal_stub_hits` and total call counts at exit when `native_vi_hal.dll`
/// was loaded. Safe to call multiple times (logs once); no-op on retail boots.
pub fn log_exit_summary() {
    let Some(api) = ACTIVE_TELEMETRY.get() else {
        return;
    };
    if EXIT_SUMMARY_LOGGED.swap(true, Ordering::AcqRel) {
        return;
    }
    let slots = api
        .export_count
        .map_or(NVI_HAL_SLOT_COUNT as u32, |f| unsafe { f() });
    let mut stub_hits: u64 = 0;
    let mut total_calls: u64 = 0;
    let mut hit_details: Vec<String> = Vec::new();
    for i in 0..slots {
        if let Some(f) = api.total_call_count {
            total_calls = total_calls.saturating_add(unsafe { f(i) });
        }
        if let Some(f) = api.stub_hit_count {
            let h = unsafe { f(i) };
            if h > 0 {
                stub_hits = stub_hits.saturating_add(h);
                let name = api
                    .export_name
                    .and_then(|nf| {
                        let p = unsafe { nf(i) };
                        (!p.is_null()).then(|| {
                            unsafe { CStr::from_ptr(p) }
                                .to_str()
                                .unwrap_or("<utf8>")
                                .to_owned()
                        })
                    })
                    .unwrap_or_else(|| format!("slot_{i}"));
                hit_details.push(format!("{name}={h}"));
            }
        }
    }
    tracing::info!(
        nvi_hal_stub_hits = stub_hits,
        nvi_hal_total_calls = total_calls,
        slots,
        "larp: exit summary"
    );
    println!(
        "larp: exit summary nvi_hal_stub_hits={stub_hits} total_calls={total_calls} slots={slots}"
    );
    if !hit_details.is_empty() {
        let joined = hit_details.join(", ");
        tracing::warn!(stubs = %joined, "larp: unbacked HAL stub hits");
        println!("larp: unbacked HAL stub hits: {joined}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vtable_layout_and_required_49_slots_have_zero_nulls() {
        assert_eq!(core::mem::size_of::<NviHalVtable>(), 664);
        assert_eq!(NVI_HAL_SLOT_COUNT, 82);
        assert_eq!(NVI_HAL_REQUIRED_TITLE_SLOTS, 49);

        let vt = NviHalVtable::from_hle_backend().expect("all 49 required title slots must be backed");
        assert_eq!(vt.abi_version, NVI_HAL_ABI_VERSION);
        assert_eq!(vt.struct_size, 664);
        assert_eq!(vt.missing_required_slots(), Vec::<&str>::new());
        assert_eq!(vt.required_populated_count(), 49);
        assert_eq!(vt.populated_slot_count(), 52);

        // Spot-check critical required slots explicitly.
        assert!(vt.d3d12_xbox_create_device.is_some());
        assert!(vt.d3d12_configure_virtual_memory_x.is_some());
        assert!(vt.d3d12_serialize_versioned_root_signature.is_some());
        assert!(vt.dstorage_get_factory.is_some());
        assert!(vt.game_input_create.is_some());
        assert!(vt.bvh_ctor.is_some());
        assert!(vt.bvh_dtor.is_some());
        assert!(vt.bvh_build_batched_2x.is_some());
        assert!(vt.bvh_copy.is_some());
        assert!(vt.bvh_prebuild_info.is_some());
        assert!(vt.bvh_rehydrate_batched_2x.is_some());
        assert!(vt.bvh_set_64bit_morton_codes.is_some());
        assert!(vt.ffx_create_context.is_some());
        assert!(vt.ffx_destroy_context.is_some());
        assert!(vt.ffx_dispatch.is_some());
        assert!(vt.ffx_query.is_some());
        assert!(vt.xsystem_get_device_type.is_some());
        assert!(vt.xsystem_get_analytics_info.is_some());
        assert!(vt.on_clwb_range.is_some());
    }

    #[test]
    fn host_bvh_and_xsystem_adapters_behave_cleanly() {
        let mut dummy: u64 = 0x1234;
        let ptr = (&raw mut dummy).cast::<c_void>();
        // SAFETY: valid local dummy pointer for trivial ctor/dtor/flag adapters.
        let ret = unsafe { host_bvh_ctor(ptr, core::ptr::null_mut(), 1) };
        assert_eq!(ret, ptr);
        unsafe {
            host_bvh_set_64bit_morton_codes(ptr, 1);
            host_bvh_dtor(ptr);
        }

        // SAFETY: pure read of configured console type and writing into local out struct.
        let dev = unsafe { host_xsystem_get_device_type() };
        assert_eq!(xsystem_device_type(larp_gpu::console::Console::SeriesX), 7);
        assert_eq!(xsystem_device_type(larp_gpu::console::Console::SeriesS), 6);
        assert_eq!(dev, xsystem_device_type(larp_gpu::console::current()));

        let mut info = XSystemAnalyticsInfo {
            os: XSystemVersion::default(),
            hosting_os: XSystemVersion::default(),
            family: [0; 64],
            form: [0; 64],
        };
        let out = unsafe { host_xsystem_get_analytics_info(&raw mut info) };
        assert_eq!(out, &raw mut info);
        assert_eq!(info.os.major, 10);
        assert!(info.family.starts_with(b"Xbox\0"));
    }

    #[test]
    fn both_hal_names_are_recognized_in_any_case() {
        for name in ["larp_hal.dll", "Larp_HAL.DLL", "native_vi_hal.dll", "Native_VI_Hal.DLL"] {
            assert!(is_hal_dll(name), "{name}");
        }
        for name in ["kernel32.dll", "larp_runtime.dll", "larp_hal", "larp.exe"] {
            assert!(!is_hal_dll(name), "{name}");
        }
    }

    #[test]
    fn native_vi_hal_sga157_registration_preserves_slot_order_and_refuses_malformed_entries() {
        unsafe extern "system" fn mock_register(table: *const Sga157Registration) -> HResult {
            let table = unsafe { &*table };
            let valid = table.abi_version == 1 && table.struct_size == 2520
                && table.slots.iter().enumerate().all(|(index, slot)| {
                    slot.title_rva as usize == 0x1000 + 16 * index
                        && slot.reserved == 0 && slot.entry as usize == index + 1
                });
            if valid { S_OK } else { -1 }
        }
        let slots = std::array::from_fn(|index| ((0x1000 + 16 * index) as u32, index + 1));
        assert!(register_sga157(mock_register, slots).is_ok());
        let mut reordered = slots;
        reordered.swap(3, 4);
        assert!(register_sga157(mock_register, reordered).is_err());
        let mut null = slots;
        null[5].1 = 0;
        assert!(register_sga157(mock_register, null).is_err());
    }
}
