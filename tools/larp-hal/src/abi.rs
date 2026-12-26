//! Exact Win64 C/C++ ABI definitions and pluggable `HalVtable` for `native_vi_hal.dll`.

use core::ffi::{c_char, c_void};

pub type HResult = i32;
pub type WinBool = i32;

pub const S_OK: HResult = 0;
pub const E_NOTIMPL: HResult = 0x8000_4001u32 as i32;
pub const E_INVALIDARG: HResult = 0x8007_0057u32 as i32;

/// `ffxReturnCode_t::FFX_API_RETURN_ERROR_RUNTIME_ERROR` / unsupported sentinel.
pub const FFX_API_RETURN_OK: u32 = 0;
pub const FFX_API_RETURN_NO_PROVIDER: u32 = 7;

/// `XSystemDeviceType::XboxScarlettAnaconda` (Xbox Series X compat mode).
pub const XSYSTEM_DEVICE_TYPE_XBOX_SCARLETT_ANACONDA: u32 = 5;

/// ABI version checked by `nvi_hal_register_backend`.
pub const NVI_HAL_ABI_VERSION: u32 = 1;

/// Total number of dispatchable HAL export slots in `HalVtable`.
pub const HAL_SLOT_COUNT: usize = 82;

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

impl Default for XSystemAnalyticsInfo {
    fn default() -> Self {
        Self {
            os: XSystemVersion::default(),
            hosting_os: XSystemVersion::default(),
            family: [0u8; 64],
            form: [0u8; 64],
        }
    }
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
pub type FnD3D12XboxCreateDevice = unsafe extern "system" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *mut *mut c_void,
) -> HResult;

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

/// Stable C-ABI pluggable dispatch table registered via `nvi_hal_register_backend`.
///
/// Any `None` (NULL) function pointer leaves that slot on its built-in standalone PC
/// implementation or telemetry-tracked deterministic stub.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HalVtable {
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

impl Default for HalVtable {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl HalVtable {
    pub const fn zeroed() -> Self {
        Self {
            abi_version: NVI_HAL_ABI_VERSION,
            struct_size: core::mem::size_of::<Self>() as u32,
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
}

/// Scarlett Anaconda (Xbox Series X) default title memory budgets for standalone PC fallback.
pub const XMEM_DEFAULT_GPU_OPTIMAL_BYTES: usize = 10 * 1024 * 1024 * 1024;
pub const XMEM_DEFAULT_TITLE_LIMIT_BYTES: usize = 135 * 1024 * 1024 * 1024 / 10;
