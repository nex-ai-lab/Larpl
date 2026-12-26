//! Lock-free atomic dispatch table, backend registration, and stub telemetry.

use core::ffi::{CStr, c_char, c_void};
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU64, Ordering};

use crate::abi::{
    E_INVALIDARG, HAL_SLOT_COUNT, HResult, HalVtable, NVI_HAL_ABI_VERSION, S_OK, StubLogCallback,
};

/// Slot index constants matching `HalVtable` field order 1-to-1.
#[repr(usize)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Slot {
    // XboxBvhBuilder (7)
    BvhCtor = 0,
    BvhDtor = 1,
    BvhBuildBatched2X = 2,
    BvhCopy = 3,
    BvhPrebuildInfo = 4,
    BvhRehydrateBatched2X = 5,
    BvhSet64BitMortonCodes = 6,

    // AcpHal / Apu (9)
    AcpHalAllocateShapeContexts = 7,
    AcpHalCreate = 8,
    AcpHalReleaseShapeContexts = 9,
    ApuAlloc = 10,
    ApuCreateHeap = 11,
    ApuFree = 12,
    ApuIsVirtualAddressValid = 13,
    ApuMapApuAddress = 14,
    ApuMapVirtualAddress = 15,

    // d3d12_xs (3)
    D3D12ConfigureVirtualMemoryX = 16,
    D3D12SerializeVersionedRootSignature = 17,
    D3D12XboxCreateDevice = 18,

    // XCRDAPI (1)
    DStorageGetFactory = 19,

    // GameInput (1)
    GameInputCreate = 20,

    // xapu (5)
    XApuConnect = 21,
    XApuDequeueResult = 22,
    XApuDisconnect = 23,
    XApuEnqueueCommand = 24,
    XApuGetResultCount = 25,

    // chad / XDsp (5)
    XDspActivate = 26,
    XDspConnectWithMaxStreamLimit = 27,
    XDspDeactivate = 28,
    XDspDisconnect = 29,
    XDspSubmitCommand = 30,

    // xg_xs (2)
    XGCreateTextureComputer = 31,
    XGSuggestSwizzleMode = 32,

    // xmem (12)
    XMemAlloc = 33,
    XMemAllocDefault = 34,
    XMemAllocatePhysicalPages = 35,
    XMemFree = 36,
    XMemFreeDefault = 37,
    XMemFreePhysicalPages = 38,
    XMemGetWorkingSetStatistics = 39,
    XMemIsToolsMemAvailable = 40,
    XMemMapPhysicalPages = 41,
    XMemMapPhysicalPagesScatter = 42,
    XMemTransferMemory = 43,
    XMemVirtualAlloc = 44,

    // amd_fidelityfx_loader_xbox (4)
    FfxCreateContext = 45,
    FfxDestroyContext = 46,
    FfxDispatch = 47,
    FfxQuery = 48,

    // XSystem PC primitives (2)
    XSystemGetDeviceType = 49,
    XSystemGetAnalyticsInfo = 50,

    // CLWB publish hook (1)
    OnClwbRange = 51,

    // Step 1 + Step 2 SGA baked detours (30)
    SgaBindDrawVertexStreams33cc0 = 52,
    SgaBindShaderParams4da8bd0 = 53,
    SgaClearBoundSlots4da9ec0 = 54,
    SgaCopyCbvGated4fd2bf0 = 55,
    SgaCopySrvGated4fd2b50 = 56,
    SgaCopyUavGated4fd2c60 = 57,
    SgaDispatchCmpList13e340 = 58,
    SgaDispatchGfxList56a20 = 59,
    SgaDispatchMesh555e640 = 60,
    SgaDrawBfa70 = 61,
    SgaDrawIndexed248ce00 = 62,
    SgaDrawIndexedSingle274750 = 63,
    SgaFillCmpTables4eec8e0 = 64,
    SgaFillGfxTables4d9efd0 = 65,
    SgaFlushCmpStateCmpList248c6b0 = 66,
    SgaFlushCmpStateGfxList248c2a0 = 67,
    SgaFlushGfxRootArgs32130 = 68,
    SgaFlushGfxState32520 = 69,
    SgaIndirectDispatchCmpHeap248cd20 = 70,
    SgaIndirectDispatchCmpItem94360 = 71,
    SgaIndirectDispatchHeap248cbe0 = 72,
    SgaIndirectDispatchItem248ca90 = 73,
    SgaIndirectDrawHeap248d1b0 = 74,
    SgaIndirectDrawIndexedHeap248d500 = 75,
    SgaIndirectDrawIndexedItem248d350 = 76,
    SgaIndirectDrawItem248d000 = 77,
    SgaIndirectMeshHeap555e800 = 78,
    SgaIndirectMeshItem4e33e10 = 79,
    SgaReapplyCachedState575f0 = 80,
    SgaSetCachedResource248c140 = 81,
}

/// Static NUL-terminated export names indexed by `Slot as usize`.
pub static EXPORT_NAMES: [&CStr; HAL_SLOT_COUNT] = [
    c"??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z",
    c"??1XboxBvhBuilder@@QEAA@XZ",
    c"?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z",
    c"?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z",
    c"?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z",
    c"?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z",
    c"?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z",
    c"AcpHalAllocateShapeContexts",
    c"AcpHalCreate",
    c"AcpHalReleaseShapeContexts",
    c"ApuAlloc",
    c"ApuCreateHeap",
    c"ApuFree",
    c"ApuIsVirtualAddressValid",
    c"ApuMapApuAddress",
    c"ApuMapVirtualAddress",
    c"D3D12ConfigureVirtualMemoryX",
    c"D3D12SerializeVersionedRootSignature",
    c"D3D12XboxCreateDevice",
    c"DStorageGetFactory",
    c"GameInputCreate",
    c"XApuConnect",
    c"XApuDequeueResult",
    c"XApuDisconnect",
    c"XApuEnqueueCommand",
    c"XApuGetResultCount",
    c"XDspActivate",
    c"XDspConnectWithMaximumStreamLimit",
    c"XDspDeactivate",
    c"XDspDisconnect",
    c"XDspSubmitCommand",
    c"XGCreateTextureComputer",
    c"XGSuggestSwizzleMode",
    c"XMemAlloc",
    c"XMemAllocDefault",
    c"XMemAllocatePhysicalPages",
    c"XMemFree",
    c"XMemFreeDefault",
    c"XMemFreePhysicalPages",
    c"XMemGetWorkingSetStatistics",
    c"XMemIsToolsMemAvailable",
    c"XMemMapPhysicalPages",
    c"XMemMapPhysicalPagesScatter",
    c"XMemTransferMemory",
    c"XMemVirtualAlloc",
    c"ffxCreateContext",
    c"ffxDestroyContext",
    c"ffxDispatch",
    c"ffxQuery",
    c"XSystemGetDeviceType",
    c"XSystemGetAnalyticsInfo",
    c"nvi_on_clwb_range",
    c"nvi_sga_bind_draw_vertex_streams_33cc0",
    c"nvi_sga_bind_shader_params_4da8bd0",
    c"nvi_sga_clear_bound_slots_4da9ec0",
    c"nvi_sga_copy_cbv_gated_4fd2bf0",
    c"nvi_sga_copy_srv_gated_4fd2b50",
    c"nvi_sga_copy_uav_gated_4fd2c60",
    c"nvi_sga_dispatch_cmp_list_13e340",
    c"nvi_sga_dispatch_gfx_list_56a20",
    c"nvi_sga_dispatch_mesh_555e640",
    c"nvi_sga_draw_bfa70",
    c"nvi_sga_draw_indexed_248ce00",
    c"nvi_sga_draw_indexed_single_274750",
    c"nvi_sga_fill_cmp_tables_4eec8e0",
    c"nvi_sga_fill_gfx_tables_4d9efd0",
    c"nvi_sga_flush_cmp_state_cmp_list_248c6b0",
    c"nvi_sga_flush_cmp_state_gfx_list_248c2a0",
    c"nvi_sga_flush_gfx_root_args_32130",
    c"nvi_sga_flush_gfx_state_32520",
    c"nvi_sga_indirect_dispatch_cmp_heap_248cd20",
    c"nvi_sga_indirect_dispatch_cmp_item_94360",
    c"nvi_sga_indirect_dispatch_heap_248cbe0",
    c"nvi_sga_indirect_dispatch_item_248ca90",
    c"nvi_sga_indirect_draw_heap_248d1b0",
    c"nvi_sga_indirect_draw_indexed_heap_248d500",
    c"nvi_sga_indirect_draw_indexed_item_248d350",
    c"nvi_sga_indirect_draw_item_248d000",
    c"nvi_sga_indirect_mesh_heap_555e800",
    c"nvi_sga_indirect_mesh_item_4e33e10",
    c"nvi_sga_reapply_cached_state_575f0",
    c"nvi_sga_set_cached_resource_248c140",
];

static HAL_SLOTS: [AtomicPtr<c_void>; HAL_SLOT_COUNT] =
    [const { AtomicPtr::new(ptr::null_mut()) }; HAL_SLOT_COUNT];

#[cfg(all(windows, feature = "full-sga157"))]
pub(crate) fn has_all_rehosted_slots() -> bool {
    const REHOSTED_SLOTS: usize = Slot::XSystemGetDeviceType as usize;
    const {
        assert!(REHOSTED_SLOTS == 49);
    }
    HAL_SLOTS[..REHOSTED_SLOTS]
        .iter()
        .all(|slot| !slot.load(Ordering::Acquire).is_null())
}
static TOTAL_CALLS: [AtomicU64; HAL_SLOT_COUNT] = [const { AtomicU64::new(0) }; HAL_SLOT_COUNT];
static STUB_HITS: [AtomicU64; HAL_SLOT_COUNT] = [const { AtomicU64::new(0) }; HAL_SLOT_COUNT];
static BACKEND_REGISTERED: AtomicBool = AtomicBool::new(false);
static STUB_LOG_CB: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
// 0 = uninitialized, 1 = disabled, 2 = enabled
static ENV_LOG_STATE: AtomicU8 = AtomicU8::new(0);

#[cfg(windows)]
unsafe extern "system" {
    fn OutputDebugStringA(lp_output_string: *const c_char);
}

#[inline]
pub fn record_call(slot: Slot) {
    TOTAL_CALLS[slot as usize].fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub fn load_slot(slot: Slot) -> *mut c_void {
    HAL_SLOTS[slot as usize].load(Ordering::Acquire)
}

#[inline]
fn env_logging_enabled() -> bool {
    match ENV_LOG_STATE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let enabled = std::env::var_os("NVI_HAL_LOG")
                .map(|v| v != "0" && !v.is_empty())
                .unwrap_or(false);
            ENV_LOG_STATE.store(if enabled { 2 } else { 1 }, Ordering::Relaxed);
            enabled
        }
    }
}

pub fn record_stub_hit(slot: Slot) {
    let idx = slot as usize;
    let count = STUB_HITS[idx].fetch_add(1, Ordering::Relaxed) + 1;
    let name_ptr = EXPORT_NAMES[idx].as_ptr();

    let cb = STUB_LOG_CB.load(Ordering::Acquire);
    if !cb.is_null() {
        // SAFETY: `STUB_LOG_CB` stores only `StubLogCallback` pointers registered via
        // `nvi_hal_set_stub_log_callback`.
        let f: StubLogCallback = unsafe { core::mem::transmute(cb) };
        unsafe { f(name_ptr, count) };
    }

    if env_logging_enabled() && (count <= 4 || count.is_power_of_two()) {
        let name = EXPORT_NAMES[idx].to_str().unwrap_or("<unknown>");
        #[cfg(windows)]
        {
            let msg = format!("[larp_hal] unbacked stub hit: {name} (count={count})\n\0");
            unsafe { OutputDebugStringA(msg.as_ptr().cast()) };
        }
        #[cfg(not(windows))]
        {
            eprintln!("[larp_hal] unbacked stub hit: {name} (count={count})");
        }
    }
}

macro_rules! store_fn_slot {
    ($slot:expr, $opt_fn:expr) => {{
        let ptr: *mut c_void = match $opt_fn {
            Some(f) => f as *const () as *mut c_void,
            None => ptr::null_mut(),
        };
        HAL_SLOTS[$slot as usize].store(ptr, Ordering::Release);
    }};
}

/// Returns the `HalVtable` ABI version supported by this DLL.
#[unsafe(no_mangle)]
pub extern "system" fn nvi_hal_abi_version() -> u32 {
    NVI_HAL_ABI_VERSION
}

/// Registers (or clears when `vtable == NULL`) the live host backend dispatch table.
///
/// # Safety
/// If `vtable` is non-null, it must point to a valid, readable `HalVtable` initialized with
/// `abi_version == NVI_HAL_ABI_VERSION` and `struct_size >= size_of::<HalVtable>()`.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn nvi_hal_register_backend(vtable: *const HalVtable) -> HResult {
    if vtable.is_null() {
        for slot in &HAL_SLOTS {
            slot.store(ptr::null_mut(), Ordering::Release);
        }
        BACKEND_REGISTERED.store(false, Ordering::Release);
        return S_OK;
    }

    // SAFETY: Caller guarantees `vtable` is valid for reading `HalVtable`.
    let vt = unsafe { &*vtable };
    if vt.abi_version != NVI_HAL_ABI_VERSION
        || (vt.struct_size as usize) < core::mem::size_of::<HalVtable>()
    {
        return E_INVALIDARG;
    }

    store_fn_slot!(Slot::BvhCtor, vt.bvh_ctor);
    store_fn_slot!(Slot::BvhDtor, vt.bvh_dtor);
    store_fn_slot!(Slot::BvhBuildBatched2X, vt.bvh_build_batched_2x);
    store_fn_slot!(Slot::BvhCopy, vt.bvh_copy);
    store_fn_slot!(Slot::BvhPrebuildInfo, vt.bvh_prebuild_info);
    store_fn_slot!(Slot::BvhRehydrateBatched2X, vt.bvh_rehydrate_batched_2x);
    store_fn_slot!(Slot::BvhSet64BitMortonCodes, vt.bvh_set_64bit_morton_codes);

    store_fn_slot!(
        Slot::AcpHalAllocateShapeContexts,
        vt.acp_hal_allocate_shape_contexts
    );
    store_fn_slot!(Slot::AcpHalCreate, vt.acp_hal_create);
    store_fn_slot!(
        Slot::AcpHalReleaseShapeContexts,
        vt.acp_hal_release_shape_contexts
    );
    store_fn_slot!(Slot::ApuAlloc, vt.apu_alloc);
    store_fn_slot!(Slot::ApuCreateHeap, vt.apu_create_heap);
    store_fn_slot!(Slot::ApuFree, vt.apu_free);
    store_fn_slot!(
        Slot::ApuIsVirtualAddressValid,
        vt.apu_is_virtual_address_valid
    );
    store_fn_slot!(Slot::ApuMapApuAddress, vt.apu_map_apu_address);
    store_fn_slot!(Slot::ApuMapVirtualAddress, vt.apu_map_virtual_address);

    store_fn_slot!(
        Slot::D3D12ConfigureVirtualMemoryX,
        vt.d3d12_configure_virtual_memory_x
    );
    store_fn_slot!(
        Slot::D3D12SerializeVersionedRootSignature,
        vt.d3d12_serialize_versioned_root_signature
    );
    store_fn_slot!(Slot::D3D12XboxCreateDevice, vt.d3d12_xbox_create_device);

    store_fn_slot!(Slot::DStorageGetFactory, vt.dstorage_get_factory);
    store_fn_slot!(Slot::GameInputCreate, vt.game_input_create);

    store_fn_slot!(Slot::XApuConnect, vt.xapu_connect);
    store_fn_slot!(Slot::XApuDequeueResult, vt.xapu_dequeue_result);
    store_fn_slot!(Slot::XApuDisconnect, vt.xapu_disconnect);
    store_fn_slot!(Slot::XApuEnqueueCommand, vt.xapu_enqueue_command);
    store_fn_slot!(Slot::XApuGetResultCount, vt.xapu_get_result_count);

    store_fn_slot!(Slot::XDspActivate, vt.xdsp_activate);
    store_fn_slot!(
        Slot::XDspConnectWithMaxStreamLimit,
        vt.xdsp_connect_with_max_stream_limit
    );
    store_fn_slot!(Slot::XDspDeactivate, vt.xdsp_deactivate);
    store_fn_slot!(Slot::XDspDisconnect, vt.xdsp_disconnect);
    store_fn_slot!(Slot::XDspSubmitCommand, vt.xdsp_submit_command);

    store_fn_slot!(Slot::XGCreateTextureComputer, vt.xg_create_texture_computer);
    store_fn_slot!(Slot::XGSuggestSwizzleMode, vt.xg_suggest_swizzle_mode);

    store_fn_slot!(Slot::XMemAlloc, vt.xmem_alloc);
    store_fn_slot!(Slot::XMemAllocDefault, vt.xmem_alloc_default);
    store_fn_slot!(
        Slot::XMemAllocatePhysicalPages,
        vt.xmem_allocate_physical_pages
    );
    store_fn_slot!(Slot::XMemFree, vt.xmem_free);
    store_fn_slot!(Slot::XMemFreeDefault, vt.xmem_free_default);
    store_fn_slot!(Slot::XMemFreePhysicalPages, vt.xmem_free_physical_pages);
    store_fn_slot!(
        Slot::XMemGetWorkingSetStatistics,
        vt.xmem_get_working_set_statistics
    );
    store_fn_slot!(
        Slot::XMemIsToolsMemAvailable,
        vt.xmem_is_tools_mem_available
    );
    store_fn_slot!(Slot::XMemMapPhysicalPages, vt.xmem_map_physical_pages);
    store_fn_slot!(
        Slot::XMemMapPhysicalPagesScatter,
        vt.xmem_map_physical_pages_scatter
    );
    store_fn_slot!(Slot::XMemTransferMemory, vt.xmem_transfer_memory);
    store_fn_slot!(Slot::XMemVirtualAlloc, vt.xmem_virtual_alloc);

    store_fn_slot!(Slot::FfxCreateContext, vt.ffx_create_context);
    store_fn_slot!(Slot::FfxDestroyContext, vt.ffx_destroy_context);
    store_fn_slot!(Slot::FfxDispatch, vt.ffx_dispatch);
    store_fn_slot!(Slot::FfxQuery, vt.ffx_query);

    store_fn_slot!(Slot::XSystemGetDeviceType, vt.xsystem_get_device_type);
    store_fn_slot!(Slot::XSystemGetAnalyticsInfo, vt.xsystem_get_analytics_info);

    store_fn_slot!(Slot::OnClwbRange, vt.on_clwb_range);

    store_fn_slot!(
        Slot::SgaBindDrawVertexStreams33cc0,
        vt.sga_bind_draw_vertex_streams_33cc0
    );
    store_fn_slot!(
        Slot::SgaBindShaderParams4da8bd0,
        vt.sga_bind_shader_params_4da8bd0
    );
    store_fn_slot!(
        Slot::SgaClearBoundSlots4da9ec0,
        vt.sga_clear_bound_slots_4da9ec0
    );
    store_fn_slot!(Slot::SgaCopyCbvGated4fd2bf0, vt.sga_copy_cbv_gated_4fd2bf0);
    store_fn_slot!(Slot::SgaCopySrvGated4fd2b50, vt.sga_copy_srv_gated_4fd2b50);
    store_fn_slot!(Slot::SgaCopyUavGated4fd2c60, vt.sga_copy_uav_gated_4fd2c60);
    store_fn_slot!(
        Slot::SgaDispatchCmpList13e340,
        vt.sga_dispatch_cmp_list_13e340
    );
    store_fn_slot!(
        Slot::SgaDispatchGfxList56a20,
        vt.sga_dispatch_gfx_list_56a20
    );
    store_fn_slot!(Slot::SgaDispatchMesh555e640, vt.sga_dispatch_mesh_555e640);
    store_fn_slot!(Slot::SgaDrawBfa70, vt.sga_draw_bfa70);
    store_fn_slot!(Slot::SgaDrawIndexed248ce00, vt.sga_draw_indexed_248ce00);
    store_fn_slot!(
        Slot::SgaDrawIndexedSingle274750,
        vt.sga_draw_indexed_single_274750
    );
    store_fn_slot!(
        Slot::SgaFillCmpTables4eec8e0,
        vt.sga_fill_cmp_tables_4eec8e0
    );
    store_fn_slot!(
        Slot::SgaFillGfxTables4d9efd0,
        vt.sga_fill_gfx_tables_4d9efd0
    );
    store_fn_slot!(
        Slot::SgaFlushCmpStateCmpList248c6b0,
        vt.sga_flush_cmp_state_cmp_list_248c6b0
    );
    store_fn_slot!(
        Slot::SgaFlushCmpStateGfxList248c2a0,
        vt.sga_flush_cmp_state_gfx_list_248c2a0
    );
    store_fn_slot!(
        Slot::SgaFlushGfxRootArgs32130,
        vt.sga_flush_gfx_root_args_32130
    );
    store_fn_slot!(Slot::SgaFlushGfxState32520, vt.sga_flush_gfx_state_32520);
    store_fn_slot!(
        Slot::SgaIndirectDispatchCmpHeap248cd20,
        vt.sga_indirect_dispatch_cmp_heap_248cd20
    );
    store_fn_slot!(
        Slot::SgaIndirectDispatchCmpItem94360,
        vt.sga_indirect_dispatch_cmp_item_94360
    );
    store_fn_slot!(
        Slot::SgaIndirectDispatchHeap248cbe0,
        vt.sga_indirect_dispatch_heap_248cbe0
    );
    store_fn_slot!(
        Slot::SgaIndirectDispatchItem248ca90,
        vt.sga_indirect_dispatch_item_248ca90
    );
    store_fn_slot!(
        Slot::SgaIndirectDrawHeap248d1b0,
        vt.sga_indirect_draw_heap_248d1b0
    );
    store_fn_slot!(
        Slot::SgaIndirectDrawIndexedHeap248d500,
        vt.sga_indirect_draw_indexed_heap_248d500
    );
    store_fn_slot!(
        Slot::SgaIndirectDrawIndexedItem248d350,
        vt.sga_indirect_draw_indexed_item_248d350
    );
    store_fn_slot!(
        Slot::SgaIndirectDrawItem248d000,
        vt.sga_indirect_draw_item_248d000
    );
    store_fn_slot!(
        Slot::SgaIndirectMeshHeap555e800,
        vt.sga_indirect_mesh_heap_555e800
    );
    store_fn_slot!(
        Slot::SgaIndirectMeshItem4e33e10,
        vt.sga_indirect_mesh_item_4e33e10
    );
    store_fn_slot!(
        Slot::SgaReapplyCachedState575f0,
        vt.sga_reapply_cached_state_575f0
    );
    store_fn_slot!(
        Slot::SgaSetCachedResource248c140,
        vt.sga_set_cached_resource_248c140
    );

    BACKEND_REGISTERED.store(true, Ordering::Release);
    S_OK
}

/// Returns `1` if a host backend is currently registered, else `0`.
#[unsafe(no_mangle)]
pub extern "system" fn nvi_hal_is_backend_registered() -> i32 {
    i32::from(BACKEND_REGISTERED.load(Ordering::Acquire))
}

/// Returns total number of tracked HAL dispatch slots (`HAL_SLOT_COUNT`).
#[unsafe(no_mangle)]
pub extern "system" fn nvi_hal_export_count() -> u32 {
    HAL_SLOT_COUNT as u32
}

/// Returns the static NUL-terminated export name for slot `index`, or `NULL` if out of range.
#[unsafe(no_mangle)]
pub extern "system" fn nvi_hal_export_name(index: u32) -> *const c_char {
    EXPORT_NAMES
        .get(index as usize)
        .map_or(ptr::null(), |s| s.as_ptr())
}

/// Returns the number of unbacked stub invocations for slot `index` (or `0` if out of range).
#[unsafe(no_mangle)]
pub extern "system" fn nvi_hal_stub_hit_count(index: u32) -> u64 {
    STUB_HITS
        .get(index as usize)
        .map_or(0, |c| c.load(Ordering::Relaxed))
}

/// Returns total invocations (backed + fallback + stub) for slot `index`.
#[unsafe(no_mangle)]
pub extern "system" fn nvi_hal_total_call_count(index: u32) -> u64 {
    TOTAL_CALLS
        .get(index as usize)
        .map_or(0, |c| c.load(Ordering::Relaxed))
}

/// Zeros all per-export call and stub-hit telemetry counters.
#[unsafe(no_mangle)]
pub extern "system" fn nvi_hal_reset_telemetry() {
    for c in &TOTAL_CALLS {
        c.store(0, Ordering::Relaxed);
    }
    for c in &STUB_HITS {
        c.store(0, Ordering::Relaxed);
    }
}

/// Registers (or clears when `None`) an optional callback notified on every unbacked stub hit.
#[unsafe(no_mangle)]
pub extern "system" fn nvi_hal_set_stub_log_callback(cb: Option<StubLogCallback>) {
    let ptr = match cb {
        Some(f) => f as *const () as *mut c_void,
        None => ptr::null_mut(),
    };
    STUB_LOG_CB.store(ptr, Ordering::Release);
}
