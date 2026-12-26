//! All 49 rehosted Xbox exports + standalone PC OS primitives + Step 1/2 SGA detours + CLWB hook.
//!
//! Every export uses lock-free atomic dispatch through `dispatch::load_slot` with exact Win64 ABI
//! signatures matching `larp-hle`, `larp-gpu`, `larp-recomp`, and the `Native-VI.exe` IAT.

#![allow(non_snake_case, clippy::missing_safety_doc, clippy::too_many_arguments)]

use core::ffi::c_void;
use core::ptr;

use crate::abi::{
    E_NOTIMPL, FFX_API_RETURN_NO_PROVIDER, FnAcpHalAllocateShapeContexts, FnAcpHalCreate,
    FnAcpHalReleaseShapeContexts, FnApuAlloc, FnApuCreateHeap, FnApuFree,
    FnApuIsVirtualAddressValid, FnApuMapApuAddress, FnApuMapVirtualAddress, FnBvhBuildBatched2X,
    FnBvhCopy, FnBvhCtor, FnBvhDtor, FnBvhPrebuildInfo, FnBvhRehydrateBatched2X,
    FnBvhSet64BitMortonCodes, FnD3D12ConfigureVirtualMemoryX,
    FnD3D12SerializeVersionedRootSignature, FnD3D12XboxCreateDevice, FnDStorageGetFactory,
    FnFfxCreateContext, FnFfxDestroyContext, FnFfxDispatch, FnFfxQuery, FnGameInputCreate,
    FnXApuConnect, FnXApuDequeueResult, FnXApuDisconnect, FnXApuEnqueueCommand,
    FnXApuGetResultCount, FnXDspActivate, FnXDspConnectWithMaxStreamLimit, FnXDspDeactivate,
    FnXDspDisconnect, FnXDspSubmitCommand, FnXGCreateTextureComputer, FnXGSuggestSwizzleMode,
    FnXMemAlloc, FnXMemAllocatePhysicalPages, FnXMemFree, FnXMemFreePhysicalPages,
    FnXMemGetWorkingSetStatistics, FnXMemIsToolsMemAvailable, FnXMemMapPhysicalPages,
    FnXMemMapPhysicalPagesScatter, FnXMemTransferMemory, FnXMemVirtualAlloc,
    FnXSystemGetAnalyticsInfo, FnXSystemGetDeviceType, HResult, WinBool, XMemWorkingSetStatistics,
    XSystemAnalyticsInfo,
};
#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
use crate::abi::{
    FnOnClwbRange, FnSgaBindDrawVertexStreams, FnSgaCopyCbvGated, FnSgaCopySrvUavGated,
    FnSgaCtxDirty, FnSgaCtxOnly, FnSgaCtxPtrPtr, FnSgaDispatch3, FnSgaDispatchMesh,
    FnSgaDrawIndexed5, FnSgaDrawIndexedSingle, FnSgaIndirectHeap, FnSgaIndirectHeapOff,
    FnSgaIndirectItem, FnSgaMatCtxBc, FnSgaSetCachedResource,
};
use crate::dispatch::{Slot, load_slot, record_call, record_stub_hit};
use crate::pc_fallback;

macro_rules! hal_stub_export {
    (
        $fn_name:ident,
        $slot:expr,
        $fn_ty:ty,
        ($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty,
        $default_expr:expr
    ) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "system" fn $fn_name($($arg: $ty),*) -> $ret {
            record_call($slot);
            let p = load_slot($slot);
            if !p.is_null() {
                // SAFETY: Slot only ever holds a pointer registered with matching `$fn_ty`.
                let f: $fn_ty = unsafe { core::mem::transmute(p) };
                return unsafe { f($($arg),*) };
            }
            record_stub_hit($slot);
            $default_expr
        }
    };
}

macro_rules! hal_fallback_export {
    (
        $fn_name:ident,
        $slot:expr,
        $fn_ty:ty,
        ($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty,
        $fallback:expr
    ) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "system" fn $fn_name($($arg: $ty),*) -> $ret {
            record_call($slot);
            let p = load_slot($slot);
            if !p.is_null() {
                // SAFETY: Slot only ever holds a pointer registered with matching `$fn_ty`.
                let f: $fn_ty = unsafe { core::mem::transmute(p) };
                return unsafe { f($($arg),*) };
            }
            $fallback
        }
    };
}

// ============================================================================
// 1. XboxBvhBuilder.dll (7 MSVC C++ mangled exports mapped in .def)
// ============================================================================

hal_stub_export!(
    nvi_bvh_ctor,
    Slot::BvhCtor,
    FnBvhCtor,
    (this: *mut c_void, device: *mut c_void, flag: u8) -> *mut c_void,
    this
);

hal_stub_export!(
    nvi_bvh_dtor,
    Slot::BvhDtor,
    FnBvhDtor,
    (this: *mut c_void) -> (),
    ()
);

hal_stub_export!(
    nvi_bvh_build_batched_2x,
    Slot::BvhBuildBatched2X,
    FnBvhBuildBatched2X,
    (this: *mut c_void, list: *mut c_void, count: u32, descs: *const c_void) -> (),
    ()
);

hal_stub_export!(
    nvi_bvh_copy,
    Slot::BvhCopy,
    FnBvhCopy,
    (this: *mut c_void, list: *mut c_void, dest: u64, source: u64, mode: u32) -> (),
    ()
);

hal_stub_export!(
    nvi_bvh_prebuild_info,
    Slot::BvhPrebuildInfo,
    FnBvhPrebuildInfo,
    (this: *mut c_void, inputs: *const c_void, stream: *const c_void, info: *mut c_void) -> (),
    ()
);

hal_stub_export!(
    nvi_bvh_rehydrate_batched_2x,
    Slot::BvhRehydrateBatched2X,
    FnBvhRehydrateBatched2X,
    (this: *mut c_void, list: *mut c_void, count: u32, descs: *const c_void, cpu: *const u64) -> HResult,
    E_NOTIMPL
);

hal_stub_export!(
    nvi_bvh_set_64bit_morton_codes,
    Slot::BvhSet64BitMortonCodes,
    FnBvhSet64BitMortonCodes,
    (this: *mut c_void, enable: u8) -> (),
    ()
);

// ============================================================================
// 2. AcpHal.dll (9 exports)
// ============================================================================

hal_stub_export!(
    AcpHalAllocateShapeContexts,
    Slot::AcpHalAllocateShapeContexts,
    FnAcpHalAllocateShapeContexts,
    (contexts: *mut c_void) -> HResult,
    E_NOTIMPL
);

hal_stub_export!(
    AcpHalCreate,
    Slot::AcpHalCreate,
    FnAcpHalCreate,
    (out: *mut *mut c_void) -> HResult,
    E_NOTIMPL
);

hal_stub_export!(
    AcpHalReleaseShapeContexts,
    Slot::AcpHalReleaseShapeContexts,
    FnAcpHalReleaseShapeContexts,
    () -> HResult,
    E_NOTIMPL
);

hal_stub_export!(
    ApuAlloc,
    Slot::ApuAlloc,
    FnApuAlloc,
    (out: *mut *mut c_void, apu: *mut u32, size: u32, align: u32, flags: u32) -> HResult,
    E_NOTIMPL
);

hal_stub_export!(
    ApuCreateHeap,
    Slot::ApuCreateHeap,
    FnApuCreateHeap,
    (cached: u32, non_cached: u32) -> HResult,
    E_NOTIMPL
);

hal_stub_export!(
    ApuFree,
    Slot::ApuFree,
    FnApuFree,
    (ptr: *mut c_void) -> (),
    ()
);

hal_stub_export!(
    ApuIsVirtualAddressValid,
    Slot::ApuIsVirtualAddressValid,
    FnApuIsVirtualAddressValid,
    (ptr: *const c_void, align: u32) -> u8,
    0
);

hal_stub_export!(
    ApuMapApuAddress,
    Slot::ApuMapApuAddress,
    FnApuMapApuAddress,
    (apu: u32) -> *mut c_void,
    ptr::null_mut()
);

hal_stub_export!(
    ApuMapVirtualAddress,
    Slot::ApuMapVirtualAddress,
    FnApuMapVirtualAddress,
    (ptr: *const c_void) -> u32,
    0
);

// ============================================================================
// 3. d3d12_xs.dll (3 exports)
// ============================================================================

hal_stub_export!(
    D3D12ConfigureVirtualMemoryX,
    Slot::D3D12ConfigureVirtualMemoryX,
    FnD3D12ConfigureVirtualMemoryX,
    (config: *mut c_void) -> HResult,
    E_NOTIMPL
);

hal_stub_export!(
    D3D12SerializeVersionedRootSignature,
    Slot::D3D12SerializeVersionedRootSignature,
    FnD3D12SerializeVersionedRootSignature,
    (desc: *const c_void, blob: *mut *mut c_void, error: *mut *mut c_void) -> HResult,
    E_NOTIMPL
);

hal_stub_export!(
    D3D12XboxCreateDevice,
    Slot::D3D12XboxCreateDevice,
    FnD3D12XboxCreateDevice,
    (adapter: *const c_void, parameters: *const c_void, iid: *const c_void, out: *mut *mut c_void) -> HResult,
    E_NOTIMPL
);

// ============================================================================
// 4. XCRDAPI.dll (1 export)
// ============================================================================

hal_stub_export!(
    DStorageGetFactory,
    Slot::DStorageGetFactory,
    FnDStorageGetFactory,
    (iid: *const c_void, out: *mut *mut c_void) -> HResult,
    E_NOTIMPL
);

// ============================================================================
// 5. GameInput.dll (1 export, strictly @1 in .def)
// ============================================================================

hal_stub_export!(
    GameInputCreate,
    Slot::GameInputCreate,
    FnGameInputCreate,
    (out: *mut *mut c_void) -> HResult,
    E_NOTIMPL
);

// ============================================================================
// 6. xapu.dll (5 exports)
// ============================================================================

hal_stub_export!(
    XApuConnect,
    Slot::XApuConnect,
    FnXApuConnect,
    (input: *const c_void, output: *mut c_void, handle: *mut *mut c_void) -> HResult,
    E_NOTIMPL
);

hal_stub_export!(
    XApuDequeueResult,
    Slot::XApuDequeueResult,
    FnXApuDequeueResult,
    (handle: *mut c_void, out: *mut c_void) -> HResult,
    E_NOTIMPL
);

hal_stub_export!(
    XApuDisconnect,
    Slot::XApuDisconnect,
    FnXApuDisconnect,
    (handle: *mut c_void) -> HResult,
    E_NOTIMPL
);

hal_stub_export!(
    XApuEnqueueCommand,
    Slot::XApuEnqueueCommand,
    FnXApuEnqueueCommand,
    (handle: *mut c_void, command: *const c_void, total: *mut u32) -> HResult,
    E_NOTIMPL
);

hal_stub_export!(
    XApuGetResultCount,
    Slot::XApuGetResultCount,
    FnXApuGetResultCount,
    (handle: *mut c_void, total: *mut u32) -> u32,
    0
);

// ============================================================================
// 7. chad.dll / XDsp (5 exports)
// ============================================================================

hal_stub_export!(
    XDspActivate,
    Slot::XDspActivate,
    FnXDspActivate,
    (dsp: *mut c_void, desc: *const c_void, status: *mut *const c_void, stream: *mut *mut c_void) -> HResult,
    E_NOTIMPL
);

hal_stub_export!(
    XDspConnectWithMaximumStreamLimit,
    Slot::XDspConnectWithMaxStreamLimit,
    FnXDspConnectWithMaxStreamLimit,
    (
        base: *mut c_void,
        base_length: u32,
        ir_seconds: u32,
        max_streams: u32,
        max_channels: u32,
        out: *mut *mut c_void,
    ) -> HResult,
    E_NOTIMPL
);

hal_stub_export!(
    XDspDeactivate,
    Slot::XDspDeactivate,
    FnXDspDeactivate,
    (stream: *mut c_void) -> HResult,
    E_NOTIMPL
);

hal_stub_export!(
    XDspDisconnect,
    Slot::XDspDisconnect,
    FnXDspDisconnect,
    (dsp: *mut c_void) -> HResult,
    E_NOTIMPL
);

hal_stub_export!(
    XDspSubmitCommand,
    Slot::XDspSubmitCommand,
    FnXDspSubmitCommand,
    (stream: *mut c_void, command: *const c_void, ticket: *mut u32) -> HResult,
    E_NOTIMPL
);

// ============================================================================
// 8. xg_xs.dll (2 exports)
// ============================================================================

hal_stub_export!(
    XGCreateTextureComputer,
    Slot::XGCreateTextureComputer,
    FnXGCreateTextureComputer,
    (desc: *const c_void, out: *mut *mut c_void) -> HResult,
    E_NOTIMPL
);

hal_stub_export!(
    XGSuggestSwizzleMode,
    Slot::XGSuggestSwizzleMode,
    FnXGSuggestSwizzleMode,
    (desc: *const c_void, flags: u32, out: *mut u32) -> HResult,
    E_NOTIMPL
);

// ============================================================================
// 9. xmem.dll (12 exports — real standalone PC VirtualAlloc/Free fallbacks!)
// ============================================================================

hal_fallback_export!(
    XMemAlloc,
    Slot::XMemAlloc,
    FnXMemAlloc,
    (size: usize, attributes: u64) -> *mut c_void,
    pc_fallback::xmem_alloc(size, attributes)
);

hal_fallback_export!(
    XMemAllocDefault,
    Slot::XMemAllocDefault,
    FnXMemAlloc,
    (size: usize, attributes: u64) -> *mut c_void,
    pc_fallback::xmem_alloc(size, attributes)
);

hal_stub_export!(
    XMemAllocatePhysicalPages,
    Slot::XMemAllocatePhysicalPages,
    FnXMemAllocatePhysicalPages,
    (flags: u64, count: *mut usize, pages: *mut usize) -> WinBool,
    0
);

unsafe fn xmem_free(slot: Slot, address: *mut c_void, attributes: u64) {
    record_call(slot);
    let backend = load_slot(slot);
    if backend.is_null() {
        unsafe { pc_fallback::xmem_free(address, attributes) };
    } else if !unsafe { pc_fallback::try_free_xmem_allocation(address) } {
        let free: FnXMemFree = unsafe { core::mem::transmute(backend) };
        unsafe { free(address, attributes) };
    }
}

/// # Safety
/// If non-null, `address` must be a live allocation accepted by the XMem ABI.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn XMemFree(address: *mut c_void, attributes: u64) {
    unsafe { xmem_free(Slot::XMemFree, address, attributes) };
}

/// # Safety
/// If non-null, `address` must be a live allocation accepted by the XMem ABI.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    unsafe { xmem_free(Slot::XMemFreeDefault, address, attributes) };
}

hal_stub_export!(
    XMemFreePhysicalPages,
    Slot::XMemFreePhysicalPages,
    FnXMemFreePhysicalPages,
    (count: usize, pages: *const usize) -> WinBool,
    0
);

hal_fallback_export!(
    XMemGetWorkingSetStatistics,
    Slot::XMemGetWorkingSetStatistics,
    FnXMemGetWorkingSetStatistics,
    (which: u32, out: *mut XMemWorkingSetStatistics) -> WinBool,
    unsafe { pc_fallback::xmem_get_working_set_statistics(which, out) }
);

hal_fallback_export!(
    XMemIsToolsMemAvailable,
    Slot::XMemIsToolsMemAvailable,
    FnXMemIsToolsMemAvailable,
    () -> WinBool,
    pc_fallback::xmem_is_tools_mem_available()
);

hal_stub_export!(
    XMemMapPhysicalPages,
    Slot::XMemMapPhysicalPages,
    FnXMemMapPhysicalPages,
    (address: *mut c_void, count: usize, pages: *const usize) -> *mut c_void,
    ptr::null_mut()
);

hal_stub_export!(
    XMemMapPhysicalPagesScatter,
    Slot::XMemMapPhysicalPagesScatter,
    FnXMemMapPhysicalPagesScatter,
    (addresses: *const *mut c_void, count: usize, pages: *const usize) -> WinBool,
    0
);

hal_fallback_export!(
    XMemTransferMemory,
    Slot::XMemTransferMemory,
    FnXMemTransferMemory,
    (kind: u32, size: usize) -> WinBool,
    pc_fallback::xmem_transfer_memory(kind, size)
);

hal_fallback_export!(
    XMemVirtualAlloc,
    Slot::XMemVirtualAlloc,
    FnXMemVirtualAlloc,
    (base: *mut c_void, size: usize, kind: u32, flags: u64, protect: u32) -> *mut c_void,
    unsafe { pc_fallback::xmem_virtual_alloc(base, size, kind, flags, protect) }
);

// ============================================================================
// 10. amd_fidelityfx_loader_xbox.dll (4 exports)
// ============================================================================

hal_stub_export!(
    ffxCreateContext,
    Slot::FfxCreateContext,
    FnFfxCreateContext,
    (context: *mut c_void, desc: *mut c_void, allocator: *const c_void) -> u32,
    FFX_API_RETURN_NO_PROVIDER
);

hal_stub_export!(
    ffxDestroyContext,
    Slot::FfxDestroyContext,
    FnFfxDestroyContext,
    (context: *mut c_void, allocator: *const c_void) -> u32,
    FFX_API_RETURN_NO_PROVIDER
);

hal_stub_export!(
    ffxDispatch,
    Slot::FfxDispatch,
    FnFfxDispatch,
    (context: *mut c_void, desc: *const c_void) -> u32,
    FFX_API_RETURN_NO_PROVIDER
);

hal_stub_export!(
    ffxQuery,
    Slot::FfxQuery,
    FnFfxQuery,
    (context: *mut c_void, desc: *mut c_void) -> u32,
    FFX_API_RETURN_NO_PROVIDER
);

// ============================================================================
// 11. Standalone PC OS / Query Primitives (XSystem)
// ============================================================================

hal_fallback_export!(
    XSystemGetDeviceType,
    Slot::XSystemGetDeviceType,
    FnXSystemGetDeviceType,
    () -> u32,
    pc_fallback::xsystem_get_device_type()
);

hal_fallback_export!(
    XSystemGetAnalyticsInfo,
    Slot::XSystemGetAnalyticsInfo,
    FnXSystemGetAnalyticsInfo,
    (out: *mut XSystemAnalyticsInfo) -> *mut XSystemAnalyticsInfo,
    unsafe { pc_fallback::xsystem_get_analytics_info(out) }
);

// ============================================================================
// 12. CLWB Publish Hook & 30 Step 1 + Step 2 SGA Baked Detours (`detours` feature)
// ============================================================================

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_on_clwb_range,
    Slot::OnClwbRange,
    FnOnClwbRange,
    (base: u64, limit: u64) -> (),
    ()
);

/// Alias export for `nvi_on_clwb_range` so hosts querying `nvi_clwb_publish` resolve cleanly.
#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
#[unsafe(no_mangle)]
pub unsafe extern "system" fn nvi_clwb_publish(base: u64, limit: u64) {
    unsafe { nvi_on_clwb_range(base, limit) }
}

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_bind_draw_vertex_streams_33cc0,
    Slot::SgaBindDrawVertexStreams33cc0,
    FnSgaBindDrawVertexStreams,
    (geom: *const u8, mask_ptr: *const u32) -> u32,
    0
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_bind_shader_params_4da8bd0,
    Slot::SgaBindShaderParams4da8bd0,
    FnSgaMatCtxBc,
    (mat: *const u8, ctx: *mut u8, bc: *const u8) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_clear_bound_slots_4da9ec0,
    Slot::SgaClearBoundSlots4da9ec0,
    FnSgaCtxOnly,
    (ctx: *mut u8) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_copy_cbv_gated_4fd2bf0,
    Slot::SgaCopyCbvGated4fd2bf0,
    FnSgaCopyCbvGated,
    (table_base: *mut u8, entry: u32, obj: *const u8) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_copy_srv_gated_4fd2b50,
    Slot::SgaCopySrvGated4fd2b50,
    FnSgaCopySrvUavGated,
    (table: *mut u8, entry_ptr: *const u32, obj: *const u8) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_copy_uav_gated_4fd2c60,
    Slot::SgaCopyUavGated4fd2c60,
    FnSgaCopySrvUavGated,
    (table: *mut u8, entry_ptr: *const u32, obj: *const u8) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_dispatch_cmp_list_13e340,
    Slot::SgaDispatchCmpList13e340,
    FnSgaDispatch3,
    (ctx: *mut u8, x: u32, y: u32, z: u32) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_dispatch_gfx_list_56a20,
    Slot::SgaDispatchGfxList56a20,
    FnSgaDispatch3,
    (ctx: *mut u8, x: u32, y: u32, z: u32) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_dispatch_mesh_555e640,
    Slot::SgaDispatchMesh555e640,
    FnSgaDispatchMesh,
    (ctx: *mut u8, count: u32) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_draw_bfa70,
    Slot::SgaDrawBfa70,
    FnSgaDispatch3,
    (ctx: *mut u8, count: u32, instance_count: u32, start: u32) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_draw_indexed_248ce00,
    Slot::SgaDrawIndexed248ce00,
    FnSgaDrawIndexed5,
    (ctx: *mut u8, index_count: u32, instance_count: u32, start_index: u32, base_vertex: i32) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_draw_indexed_single_274750,
    Slot::SgaDrawIndexedSingle274750,
    FnSgaDrawIndexedSingle,
    (ctx: *mut u8, index_count: u32, start_index: u32, base_vertex: i32) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_fill_cmp_tables_4eec8e0,
    Slot::SgaFillCmpTables4eec8e0,
    FnSgaCtxPtrPtr,
    (ctx: *mut u8, layout: *const u8, table_dst: *mut u8) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_fill_gfx_tables_4d9efd0,
    Slot::SgaFillGfxTables4d9efd0,
    FnSgaCtxPtrPtr,
    (ctx: *mut u8, layout: *const u8, table_dst: *mut u8) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_flush_cmp_state_cmp_list_248c6b0,
    Slot::SgaFlushCmpStateCmpList248c6b0,
    FnSgaCtxOnly,
    (ctx: *mut u8) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_flush_cmp_state_gfx_list_248c2a0,
    Slot::SgaFlushCmpStateGfxList248c2a0,
    FnSgaCtxOnly,
    (ctx: *mut u8) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_flush_gfx_root_args_32130,
    Slot::SgaFlushGfxRootArgs32130,
    FnSgaCtxDirty,
    (ctx: *mut u8, dirty: u64) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_flush_gfx_state_32520,
    Slot::SgaFlushGfxState32520,
    FnSgaCtxDirty,
    (ctx: *mut u8, dirty: u64) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_indirect_dispatch_cmp_heap_248cd20,
    Slot::SgaIndirectDispatchCmpHeap248cd20,
    FnSgaIndirectHeap,
    (ctx: *mut u8, address: u64) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_indirect_dispatch_cmp_item_94360,
    Slot::SgaIndirectDispatchCmpItem94360,
    FnSgaIndirectItem,
    (ctx: *mut u8, item: *const u8, extra: u32) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_indirect_dispatch_heap_248cbe0,
    Slot::SgaIndirectDispatchHeap248cbe0,
    FnSgaIndirectHeapOff,
    (ctx: *mut u8, address: u64, offset: u32) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_indirect_dispatch_item_248ca90,
    Slot::SgaIndirectDispatchItem248ca90,
    FnSgaIndirectItem,
    (ctx: *mut u8, item: *const u8, extra: u32) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_indirect_draw_heap_248d1b0,
    Slot::SgaIndirectDrawHeap248d1b0,
    FnSgaIndirectHeap,
    (ctx: *mut u8, address: u64) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_indirect_draw_indexed_heap_248d500,
    Slot::SgaIndirectDrawIndexedHeap248d500,
    FnSgaIndirectHeap,
    (ctx: *mut u8, address: u64) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_indirect_draw_indexed_item_248d350,
    Slot::SgaIndirectDrawIndexedItem248d350,
    FnSgaIndirectItem,
    (ctx: *mut u8, item: *const u8, extra: u32) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_indirect_draw_item_248d000,
    Slot::SgaIndirectDrawItem248d000,
    FnSgaIndirectItem,
    (ctx: *mut u8, item: *const u8, extra: u32) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_indirect_mesh_heap_555e800,
    Slot::SgaIndirectMeshHeap555e800,
    FnSgaIndirectHeap,
    (ctx: *mut u8, address: u64) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_indirect_mesh_item_4e33e10,
    Slot::SgaIndirectMeshItem4e33e10,
    FnSgaIndirectItem,
    (ctx: *mut u8, item: *const u8, extra: u32) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_reapply_cached_state_575f0,
    Slot::SgaReapplyCachedState575f0,
    FnSgaCtxOnly,
    (ctx: *mut u8) -> (),
    ()
);

#[cfg(all(feature = "detours", not(feature = "full-sga157")))]
hal_stub_export!(
    nvi_sga_set_cached_resource_248c140,
    Slot::SgaSetCachedResource248c140,
    FnSgaSetCachedResource,
    (ctx: *mut u8, object: usize) -> (),
    ()
);
