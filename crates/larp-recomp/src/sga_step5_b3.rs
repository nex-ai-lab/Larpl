//! Step 5 Batch 3 native `sga` rip-out (22 small `callers<=1` functions, 35–310 B).
//!
//! Covers 22 unhooked, instruction-verified title layer entries with zero host-hook collisions:
//! - XMem virtual/physical page & scratch-pool setup: `0x2474660`, `0x5eb1fa0`, `0x5ba6c10`,
//!   `0x1d6e620`
//! - Ring/region teardown, release, page-table init, slow alloc & page acquire: `0x2481c30`,
//!   `0x2472e80`, `0x24731c0`, `0x50b8970`, `0x4d9f450`, `0x4e9b480`, `0x247ac20`, `0x2475030`,
//!   `0x24753f0`
//! - Auxiliary heap init/shutdown: `0x43ae950`, `0x5b52510`
//! - Device/frame/pipeline/buffer/BVH/XG seams: `0x24845b0` (`device:0x280`),
//!   `0x2480050` (`device:0x218`), `0x56ac100` (`XboxBvhBuilder`), `0x1a0dc40` (`device:0xc8`),
//!   `0xbd96a0` & `0x24908f0` (`XboxBvhBuilder` + `list:0xd0`), `0x979c40` (`XGCreateTextureComputer`)
//!
//! Host-owned skips (6 of 28 candidate RVAs):
//! - `0x5c5ff00` (267 B): boot-hooked by `apps/larp/src/poolfix.rs` (Hook 1, R3/R4 slab +4 MiB
//!   expansion) and `crates/larp-game/src/hooks.rs` (`rva: 0x5C5_FF00`).
//! - `0x5eb2780` (65 B): patched at `0x5eb278d` (`+0xd`, inside prologue) by
//!   `apps/larp/src/hooks.rs::capacities` (`alias_page_table_uses[3]`).
//! - `0x378c0` (108 B), `0x4c100` (108 B), `0x248d6d0` (124 B), `0x248d780` (124 B): patched at
//!   `+0x1d` (`0x10 -> 0x100` for PC 256 B CBV alignment) by
//!   `apps/larp/src/hooks.rs::constant_uploads` (`constant_alignments[2..=5]`).
//!
//! Strictly default-OFF: gated on `LARP_SGA_STEP5=off|check|native` (default `off`).

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use super::runtime_cell::RuntimeCell;
use super::sga_record::{Baked, Drift, Memory, ProcessMemory};
use super::sga_step3::breakpoint;
use super::sga_step4::{Report, SgaStep4Mode};
use super::sga_step5::{ENV as STEP5_ENV, StateCheck};

/// Environment variable selecting `off`, `check`, or `native` (shared with Step 5).
pub const ENV: &str = STEP5_ENV;

pub fn mode_from_env() -> SgaStep4Mode {
    SgaStep4Mode::parse(std::env::var(ENV).ok().as_deref())
}

pub mod list_slot {
    pub const RESOURCE_BARRIER: usize = 0xd0;
}

pub mod device_slot {
    pub const GET_RESOURCE_ALLOCATION_INFO: usize = 0xc8;
    pub const CREATE_PIPELINE_STATE_X_218: usize = 0x218;
    pub const WAIT_FRAME_EVENT_X: usize = 0x280;
}

pub mod object_slot {
    pub const RELEASE: usize = 0x10;
}

pub mod title_rva {
    // 22 implemented Step 5 Batch 3 targets (unhooked in scarlett.exe).
    pub const XMEM_MAP_SINGLE_PAGE: usize = 0x247_4660;
    pub const XMEM_ALLOC_GPU_VA_REGION: usize = 0x5eb_1fa0;
    pub const INIT_SGA_SCRATCH_POOL_20MB: usize = 0x5ba_6c10;
    pub const RING_AND_REGION_SHUTDOWN_RESET: usize = 0x248_1c30;
    pub const SGA_AUX_HEAP_SHUTDOWN: usize = 0x43a_e950;
    pub const RING_CHECK_AND_RELEASE_PTR: usize = 0x247_2e80;
    pub const XMEM_ALLOC_PRIMARY_AND_OPT_SECONDARY: usize = 0x1d6_e620;
    pub const RING_BUFFER_RELEASE_RESOURCES: usize = 0x247_31c0;
    pub const CMP_RING_ACQUIRE_PAGE: usize = 0x50b_8970;
    pub const GFX_RING_ALLOC_SLOW: usize = 0x4d9_f450;
    pub const GFX_RING_ACQUIRE_PAGE: usize = 0x4e9_b480;
    pub const SGA_AUX_HEAP_INIT: usize = 0x5b5_2510;
    pub const FRAME_WAIT_EVENT_SYNC: usize = 0x248_45b0;
    pub const PIPELINE_LIBRARY_LOAD_218: usize = 0x248_0050;
    pub const BVH_GET_PREBUILD_INFO: usize = 0x56a_c100;
    pub const BUFFER_GET_ALLOC_INFO: usize = 0x1a0_dc40;
    pub const RING_PAGE_TABLE_INIT: usize = 0x247_ac20;
    pub const GFX_CTX_TEARDOWN_RESET: usize = 0x247_5030;
    pub const CMP_CTX_TEARDOWN_RESET: usize = 0x247_53f0;
    pub const CMP_BVH_COPY_BATCH_UAV_BARRIER: usize = 0x0bd_96a0;
    pub const GFX_BVH_COPY_BATCH_UAV_BARRIER: usize = 0x249_08f0;
    pub const TEX_INIT_XG_LAYOUT: usize = 0x097_9c40;

    // Skipped host-owned RVAs (boot-patched in apps/larp/src/{poolfix,hooks}.rs).
    pub const SKIPPED_REGION_SIZES_HOST_OWNED: usize = 0x5c5_ff00;
    pub const SKIPPED_XMEM_ALLOC_PHYS_PAGES_64K_HOST_OWNED: usize = 0x5eb_2780;
    pub const SKIPPED_GFX_RING_UPLOAD_BIND_CBV_HOST_OWNED: usize = 0x003_78c0;
    pub const SKIPPED_CMP_RING_UPLOAD_BIND_CBV_HOST_OWNED: usize = 0x004_c100;
    pub const SKIPPED_GFX_RING_CALLBACK_BIND_CBV_HOST_OWNED: usize = 0x248_d6d0;
    pub const SKIPPED_CMP_RING_CALLBACK_BIND_CBV_HOST_OWNED: usize = 0x248_d780;

    // Title helpers & import thunks called by native Step 5 Batch 3 entries.
    pub const XMEM_VIRTUAL_ALLOC: usize = 0x5f3_fcc0;
    pub const XMEM_MAP_PHYSICAL_PAGES: usize = 0x5f3_fce0;
    pub const XMEM_ALLOC: usize = 0x5f3_fd90;
    pub const XMEM_FREE: usize = 0x5f3_fda0;
    pub const XG_CREATE_TEXTURE_COMPUTER: usize = 0x5f3_ff40;

    pub const INIT_SCRATCH_POOL_ALLOC: usize = 0x1da_dc90;
    pub const INIT_SCRATCH_POOL_OBJ: usize = 0x1cf_f250;
    pub const RING_SHUTDOWN: usize = 0x247_3090;
    pub const REGION_TEARDOWN: usize = 0x501_f480;
    pub const AUX_CLEANUP_A: usize = 0x43a_e9c0;
    pub const AUX_CLEANUP_B: usize = 0x43a_e9d0;
    pub const AUX_DESTROY: usize = 0x583_67a0;
    pub const RING_RELEASE_PAGE: usize = 0x4da_9f50;
    pub const RELEASE_HELPER_A: usize = 0x06b_9a20;
    pub const RELEASE_HELPER_B: usize = 0x1b7_8860;
    pub const RING_POP_FREE_PAGE: usize = 0x005_c280;
    pub const RING_NODE_ACQUIRE: usize = 0x4e9_b520;
    pub const RING_NODE_RELEASE: usize = 0x4e9_b530;
    pub const RING_TRY_BUMP: usize = 0x000_49a0;
    pub const RING_REFILL_PAGE: usize = 0x000_49b0;
    pub const RING_RETIRE_PAGE: usize = 0x4d9_f4f0;
    pub const AUX_MODE_CHECK: usize = 0x007_5140;
    pub const AUX_PREPARE: usize = 0x5b5_25b0;
    pub const AUX_CREATE: usize = 0x1d6_bda0;
    pub const AUX_FINALIZE: usize = 0x5b5_25d0;
    pub const FRAME_SYNC_NOTIFY: usize = 0x247_ab10;
    pub const FNV1A_HASH8: usize = 0x4ef_d510;
    pub const CHECK_HRESULT: usize = 0x4e9_b660;
    pub const ALLOC_PAGE_TABLE: usize = 0x4f9_7130;
    pub const CTX_FREE: usize = 0x010_8660;
    pub const CTX_RELEASE_ARRAY: usize = 0x247_5250;
    pub const OPEN_GFX_LIST: usize = 0x018_8430;
    pub const OPEN_CMP_LIST: usize = 0x247_4a90;
    pub const CMP_BVH_NEED_SYNC: usize = 0x4f2_5d00;
    pub const CMP_BVH_POST_SYNC: usize = 0x56a_4940;
    pub const GFX_BVH_NEED_SYNC: usize = 0x4e8_8f60;
    pub const GFX_BVH_POST_SYNC: usize = 0x005_6cb0;
    pub const BVH_WAIT_STATE: usize = 0x003_7a50;
    pub const BUILD_XG_DESC: usize = 0x4ec_c7f0;
    pub const TEX_MIP_WIDTH: usize = 0x16f_7250;
    pub const TEX_MIP_ROW_PITCH: usize = 0x16f_7280;
    pub const TEX_MIP_HEIGHT: usize = 0x515_1f10;
    pub const TEX_MIP_DEPTH: usize = 0x097_9900;
    pub const TEX_FMT_BITS: usize = 0x4d9_f3c0;

    // IAT slots (XboxBvhBuilder.dll indirect calls).
    pub const IAT_BVH_COPY_ACCEL_STRUCT: usize = 0x679_3f90;
    pub const IAT_BVH_GET_PREBUILD_INFO: usize = 0x679_3f98;
    pub const IAT_BVH_SET_64BIT_MORTON: usize = 0x679_3fa8;

    // Title globals & rodata constants read/written by Step 5 Batch 3 entries.
    pub const DEVICE: usize = 0x875_9d00;
    pub const REGION_DEFAULT_VTABLE: usize = 0x61e_0360;
    pub const PSO_IID_61E06B8: usize = 0x61e_06b8;
    pub const CTX_SLOT_VTABLE: usize = 0x61e_cda0;
    pub const FRAME_SLOTS: usize = 0x75d_e4b0;
    pub const BVH_BUILDER: usize = 0x75d_f0a8;
    pub const REGION_INITIALIZED: usize = 0x75d_f0e0;
    pub const REGION_VTABLE_SLOT: usize = 0x75d_f0e8;
    pub const REGION_FLAGS: usize = 0x75d_f0f6;
    pub const RING_RESOURCE: usize = 0x75d_f108;
    pub const REGION_FIELD_75DF120: usize = 0x75d_f120;
    pub const RING_RES_A: usize = 0x75d_f128;
    pub const RING_RES_B: usize = 0x75d_f130;
    pub const REGION_ZERO_B_START: usize = 0x75d_f168;
    pub const RING_BASE: usize = 0x75d_f1b8;
    pub const RING_PAGE_TABLE: usize = 0x75d_f1c0;
    pub const RING_PAGE_COUNT: usize = 0x75d_f1c8;
    pub const RING_PAGE_SIZE: usize = 0x75d_f1cc;
    pub const RING_TOTAL_SIZE: usize = 0x75d_f1d0;
    pub const RING_FREE_SENTINEL: usize = 0x75d_f1d8;
    pub const RING_FREE_HEAD: usize = 0x75d_f1e0;
    pub const RING_SENTINEL_WORDS: usize = 0x75d_f1e8;
    pub const FRAME_SYNC_STATE: usize = 0x75e_0e90;
    pub const FRAME_SYNC_FLAG: usize = 0x75e_0e93;
    pub const FRAME_SYNC_VAL: usize = 0x75e_0e94;
    pub const SCRATCH_POOL_BASE: usize = 0x78c_b800;
    pub const SCRATCH_POOL_PTR: usize = 0x78c_b808;
    pub const SCRATCH_POOL_OBJ: usize = 0x78c_b810;
    pub const AUX_OBJ: usize = 0x9ae_a4d8;
    pub const AUX_BUF: usize = 0x9ae_a500;
    pub const AUX_USE_XMEM_FLAGS: usize = 0x9ae_a508;
    pub const AUX_COUNT: usize = 0x9ae_a50c;
    pub const AUX_SIZE: usize = 0x9ae_a510;
    pub const SECONDARY_ALLOC: usize = 0xabc_e1c0;
}

/// Live or test-fixture addresses of all title globals, rodata constants, and IAT slots.
#[derive(Debug, Clone, Copy)]
pub struct Addresses {
    pub device: usize,
    pub region_default_vtable: usize,
    pub pso_iid: usize,
    pub ctx_slot_vtable: usize,
    pub frame_slots: usize,
    pub bvh_builder: usize,
    pub region_initialized: usize,
    pub region_vtable_slot: usize,
    pub region_flags: usize,
    pub ring_resource: usize,
    pub region_field_75df120: usize,
    pub ring_res_a: usize,
    pub ring_res_b: usize,
    pub region_zero_b_start: usize,
    pub ring_base: usize,
    pub ring_page_table: usize,
    pub ring_page_count: usize,
    pub ring_page_size: usize,
    pub ring_total_size: usize,
    pub ring_free_sentinel: usize,
    pub ring_free_head: usize,
    pub ring_sentinel_words: usize,
    pub frame_sync_state: usize,
    pub frame_sync_flag: usize,
    pub frame_sync_val: usize,
    pub scratch_pool_base: usize,
    pub scratch_pool_ptr: usize,
    pub scratch_pool_obj: usize,
    pub aux_obj: usize,
    pub aux_buf: usize,
    pub aux_use_xmem_flags: usize,
    pub aux_count: usize,
    pub aux_size: usize,
    pub secondary_alloc: usize,
    pub iat_bvh_copy_accel_struct: usize,
    pub iat_bvh_get_prebuild_info: usize,
    pub iat_bvh_set_64bit_morton: usize,
}

impl Addresses {
    pub const fn from_image(base: usize) -> Self {
        Self {
            device: base + title_rva::DEVICE,
            region_default_vtable: base + title_rva::REGION_DEFAULT_VTABLE,
            pso_iid: base + title_rva::PSO_IID_61E06B8,
            ctx_slot_vtable: base + title_rva::CTX_SLOT_VTABLE,
            frame_slots: base + title_rva::FRAME_SLOTS,
            bvh_builder: base + title_rva::BVH_BUILDER,
            region_initialized: base + title_rva::REGION_INITIALIZED,
            region_vtable_slot: base + title_rva::REGION_VTABLE_SLOT,
            region_flags: base + title_rva::REGION_FLAGS,
            ring_resource: base + title_rva::RING_RESOURCE,
            region_field_75df120: base + title_rva::REGION_FIELD_75DF120,
            ring_res_a: base + title_rva::RING_RES_A,
            ring_res_b: base + title_rva::RING_RES_B,
            region_zero_b_start: base + title_rva::REGION_ZERO_B_START,
            ring_base: base + title_rva::RING_BASE,
            ring_page_table: base + title_rva::RING_PAGE_TABLE,
            ring_page_count: base + title_rva::RING_PAGE_COUNT,
            ring_page_size: base + title_rva::RING_PAGE_SIZE,
            ring_total_size: base + title_rva::RING_TOTAL_SIZE,
            ring_free_sentinel: base + title_rva::RING_FREE_SENTINEL,
            ring_free_head: base + title_rva::RING_FREE_HEAD,
            ring_sentinel_words: base + title_rva::RING_SENTINEL_WORDS,
            frame_sync_state: base + title_rva::FRAME_SYNC_STATE,
            frame_sync_flag: base + title_rva::FRAME_SYNC_FLAG,
            frame_sync_val: base + title_rva::FRAME_SYNC_VAL,
            scratch_pool_base: base + title_rva::SCRATCH_POOL_BASE,
            scratch_pool_ptr: base + title_rva::SCRATCH_POOL_PTR,
            scratch_pool_obj: base + title_rva::SCRATCH_POOL_OBJ,
            aux_obj: base + title_rva::AUX_OBJ,
            aux_buf: base + title_rva::AUX_BUF,
            aux_use_xmem_flags: base + title_rva::AUX_USE_XMEM_FLAGS,
            aux_count: base + title_rva::AUX_COUNT,
            aux_size: base + title_rva::AUX_SIZE,
            secondary_alloc: base + title_rva::SECONDARY_ALLOC,
            iat_bvh_copy_accel_struct: base + title_rva::IAT_BVH_COPY_ACCEL_STRUCT,
            iat_bvh_get_prebuild_info: base + title_rva::IAT_BVH_GET_PREBUILD_INFO,
            iat_bvh_set_64bit_morton: base + title_rva::IAT_BVH_SET_64BIT_MORTON,
        }
    }
}

pub type ReleaseObjectFn = unsafe extern "system" fn(*mut c_void) -> u32;
pub type ResourceBarrierFn = unsafe extern "system" fn(*mut c_void, u32, *const c_void);
pub type GetResourceAllocationInfoFn =
    unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, *const c_void) -> *mut c_void;
pub type CreatePipelineStateX218Fn =
    unsafe extern "system" fn(*mut c_void, *const c_void, *const c_void, *mut *mut c_void) -> i32;
pub type WaitFrameEventXFn =
    unsafe extern "system" fn(*mut c_void, u32, u32, *const c_void, u32, *mut u64) -> i32;

/// Host D3D12 COM bridge callbacks used by Step 5 Batch 3 native entries.
#[derive(Clone, Copy)]
pub struct Step5B3Bridge {
    pub release_object: ReleaseObjectFn,
    pub resource_barrier: ResourceBarrierFn,
    pub get_resource_allocation_info: GetResourceAllocationInfoFn,
    pub create_pipeline_state_x_218: CreatePipelineStateX218Fn,
    pub wait_frame_event_x: WaitFrameEventXFn,
}

unsafe fn vtable_method<T: Copy>(object: *mut c_void, byte_offset: usize) -> T {
    unsafe {
        let vtable = *(object as *const *const u8);
        let entry = vtable.add(byte_offset) as *const T;
        entry.read()
    }
}

unsafe extern "system" fn direct_release_object(object: *mut c_void) -> u32 {
    if object.is_null() {
        return 0;
    }
    unsafe { vtable_method::<ReleaseObjectFn>(object, object_slot::RELEASE)(object) }
}

unsafe extern "system" fn direct_resource_barrier(list: *mut c_void, count: u32, barriers: *const c_void) {
    if list.is_null() {
        return;
    }
    unsafe { vtable_method::<ResourceBarrierFn>(list, list_slot::RESOURCE_BARRIER)(list, count, barriers) }
}

unsafe extern "system" fn direct_get_resource_allocation_info(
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
        vtable_method::<GetResourceAllocationInfoFn>(device, device_slot::GET_RESOURCE_ALLOCATION_INFO)(
            out,
            device,
            visible_mask,
            count,
            descs,
        )
    }
}

unsafe extern "system" fn direct_create_pipeline_state_x_218(
    device: *mut c_void,
    desc: *const c_void,
    iid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if device.is_null() {
        return 0x8000_4003_u32 as i32;
    }
    unsafe {
        vtable_method::<CreatePipelineStateX218Fn>(device, device_slot::CREATE_PIPELINE_STATE_X_218)(
            device, desc, iid, out,
        )
    }
}

unsafe extern "system" fn direct_wait_frame_event_x(
    device: *mut c_void,
    kind: u32,
    timeout_ms: u32,
    list: *const c_void,
    flags: u32,
    token: *mut u64,
) -> i32 {
    if device.is_null() {
        return 0x8000_4003_u32 as i32;
    }
    unsafe {
        vtable_method::<WaitFrameEventXFn>(device, device_slot::WAIT_FRAME_EVENT_X)(
            device, kind, timeout_ms, list, flags, token,
        )
    }
}

impl Step5B3Bridge {
    /// Direct vtable-slot bridge usable when the caller does not supply a custom `sga_bridge` table.
    pub const fn vtable_direct() -> Self {
        Self {
            release_object: direct_release_object,
            resource_barrier: direct_resource_barrier,
            get_resource_allocation_info: direct_get_resource_allocation_info,
            create_pipeline_state_x_218: direct_create_pipeline_state_x_218,
            wait_frame_event_x: direct_wait_frame_event_x,
        }
    }
}

pub type VoidFn = unsafe extern "win64" fn();
pub type PtrFn = unsafe extern "win64" fn(u64);
pub type PtrRetU64Fn = unsafe extern "win64" fn(u64) -> u64;
pub type PtrRetU32Fn = unsafe extern "win64" fn(u64) -> u32;
pub type PtrRetU8Fn = unsafe extern "win64" fn(u64) -> u8;
pub type RetU8Fn = unsafe extern "win64" fn() -> u8;
pub type RetU64Fn = unsafe extern "win64" fn() -> u64;
pub type CheckHresultFn = unsafe extern "win64" fn(i32) -> i32;
pub type XMemVirtualAllocFn = unsafe extern "win64" fn(u64, u64, u32, u32, u32) -> u64;
pub type XMemMapPhysPagesFn = unsafe extern "win64" fn(u64, u32, *const u64) -> u64;
pub type XMemAllocFn = unsafe extern "win64" fn(u64, u64) -> u64;
pub type XMemFreeFn = unsafe extern "win64" fn(u64, u64);
pub type XgCreateComputerFn = unsafe extern "win64" fn(*const u8, *mut u64) -> i32;
pub type XgGetLayoutFn = unsafe extern "win64" fn(*mut c_void, *mut u8) -> i32;
pub type RingReleaseFn = unsafe extern "win64" fn(u64, u64);
pub type RingTakeFn = unsafe extern "win64" fn(u64, u32, u32) -> u64;
pub type RingNodeReleaseFn = unsafe extern "win64" fn(u64, u32);
pub type RingRefillPageFn = unsafe extern "win64" fn(u64, *mut u64, *mut u64) -> u64;
pub type Fnv1aHash8Fn = unsafe extern "win64" fn(*const u64) -> u64;
pub type BvhCopyFn = unsafe extern "win64" fn(u64, u64, u64, u64, u32);
pub type BvhPrebuildFn = unsafe extern "win64" fn(u64, *const u32, *const c_void, *mut u64);
pub type BvhSetMortonFn = unsafe extern "win64" fn(u64, u8);
pub type BvhWaitStateFn = unsafe extern "win64" fn(u64, u32, u8);
pub type BuildXgDescFn = unsafe extern "win64" fn(*mut u8, u64, u64, u8);
pub type TexMipDimFn = unsafe extern "win64" fn(u32, u32, u32) -> u32;
pub type TexMipPitchFn = unsafe extern "win64" fn(u64, u32) -> u32;
pub type TexMipDepthFn = unsafe extern "win64" fn(u32, u8, u32) -> u32;
pub type TexFmtBitsFn = unsafe extern "win64" fn(u8) -> u32;

/// Title helper function pointers resolved from the mapped image (or mocked in unit tests).
#[derive(Clone, Copy)]
pub struct Step5B3Title {
    pub xmem_virtual_alloc: XMemVirtualAllocFn,
    pub xmem_map_physical_pages: XMemMapPhysPagesFn,
    pub xmem_alloc: XMemAllocFn,
    pub xmem_free: XMemFreeFn,
    pub xg_create_texture_computer: XgCreateComputerFn,
    pub init_scratch_pool_alloc: PtrFn,
    pub init_scratch_pool_obj: PtrFn,
    pub ring_shutdown: VoidFn,
    pub region_teardown: PtrFn,
    pub aux_cleanup_a: PtrFn,
    pub aux_cleanup_b: PtrFn,
    pub aux_destroy: PtrFn,
    pub ring_release_page: RingReleaseFn,
    pub release_helper_a: PtrFn,
    pub release_helper_b: PtrFn,
    pub ring_pop_free_page: PtrRetU64Fn,
    pub ring_node_acquire: PtrRetU32Fn,
    pub ring_node_release: RingNodeReleaseFn,
    pub ring_try_bump: RingTakeFn,
    pub ring_refill_page: RingRefillPageFn,
    pub ring_retire_page: RingReleaseFn,
    pub aux_mode_check: RetU8Fn,
    pub aux_prepare: PtrRetU8Fn,
    pub aux_create: RetU64Fn,
    pub aux_finalize: PtrRetU8Fn,
    pub frame_sync_notify: PtrFn,
    pub fnv1a_hash8: Fnv1aHash8Fn,
    pub check_hresult: CheckHresultFn,
    pub alloc_page_table: PtrRetU64Fn,
    pub ctx_free: PtrFn,
    pub ctx_release_array: PtrFn,
    pub open_gfx_list: PtrFn,
    pub open_cmp_list: PtrFn,
    pub cmp_bvh_need_sync: PtrRetU8Fn,
    pub cmp_bvh_post_sync: PtrFn,
    pub gfx_bvh_need_sync: PtrRetU8Fn,
    pub gfx_bvh_post_sync: PtrFn,
    pub bvh_wait_state: BvhWaitStateFn,
    pub build_xg_desc: BuildXgDescFn,
    pub tex_mip_width: TexMipDimFn,
    pub tex_mip_row_pitch: TexMipPitchFn,
    pub tex_mip_height: TexMipDimFn,
    pub tex_mip_depth: TexMipDepthFn,
    pub tex_fmt_bits: TexFmtBitsFn,
    /// Optional direct overrides for the 3 `XboxBvhBuilder.dll` IAT calls and `XGTextureAddressComputer`
    /// vtable slot `+0x10`. When `None` (live production), the runtime dereferences the live IAT/vtable.
    pub bvh_copy_accel_struct: Option<BvhCopyFn>,
    pub bvh_get_prebuild_info: Option<BvhPrebuildFn>,
    pub bvh_set_64bit_morton: Option<BvhSetMortonFn>,
    pub xg_get_resource_layout: Option<XgGetLayoutFn>,
    pub trap: fn(),
}

impl Step5B3Title {
    /// # Safety
    /// `base` must be the mapped retail title image containing the verified helpers.
    pub unsafe fn from_image(base: usize) -> Self {
        unsafe {
            Self {
                xmem_virtual_alloc: std::mem::transmute::<usize, XMemVirtualAllocFn>(
                    base + title_rva::XMEM_VIRTUAL_ALLOC,
                ),
                xmem_map_physical_pages: std::mem::transmute::<usize, XMemMapPhysPagesFn>(
                    base + title_rva::XMEM_MAP_PHYSICAL_PAGES,
                ),
                xmem_alloc: std::mem::transmute::<usize, XMemAllocFn>(base + title_rva::XMEM_ALLOC),
                xmem_free: std::mem::transmute::<usize, XMemFreeFn>(base + title_rva::XMEM_FREE),
                xg_create_texture_computer: std::mem::transmute::<usize, XgCreateComputerFn>(
                    base + title_rva::XG_CREATE_TEXTURE_COMPUTER,
                ),
                init_scratch_pool_alloc: std::mem::transmute::<usize, PtrFn>(
                    base + title_rva::INIT_SCRATCH_POOL_ALLOC,
                ),
                init_scratch_pool_obj: std::mem::transmute::<usize, PtrFn>(
                    base + title_rva::INIT_SCRATCH_POOL_OBJ,
                ),
                ring_shutdown: std::mem::transmute::<usize, VoidFn>(base + title_rva::RING_SHUTDOWN),
                region_teardown: std::mem::transmute::<usize, PtrFn>(base + title_rva::REGION_TEARDOWN),
                aux_cleanup_a: std::mem::transmute::<usize, PtrFn>(base + title_rva::AUX_CLEANUP_A),
                aux_cleanup_b: std::mem::transmute::<usize, PtrFn>(base + title_rva::AUX_CLEANUP_B),
                aux_destroy: std::mem::transmute::<usize, PtrFn>(base + title_rva::AUX_DESTROY),
                ring_release_page: std::mem::transmute::<usize, RingReleaseFn>(
                    base + title_rva::RING_RELEASE_PAGE,
                ),
                release_helper_a: std::mem::transmute::<usize, PtrFn>(base + title_rva::RELEASE_HELPER_A),
                release_helper_b: std::mem::transmute::<usize, PtrFn>(base + title_rva::RELEASE_HELPER_B),
                ring_pop_free_page: std::mem::transmute::<usize, PtrRetU64Fn>(
                    base + title_rva::RING_POP_FREE_PAGE,
                ),
                ring_node_acquire: std::mem::transmute::<usize, PtrRetU32Fn>(
                    base + title_rva::RING_NODE_ACQUIRE,
                ),
                ring_node_release: std::mem::transmute::<usize, RingNodeReleaseFn>(
                    base + title_rva::RING_NODE_RELEASE,
                ),
                ring_try_bump: std::mem::transmute::<usize, RingTakeFn>(base + title_rva::RING_TRY_BUMP),
                ring_refill_page: std::mem::transmute::<usize, RingRefillPageFn>(
                    base + title_rva::RING_REFILL_PAGE,
                ),
                ring_retire_page: std::mem::transmute::<usize, RingReleaseFn>(
                    base + title_rva::RING_RETIRE_PAGE,
                ),
                aux_mode_check: std::mem::transmute::<usize, RetU8Fn>(base + title_rva::AUX_MODE_CHECK),
                aux_prepare: std::mem::transmute::<usize, PtrRetU8Fn>(base + title_rva::AUX_PREPARE),
                aux_create: std::mem::transmute::<usize, RetU64Fn>(base + title_rva::AUX_CREATE),
                aux_finalize: std::mem::transmute::<usize, PtrRetU8Fn>(base + title_rva::AUX_FINALIZE),
                frame_sync_notify: std::mem::transmute::<usize, PtrFn>(base + title_rva::FRAME_SYNC_NOTIFY),
                fnv1a_hash8: std::mem::transmute::<usize, Fnv1aHash8Fn>(base + title_rva::FNV1A_HASH8),
                check_hresult: std::mem::transmute::<usize, CheckHresultFn>(
                    base + title_rva::CHECK_HRESULT,
                ),
                alloc_page_table: std::mem::transmute::<usize, PtrRetU64Fn>(
                    base + title_rva::ALLOC_PAGE_TABLE,
                ),
                ctx_free: std::mem::transmute::<usize, PtrFn>(base + title_rva::CTX_FREE),
                ctx_release_array: std::mem::transmute::<usize, PtrFn>(base + title_rva::CTX_RELEASE_ARRAY),
                open_gfx_list: std::mem::transmute::<usize, PtrFn>(base + title_rva::OPEN_GFX_LIST),
                open_cmp_list: std::mem::transmute::<usize, PtrFn>(base + title_rva::OPEN_CMP_LIST),
                cmp_bvh_need_sync: std::mem::transmute::<usize, PtrRetU8Fn>(
                    base + title_rva::CMP_BVH_NEED_SYNC,
                ),
                cmp_bvh_post_sync: std::mem::transmute::<usize, PtrFn>(base + title_rva::CMP_BVH_POST_SYNC),
                gfx_bvh_need_sync: std::mem::transmute::<usize, PtrRetU8Fn>(
                    base + title_rva::GFX_BVH_NEED_SYNC,
                ),
                gfx_bvh_post_sync: std::mem::transmute::<usize, PtrFn>(base + title_rva::GFX_BVH_POST_SYNC),
                bvh_wait_state: std::mem::transmute::<usize, BvhWaitStateFn>(
                    base + title_rva::BVH_WAIT_STATE,
                ),
                build_xg_desc: std::mem::transmute::<usize, BuildXgDescFn>(
                    base + title_rva::BUILD_XG_DESC,
                ),
                tex_mip_width: std::mem::transmute::<usize, TexMipDimFn>(base + title_rva::TEX_MIP_WIDTH),
                tex_mip_row_pitch: std::mem::transmute::<usize, TexMipPitchFn>(
                    base + title_rva::TEX_MIP_ROW_PITCH,
                ),
                tex_mip_height: std::mem::transmute::<usize, TexMipDimFn>(base + title_rva::TEX_MIP_HEIGHT),
                tex_mip_depth: std::mem::transmute::<usize, TexMipDepthFn>(
                    base + title_rva::TEX_MIP_DEPTH,
                ),
                tex_fmt_bits: std::mem::transmute::<usize, TexFmtBitsFn>(base + title_rva::TEX_FMT_BITS),
                bvh_copy_accel_struct: None,
                bvh_get_prebuild_info: None,
                bvh_set_64bit_morton: None,
                xg_get_resource_layout: None,
                trap: breakpoint,
            }
        }
    }
}

/// Discriminator for the 22 Step 5 Batch 3 targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Step5B3Kind {
    XmemMapSinglePage,
    XmemAllocGpuVaRegion,
    InitSgaScratchPool20mb,
    RingAndRegionShutdownReset,
    SgaAuxHeapShutdown,
    RingCheckAndReleasePtr,
    XmemAllocPrimaryAndOptSecondary,
    RingBufferReleaseResources,
    CmpRingAcquirePage,
    GfxRingAllocSlow,
    GfxRingAcquirePage,
    SgaAuxHeapInit,
    FrameWaitEventSync,
    PipelineLibraryLoad218,
    BvhGetPrebuildInfo,
    BufferGetAllocInfo,
    RingPageTableInit,
    GfxCtxTeardownReset,
    CmpCtxTeardownReset,
    CmpBvhCopyBatchUavBarrier,
    GfxBvhCopyBatchUavBarrier,
    TexInitXgLayout,
}

impl Step5B3Kind {
    /// None of the 22 Step 5 Batch 3 functions read title TLS (`gs:[0x58]`).
    pub const fn needs_title_tls(self) -> bool {
        false
    }
}

/// A Step 5 Batch 3 target excluded because a host boot hook or patch already owns the RVA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkippedHostOwned {
    pub rva: usize,
    pub size: usize,
    pub owner: &'static str,
    pub why: &'static str,
}

pub static SKIPPED_HOST_OWNED: [SkippedHostOwned; 6] = [
    SkippedHostOwned {
        rva: title_rva::SKIPPED_REGION_SIZES_HOST_OWNED,
        size: 267,
        owner: "apps/larp/src/poolfix.rs & crates/larp-game/src/hooks.rs",
        why: "boot-hooked Hook 1 expanding R3/R4 descriptor slab sizes by +4 MiB; never double-detour",
    },
    SkippedHostOwned {
        rva: title_rva::SKIPPED_XMEM_ALLOC_PHYS_PAGES_64K_HOST_OWNED,
        size: 65,
        owner: "apps/larp/src/hooks.rs::capacities",
        why: "alias_page_table_uses[3] patches 0x5eb278d (+0xd inside the 24 B prologue) to the enlarged near_data alias table",
    },
    SkippedHostOwned {
        rva: title_rva::SKIPPED_GFX_RING_UPLOAD_BIND_CBV_HOST_OWNED,
        size: 108,
        owner: "apps/larp/src/constant_uploads.rs::align",
        why: "constant_alignments[2] patches 0x378dd (+0x1d) from 0x10 to 0x100 for PC 256 B CBV alignment",
    },
    SkippedHostOwned {
        rva: title_rva::SKIPPED_CMP_RING_UPLOAD_BIND_CBV_HOST_OWNED,
        size: 108,
        owner: "apps/larp/src/constant_uploads.rs::align",
        why: "constant_alignments[3] patches 0x4c11d (+0x1d) from 0x10 to 0x100 for PC 256 B CBV alignment",
    },
    SkippedHostOwned {
        rva: title_rva::SKIPPED_GFX_RING_CALLBACK_BIND_CBV_HOST_OWNED,
        size: 124,
        owner: "apps/larp/src/constant_uploads.rs::align",
        why: "constant_alignments[4] patches 0x248d6ed (+0x1d) from 0x10 to 0x100 for PC 256 B CBV alignment",
    },
    SkippedHostOwned {
        rva: title_rva::SKIPPED_CMP_RING_CALLBACK_BIND_CBV_HOST_OWNED,
        size: 124,
        owner: "apps/larp/src/constant_uploads.rs::align",
        why: "constant_alignments[5] patches 0x248d79d (+0x1d) from 0x10 to 0x100 for PC 256 B CBV alignment",
    },
];

/// Metadata for one verified Step 5 Batch 3 detour target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step5B3Target {
    pub baked: Baked,
    pub kind: Step5B3Kind,
    pub size: usize,
    pub verify_len: usize,
    pub fallback_len: Option<usize>,
}

impl Step5B3Target {
    pub fn verify_prologue(&self) -> &[u8] {
        &self.baked.prologue[..self.verify_len]
    }
}

pub const TARGET_COUNT: usize = 22;

pub static NATIVE_TARGETS: [Step5B3Target; TARGET_COUNT] = [
    Step5B3Target {
        baked: Baked {
            rva: title_rva::XMEM_MAP_SINGLE_PAGE,
            export: "nvi_sga_xmem_map_single_page_2474660",
            prologue: [
                0x48, 0x83, 0xec, 0x28, 0x4c, 0x8d, 0x44, 0x24, 0x20, 0x49, 0x89, 0x10,
                0xba, 0x01, 0x00, 0x00, 0x00, 0xe8, 0x6a, 0xb6, 0xac, 0x03, 0x48, 0x85,
            ],
        },
        kind: Step5B3Kind::XmemMapSinglePage,
        size: 35,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B3Target {
        baked: Baked {
            rva: title_rva::XMEM_ALLOC_GPU_VA_REGION,
            export: "nvi_sga_xmem_alloc_gpu_va_region_5eb1fa0",
            prologue: [
                0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xca, 0x41, 0xb9, 0x23, 0x00, 0x00,
                0x00, 0x31, 0xc9, 0x41, 0xb8, 0x00, 0x20, 0x40, 0x20, 0xc7, 0x44, 0x24,
            ],
        },
        kind: Step5B3Kind::XmemAllocGpuVaRegion,
        size: 47,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B3Target {
        baked: Baked {
            rva: title_rva::INIT_SGA_SCRATCH_POOL_20MB,
            export: "nvi_sga_init_sga_scratch_pool_20mb_5ba6c10",
            prologue: [
                0x56, 0x48, 0x83, 0xec, 0x30, 0xba, 0x00, 0x00, 0x40, 0x01, 0x41, 0xb9,
                0x81, 0x01, 0x00, 0x00, 0x31, 0xc9, 0x41, 0xb8, 0x00, 0x30, 0x40, 0x20,
            ],
        },
        kind: Step5B3Kind::InitSgaScratchPool20mb,
        size: 95,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B3Target {
        baked: Baked {
            rva: title_rva::RING_AND_REGION_SHUTDOWN_RESET,
            export: "nvi_sga_ring_and_region_shutdown_reset_2481c30",
            prologue: [
                0x48, 0x83, 0xec, 0x28, 0xe8, 0x57, 0x14, 0xff, 0xff, 0x48, 0x8d, 0x0d,
                0xa8, 0xd4, 0x15, 0x05, 0xc6, 0x05, 0x99, 0xd4, 0x15, 0x05, 0x00, 0xe8,
            ],
        },
        kind: Step5B3Kind::RingAndRegionShutdownReset,
        size: 102,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B3Target {
        baked: Baked {
            rva: title_rva::SGA_AUX_HEAP_SHUTDOWN,
            export: "nvi_sga_sga_aux_heap_shutdown_43ae950",
            prologue: [
                0x56, 0x48, 0x83, 0xec, 0x20, 0x80, 0xb9, 0xc8, 0x04, 0x00, 0x00, 0x01,
                0x75, 0x1e, 0x48, 0x8b, 0x81, 0x88, 0x04, 0x00, 0x00, 0x48, 0x89, 0xce,
            ],
        },
        kind: Step5B3Kind::SgaAuxHeapShutdown,
        size: 103,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B3Target {
        baked: Baked {
            rva: title_rva::RING_CHECK_AND_RELEASE_PTR,
            export: "nvi_sga_ring_check_and_release_ptr_2472e80",
            prologue: [
                0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce, 0x48, 0x2b, 0x35,
                0x28, 0xc3, 0x16, 0x05, 0x48, 0x8b, 0x3d, 0x39, 0xc3, 0x16, 0x05, 0x48,
            ],
        },
        kind: Step5B3Kind::RingCheckAndReleasePtr,
        size: 105,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B3Target {
        baked: Baked {
            rva: title_rva::XMEM_ALLOC_PRIMARY_AND_OPT_SECONDARY,
            export: "nvi_sga_xmem_alloc_primary_and_opt_secondary_1d6e620",
            prologue: [
                0x56, 0x53, 0x48, 0x83, 0xec, 0x28, 0x4c, 0x89, 0xc6, 0x89, 0xd3, 0x48,
                0x89, 0xca, 0x41, 0xb9, 0x81, 0x01, 0x00, 0x00, 0x31, 0xc9, 0x41, 0xb8,
            ],
        },
        kind: Step5B3Kind::XmemAllocPrimaryAndOptSecondary,
        size: 121,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B3Target {
        baked: Baked {
            rva: title_rva::RING_BUFFER_RELEASE_RESOURCES,
            export: "nvi_sga_ring_buffer_release_resources_24731c0",
            prologue: [
                0x56, 0x48, 0x83, 0xec, 0x20, 0x0f, 0xb7, 0x35, 0x2a, 0xbf, 0x16, 0x05,
                0x89, 0xf0, 0x83, 0xe0, 0xfb, 0x66, 0x89, 0x05, 0x1e, 0xbf, 0x16, 0x05,
            ],
        },
        kind: Step5B3Kind::RingBufferReleaseResources,
        size: 125,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B3Target {
        baked: Baked {
            rva: title_rva::CMP_RING_ACQUIRE_PAGE,
            export: "nvi_sga_cmp_ring_acquire_page_50b8970",
            prologue: [
                0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48,
                0x8b, 0x59, 0x08, 0x48, 0x81, 0xc1, 0x00, 0xdd, 0xfe, 0xff, 0x4c, 0x89,
            ],
        },
        kind: Step5B3Kind::CmpRingAcquirePage,
        size: 146,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B3Target {
        baked: Baked {
            rva: title_rva::GFX_RING_ALLOC_SLOW,
            export: "nvi_sga_gfx_ring_alloc_slow_4d9f450",
            prologue: [
                0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0x48,
                0x8d, 0xb1, 0x80, 0xd8, 0xfe, 0xff, 0x49, 0x89, 0xce, 0x44, 0x89, 0xc7,
            ],
        },
        kind: Step5B3Kind::GfxRingAllocSlow,
        size: 147,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B3Target {
        baked: Baked {
            rva: title_rva::GFX_RING_ACQUIRE_PAGE,
            export: "nvi_sga_gfx_ring_acquire_page_4e9b480",
            prologue: [
                0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48,
                0x8b, 0x59, 0x08, 0x48, 0x81, 0xc1, 0x80, 0xd8, 0xfe, 0xff, 0x4c, 0x89,
            ],
        },
        kind: Step5B3Kind::GfxRingAcquirePage,
        size: 149,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B3Target {
        baked: Baked {
            rva: title_rva::SGA_AUX_HEAP_INIT,
            export: "nvi_sga_sga_aux_heap_init_5b52510",
            prologue: [
                0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0xce, 0xc6, 0x81, 0xc8, 0x04,
                0x00, 0x00, 0x00, 0xe8, 0x1c, 0x2c, 0x52, 0xfa, 0x84, 0xc0, 0xb8, 0x18,
            ],
        },
        kind: Step5B3Kind::SgaAuxHeapInit,
        size: 150,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B3Target {
        baked: Baked {
            rva: title_rva::FRAME_WAIT_EVENT_SYNC,
            export: "nvi_sga_frame_wait_event_sync_24845b0",
            prologue: [
                0x48, 0x83, 0xec, 0x38, 0x83, 0xe1, 0x0f, 0x48, 0x8d, 0x15, 0xf2, 0x9e,
                0x15, 0x05, 0x48, 0x8d, 0x0c, 0xc9, 0xc1, 0xe1, 0x04, 0x8b, 0x44, 0x11,
            ],
        },
        kind: Step5B3Kind::FrameWaitEventSync,
        size: 166,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B3Target {
        baked: Baked {
            rva: title_rva::PIPELINE_LIBRARY_LOAD_218,
            export: "nvi_sga_pipeline_library_load_218_2480050",
            prologue: [
                0x56, 0x57, 0x48, 0x83, 0xec, 0x38, 0x48, 0x89, 0xcf, 0x48, 0x8d, 0x4c,
                0x24, 0x30, 0x4c, 0x89, 0xc6, 0x48, 0x89, 0x11, 0xe8, 0xa7, 0xd4, 0xa7,
            ],
        },
        kind: Step5B3Kind::PipelineLibraryLoad218,
        size: 168,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B3Target {
        baked: Baked {
            rva: title_rva::BVH_GET_PREBUILD_INFO,
            export: "nvi_sga_bvh_get_prebuild_info_56ac100",
            prologue: [
                0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x60, 0x48, 0x89, 0xcb, 0x48, 0x8b,
                0x0d, 0x97, 0x2f, 0xf3, 0x01, 0x48, 0x89, 0xd7, 0xb2, 0x01, 0x4c, 0x89,
            ],
        },
        kind: Step5B3Kind::BvhGetPrebuildInfo,
        size: 183,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B3Target {
        baked: Baked {
            rva: title_rva::BUFFER_GET_ALLOC_INFO,
            export: "nvi_sga_buffer_get_alloc_info_1a0dc40",
            prologue: [
                0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x70, 0x0f, 0xaf, 0xca, 0x48, 0x8b,
                0x9c, 0x24, 0xb0, 0x00, 0x00, 0x00, 0x48, 0x8b, 0xbc, 0x24, 0xb8, 0x00,
            ],
        },
        kind: Step5B3Kind::BufferGetAllocInfo,
        size: 213,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B3Target {
        baked: Baked {
            rva: title_rva::RING_PAGE_TABLE_INIT,
            export: "nvi_sga_ring_page_table_init_247ac20",
            prologue: [
                0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x44, 0x89, 0xc0, 0x48, 0x89,
                0x0d, 0x87, 0x45, 0x16, 0x05, 0x89, 0x15, 0x91, 0x45, 0x16, 0x05, 0x44,
            ],
        },
        kind: Step5B3Kind::RingPageTableInit,
        size: 232,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B3Target {
        baked: Baked {
            rva: title_rva::GFX_CTX_TEARDOWN_RESET,
            export: "nvi_sga_gfx_ctx_teardown_reset_2475030",
            prologue: [
                0x56, 0x48, 0x83, 0xec, 0x20, 0xc4, 0xe2, 0x7d, 0x59, 0x05, 0xca, 0xa0,
                0x16, 0x05, 0x48, 0x89, 0xce, 0x31, 0xc0, 0xc5, 0xf1, 0xef, 0xc9, 0xc5,
            ],
        },
        kind: Step5B3Kind::GfxCtxTeardownReset,
        size: 265,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B3Target {
        baked: Baked {
            rva: title_rva::CMP_CTX_TEARDOWN_RESET,
            export: "nvi_sga_cmp_ctx_teardown_reset_24753f0",
            prologue: [
                0x56, 0x48, 0x83, 0xec, 0x20, 0xc4, 0xe2, 0x7d, 0x59, 0x05, 0x0a, 0x9d,
                0x16, 0x05, 0x48, 0x89, 0xce, 0x31, 0xc0, 0xc5, 0xf1, 0xef, 0xc9, 0xc5,
            ],
        },
        kind: Step5B3Kind::CmpCtxTeardownReset,
        size: 265,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B3Target {
        baked: Baked {
            rva: title_rva::CMP_BVH_COPY_BATCH_UAV_BARRIER,
            export: "nvi_sga_cmp_bvh_copy_batch_uav_barrier_bd96a0",
            prologue: [
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
                0x48, 0x83, 0xec, 0x58, 0x45, 0x85, 0xc9, 0x0f, 0x84, 0xf4, 0x00, 0x00,
            ],
        },
        kind: Step5B3Kind::CmpBvhCopyBatchUavBarrier,
        size: 287,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B3Target {
        baked: Baked {
            rva: title_rva::GFX_BVH_COPY_BATCH_UAV_BARRIER,
            export: "nvi_sga_gfx_bvh_copy_batch_uav_barrier_24908f0",
            prologue: [
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
                0x48, 0x83, 0xec, 0x58, 0x45, 0x85, 0xc9, 0x0f, 0x84, 0xf4, 0x00, 0x00,
            ],
        },
        kind: Step5B3Kind::GfxBvhCopyBatchUavBarrier,
        size: 287,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B3Target {
        baked: Baked {
            rva: title_rva::TEX_INIT_XG_LAYOUT,
            export: "nvi_sga_tex_init_xg_layout_979c40",
            prologue: [
                0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0xb8, 0x98, 0x1b, 0x00,
                0x00, 0xe8, 0xee, 0xd4, 0xcc, 0x04, 0x48, 0x29, 0xc4, 0x48, 0x8d, 0x7c,
            ],
        },
        kind: Step5B3Kind::TexInitXgLayout,
        size: 310,
        verify_len: 24,
        fallback_len: None,
    },
];

pub fn entries() -> &'static [Step5B3Target] {
    &NATIVE_TARGETS
}

pub fn native_target(rva: usize) -> Option<&'static Step5B3Target> {
    NATIVE_TARGETS.iter().find(|t| t.baked.rva == rva)
}

pub fn site_of(rva: usize) -> Option<usize> {
    NATIVE_TARGETS.iter().position(|t| t.baked.rva == rva)
}

pub fn is_native_rva(rva: usize) -> bool {
    native_target(rva).is_some()
}

pub fn is_tls_independent_rva(rva: usize) -> bool {
    native_target(rva).is_some_and(|t| !t.kind.needs_title_tls())
}

/// Pure helper: maps the 2-bit BVH build hint extracted by `bextr eax, [rbx+0x10], 0x21a`
/// in `0x56ac100` to `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS`.
#[inline]
pub const fn bvh_prebuild_flags(mode_bits: u32) -> u32 {
    match mode_bits & 3 {
        0 => 8,
        2 => 4,
        _ => 0,
    }
}

/// Pure helper: determines whether a title texture format code uses the 4x4 block shift (`<< 2` / `>> 2`)
/// in `0x979c40` (`[0x46..0x55) | [0x5e..0x64) | [0x79..0x7d)`).
#[inline]
pub const fn tex_is_bc_format(fmt: u8) -> bool {
    fmt.wrapping_sub(0x46) < 0x0f
        || fmt.wrapping_sub(0x5e) < 0x06
        || fmt.wrapping_sub(0x79) < 0x04
}

/// Pure helper: builds the 52-byte `D3D12_RESOURCE_DESC` buffer descriptor passed to
/// `ID3D12Device::GetResourceAllocationInfo` in `0x1a0dc40`.
#[inline]
pub fn buffer_alloc_resource_desc(byte_size: u32, flags: u32) -> [u32; 14] {
    let mut desc = [0u32; 14];
    desc[0] = 1; // Dimension = D3D12_RESOURCE_DIMENSION_BUFFER
    // desc[2..4]: Alignment = 0u64
    desc[4] = byte_size; // Width low
    desc[5] = 0; // Width high
    // [0x18..0x20] = 0x0001_0001_0000_0001u64 => Height=1, DepthOrArraySize=1, MipLevels=1
    desc[6] = 1;
    desc[7] = 0x0001_0001;
    // [0x20..0x30] = vmovddup([0u32, 1u32]) => Format=0, SampleDesc={1,0}, Layout=1 (ROW_MAJOR)
    desc[8] = 0;
    desc[9] = 1;
    desc[10] = 0;
    desc[11] = 1;
    // [0x30..0x34] = (flags >> 5) & 4 (ALLOW_UNORDERED_ACCESS)
    desc[12] = (flags >> 5) & 4;
    desc
}

/// Native Step 5 Batch 3 runtime holding title helper addresses, global addresses, and host COM bridge.
pub struct Step5B3Runtime {
    pub title: Step5B3Title,
    pub at: Addresses,
    pub bridge: Step5B3Bridge,
}

static RUNTIME: RuntimeCell<Step5B3Runtime> = RuntimeCell::new();

#[inline(always)]
pub(crate) unsafe fn ring_try_bump(ctx: u64, size: u32, align: u32, ring_base_at: usize) -> u64 {
    let base = unsafe { *(ring_base_at as *const u64) };
    unsafe { crate::ring::bump_upload(ctx as *mut u8, size, align, base) as u64 }
}

impl Step5B3Runtime {
    #[inline]
    unsafe fn call_bvh_copy(&self, bvh: u64, list: u64, src: u64, dst: u64, mode: u32) {
        let f = match self.title.bvh_copy_accel_struct {
            Some(f) => f,
            None => unsafe {
                let raw = *(self.at.iat_bvh_copy_accel_struct as *const usize);
                std::mem::transmute::<usize, BvhCopyFn>(raw)
            },
        };
        unsafe { f(bvh, list, src, dst, mode) };
    }

    #[inline]
    unsafe fn call_bvh_prebuild(&self, bvh: u64, inputs: *const u32, stream: *const c_void, info: *mut u64) {
        let f = match self.title.bvh_get_prebuild_info {
            Some(f) => f,
            None => unsafe {
                let raw = *(self.at.iat_bvh_get_prebuild_info as *const usize);
                std::mem::transmute::<usize, BvhPrebuildFn>(raw)
            },
        };
        unsafe { f(bvh, inputs, stream, info) };
    }

    #[inline]
    unsafe fn call_bvh_set_morton(&self, bvh: u64, enable: u8) {
        let f = match self.title.bvh_set_64bit_morton {
            Some(f) => f,
            None => unsafe {
                let raw = *(self.at.iat_bvh_set_64bit_morton as *const usize);
                std::mem::transmute::<usize, BvhSetMortonFn>(raw)
            },
        };
        unsafe { f(bvh, enable) };
    }

    #[inline]
    unsafe fn call_xg_get_layout(&self, computer: *mut c_void, layout: *mut u8) -> i32 {
        match self.title.xg_get_resource_layout {
            Some(f) => unsafe { f(computer, layout) },
            None => unsafe { vtable_method::<XgGetLayoutFn>(computer, 0x10)(computer, layout) },
        }
    }

    /// `0x2474660`: maps 1 physical page at `addr` via `XMemMapPhysicalPages`; traps on null.
    pub unsafe fn xmem_map_single_page(&self, addr: u64, page: u64) -> u64 {
        let page_slot = page;
        let res = unsafe { (self.title.xmem_map_physical_pages)(addr, 1, &page_slot) };
        if res == 0 {
            (self.title.trap)();
        }
        res
    }

    /// `0x5eb1fa0`: reserves GPU VA region via `XMemVirtualAlloc(0, size, 0x20402000, 0x23, 0x2404)`.
    pub unsafe fn xmem_alloc_gpu_va_region(&self, size: u64) -> u64 {
        let res = unsafe { (self.title.xmem_virtual_alloc)(0, size, 0x2040_2000, 0x23, 0x2404) };
        if res == 0 {
            (self.title.trap)();
        }
        res
    }

    /// `0x5ba6c10`: allocates 20 MiB (`0x1400000`) scratch pool and initializes `0x78cb800..0x78cb810`.
    pub unsafe fn init_sga_scratch_pool_20mb(&self) {
        let mut ptr = unsafe { (self.title.xmem_virtual_alloc)(0, 0x0140_0000, 0x2040_3000, 0x181, 0x4) };
        unsafe { *(self.at.scratch_pool_base as *mut u64) = ptr };
        if ptr == 0 {
            (self.title.trap)();
            ptr = unsafe { *(self.at.scratch_pool_base as *const u64) };
        }
        unsafe { (self.title.init_scratch_pool_alloc)(ptr) };
        let obj = self.at.scratch_pool_obj as u64;
        unsafe { (self.title.init_scratch_pool_obj)(obj) };
        unsafe { *(self.at.scratch_pool_ptr as *mut u64) = obj };
    }

    /// `0x2481c30`: shuts down the ring and resets the region global block (`0x75df0e0..0x75df198`).
    pub unsafe fn ring_and_region_shutdown_reset(&self) {
        unsafe {
            (self.title.ring_shutdown)();
            #[cfg(not(test))]
            crate::ring::set_tail_arena(0, 0, 0);
            *(self.at.region_initialized as *mut u8) = 0;
            (self.title.region_teardown)(self.at.region_vtable_slot as u64);
            *(self.at.region_field_75df120 as *mut u64) = 0;
            *(self.at.region_vtable_slot as *mut u64) = self.at.region_default_vtable as u64;
            *(self.at.ring_resource as *mut u64) = 0;
            std::ptr::write_bytes(self.at.ring_res_a as *mut u8, 0, 48);
            std::ptr::write_bytes(self.at.region_zero_b_start as *mut u8, 0, 48);
        }
    }

    /// `0x43ae950`: tears down the auxiliary heap manager and frees `0x9aea500`.
    pub unsafe fn sga_aux_heap_shutdown(&self, mgr: u64) {
        unsafe {
            if *(mgr.wrapping_add(0x4c8) as *const u8) == 1 {
                (self.title.aux_cleanup_a)(*(mgr.wrapping_add(0x488) as *const u64));
                (self.title.aux_cleanup_b)(*(mgr.wrapping_add(0x490) as *const u64));
            }
            (self.title.aux_destroy)(*(self.at.aux_obj as *const u64));
            let flags = if *(self.at.aux_use_xmem_flags as *const u8) != 0 {
                0xf081_4000u64
            } else {
                0u64
            };
            let buf = *(self.at.aux_buf as *const u64);
            (self.title.xmem_free)(buf, flags);
            *(self.at.aux_buf as *mut u64) = 0;
        }
    }

    /// `0x2472e80`: checks whether `ptr` lies inside the transient ring; if so, releases its page
    /// and returns `1`, otherwise returns `0`.
    pub unsafe fn ring_check_and_release_ptr(&self, ptr: u64) -> u8 {
        unsafe {
            let offset = ptr.wrapping_sub(*(self.at.ring_base as *const u64));
            let total = *(self.at.ring_total_size as *const u64);
            if offset < total {
                let page_size = *(self.at.ring_page_size as *const u32) as u64;
                let page_idx = (offset / page_size) as u32 as u64;
                let table = *(self.at.ring_page_table as *const u64);
                let owner = *(table.wrapping_add(page_idx.wrapping_mul(0x58)).wrapping_add(0x40) as *const u64);
                let _ = *(owner.wrapping_add(0x12295) as *const u8);
                (self.title.ring_release_page)(owner, ptr);
                1
            } else {
                0
            }
        }
    }

    /// `0x1d6e620`: clears `0xabce1c0`, allocates primary region, and optionally allocates secondary.
    pub unsafe fn xmem_alloc_primary_and_opt_secondary(
        &self,
        primary_size: u64,
        alloc_secondary: u8,
        secondary_size: u64,
    ) -> u64 {
        unsafe {
            *(self.at.secondary_alloc as *mut u64) = 0;
            let primary = (self.title.xmem_virtual_alloc)(0, primary_size, 0x2040_3000, 0x181, 0x4);
            if primary == 0 {
                (self.title.trap)();
            }
            if alloc_secondary != 0 {
                let secondary = (self.title.xmem_virtual_alloc)(0, secondary_size, 0x2040_3000, 0x181, 0x4);
                *(self.at.secondary_alloc as *mut u64) = secondary;
                if secondary == 0 {
                    (self.title.trap)();
                }
            }
            primary
        }
    }

    /// `0x24731c0`: releases `0x75df128`, `0x75df130`, and COM object `0x75df108` while toggling bit 2
    /// of `0x75df0f6`.
    pub unsafe fn ring_buffer_release_resources(&self) {
        unsafe {
            let orig_flags = *(self.at.region_flags as *const u16);
            *(self.at.region_flags as *mut u16) = orig_flags & !4u16;
            let res_a = *(self.at.ring_res_a as *const u64);
            if res_a != 0 {
                (self.title.release_helper_a)(res_a);
                *(self.at.ring_res_a as *mut u64) = 0;
            }
            let res_b = *(self.at.ring_res_b as *const u64);
            if res_b != 0 {
                (self.title.release_helper_b)(res_b);
                *(self.at.ring_res_b as *mut u64) = 0;
            }
            let com_res = *(self.at.ring_resource as *const u64);
            if com_res != 0 {
                (self.bridge.release_object)(com_res as *mut c_void);
                *(self.at.ring_resource as *mut u64) = 0;
            }
            *(self.at.region_flags as *mut u16) = orig_flags | 4u16;
        }
    }

    #[inline]
    unsafe fn ring_acquire_page_common(
        &self,
        ctx: u64,
        ctx_delta: usize,
        out_base: *mut u64,
        out_avail: *mut u64,
    ) -> u64 {
        unsafe {
            let fence_obj = *(ctx.wrapping_add(8) as *const u64);
            let base_ctx = ctx.wrapping_sub(ctx_delta as u64);
            let page = (self.title.ring_pop_free_page)(base_ctx);
            if page != 0 {
                let mut node = *(page.wrapping_add(0x48) as *const u64);
                while node != 0 {
                    let obj = *(node.wrapping_add(8) as *const u64);
                    let tok = *(node.wrapping_add(0x10) as *const u32);
                    (self.title.ring_node_release)(obj, tok);
                    node = *(node as *const u64);
                }
                let page_mem = *(page.wrapping_add(0x10) as *const u64);
                crate::ring::forget_page(page_mem);
                let mut avail = *(self.at.ring_page_size as *const u32) as u64;
                *out_base = page_mem;
                let new_head = if fence_obj != 0 {
                    let hdr = page_mem.wrapping_add(avail).wrapping_sub(0x18);
                    *(hdr as *mut u64) = 0;
                    *(hdr.wrapping_add(8) as *mut u64) = fence_obj;
                    let tok = (self.title.ring_node_acquire)(fence_obj);
                    avail = avail.wrapping_sub(0x18);
                    *(hdr.wrapping_add(0x10) as *mut u32) = tok;
                    hdr
                } else {
                    0
                };
                *(page.wrapping_add(0x48) as *mut u64) = new_head;
                *out_avail = avail;
            }
            page
        }
    }

    /// `0x50b8970`: pops and prepares a fresh transient ring page for a compute context (`-0x12300`).
    pub unsafe fn cmp_ring_acquire_page(&self, ctx: u64, out_base: *mut u64, out_avail: *mut u64) -> u64 {
        unsafe { self.ring_acquire_page_common(ctx, 0x12300, out_base, out_avail) }
    }

    /// `0x4d9f450`: GFX transient ring slow-path allocator (try bump, else refill page, retry, retire old).
    #[inline(always)]
    pub unsafe fn gfx_ring_alloc_slow(&self, ctx: u64, size: u32, align: u32) -> u64 {
        let fast = unsafe { ring_try_bump(ctx, size, align, self.at.ring_base) };
        if fast != 0 {
            return fast;
        }
        unsafe { self.gfx_ring_refill_and_bump(ctx, size, align) }
    }

    #[cold]
    #[inline(never)]
    unsafe fn gfx_ring_refill_and_bump(&self, ctx: u64, size: u32, align: u32) -> u64 {
        unsafe {
            let base = *(self.at.ring_base as *const u64);
            crate::ring::refill_upload(ctx as *mut u8, size, align, base, 0x12780,
                self.title.ring_refill_page, self.title.ring_retire_page) as u64
        }
    }

    /// `0x4e9b480`: pops and prepares a fresh transient ring page for a graphics context (`-0x12780`).
    pub unsafe fn gfx_ring_acquire_page(&self, ctx: u64, out_base: *mut u64, out_avail: *mut u64) -> u64 {
        unsafe { self.ring_acquire_page_common(ctx, 0x12780, out_base, out_avail) }
    }

    /// `0x5b52510`: initializes the auxiliary heap globals, buffer, and manager object.
    pub unsafe fn sga_aux_heap_init(&self, mgr: u64) -> u8 {
        unsafe {
            *(mgr.wrapping_add(0x4c8) as *mut u8) = 0;
            let is_small = (self.title.aux_mode_check)() != 0;
            let count = if is_small { 0x18u32 } else { 0x1eu32 };
            let size = if is_small { 0x00a0_0000u32 } else { 0x01e0_0000u32 };
            *(self.at.aux_count as *mut u32) = count;
            *(self.at.aux_size as *mut u32) = size;
            if (self.title.aux_prepare)(mgr) != 0 {
                let flags = if *(self.at.aux_use_xmem_flags as *const u8) != 0 {
                    0xf081_4000u64
                } else {
                    0u64
                };
                let alloc_bytes = *(self.at.aux_size as *const u32) as u64;
                let buf = (self.title.xmem_alloc)(alloc_bytes, flags);
                *(self.at.aux_buf as *mut u64) = buf;
                let obj = (self.title.aux_create)();
                *(self.at.aux_obj as *mut u64) = obj;
                let ok = (self.title.aux_finalize)(mgr);
                *(mgr.wrapping_add(0x4c8) as *mut u8) = ok;
                return ok & 1;
            }
            *(mgr.wrapping_add(0x4c8) as *const u8) & 1
        }
    }

    /// `0x24845b0`: updates frame-event sync state from slot `idx & 0xf` and waits via `device:0x280`.
    pub unsafe fn frame_wait_event_sync(&self, idx: u32) -> u64 {
        unsafe {
            let slot_off = ((idx & 0xf) as usize) * 0x90;
            let entry = self.at.frame_slots + slot_off;
            let val = *(entry.wrapping_add(0x1c) as *const u32);
            let kind = *(entry.wrapping_add(0x20) as *const u8);
            let is_two = u8::from(kind == 2);
            let cur_flag = *(self.at.frame_sync_flag as *const u8);
            let need_update = cur_flag != is_two
                || (kind == 2 && *(self.at.frame_sync_val as *const u32) != val);
            let should_wait = if need_update {
                *(self.at.frame_sync_flag as *mut u8) = is_two;
                *(self.at.frame_sync_val as *mut u32) = val;
                (self.title.frame_sync_notify)(self.at.frame_sync_state as u64);
                (*(self.at.frame_sync_flag as *const u8) & 1) != 0
            } else {
                kind == 2
            };
            if !should_wait {
                return 0;
            }
            let device = *(self.at.device as *const u64) as *mut c_void;
            let mut token: u64 = 0;
            let hr = (self.bridge.wait_frame_event_x)(
                device,
                0,
                u32::MAX,
                std::ptr::null(),
                0,
                &mut token,
            );
            if hr < 0 {
                (self.title.trap)();
            }
            token
        }
    }

    /// `0x2480050`: looks up `key` in the MSVC hash map at `lib+0x128..0x158`, stores `payload`,
    /// and invokes `device:0x218` with IID `0x61e06b8`.
    pub unsafe fn pipeline_library_load_218(&self, lib: u64, key: u64, payload: u64) -> u64 {
        unsafe {
            let key_slot = key;
            let hash = (self.title.fnv1a_hash8)(&key_slot);
            let mask = *(lib.wrapping_add(0x150) as *const u64);
            let bucket = hash & mask;
            let buckets = *(lib.wrapping_add(0x138) as *const u64);
            let end_node = *(lib.wrapping_add(0x128) as *const u64);
            let mut node = *(buckets.wrapping_add(bucket << 4).wrapping_add(8) as *const u64);
            if node == end_node {
                return 0;
            }
            if *(node.wrapping_add(0x10) as *const u64) != key_slot {
                let last_node = *(buckets.wrapping_add(bucket << 4) as *const u64);
                loop {
                    if node == last_node {
                        return 0;
                    }
                    node = *(node.wrapping_add(8) as *const u64);
                    if *(node.wrapping_add(0x10) as *const u64) == key_slot {
                        break;
                    }
                }
            }
            if node == end_node {
                return 0;
            }
            *(node.wrapping_add(0x18) as *mut u64) = payload;
            let desc_ptr = node.wrapping_add(0x18) as *const c_void;
            let device = *(self.at.device as *const u64) as *mut c_void;
            let mut out_pso: *mut c_void = std::ptr::null_mut();
            let hr = (self.bridge.create_pipeline_state_x_218)(
                device,
                desc_ptr,
                self.at.pso_iid as *const c_void,
                &mut out_pso,
            );
            (self.title.check_hresult)(hr);
            if hr < 0 { 0 } else { out_pso as u64 }
        }
    }

    /// `0x56ac100`: queries `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo`
    /// bracketed by `Set64BitMortonCodes(true)` / `Set64BitMortonCodes(false)`.
    pub unsafe fn bvh_get_prebuild_info(
        &self,
        desc_obj: u64,
        out_result_bytes: *mut u64,
        out_scratch_bytes: *mut u64,
    ) {
        unsafe {
            let bvh = *(self.at.bvh_builder as *const u64);
            self.call_bvh_set_morton(bvh, 1);
            let word = *(desc_obj.wrapping_add(0x10) as *const u32);
            let mode_bits = (word >> 26) & 3;
            let count = word & 0x03ff_ffff;
            let flags = bvh_prebuild_flags(mode_bits);
            let inputs: [u32; 6] = [0, flags, count, 0, 0, 0];
            let mut prebuild_info = [0u64; 3];
            let bvh = *(self.at.bvh_builder as *const u64);
            self.call_bvh_prebuild(bvh, inputs.as_ptr(), std::ptr::null(), prebuild_info.as_mut_ptr());
            *out_result_bytes = prebuild_info[0];
            *out_scratch_bytes = prebuild_info[1];
            let bvh = *(self.at.bvh_builder as *const u64);
            self.call_bvh_set_morton(bvh, 0);
        }
    }

    /// `0x1a0dc40`: computes buffer allocation size & alignment via `ID3D12Device::GetResourceAllocationInfo` (`device:0xc8`).
    pub unsafe fn buffer_get_alloc_info(
        &self,
        count: u32,
        stride: u32,
        flags: u32,
        fmt: u32,
        out_size: *mut u32,
        out_align: *mut u32,
    ) {
        unsafe {
            let mut byte_size = count.wrapping_mul(stride);
            let align0 = if fmt == 0x27 { 0x10 } else { stride };
            let align1 = if align0 == 0 { 4 } else { align0 };
            *out_size = byte_size;
            *out_align = align1;
            if (flags & 7) != 0 {
                *out_align = 0x10;
                byte_size = byte_size.wrapping_add(0xf) & !0xf;
                *out_size = byte_size;
            }
            let desc = buffer_alloc_resource_desc(byte_size, flags);
            let device = *(self.at.device as *const u64) as *mut c_void;
            let mut info = [0u64; 2];
            (self.bridge.get_resource_allocation_info)(
                info.as_mut_ptr() as *mut c_void,
                device,
                1,
                1,
                desc.as_ptr() as *const c_void,
            );
            *out_size = info[0] as u32;
            *out_align = info[1] as u32;
        }
    }

    /// `0x247ac20`: initializes the transient ring page table and circular free list (`0x75df1b8..0x75df214`).
    pub unsafe fn ring_page_table_init(&self, base_addr: u64, page_count: u32, page_size: u32) {
        unsafe {
            #[cfg(not(test))]
            crate::ring::set_tail_arena(base_addr, page_count, page_size);
            *(self.at.ring_base as *mut u64) = base_addr;
            *(self.at.ring_page_count as *mut u32) = page_count;
            *(self.at.ring_page_size as *mut u32) = page_size;
            let total = page_size.wrapping_mul(page_count) as u64;
            *(self.at.ring_total_size as *mut u64) = total;
            let table_bytes = (page_count as u64).wrapping_mul(0x58);
            let table = (self.title.alloc_page_table)(table_bytes);
            *(self.at.ring_page_table as *mut u64) = table;
            *(self.at.ring_free_head as *mut u64) = table;
            let sentinel_words = self.at.ring_sentinel_words as *mut u32;
            for i in 0..11u32 {
                *sentinel_words.add(i as usize) = 0xff00_ffff | (i << 16);
            }
            let sentinel = self.at.ring_free_sentinel as u64;
            let end = table.wrapping_add(table_bytes);
            let mut cur = table;
            let mut prev = sentinel;
            let mut addr = base_addr;
            let mut last;
            loop {
                let next_slot = cur.wrapping_add(0x58);
                let next_link = if next_slot < end { next_slot } else { sentinel };
                *(cur as *mut u64) = prev;
                *(cur.wrapping_add(0x08) as *mut u64) = next_link;
                *(cur.wrapping_add(0x10) as *mut u64) = addr;
                *(cur.wrapping_add(0x18) as *mut u64) = u64::MAX;
                *(cur.wrapping_add(0x20) as *mut u64) = 0;
                *(cur.wrapping_add(0x28) as *mut u32) = u32::MAX;
                *(cur.wrapping_add(0x30) as *mut u64) = 0;
                *(cur.wrapping_add(0x38) as *mut u64) = 0;
                *(cur.wrapping_add(0x48) as *mut u64) = 0;
                *(cur.wrapping_add(0x50) as *mut u32) = u32::MAX;
                prev = cur;
                last = cur;
                addr = addr.wrapping_add(page_size as u64);
                cur = next_slot;
                if cur >= end {
                    break;
                }
            }
            *(sentinel as *mut u64) = last;
        }
    }

    #[inline]
    unsafe fn ctx_teardown_reset_common(&self, ctx: u64, slot_table_neg_off: u64) {
        unsafe {
            let ring_res = *(self.at.ring_resource as *const u64);
            if ring_res != 0 {
                let base_slot = ctx.wrapping_sub(slot_table_neg_off);
                for i in 0..408usize {
                    let p = base_slot.wrapping_add((i * 0x40) as u64) as *mut u64;
                    if *p == ring_res {
                        *p = 0;
                    }
                }
            }
            (self.title.ctx_free)(*(ctx.wrapping_add(0x1f9d8) as *const u64));
            let vtable = self.at.ctx_slot_vtable as u64;
            for i in 0..0x730usize {
                *(ctx.wrapping_add(0x2e000).wrapping_sub((i * 0x20) as u64) as *mut u64) = vtable;
            }
            (self.title.ctx_release_array)(*(ctx.wrapping_add(0x28) as *const u64));
        }
    }

    /// `0x2475030`: GFX context teardown/reset (clears ring refs from `ctx-0xb320`, resets 1840 slots).
    pub unsafe fn gfx_ctx_teardown_reset(&self, ctx: u64) {
        unsafe { self.ctx_teardown_reset_common(ctx, 0xb320) }
    }

    /// `0x24753f0`: CMP context teardown/reset (clears ring refs from `ctx-0xaea0`, resets 1840 slots).
    pub unsafe fn cmp_ctx_teardown_reset(&self, ctx: u64) {
        unsafe { self.ctx_teardown_reset_common(ctx, 0xaea0) }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn bvh_copy_batch_common(
        &self,
        ctx: u64,
        dsts: *const u64,
        srcs: *const u64,
        count: u32,
        ctx_delta: u64,
        state_neg_off: u64,
        open_list: PtrFn,
        need_sync: PtrRetU8Fn,
        post_sync: PtrFn,
    ) {
        if count == 0 {
            return;
        }
        unsafe {
            let base_ctx = ctx.wrapping_sub(ctx_delta);
            for i in 0..(count as usize) {
                let bvh = *(self.at.bvh_builder as *const u64);
                let dst = *dsts.add(i);
                let src = *srcs.add(i);
                let mut list = *(ctx.wrapping_add(0x48) as *const u64);
                if list == 0 {
                    open_list(ctx);
                    list = *(ctx.wrapping_add(0x48) as *const u64);
                }
                self.call_bvh_copy(bvh, list, src, dst, 1);
                let state_ptr = *(ctx.wrapping_sub(state_neg_off) as *const u64);
                if (*(state_ptr as *const u32) & 0x0c00_0000) == 0 && need_sync(base_ctx) != 0 {
                    let st = *(ctx.wrapping_sub(state_neg_off) as *const u64);
                    while ((*(st as *const AtomicU32)).load(Ordering::Acquire) & 0x0e00_0000) != 0x0200_0000 {
                        (self.title.bvh_wait_state)(st, 0, 1);
                    }
                    post_sync(base_ctx);
                }
            }
            let barrier: [u64; 4] = [2, 0, 0, 0];
            let mut list = *(ctx.wrapping_add(0x48) as *const u64);
            if list == 0 {
                open_list(ctx);
                list = *(ctx.wrapping_add(0x48) as *const u64);
            }
            (self.bridge.resource_barrier)(list as *mut c_void, 1, barrier.as_ptr() as *const c_void);
        }
    }

    /// `0xbd96a0`: compute-context batch BVH copy + trailing global UAV barrier (`list:0xd0`).
    pub unsafe fn cmp_bvh_copy_batch_uav_barrier(
        &self,
        ctx: u64,
        dsts: *const u64,
        srcs: *const u64,
        count: u32,
    ) {
        unsafe {
            self.bvh_copy_batch_common(
                ctx,
                dsts,
                srcs,
                count,
                0x12300,
                0x168,
                self.title.open_cmp_list,
                self.title.cmp_bvh_need_sync,
                self.title.cmp_bvh_post_sync,
            );
        }
    }

    /// `0x24908f0`: graphics-context batch BVH copy + trailing global UAV barrier (`list:0xd0`).
    pub unsafe fn gfx_bvh_copy_batch_uav_barrier(
        &self,
        ctx: u64,
        dsts: *const u64,
        srcs: *const u64,
        count: u32,
    ) {
        unsafe {
            self.bvh_copy_batch_common(
                ctx,
                dsts,
                srcs,
                count,
                0x12780,
                0x5e8,
                self.title.open_gfx_list,
                self.title.gfx_bvh_need_sync,
                self.title.gfx_bvh_post_sync,
            );
        }
    }

    /// `0x979c40`: creates an `XGTextureAddressComputer` and populates subresource layout fields at `out`.
    pub unsafe fn tex_init_xg_layout(
        &self,
        out: u64,
        tex_desc: u64,
        extra: u64,
        mip: u32,
        array_slice: u32,
    ) -> u8 {
        unsafe {
            let mut xg_desc = [0u64; 7];
            (self.title.build_xg_desc)(xg_desc.as_mut_ptr() as *mut u8, tex_desc, extra, 1);
            let hr = (self.title.xg_create_texture_computer)(
                xg_desc.as_ptr() as *const u8,
                out.wrapping_add(8) as *mut u64,
            );
            (self.title.check_hresult)(hr);
            if hr < 0 {
                return 0;
            }
            let computer = (out.wrapping_add(8) as *const u64).read_unaligned() as *mut c_void;
            let mut layout = [0u64; 0x1b40 / 8];
            self.call_xg_get_layout(computer, layout.as_mut_ptr() as *mut u8);
            let mip_idx = (mip as i32 as i64) as isize;
            let plane_off = mip_idx.wrapping_mul(0x70);
            let base_p = layout.as_ptr() as *const u8;
            (out.wrapping_add(0x10) as *mut u32).write_unaligned((base_p.offset(plane_off + 0x6c) as *const u32).read_unaligned());
            (out.wrapping_add(0x38) as *mut u64).write_unaligned((base_p.offset(plane_off + 0x50) as *const u64).read_unaligned());
            (out.wrapping_add(0x40) as *mut u64).write_unaligned((base_p.offset(plane_off + 0x60) as *const u64).read_unaligned());
            *(out.wrapping_add(0x14) as *mut u32) = mip;
            let mip_count = *(tex_desc.wrapping_add(0x0a) as *const u8) as u32;
            *(out.wrapping_add(0x18) as *mut u32) = mip_count.wrapping_mul(array_slice).wrapping_add(mip);
            let fmt = *(tex_desc.wrapping_add(0x07) as *const u8);
            let shift = if tex_is_bc_format(fmt) { 2u32 } else { 0u32 };
            let w = (self.title.tex_mip_width)(*(tex_desc as *const u16) as u32, fmt as u32, mip);
            *(out.wrapping_add(0x20) as *mut u32) = w.wrapping_shl(shift);
            *(out.wrapping_add(0x24) as *mut u32) = (self.title.tex_mip_row_pitch)(tex_desc, mip);
            let h = (self.title.tex_mip_height)(
                *(tex_desc.wrapping_add(2) as *const u16) as u32,
                fmt as u32,
                mip,
            );
            *(out.wrapping_add(0x28) as *mut u32) = h.wrapping_shr(shift);
            *(out.wrapping_add(0x2c) as *mut u32) = (self.title.tex_mip_depth)(
                *(tex_desc.wrapping_add(4) as *const u16) as u32,
                *(tex_desc.wrapping_add(6) as *const u8),
                mip,
            );
            let bpp = (self.title.tex_fmt_bits)(fmt);
            *(out.wrapping_add(0x30) as *mut u32) = bpp >> 3;
            1
        }
    }
}

/// Exact Win64 native detour entry points for all 22 Step 5 Batch 3 targets.
pub mod entry {
    use super::*;

    #[inline(always)]
    fn rt() -> &'static Step5B3Runtime {
        unsafe { RUNTIME.get_unchecked() }
    }

    pub unsafe extern "win64" fn xmem_map_single_page(addr: u64, page: u64) -> u64 {
        unsafe { rt().xmem_map_single_page(addr, page) }
    }

    pub unsafe extern "win64" fn xmem_alloc_gpu_va_region(size: u64) -> u64 {
        unsafe { rt().xmem_alloc_gpu_va_region(size) }
    }

    pub unsafe extern "win64" fn init_sga_scratch_pool_20mb() {
        unsafe { rt().init_sga_scratch_pool_20mb() }
    }

    pub unsafe extern "win64" fn ring_and_region_shutdown_reset() {
        unsafe { rt().ring_and_region_shutdown_reset() }
    }

    pub unsafe extern "win64" fn sga_aux_heap_shutdown(mgr: u64) {
        unsafe { rt().sga_aux_heap_shutdown(mgr) }
    }

    pub unsafe extern "win64" fn ring_check_and_release_ptr(ptr: u64) -> u8 {
        unsafe { rt().ring_check_and_release_ptr(ptr) }
    }

    pub unsafe extern "win64" fn xmem_alloc_primary_and_opt_secondary(
        primary_size: u64,
        alloc_secondary: u8,
        secondary_size: u64,
    ) -> u64 {
        unsafe { rt().xmem_alloc_primary_and_opt_secondary(primary_size, alloc_secondary, secondary_size) }
    }

    pub unsafe extern "win64" fn ring_buffer_release_resources() {
        unsafe { rt().ring_buffer_release_resources() }
    }

    pub unsafe extern "win64" fn cmp_ring_acquire_page(
        ctx: u64,
        out_base: *mut u64,
        out_avail: *mut u64,
    ) -> u64 {
        unsafe { rt().cmp_ring_acquire_page(ctx, out_base, out_avail) }
    }

    pub unsafe extern "win64" fn gfx_ring_alloc_slow(ctx: u64, size: u32, align: u32) -> u64 {
        unsafe { rt().gfx_ring_alloc_slow(ctx, size, align) }
    }

    pub unsafe extern "win64" fn gfx_ring_acquire_page(
        ctx: u64,
        out_base: *mut u64,
        out_avail: *mut u64,
    ) -> u64 {
        unsafe { rt().gfx_ring_acquire_page(ctx, out_base, out_avail) }
    }

    pub unsafe extern "win64" fn sga_aux_heap_init(mgr: u64) -> u8 {
        unsafe { rt().sga_aux_heap_init(mgr) }
    }

    pub unsafe extern "win64" fn frame_wait_event_sync(idx: u32) -> u64 {
        unsafe { rt().frame_wait_event_sync(idx) }
    }

    pub unsafe extern "win64" fn pipeline_library_load_218(lib: u64, key: u64, payload: u64) -> u64 {
        unsafe { rt().pipeline_library_load_218(lib, key, payload) }
    }

    pub unsafe extern "win64" fn bvh_get_prebuild_info(
        desc_obj: u64,
        out_result_bytes: *mut u64,
        out_scratch_bytes: *mut u64,
    ) {
        unsafe { rt().bvh_get_prebuild_info(desc_obj, out_result_bytes, out_scratch_bytes) }
    }

    pub unsafe extern "win64" fn buffer_get_alloc_info(
        count: u32,
        stride: u32,
        flags: u32,
        fmt: u32,
        out_size: *mut u32,
        out_align: *mut u32,
    ) {
        unsafe { rt().buffer_get_alloc_info(count, stride, flags, fmt, out_size, out_align) }
    }

    pub unsafe extern "win64" fn ring_page_table_init(base_addr: u64, page_count: u32, page_size: u32) {
        unsafe { rt().ring_page_table_init(base_addr, page_count, page_size) }
    }

    pub unsafe extern "win64" fn gfx_ctx_teardown_reset(ctx: u64) {
        unsafe { rt().gfx_ctx_teardown_reset(ctx) }
    }

    pub unsafe extern "win64" fn cmp_ctx_teardown_reset(ctx: u64) {
        unsafe { rt().cmp_ctx_teardown_reset(ctx) }
    }

    pub unsafe extern "win64" fn cmp_bvh_copy_batch_uav_barrier(
        ctx: u64,
        dsts: *const u64,
        srcs: *const u64,
        count: u32,
    ) {
        unsafe { rt().cmp_bvh_copy_batch_uav_barrier(ctx, dsts, srcs, count) }
    }

    pub unsafe extern "win64" fn gfx_bvh_copy_batch_uav_barrier(
        ctx: u64,
        dsts: *const u64,
        srcs: *const u64,
        count: u32,
    ) {
        unsafe { rt().gfx_bvh_copy_batch_uav_barrier(ctx, dsts, srcs, count) }
    }

    pub unsafe extern "win64" fn tex_init_xg_layout(
        out: u64,
        tex_desc: u64,
        extra: u64,
        mip: u32,
        array_slice: u32,
    ) -> u8 {
        unsafe { rt().tex_init_xg_layout(out, tex_desc, extra, mip, array_slice) }
    }
}

pub fn native_entry(rva: usize) -> Option<usize> {
    let target = native_target(rva)?;
    Some(match target.kind {
        Step5B3Kind::XmemMapSinglePage => entry::xmem_map_single_page as *const () as usize,
        Step5B3Kind::XmemAllocGpuVaRegion => entry::xmem_alloc_gpu_va_region as *const () as usize,
        Step5B3Kind::InitSgaScratchPool20mb => entry::init_sga_scratch_pool_20mb as *const () as usize,
        Step5B3Kind::RingAndRegionShutdownReset => entry::ring_and_region_shutdown_reset as *const () as usize,
        Step5B3Kind::SgaAuxHeapShutdown => entry::sga_aux_heap_shutdown as *const () as usize,
        Step5B3Kind::RingCheckAndReleasePtr => entry::ring_check_and_release_ptr as *const () as usize,
        Step5B3Kind::XmemAllocPrimaryAndOptSecondary => {
            entry::xmem_alloc_primary_and_opt_secondary as *const () as usize
        }
        Step5B3Kind::RingBufferReleaseResources => entry::ring_buffer_release_resources as *const () as usize,
        Step5B3Kind::CmpRingAcquirePage => entry::cmp_ring_acquire_page as *const () as usize,
        Step5B3Kind::GfxRingAllocSlow => entry::gfx_ring_alloc_slow as *const () as usize,
        Step5B3Kind::GfxRingAcquirePage => entry::gfx_ring_acquire_page as *const () as usize,
        Step5B3Kind::SgaAuxHeapInit => entry::sga_aux_heap_init as *const () as usize,
        Step5B3Kind::FrameWaitEventSync => entry::frame_wait_event_sync as *const () as usize,
        Step5B3Kind::PipelineLibraryLoad218 => entry::pipeline_library_load_218 as *const () as usize,
        Step5B3Kind::BvhGetPrebuildInfo => entry::bvh_get_prebuild_info as *const () as usize,
        Step5B3Kind::BufferGetAllocInfo => entry::buffer_get_alloc_info as *const () as usize,
        Step5B3Kind::RingPageTableInit => entry::ring_page_table_init as *const () as usize,
        Step5B3Kind::GfxCtxTeardownReset => entry::gfx_ctx_teardown_reset as *const () as usize,
        Step5B3Kind::CmpCtxTeardownReset => entry::cmp_ctx_teardown_reset as *const () as usize,
        Step5B3Kind::CmpBvhCopyBatchUavBarrier => entry::cmp_bvh_copy_batch_uav_barrier as *const () as usize,
        Step5B3Kind::GfxBvhCopyBatchUavBarrier => entry::gfx_bvh_copy_batch_uav_barrier as *const () as usize,
        Step5B3Kind::TexInitXgLayout => entry::tex_init_xg_layout as *const () as usize,
    })
}

// ---------------------------------------------------------------------------
// Self-contained live `check` mode (snapshot -> original -> verify_state)
// ---------------------------------------------------------------------------

/// Pre-call state snapshot captured before the title body runs in `check` mode.
#[derive(Debug, Clone, Copy, Default)]
pub struct Before {
    pub ring_base: u64,
    pub ring_total_size: u64,
    pub ring_page_size: u32,
    pub region_flags: u16,
    pub fence_obj: u64,
    pub frame_slot_kind: u8,
    pub frame_slot_val: u32,
    pub tex_mip_count: u8,
}

pub fn snapshot(mem: &impl Memory, at: &Addresses, kind: Step5B3Kind, args: &[u64]) -> Before {
    let mut b = Before::default();
    match kind {
        Step5B3Kind::RingCheckAndReleasePtr => {
            b.ring_base = mem.u64(at.ring_base);
            b.ring_total_size = mem.u64(at.ring_total_size);
        }
        Step5B3Kind::RingBufferReleaseResources => {
            b.region_flags = (mem.u32(at.region_flags) & 0xffff) as u16;
        }
        Step5B3Kind::CmpRingAcquirePage | Step5B3Kind::GfxRingAcquirePage => {
            if let Some(&ctx) = args.first()
                && ctx != 0
            {
                b.fence_obj = mem.u64(ctx.wrapping_add(8) as usize);
            }
            b.ring_page_size = mem.u32(at.ring_page_size);
        }
        Step5B3Kind::FrameWaitEventSync => {
            let idx = args.first().copied().unwrap_or(0) as u32;
            let entry = at.frame_slots + ((idx & 0xf) as usize) * 0x90;
            b.frame_slot_val = mem.u32(entry.wrapping_add(0x1c));
            b.frame_slot_kind = mem.u8(entry.wrapping_add(0x20));
        }
        Step5B3Kind::TexInitXgLayout => {
            if let Some(&tex_desc) = args.get(1)
                && tex_desc != 0
            {
                b.tex_mip_count = mem.u8(tex_desc.wrapping_add(0x0a) as usize);
            }
        }
        _ => {}
    }
    b
}

fn push_drift(drifts: &mut Vec<Drift>, field: &'static str, native: u64, xbox: u64) {
    if native != xbox {
        drifts.push(Drift { command: 0, field, element: 0, native, xbox });
    }
}

/// Verifies post-call memory & return invariants of the title body against Step 5 Batch 3 semantics.
pub fn verify_state(
    mem: &impl Memory,
    at: &Addresses,
    kind: Step5B3Kind,
    args: &[u64],
    before: &Before,
    result: u64,
) -> StateCheck {
    let mut drifts = Vec::new();
    match kind {
        Step5B3Kind::XmemMapSinglePage | Step5B3Kind::XmemAllocGpuVaRegion => {
            if result == 0 {
                push_drift(&mut drifts, "non_null_result", 1, 0);
            }
        }
        Step5B3Kind::InitSgaScratchPool20mb => {
            push_drift(
                &mut drifts,
                "scratch_pool_ptr",
                at.scratch_pool_obj as u64,
                mem.u64(at.scratch_pool_ptr),
            );
            if mem.u64(at.scratch_pool_base) == 0 {
                push_drift(&mut drifts, "scratch_pool_base_non_null", 1, 0);
            }
        }
        Step5B3Kind::RingAndRegionShutdownReset => {
            push_drift(&mut drifts, "region_initialized", 0, mem.u8(at.region_initialized) as u64);
            push_drift(&mut drifts, "region_field_75df120", 0, mem.u64(at.region_field_75df120));
            push_drift(
                &mut drifts,
                "region_vtable_slot",
                at.region_default_vtable as u64,
                mem.u64(at.region_vtable_slot),
            );
            push_drift(&mut drifts, "ring_resource", 0, mem.u64(at.ring_resource));
            for i in 0..6usize {
                push_drift(&mut drifts, "ring_zero_a", 0, mem.u64(at.ring_res_a + i * 8));
                push_drift(&mut drifts, "ring_zero_b", 0, mem.u64(at.region_zero_b_start + i * 8));
            }
        }
        Step5B3Kind::SgaAuxHeapShutdown => {
            push_drift(&mut drifts, "aux_buf", 0, mem.u64(at.aux_buf));
        }
        Step5B3Kind::RingCheckAndReleasePtr => {
            let ptr = args.first().copied().unwrap_or(0);
            let expected = u64::from(ptr.wrapping_sub(before.ring_base) < before.ring_total_size);
            push_drift(&mut drifts, "in_ring_ret", expected, result & 0xff);
        }
        Step5B3Kind::XmemAllocPrimaryAndOptSecondary => {
            if result == 0 {
                push_drift(&mut drifts, "primary_non_null", 1, 0);
            }
            let alloc_sec = (args.get(1).copied().unwrap_or(0) & 0xff) != 0;
            let sec = mem.u64(at.secondary_alloc);
            if !alloc_sec {
                push_drift(&mut drifts, "secondary_cleared", 0, sec);
            } else if sec == 0 {
                push_drift(&mut drifts, "secondary_non_null", 1, 0);
            }
        }
        Step5B3Kind::RingBufferReleaseResources => {
            push_drift(&mut drifts, "ring_res_a", 0, mem.u64(at.ring_res_a));
            push_drift(&mut drifts, "ring_res_b", 0, mem.u64(at.ring_res_b));
            push_drift(&mut drifts, "ring_resource", 0, mem.u64(at.ring_resource));
            let expected_flags = (before.region_flags | 4u16) as u64;
            let actual_flags = (mem.u32(at.region_flags) & 0xffff) as u64;
            push_drift(&mut drifts, "region_flags", expected_flags, actual_flags);
        }
        Step5B3Kind::CmpRingAcquirePage | Step5B3Kind::GfxRingAcquirePage => {
            if result != 0 {
                let out_base = args.get(1).copied().unwrap_or(0);
                let out_avail = args.get(2).copied().unwrap_or(0);
                let page_mem = mem.u64(result.wrapping_add(0x10) as usize);
                if out_base != 0 {
                    push_drift(&mut drifts, "out_base", page_mem, mem.u64(out_base as usize));
                }
                let expected_avail = if before.fence_obj != 0 {
                    (before.ring_page_size as u64).wrapping_sub(0x18)
                } else {
                    before.ring_page_size as u64
                };
                if out_avail != 0 {
                    push_drift(&mut drifts, "out_avail", expected_avail, mem.u64(out_avail as usize));
                }
                let expected_head = if before.fence_obj != 0 {
                    page_mem.wrapping_add(before.ring_page_size as u64).wrapping_sub(0x18)
                } else {
                    0
                };
                push_drift(&mut drifts, "page_head", expected_head, mem.u64(result.wrapping_add(0x48) as usize));
            }
        }
        Step5B3Kind::GfxRingAllocSlow => {
            if result == 0 {
                push_drift(&mut drifts, "alloc_non_null", 1, 0);
            }
        }
        Step5B3Kind::SgaAuxHeapInit => {
            let mgr = args.first().copied().unwrap_or(0);
            if mgr != 0 {
                let flag = mem.u8(mgr.wrapping_add(0x4c8) as usize) as u64;
                push_drift(&mut drifts, "ret_matches_flag", flag & 1, result & 0xff);
            }
            let count = mem.u32(at.aux_count);
            if count != 0x18 && count != 0x1e {
                push_drift(&mut drifts, "aux_count_valid", 0x1e, count as u64);
            }
        }
        Step5B3Kind::FrameWaitEventSync => {
            if before.frame_slot_kind != 2 && result != 0 {
                push_drift(&mut drifts, "non_wait_ret_zero", 0, result);
            }
        }
        Step5B3Kind::PipelineLibraryLoad218 => {}
        Step5B3Kind::BvhGetPrebuildInfo => {}
        Step5B3Kind::BufferGetAllocInfo => {
            let out_align = args.get(5).copied().unwrap_or(0);
            if out_align != 0 && mem.u32(out_align as usize) == 0 {
                push_drift(&mut drifts, "out_align_non_zero", 1, 0);
            }
        }
        Step5B3Kind::RingPageTableInit => {
            let base_addr = args.first().copied().unwrap_or(0);
            let page_count = args.get(1).copied().unwrap_or(0) as u32;
            let page_size = args.get(2).copied().unwrap_or(0) as u32;
            push_drift(&mut drifts, "ring_base", base_addr, mem.u64(at.ring_base));
            push_drift(&mut drifts, "ring_page_count", page_count as u64, mem.u32(at.ring_page_count) as u64);
            push_drift(&mut drifts, "ring_page_size", page_size as u64, mem.u32(at.ring_page_size) as u64);
            let expected_total = page_size.wrapping_mul(page_count) as u64;
            push_drift(&mut drifts, "ring_total_size", expected_total, mem.u64(at.ring_total_size));
            for i in 0..11usize {
                let expected = (0xff00_ffffu32 | ((i as u32) << 16)) as u64;
                push_drift(
                    &mut drifts,
                    "sentinel_word",
                    expected,
                    mem.u32(at.ring_sentinel_words + i * 4) as u64,
                );
            }
        }
        Step5B3Kind::GfxCtxTeardownReset | Step5B3Kind::CmpCtxTeardownReset => {
            let ctx = args.first().copied().unwrap_or(0);
            if ctx != 0 {
                let vtable = at.ctx_slot_vtable as u64;
                push_drift(&mut drifts, "slot_first", vtable, mem.u64(ctx.wrapping_add(0x1fa20) as usize));
                push_drift(&mut drifts, "slot_last", vtable, mem.u64(ctx.wrapping_add(0x2e000) as usize));
            }
        }
        Step5B3Kind::CmpBvhCopyBatchUavBarrier | Step5B3Kind::GfxBvhCopyBatchUavBarrier => {}
        Step5B3Kind::TexInitXgLayout => {
            let out = args.first().copied().unwrap_or(0);
            let mip = args.get(3).copied().unwrap_or(0) as u32;
            let slice = args.get(4).copied().unwrap_or(0) as u32;
            if (result & 0xff) != 0 && out != 0 {
                push_drift(&mut drifts, "out_mip", mip as u64, mem.u32(out.wrapping_add(0x14) as usize) as u64);
                let expected_sub = (before.tex_mip_count as u32).wrapping_mul(slice).wrapping_add(mip) as u64;
                push_drift(&mut drifts, "out_subresource", expected_sub, mem.u32(out.wrapping_add(0x18) as usize) as u64);
            }
        }
    }
    if drifts.is_empty() {
        StateCheck::Matched
    } else {
        StateCheck::Mismatched(drifts)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CheckCounts {
    pub matched: u64,
    pub mismatched: u64,
    pub unverified: u64,
}

struct SiteStat {
    matched: AtomicU64,
    mismatched: AtomicU64,
    unverified: AtomicU64,
    first: OnceLock<Vec<Drift>>,
}

impl SiteStat {
    const fn new() -> Self {
        Self {
            matched: AtomicU64::new(0),
            mismatched: AtomicU64::new(0),
            unverified: AtomicU64::new(0),
            first: OnceLock::new(),
        }
    }
}

static CHECK_AT: OnceLock<Addresses> = OnceLock::new();
static CHECK_TRAMPS: [AtomicUsize; TARGET_COUNT] = [const { AtomicUsize::new(0) }; TARGET_COUNT];
static CHECK_STATS: [SiteStat; TARGET_COUNT] = [const { SiteStat::new() }; TARGET_COUNT];
static CHECK_LOG_LOCK: Mutex<()> = Mutex::new(());

fn record_check(site: usize, verdict: StateCheck) {
    let stat = &CHECK_STATS[site];
    match verdict {
        StateCheck::Matched => {
            stat.matched.fetch_add(1, Ordering::Relaxed);
        }
        StateCheck::Unverified => {
            stat.unverified.fetch_add(1, Ordering::Relaxed);
        }
        StateCheck::Mismatched(drifts) => {
            stat.mismatched.fetch_add(1, Ordering::Relaxed);
            if stat.first.set(drifts.clone()).is_ok() {
                let _g = CHECK_LOG_LOCK.lock();
                let baked = &NATIVE_TARGETS[site].baked;
                tracing::warn!(
                    rva = format_args!("{:#x}", baked.rva),
                    name = baked.export,
                    ?drifts,
                    "sga step 5 b3 check: state mismatch"
                );
            }
        }
    }
}

pub fn check_counts(rva: usize) -> Option<CheckCounts> {
    let site = site_of(rva)?;
    let s = &CHECK_STATS[site];
    Some(CheckCounts {
        matched: s.matched.load(Ordering::Relaxed),
        mismatched: s.mismatched.load(Ordering::Relaxed),
        unverified: s.unverified.load(Ordering::Relaxed),
    })
}

pub fn check_first_mismatch(rva: usize) -> Option<Vec<Drift>> {
    let site = site_of(rva)?;
    CHECK_STATS[site].first.get().cloned()
}

pub fn check_summary() -> Vec<(&'static Baked, CheckCounts)> {
    NATIVE_TARGETS
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let s = &CHECK_STATS[i];
            (
                &t.baked,
                CheckCounts {
                    matched: s.matched.load(Ordering::Relaxed),
                    mismatched: s.mismatched.load(Ordering::Relaxed),
                    unverified: s.unverified.load(Ordering::Relaxed),
                },
            )
        })
        .collect()
}

/// Logs one line per Batch 3 `check` wrapper that ran; logs nothing when none ran.
pub fn log_check_summary() {
    for (baked, seen) in check_summary() {
        let calls = seen.matched + seen.mismatched + seen.unverified;
        if calls != 0 {
            tracing::info!(
                site = baked.export,
                rva = format_args!("{:#x}", baked.rva),
                calls,
                matched = seen.matched,
                mismatched = seen.mismatched,
                unverified = seen.unverified,
                "sga step 5 b3 check summary"
            );
        }
    }
}

type CheckTitleFn = unsafe extern "win64" fn(u64, u64, u64, u64, u64, u64) -> u64;

unsafe extern "win64" fn check_runner<const SITE: usize>(
    a: u64,
    b: u64,
    c: u64,
    d: u64,
    e: u64,
    f: u64,
) -> u64 {
    let rva = NATIVE_TARGETS[SITE].baked.rva;
    let original = super::bridge::host_original(rva)
        .unwrap_or_else(|| CHECK_TRAMPS[SITE].load(Ordering::Acquire));
    if original == 0 {
        return 0;
    }
    let orig_fn = unsafe { std::mem::transmute::<usize, CheckTitleFn>(original) };
    let Some(at) = CHECK_AT.get() else {
        return unsafe { orig_fn(a, b, c, d, e, f) };
    };
    let mem = unsafe { ProcessMemory::new() };
    let args = [a, b, c, d, e, f];
    let kind = NATIVE_TARGETS[SITE].kind;
    let before = snapshot(&mem, at, kind, &args);
    let result = unsafe { orig_fn(a, b, c, d, e, f) };
    let verdict = verify_state(&mem, at, kind, &args, &before, result);
    record_check(SITE, verdict);
    result
}

const CHECK_RUNNERS: [CheckTitleFn; TARGET_COUNT] = [
    check_runner::<0>,
    check_runner::<1>,
    check_runner::<2>,
    check_runner::<3>,
    check_runner::<4>,
    check_runner::<5>,
    check_runner::<6>,
    check_runner::<7>,
    check_runner::<8>,
    check_runner::<9>,
    check_runner::<10>,
    check_runner::<11>,
    check_runner::<12>,
    check_runner::<13>,
    check_runner::<14>,
    check_runner::<15>,
    check_runner::<16>,
    check_runner::<17>,
    check_runner::<18>,
    check_runner::<19>,
    check_runner::<20>,
    check_runner::<21>,
];

pub fn check_entry(rva: usize) -> Option<usize> {
    site_of(rva).map(|i| CHECK_RUNNERS[i] as *const () as usize)
}

/// Applies `LARP_SGA_STEP5=off|check|native` for Batch 3 (default `off`: zero patches).
///
/// # Safety
/// The mapped title image of `size` bytes at `base` must be live and idle.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize, bridge: Option<Step5B3Bridge>) -> Report {
    unsafe { apply(mode_from_env(), base, size, bridge) }
}

#[cfg(windows)]
pub(crate) unsafe fn init_baked_state(base: usize, bridge: Step5B3Bridge) -> Result<(), &'static str> {
    let runtime = Step5B3Runtime {
        title: unsafe { Step5B3Title::from_image(base) },
        at: Addresses::from_image(base),
        bridge,
    };
    RUNTIME.set(runtime).map_err(|_| "SGA Step 5 B3 runtime already initialized")
}

/// `Off` touches nothing. `Check` verifies all 22 prologues and installs self-contained per-call
/// wrappers. `Native` verifies all 22 prologues first (fail-closed) and detours them onto
/// `Step5B3Runtime`.
///
/// # Safety
/// The title image of `size` bytes must be mapped at `base` with no title thread running yet.
#[cfg(windows)]
pub unsafe fn apply(mode: SgaStep4Mode, base: usize, size: usize, bridge: Option<Step5B3Bridge>) -> Report {
    use super::{FunctionTarget, RecompStatus};

    let mut report = Report { mode, ..Report::default() };
    if mode == SgaStep4Mode::Off {
        return report;
    }
    let function = |target: &'static Step5B3Target, replacement| FunctionTarget {
        name: target.baked.export,
        offset: target.baked.rva,
        prologue: target.verify_prologue(),
        replacement,
    };
    for target in &NATIVE_TARGETS {
        match unsafe { super::verify_target(base, size, &function(target, 0)) } {
            RecompStatus::Done => report.verified += 1,
            status => {
                report.mismatched += 1;
                tracing::warn!(
                    rva = target.baked.rva,
                    name = target.baked.export,
                    ?status,
                    "sga step 5 b3: prologue differs"
                );
            }
        }
    }
    tracing::info!(
        ?mode,
        verified = report.verified,
        mismatched = report.mismatched,
        "sga step 5 b3: prologues checked"
    );
    if mode.installs_checks() {
        let _ = CHECK_AT.set(Addresses::from_image(base));
        for (site, target) in NATIVE_TARGETS.iter().enumerate() {
            let ft = function(target, CHECK_RUNNERS[site] as *const () as usize);
            match unsafe {
                super::install_wrapper_with_len(base, size, &ft, &CHECK_TRAMPS[site], target.fallback_len)
            } {
                RecompStatus::Done => report.installed += 1,
                status => {
                    report.refused += 1;
                    tracing::warn!(
                        rva = target.baked.rva,
                        name = target.baked.export,
                        ?status,
                        "sga step 5 b3: check wrapper refused"
                    );
                }
            }
        }
        tracing::info!(
            installed = report.installed,
            refused = report.refused,
            "sga step 5 b3: live per-call checks installed"
        );
        return report;
    }
    if report.mismatched != 0 {
        tracing::warn!(
            mismatched = report.mismatched,
            "sga step 5 b3: native refused, an entry is not the code the targets were cut from"
        );
        return report;
    }
    let Some(bridge) = bridge else {
        tracing::warn!("sga step 5 b3: native refused, no host bridge");
        return report;
    };
    let Some(mut pool) = super::DetourPool::new(base) else {
        tracing::warn!("sga step 5 b3: native refused, no stub memory near the image");
        return report;
    };
    if unsafe { init_baked_state(base, bridge) }.is_err() {
        tracing::warn!("sga step 5 b3: native refused, already applied");
        return report;
    }
    for target in &NATIVE_TARGETS {
        let Some(replacement) = native_entry(target.baked.rva) else {
            report.refused += 1;
            continue;
        };
        match unsafe { super::install_detour(base, size, &mut pool, &function(target, replacement)) } {
            RecompStatus::Done => report.installed += 1,
            status => {
                report.refused += 1;
                tracing::warn!(
                    rva = target.baked.rva,
                    name = target.baked.export,
                    ?status,
                    "sga step 5 b3: native detour refused"
                );
            }
        }
    }
    tracing::info!(
        installed = report.installed,
        refused = report.refused,
        "sga step 5 b3: native entries installed"
    );
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::BTreeSet;
    use std::sync::Mutex;

    /// Serializes tests that use the shared thread-local/global mock log & state.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    thread_local! {
        static LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
        static TRAPS: RefCell<u32> = const { RefCell::new(0) };
        static MOCK_STATE: RefCell<MockState> = RefCell::new(MockState::default());
    }

    #[derive(Default)]
    struct MockState {
        xmem_valloc_returns: Vec<u64>,
        xmem_map_return: u64,
        xmem_alloc_return: u64,
        ring_pop_return: u64,
        ring_node_tok: u32,
        ring_try_bump_returns: Vec<u64>,
        ring_refill_ret: u64,
        ring_refill_base: u64,
        ring_refill_avail: u64,
        aux_mode_small: u8,
        aux_prepare_ok: u8,
        aux_prepare_mut_size_ptr: usize,
        aux_prepare_mut_size_val: Option<u32>,
        aux_create_ret: u64,
        aux_finalize_ret: u8,
        frame_notify_clear_flag_ptr: usize,
        wait_frame_hr: i32,
        wait_frame_token: u64,
        fnv_hash: u64,
        pso_hr: i32,
        pso_out: u64,
        bvh_prebuild_out: [u64; 3],
        alloc_info_out: [u64; 2],
        alloc_page_table_ret: u64,
        open_list_write_val: u64,
        bvh_need_sync: u8,
        bvh_wait_target_ptr: usize,
        bvh_wait_ticks_to_ready: u32,
        xg_create_hr: i32,
        xg_computer_ptr: u64,
        xg_layout_mip: usize,
        xg_layout_u32_6c: u32,
        xg_layout_u64_50: u64,
        xg_layout_u64_60: u64,
        tex_w: u32,
        tex_pitch: u32,
        tex_h: u32,
        tex_depth: u32,
        tex_bits: u32,
        region_flags_ptr: usize,
        scratch_base_ptr: usize,
        scratch_trap_recover_val: u64,
    }

    fn reset_mocks() {
        LOG.with(|l| l.borrow_mut().clear());
        TRAPS.with(|t| *t.borrow_mut() = 0);
        MOCK_STATE.with(|s| *s.borrow_mut() = MockState::default());
    }

    fn log(msg: impl Into<String>) {
        LOG.with(|l| l.borrow_mut().push(msg.into()));
    }

    fn take_log() -> Vec<String> {
        LOG.with(|l| std::mem::take(&mut *l.borrow_mut()))
    }

    fn traps() -> u32 {
        TRAPS.with(|t| *t.borrow())
    }

    fn mock_trap() {
        TRAPS.with(|t| *t.borrow_mut() += 1);
        MOCK_STATE.with(|s| {
            let st = s.borrow();
            if st.scratch_base_ptr != 0 && st.scratch_trap_recover_val != 0 {
                unsafe { *(st.scratch_base_ptr as *mut u64) = st.scratch_trap_recover_val };
            }
        });
        log("trap");
    }

    unsafe extern "win64" fn mock_xmem_virtual_alloc(
        addr: u64,
        size: u64,
        alloc_type: u32,
        protect: u32,
        extra: u32,
    ) -> u64 {
        log(format!("valloc:{addr:#x},{size:#x},{alloc_type:#x},{protect:#x},{extra:#x}"));
        MOCK_STATE.with(|s| {
            let mut st = s.borrow_mut();
            if st.xmem_valloc_returns.is_empty() {
                0
            } else {
                st.xmem_valloc_returns.remove(0)
            }
        })
    }

    unsafe extern "win64" fn mock_xmem_map_phys(addr: u64, count: u32, pages: *const u64) -> u64 {
        let page0 = unsafe { *pages };
        log(format!("map_phys:{addr:#x},{count},{page0:#x}"));
        MOCK_STATE.with(|s| s.borrow().xmem_map_return)
    }

    unsafe extern "win64" fn mock_xmem_alloc(size: u64, flags: u64) -> u64 {
        log(format!("xmem_alloc:{size:#x},{flags:#x}"));
        MOCK_STATE.with(|s| s.borrow().xmem_alloc_return)
    }

    unsafe extern "win64" fn mock_xmem_free(ptr: u64, flags: u64) {
        log(format!("xmem_free:{ptr:#x},{flags:#x}"));
    }

    unsafe extern "win64" fn mock_xg_create(desc: *const u8, out: *mut u64) -> i32 {
        let marker = unsafe { *desc };
        log(format!("xg_create:{marker:#x}"));
        MOCK_STATE.with(|s| {
            let st = s.borrow();
            unsafe { *out = st.xg_computer_ptr };
            st.xg_create_hr
        })
    }

    unsafe extern "win64" fn mock_init_scratch_alloc(ptr: u64) {
        log(format!("init_scratch_alloc:{ptr:#x}"));
    }

    unsafe extern "win64" fn mock_init_scratch_obj(ptr: u64) {
        log(format!("init_scratch_obj:{ptr:#x}"));
    }

    unsafe extern "win64" fn mock_ring_shutdown() {
        log("ring_shutdown");
    }

    unsafe extern "win64" fn mock_region_teardown(ptr: u64) {
        log(format!("region_teardown:{ptr:#x}"));
    }

    unsafe extern "win64" fn mock_aux_cleanup_a(ptr: u64) {
        log(format!("aux_cleanup_a:{ptr:#x}"));
    }

    unsafe extern "win64" fn mock_aux_cleanup_b(ptr: u64) {
        log(format!("aux_cleanup_b:{ptr:#x}"));
    }

    unsafe extern "win64" fn mock_aux_destroy(ptr: u64) {
        log(format!("aux_destroy:{ptr:#x}"));
    }

    unsafe extern "win64" fn mock_ring_release_page(owner: u64, ptr: u64) {
        log(format!("ring_release_page:{owner:#x},{ptr:#x}"));
    }

    unsafe extern "win64" fn mock_release_a(ptr: u64) {
        let f = MOCK_STATE.with(|s| {
            let p = s.borrow().region_flags_ptr;
            if p != 0 { unsafe { *(p as *const u16) } } else { 0 }
        });
        log(format!("release_a:{ptr:#x},flags={f:#x}"));
    }

    unsafe extern "win64" fn mock_release_b(ptr: u64) {
        log(format!("release_b:{ptr:#x}"));
    }

    unsafe extern "win64" fn mock_pop_free_page(base_ctx: u64) -> u64 {
        log(format!("pop_free_page:{base_ctx:#x}"));
        MOCK_STATE.with(|s| s.borrow().ring_pop_return)
    }

    unsafe extern "win64" fn mock_node_acquire(fence_obj: u64) -> u32 {
        log(format!("node_acquire:{fence_obj:#x}"));
        MOCK_STATE.with(|s| s.borrow().ring_node_tok)
    }

    unsafe extern "win64" fn mock_node_release(obj: u64, tok: u32) {
        log(format!("node_release:{obj:#x},{tok:#x}"));
    }

    unsafe extern "win64" fn mock_ring_try_bump(base_ctx: u64, size: u32, align: u32) -> u64 {
        log(format!("ring_try_bump:{base_ctx:#x},{size},{align}"));
        MOCK_STATE.with(|s| {
            let mut st = s.borrow_mut();
            if st.ring_try_bump_returns.is_empty() {
                0
            } else {
                st.ring_try_bump_returns.remove(0)
            }
        })
    }

    unsafe extern "win64" fn mock_ring_refill_page(
        base_ctx: u64,
        out_base: *mut u64,
        out_avail: *mut u64,
    ) -> u64 {
        log(format!("ring_refill_page:{base_ctx:#x}"));
        MOCK_STATE.with(|s| {
            let st = s.borrow();
            unsafe {
                *out_base = st.ring_refill_base;
                *out_avail = st.ring_refill_avail;
            }
            st.ring_refill_ret
        })
    }

    unsafe extern "win64" fn mock_ring_retire_page(base_ctx: u64, page: u64) {
        log(format!("ring_retire_page:{base_ctx:#x},{page:#x}"));
    }

    unsafe extern "win64" fn mock_aux_mode_check() -> u8 {
        MOCK_STATE.with(|s| s.borrow().aux_mode_small)
    }

    unsafe extern "win64" fn mock_aux_prepare(mgr: u64) -> u8 {
        log(format!("aux_prepare:{mgr:#x}"));
        MOCK_STATE.with(|s| {
            let st = s.borrow();
            if let Some(v) = st.aux_prepare_mut_size_val
                && st.aux_prepare_mut_size_ptr != 0
            {
                unsafe { *(st.aux_prepare_mut_size_ptr as *mut u32) = v };
            }
            st.aux_prepare_ok
        })
    }

    unsafe extern "win64" fn mock_aux_create() -> u64 {
        log("aux_create");
        MOCK_STATE.with(|s| s.borrow().aux_create_ret)
    }

    unsafe extern "win64" fn mock_aux_finalize(mgr: u64) -> u8 {
        log(format!("aux_finalize:{mgr:#x}"));
        MOCK_STATE.with(|s| s.borrow().aux_finalize_ret)
    }

    unsafe extern "win64" fn mock_frame_sync_notify(state_ptr: u64) {
        log(format!("frame_sync_notify:{state_ptr:#x}"));
        MOCK_STATE.with(|s| {
            let p = s.borrow().frame_notify_clear_flag_ptr;
            if p != 0 {
                unsafe { *(p as *mut u8) = 0 };
            }
        });
    }

    unsafe extern "win64" fn mock_fnv1a_hash8(key_ptr: *const u64) -> u64 {
        let k = unsafe { *key_ptr };
        log(format!("fnv1a:{k:#x}"));
        MOCK_STATE.with(|s| s.borrow().fnv_hash)
    }

    unsafe extern "win64" fn mock_check_hresult(hr: i32) -> i32 {
        log(format!("check_hr:{hr:#x}"));
        hr
    }

    unsafe extern "win64" fn mock_alloc_page_table(bytes: u64) -> u64 {
        log(format!("alloc_page_table:{bytes:#x}"));
        MOCK_STATE.with(|s| s.borrow().alloc_page_table_ret)
    }

    unsafe extern "win64" fn mock_ctx_free(ptr: u64) {
        log(format!("ctx_free:{ptr:#x}"));
    }

    unsafe extern "win64" fn mock_ctx_release_array(ptr: u64) {
        log(format!("ctx_release_array:{ptr:#x}"));
    }

    unsafe extern "win64" fn mock_open_gfx_list(ctx: u64) {
        log(format!("open_gfx_list:{ctx:#x}"));
        MOCK_STATE.with(|s| {
            let v = s.borrow().open_list_write_val;
            unsafe { *(ctx.wrapping_add(0x48) as *mut u64) = v };
        });
    }

    unsafe extern "win64" fn mock_open_cmp_list(ctx: u64) {
        log(format!("open_cmp_list:{ctx:#x}"));
        MOCK_STATE.with(|s| {
            let v = s.borrow().open_list_write_val;
            unsafe { *(ctx.wrapping_add(0x48) as *mut u64) = v };
        });
    }

    unsafe extern "win64" fn mock_cmp_bvh_need_sync(base_ctx: u64) -> u8 {
        log(format!("cmp_need_sync:{base_ctx:#x}"));
        MOCK_STATE.with(|s| s.borrow().bvh_need_sync)
    }

    unsafe extern "win64" fn mock_cmp_bvh_post_sync(base_ctx: u64) {
        log(format!("cmp_post_sync:{base_ctx:#x}"));
    }

    unsafe extern "win64" fn mock_gfx_bvh_need_sync(base_ctx: u64) -> u8 {
        log(format!("gfx_need_sync:{base_ctx:#x}"));
        MOCK_STATE.with(|s| s.borrow().bvh_need_sync)
    }

    unsafe extern "win64" fn mock_gfx_bvh_post_sync(base_ctx: u64) {
        log(format!("gfx_post_sync:{base_ctx:#x}"));
    }

    unsafe extern "win64" fn mock_bvh_wait_state(st: u64, arg2: u32, arg3: u8) {
        log(format!("bvh_wait_state:{st:#x},{arg2},{arg3}"));
        MOCK_STATE.with(|s| {
            let mut m = s.borrow_mut();
            if m.bvh_wait_ticks_to_ready > 0 {
                m.bvh_wait_ticks_to_ready -= 1;
            }
            if m.bvh_wait_ticks_to_ready == 0 && m.bvh_wait_target_ptr != 0 {
                unsafe { *(m.bvh_wait_target_ptr as *mut u32) = 0x0200_0000 };
            }
        });
    }

    unsafe extern "win64" fn mock_bvh_copy(bvh: u64, list: u64, src: u64, dst: u64, mode: u32) {
        log(format!("bvh_copy:{bvh:#x},{list:#x},{src:#x},{dst:#x},{mode}"));
    }

    unsafe extern "win64" fn mock_bvh_prebuild(
        bvh: u64,
        inputs: *const u32,
        stream: *const c_void,
        info: *mut u64,
    ) {
        let words = unsafe { std::slice::from_raw_parts(inputs, 6) };
        log(format!(
            "bvh_prebuild:{bvh:#x},type={},flags={},count={},stream={:#x}",
            words[0], words[1], words[2], stream as u64
        ));
        MOCK_STATE.with(|s| {
            let out = s.borrow().bvh_prebuild_out;
            unsafe {
                *info = out[0];
                *info.add(1) = out[1];
                *info.add(2) = out[2];
            }
        });
    }

    unsafe extern "win64" fn mock_bvh_set_morton(bvh: u64, enable: u8) {
        log(format!("bvh_set_morton:{bvh:#x},{enable}"));
    }

    unsafe extern "win64" fn mock_build_xg_desc(dst: *mut u8, tex_desc: u64, extra: u64, flag: u8) {
        unsafe { *dst = 0x5a };
        log(format!("build_xg_desc:{tex_desc:#x},{extra:#x},{flag}"));
    }

    unsafe extern "win64" fn mock_xg_get_layout(computer: *mut c_void, layout: *mut u8) -> i32 {
        log(format!("xg_get_layout:{:#x}", computer as u64));
        MOCK_STATE.with(|s| {
            let st = s.borrow();
            let off = st.xg_layout_mip * 0x70;
            unsafe {
                (layout.add(off + 0x6c) as *mut u32).write_unaligned(st.xg_layout_u32_6c);
                (layout.add(off + 0x50) as *mut u64).write_unaligned(st.xg_layout_u64_50);
                (layout.add(off + 0x60) as *mut u64).write_unaligned(st.xg_layout_u64_60);
            }
        });
        0
    }

    unsafe extern "win64" fn mock_tex_w(w: u32, fmt: u32, mip: u32) -> u32 {
        log(format!("tex_w:{w},{fmt:#x},{mip}"));
        MOCK_STATE.with(|s| s.borrow().tex_w)
    }

    unsafe extern "win64" fn mock_tex_pitch(desc: u64, mip: u32) -> u32 {
        log(format!("tex_pitch:{desc:#x},{mip}"));
        MOCK_STATE.with(|s| s.borrow().tex_pitch)
    }

    unsafe extern "win64" fn mock_tex_h(h: u32, fmt: u32, mip: u32) -> u32 {
        log(format!("tex_h:{h},{fmt:#x},{mip}"));
        MOCK_STATE.with(|s| s.borrow().tex_h)
    }

    unsafe extern "win64" fn mock_tex_depth(d: u32, dim: u8, mip: u32) -> u32 {
        log(format!("tex_depth:{d},{dim},{mip}"));
        MOCK_STATE.with(|s| s.borrow().tex_depth)
    }

    unsafe extern "win64" fn mock_tex_bits(fmt: u8) -> u32 {
        log(format!("tex_bits:{fmt:#x}"));
        MOCK_STATE.with(|s| s.borrow().tex_bits)
    }

    unsafe extern "system" fn mock_bridge_release(obj: *mut c_void) -> u32 {
        log(format!("bridge_release:{:#x}", obj as u64));
        0
    }

    unsafe extern "system" fn mock_bridge_barrier(
        list: *mut c_void,
        count: u32,
        barriers: *const c_void,
    ) {
        let words = unsafe { std::slice::from_raw_parts(barriers as *const u64, 4) };
        log(format!(
            "bridge_barrier:{:#x},{count},[{},{},{},{}]",
            list as u64, words[0], words[1], words[2], words[3]
        ));
    }

    unsafe extern "system" fn mock_bridge_alloc_info(
        out: *mut c_void,
        device: *mut c_void,
        visible: u32,
        count: u32,
        descs: *const c_void,
    ) -> *mut c_void {
        let d = unsafe { std::slice::from_raw_parts(descs as *const u32, 13) };
        log(format!(
            "bridge_alloc_info:{:#x},{visible},{count},dim={},w={},h={},dm={:#x},fmt={},sc={},sq={},lay={},flags={}",
            device as u64, d[0], d[4], d[6], d[7], d[8], d[9], d[10], d[11], d[12]
        ));
        MOCK_STATE.with(|s| {
            let vals = s.borrow().alloc_info_out;
            unsafe { *(out as *mut [u64; 2]) = vals };
        });
        out
    }

    unsafe extern "system" fn mock_bridge_pso_218(
        device: *mut c_void,
        desc: *const c_void,
        iid: *const c_void,
        out: *mut *mut c_void,
    ) -> i32 {
        let payload = unsafe { *(desc as *const u64) };
        log(format!("bridge_pso_218:{:#x},payload={payload:#x},iid={:#x}", device as u64, iid as u64));
        MOCK_STATE.with(|s| {
            let st = s.borrow();
            unsafe { *out = st.pso_out as *mut c_void };
            st.pso_hr
        })
    }

    unsafe extern "system" fn mock_bridge_wait_frame(
        device: *mut c_void,
        kind: u32,
        timeout: u32,
        list: *const c_void,
        flags: u32,
        token: *mut u64,
    ) -> i32 {
        log(format!(
            "bridge_wait_frame:{:#x},{kind},{timeout:#x},{:#x},{flags}",
            device as u64, list as u64
        ));
        MOCK_STATE.with(|s| {
            let st = s.borrow();
            unsafe { *token = st.wait_frame_token };
            st.wait_frame_hr
        })
    }

    /// Backing arena for all globals read/written by `Step5B3Runtime` in unit tests.
    struct TestFixture {
        device: Box<u64>,
        region_default_vtable: Box<u64>,
        pso_iid: Box<[u8; 16]>,
        ctx_slot_vtable: Box<u64>,
        frame_slots: Box<[u64; 16 * 0x90 / 8]>,
        bvh_builder: Box<u64>,
        /// Contiguous region block covering `0x75df0e0..0x75df220` (`0x140` bytes).
        region_block: Box<[u64; 0x140 / 8]>,
        frame_sync_block: Box<[u64; 2]>,
        scratch_pool_block: Box<[u64; 8]>,
        aux_obj: Box<u64>,
        aux_buf: Box<u64>,
        aux_use_xmem_flags: Box<u8>,
        aux_count: Box<u32>,
        aux_size: Box<u32>,
        secondary_alloc: Box<u64>,
        iat_bvh_copy: Box<usize>,
        iat_bvh_prebuild: Box<usize>,
        iat_bvh_set_morton: Box<usize>,
    }

    impl TestFixture {
        fn new() -> Self {
            Self {
                device: Box::new(0xdead_0001),
                region_default_vtable: Box::new(0x61e0_3600),
                pso_iid: Box::new([0xf3, 0x30, 0x5a, 0x76, 0x24, 0xf6, 0x6f, 0x4c, 0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45]),
                ctx_slot_vtable: Box::new(0x61ec_da00),
                frame_slots: Box::new([0u64; 16 * 0x90 / 8]),
                bvh_builder: Box::new(0xb7b7_0001),
                region_block: Box::new([0u64; 0x140 / 8]),
                frame_sync_block: Box::new([0u64; 2]),
                scratch_pool_block: Box::new([0u64; 8]),
                aux_obj: Box::new(0),
                aux_buf: Box::new(0),
                aux_use_xmem_flags: Box::new(0),
                aux_count: Box::new(0),
                aux_size: Box::new(0),
                secondary_alloc: Box::new(0),
                iat_bvh_copy: Box::new(mock_bvh_copy as *const () as usize),
                iat_bvh_prebuild: Box::new(mock_bvh_prebuild as *const () as usize),
                iat_bvh_set_morton: Box::new(mock_bvh_set_morton as *const () as usize),
            }
        }

        fn addresses(&self) -> Addresses {
            let rb = self.region_block.as_ptr() as usize; // base corresponds to 0x75df0e0
            let fs = self.frame_sync_block.as_ptr() as usize; // corresponds to 0x75e0e90
            let sp = self.scratch_pool_block.as_ptr() as usize; // corresponds to 0x78cb800
            Addresses {
                device: self.device.as_ref() as *const u64 as usize,
                region_default_vtable: self.region_default_vtable.as_ref() as *const u64 as usize,
                pso_iid: self.pso_iid.as_ptr() as usize,
                ctx_slot_vtable: self.ctx_slot_vtable.as_ref() as *const u64 as usize,
                frame_slots: self.frame_slots.as_ptr() as usize,
                bvh_builder: self.bvh_builder.as_ref() as *const u64 as usize,
                region_initialized: rb,
                region_vtable_slot: rb + 0x08,
                region_flags: rb + 0x16,
                ring_resource: rb + 0x28,
                region_field_75df120: rb + 0x40,
                ring_res_a: rb + 0x48,
                ring_res_b: rb + 0x50,
                region_zero_b_start: rb + 0x88,
                ring_base: rb + 0xd8,
                ring_page_table: rb + 0xe0,
                ring_page_count: rb + 0xe8,
                ring_page_size: rb + 0xec,
                ring_total_size: rb + 0xf0,
                ring_free_sentinel: rb + 0xf8,
                ring_free_head: rb + 0x100,
                ring_sentinel_words: rb + 0x108,
                frame_sync_state: fs,
                frame_sync_flag: fs + 3,
                frame_sync_val: fs + 4,
                scratch_pool_base: sp,
                scratch_pool_ptr: sp + 8,
                scratch_pool_obj: sp + 0x10,
                aux_obj: self.aux_obj.as_ref() as *const u64 as usize,
                aux_buf: self.aux_buf.as_ref() as *const u64 as usize,
                aux_use_xmem_flags: self.aux_use_xmem_flags.as_ref() as *const u8 as usize,
                aux_count: self.aux_count.as_ref() as *const u32 as usize,
                aux_size: self.aux_size.as_ref() as *const u32 as usize,
                secondary_alloc: self.secondary_alloc.as_ref() as *const u64 as usize,
                iat_bvh_copy_accel_struct: self.iat_bvh_copy.as_ref() as *const usize as usize,
                iat_bvh_get_prebuild_info: self.iat_bvh_prebuild.as_ref() as *const usize as usize,
                iat_bvh_set_64bit_morton: self.iat_bvh_set_morton.as_ref() as *const usize as usize,
            }
        }

        fn runtime(&self) -> Step5B3Runtime {
            Step5B3Runtime {
                title: Step5B3Title {
                    xmem_virtual_alloc: mock_xmem_virtual_alloc,
                    xmem_map_physical_pages: mock_xmem_map_phys,
                    xmem_alloc: mock_xmem_alloc,
                    xmem_free: mock_xmem_free,
                    xg_create_texture_computer: mock_xg_create,
                    init_scratch_pool_alloc: mock_init_scratch_alloc,
                    init_scratch_pool_obj: mock_init_scratch_obj,
                    ring_shutdown: mock_ring_shutdown,
                    region_teardown: mock_region_teardown,
                    aux_cleanup_a: mock_aux_cleanup_a,
                    aux_cleanup_b: mock_aux_cleanup_b,
                    aux_destroy: mock_aux_destroy,
                    ring_release_page: mock_ring_release_page,
                    release_helper_a: mock_release_a,
                    release_helper_b: mock_release_b,
                    ring_pop_free_page: mock_pop_free_page,
                    ring_node_acquire: mock_node_acquire,
                    ring_node_release: mock_node_release,
                    ring_try_bump: mock_ring_try_bump,
                    ring_refill_page: mock_ring_refill_page,
                    ring_retire_page: mock_ring_retire_page,
                    aux_mode_check: mock_aux_mode_check,
                    aux_prepare: mock_aux_prepare,
                    aux_create: mock_aux_create,
                    aux_finalize: mock_aux_finalize,
                    frame_sync_notify: mock_frame_sync_notify,
                    fnv1a_hash8: mock_fnv1a_hash8,
                    check_hresult: mock_check_hresult,
                    alloc_page_table: mock_alloc_page_table,
                    ctx_free: mock_ctx_free,
                    ctx_release_array: mock_ctx_release_array,
                    open_gfx_list: mock_open_gfx_list,
                    open_cmp_list: mock_open_cmp_list,
                    cmp_bvh_need_sync: mock_cmp_bvh_need_sync,
                    cmp_bvh_post_sync: mock_cmp_bvh_post_sync,
                    gfx_bvh_need_sync: mock_gfx_bvh_need_sync,
                    gfx_bvh_post_sync: mock_gfx_bvh_post_sync,
                    bvh_wait_state: mock_bvh_wait_state,
                    build_xg_desc: mock_build_xg_desc,
                    tex_mip_width: mock_tex_w,
                    tex_mip_row_pitch: mock_tex_pitch,
                    tex_mip_height: mock_tex_h,
                    tex_mip_depth: mock_tex_depth,
                    tex_fmt_bits: mock_tex_bits,
                    bvh_copy_accel_struct: None, // Exercise live IAT indirection by default!
                    bvh_get_prebuild_info: None,
                    bvh_set_64bit_morton: None,
                    xg_get_resource_layout: None, // Exercise live COM vtable +0x10 by default!
                    trap: mock_trap,
                },
                at: self.addresses(),
                bridge: Step5B3Bridge {
                    release_object: mock_bridge_release,
                    resource_barrier: mock_bridge_barrier,
                    get_resource_allocation_info: mock_bridge_alloc_info,
                    create_pipeline_state_x_218: mock_bridge_pso_218,
                    wait_frame_event_x: mock_bridge_wait_frame,
                },
            }
        }
    }

    #[test]
    fn manifest_and_targets_match_and_exclude_host_owned() {
        assert_eq!(entries().len(), 22);
        assert_eq!(SKIPPED_HOST_OWNED.len(), 6);
        let skipped_rvas: Vec<usize> = SKIPPED_HOST_OWNED.iter().map(|s| s.rva).collect();
        assert_eq!(
            skipped_rvas,
            vec![0x5c5_ff00, 0x5eb_2780, 0x003_78c0, 0x004_c100, 0x248_d6d0, 0x248_d780]
        );
        // Host-owned RVAs must never be in NATIVE_TARGETS, native_entry, or check_entry.
        for &rva in &skipped_rvas {
            assert!(!is_native_rva(rva));
            assert!(!is_tls_independent_rva(rva));
            assert_eq!(native_target(rva), None);
            assert_eq!(native_entry(rva), None);
            assert_eq!(check_entry(rva), None);
        }

        let rvas: BTreeSet<usize> = entries().iter().map(|t| t.baked.rva).collect();
        let exports: BTreeSet<&str> = entries().iter().map(|t| t.baked.export).collect();
        let native_ptrs: BTreeSet<usize> = entries().iter().map(|t| native_entry(t.baked.rva).unwrap()).collect();
        let check_ptrs: BTreeSet<usize> = entries().iter().map(|t| check_entry(t.baked.rva).unwrap()).collect();
        assert_eq!(rvas.len(), 22);
        assert_eq!(exports.len(), 22);
        assert_eq!(native_ptrs.len(), 22);
        assert_eq!(check_ptrs.len(), 22);
        for t in entries() {
            assert!(is_native_rva(t.baked.rva));
            assert!(is_tls_independent_rva(t.baked.rva));
            assert_eq!(t.verify_len, 24);
        }

        // Cross-check against the JSON manifest fragment in testdata (zero-dep exact match).
        let text = include_str!("../testdata/sga_step5_b3_detours.json");
        assert_eq!(text.matches("\"rva\":").count(), 22);
        let mut cursor = 0usize;
        for target in entries() {
            let rva_hex = format!("\"0x{:x}\"", target.baked.rva);
            let pro_hex: String = target.baked.prologue.iter().map(|b| format!("{b:02x}")).collect();
            let pro_field = format!("\"{pro_hex}\"");
            let exp_field = format!("\"{}\"", target.baked.export);
            let r_pos = text[cursor..].find(&rva_hex).unwrap_or_else(|| panic!("missing {rva_hex}"));
            let p_pos = text[cursor + r_pos..].find(&pro_field).unwrap_or_else(|| panic!("missing prologue for {rva_hex}"));
            let e_pos = text[cursor + r_pos + p_pos..].find(&exp_field).unwrap_or_else(|| panic!("missing export {exp_field}"));
            cursor += r_pos + p_pos + e_pos + exp_field.len();
        }
        let lower = text.to_ascii_lowercase();
        for &rva in &skipped_rvas {
            let needle = format!("\"0x{rva:x}\"");
            assert!(!lower.contains(&needle), "manifest unexpectedly contains {needle}");
        }
    }

    #[test]
    fn xmem_wrappers_2474660_5eb1fa0_5ba6c10_1d6e620() {
        let _g = TEST_LOCK.lock().unwrap();
        let fx = TestFixture::new();
        let rt = fx.runtime();

        // 1. 0x2474660: success + null trap
        reset_mocks();
        MOCK_STATE.with(|s| s.borrow_mut().xmem_map_return = 0x1111_2000);
        assert_eq!(unsafe { rt.xmem_map_single_page(0x8000_0000, 0x42) }, 0x1111_2000);
        assert_eq!(traps(), 0);
        assert_eq!(take_log(), vec!["map_phys:0x80000000,1,0x42"]);

        reset_mocks();
        MOCK_STATE.with(|s| s.borrow_mut().xmem_map_return = 0);
        assert_eq!(unsafe { rt.xmem_map_single_page(0x8000_0000, 0x43) }, 0);
        assert_eq!(traps(), 1);

        // 2. 0x5eb1fa0: exact flags + null trap
        reset_mocks();
        MOCK_STATE.with(|s| s.borrow_mut().xmem_valloc_returns = vec![0x9000_0000]);
        assert_eq!(unsafe { rt.xmem_alloc_gpu_va_region(0x40_0000) }, 0x9000_0000);
        assert_eq!(traps(), 0);
        assert_eq!(take_log(), vec!["valloc:0x0,0x400000,0x20402000,0x23,0x2404"]);

        reset_mocks();
        assert_eq!(unsafe { rt.xmem_alloc_gpu_va_region(0x1000) }, 0);
        assert_eq!(traps(), 1);

        // 3. 0x5ba6c10: 20 MiB scratch pool + null-alloc trap & reload
        reset_mocks();
        MOCK_STATE.with(|s| s.borrow_mut().xmem_valloc_returns = vec![0x4400_0000]);
        unsafe { rt.init_sga_scratch_pool_20mb() };
        assert_eq!(traps(), 0);
        assert_eq!(unsafe { *(rt.at.scratch_pool_base as *const u64) }, 0x4400_0000);
        assert_eq!(unsafe { *(rt.at.scratch_pool_ptr as *const u64) }, rt.at.scratch_pool_obj as u64);
        assert_eq!(
            take_log(),
            vec![
                "valloc:0x0,0x1400000,0x20403000,0x181,0x4".to_string(),
                "init_scratch_alloc:0x44000000".to_string(),
                format!("init_scratch_obj:{:#x}", rt.at.scratch_pool_obj),
            ]
        );

        reset_mocks();
        MOCK_STATE.with(|s| {
            let mut m = s.borrow_mut();
            m.scratch_base_ptr = rt.at.scratch_pool_base;
            m.scratch_trap_recover_val = 0x5500_0000;
        });
        unsafe { rt.init_sga_scratch_pool_20mb() };
        assert_eq!(traps(), 1);
        assert!(take_log().contains(&"init_scratch_alloc:0x55000000".to_string()));

        // 4. 0x1d6e620: primary-only vs primary+secondary + traps
        reset_mocks();
        unsafe { *(rt.at.secondary_alloc as *mut u64) = 0xbeef };
        MOCK_STATE.with(|s| s.borrow_mut().xmem_valloc_returns = vec![0x7700_0000]);
        assert_eq!(unsafe { rt.xmem_alloc_primary_and_opt_secondary(0x2000, 0, 0x3000) }, 0x7700_0000);
        assert_eq!(unsafe { *(rt.at.secondary_alloc as *const u64) }, 0);
        assert_eq!(traps(), 0);

        reset_mocks();
        MOCK_STATE.with(|s| s.borrow_mut().xmem_valloc_returns = vec![0x7700_0000, 0x8800_0000]);
        assert_eq!(unsafe { rt.xmem_alloc_primary_and_opt_secondary(0x2000, 1, 0x3000) }, 0x7700_0000);
        assert_eq!(unsafe { *(rt.at.secondary_alloc as *const u64) }, 0x8800_0000);
        assert_eq!(traps(), 0);

        reset_mocks();
        MOCK_STATE.with(|s| s.borrow_mut().xmem_valloc_returns = vec![0x7700_0000, 0]);
        assert_eq!(unsafe { rt.xmem_alloc_primary_and_opt_secondary(0x2000, 1, 0x3000) }, 0x7700_0000);
        assert_eq!(traps(), 1);
    }

    #[test]
    fn shutdown_and_release_2481c30_43ae950_24731c0_5b52510() {
        let _g = TEST_LOCK.lock().unwrap();
        let fx = TestFixture::new();
        let rt = fx.runtime();

        // 0x2481c30: fill entire region block with 0xaa; ensure exact ranges zeroed and gap [0x75df158..0x75df168) preserved!
        reset_mocks();
        unsafe { std::ptr::write_bytes(rt.at.region_initialized as *mut u8, 0xaa, 0x140) };
        unsafe { rt.ring_and_region_shutdown_reset() };
        assert_eq!(unsafe { *(rt.at.region_initialized as *const u8) }, 0);
        assert_eq!(unsafe { *(rt.at.region_vtable_slot as *const u64) }, rt.at.region_default_vtable as u64);
        assert_eq!(unsafe { *(rt.at.ring_resource as *const u64) }, 0);
        assert_eq!(unsafe { *(rt.at.region_field_75df120 as *const u64) }, 0);
        for off in 0..48usize {
            assert_eq!(unsafe { *((rt.at.ring_res_a + off) as *const u8) }, 0);
            assert_eq!(unsafe { *((rt.at.region_zero_b_start + off) as *const u8) }, 0);
        }
        // Gap at 0x75df158..0x75df168 (offset 0x78..0x88 from 0x75df0e0) must remain untouched (0xaa).
        for off in 0x78..0x88usize {
            assert_eq!(unsafe { *((rt.at.region_initialized + off) as *const u8) }, 0xaa);
        }
        assert_eq!(
            take_log(),
            vec!["ring_shutdown".to_string(), format!("region_teardown:{:#x}", rt.at.region_vtable_slot)]
        );

        // 0x43ae950: flag==1 + use_xmem_flags==1 vs flag==0 + use_xmem_flags==0
        reset_mocks();
        let mut mgr = [0u64; 0x500 / 8];
        let mgr_ptr = mgr.as_mut_ptr() as u64;
        unsafe {
            *(mgr_ptr.wrapping_add(0x4c8) as *mut u8) = 1;
            *(mgr_ptr.wrapping_add(0x488) as *mut u64) = 0xaaaa;
            *(mgr_ptr.wrapping_add(0x490) as *mut u64) = 0xbbbb;
            *(rt.at.aux_obj as *mut u64) = 0xcccc;
            *(rt.at.aux_buf as *mut u64) = 0xdddd;
            *(rt.at.aux_use_xmem_flags as *mut u8) = 1;
            rt.sga_aux_heap_shutdown(mgr_ptr);
        }
        assert_eq!(unsafe { *(rt.at.aux_buf as *const u64) }, 0);
        assert_eq!(
            take_log(),
            vec![
                "aux_cleanup_a:0xaaaa",
                "aux_cleanup_b:0xbbbb",
                "aux_destroy:0xcccc",
                "xmem_free:0xdddd,0xf0814000",
            ]
        );

        reset_mocks();
        unsafe {
            *(mgr_ptr.wrapping_add(0x4c8) as *mut u8) = 2; // != 1 -> skips cleanup_a/b
            *(rt.at.aux_buf as *mut u64) = 0xeeee;
            *(rt.at.aux_use_xmem_flags as *mut u8) = 0;
            rt.sga_aux_heap_shutdown(mgr_ptr);
        }
        assert_eq!(take_log(), vec!["aux_destroy:0xcccc", "xmem_free:0xeeee,0x0"]);

        // 0x24731c0: bit 2 cleared during release and set after, non-null vs null
        reset_mocks();
        MOCK_STATE.with(|s| s.borrow_mut().region_flags_ptr = rt.at.region_flags);
        unsafe {
            *(rt.at.region_flags as *mut u16) = 0x1237; // bit 2 set + other bits
            *(rt.at.ring_res_a as *mut u64) = 0x1010;
            *(rt.at.ring_res_b as *mut u64) = 0x2020;
            *(rt.at.ring_resource as *mut u64) = 0x3030;
            rt.ring_buffer_release_resources();
        }
        assert_eq!(unsafe { *(rt.at.region_flags as *const u16) }, 0x1237);
        assert_eq!(unsafe { *(rt.at.ring_res_a as *const u64) }, 0);
        assert_eq!(unsafe { *(rt.at.ring_res_b as *const u64) }, 0);
        assert_eq!(unsafe { *(rt.at.ring_resource as *const u64) }, 0);
        assert_eq!(
            take_log(),
            vec!["release_a:0x1010,flags=0x1233", "release_b:0x2020", "bridge_release:0x3030"]
        );

        // 0x5b52510: small mode vs large mode + prepare-mutated size + prepare=0 short-circuit
        reset_mocks();
        MOCK_STATE.with(|s| {
            let mut m = s.borrow_mut();
            m.aux_mode_small = 1;
            m.aux_prepare_ok = 1;
            m.aux_prepare_mut_size_ptr = rt.at.aux_size;
            m.aux_prepare_mut_size_val = Some(0x00c0_0000);
            m.xmem_alloc_return = 0xface_0000;
            m.aux_create_ret = 0xcafe_0000;
            m.aux_finalize_ret = 0x03; // low bit 1
        });
        unsafe { *(rt.at.aux_use_xmem_flags as *mut u8) = 1 };
        let ok = unsafe { rt.sga_aux_heap_init(mgr_ptr) };
        assert_eq!(ok, 1);
        assert_eq!(unsafe { *(rt.at.aux_count as *const u32) }, 0x18);
        assert_eq!(unsafe { *(rt.at.aux_buf as *const u64) }, 0xface_0000);
        assert_eq!(unsafe { *(rt.at.aux_obj as *const u64) }, 0xcafe_0000);
        assert_eq!(unsafe { *(mgr_ptr.wrapping_add(0x4c8) as *const u8) }, 0x03);
        assert!(take_log().contains(&"xmem_alloc:0xc00000,0xf0814000".to_string()));

        reset_mocks();
        MOCK_STATE.with(|s| {
            let mut m = s.borrow_mut();
            m.aux_mode_small = 0;
            m.aux_prepare_ok = 0;
        });
        let ok2 = unsafe { rt.sga_aux_heap_init(mgr_ptr) };
        assert_eq!(ok2, 0);
        assert_eq!(unsafe { *(rt.at.aux_count as *const u32) }, 0x1e);
        assert_eq!(unsafe { *(rt.at.aux_size as *const u32) }, 0x01e0_0000);
    }

    #[test]
    fn ring_check_acquire_slow_and_init() {
        let _g = TEST_LOCK.lock().unwrap();
        let fx = TestFixture::new();
        let rt = fx.runtime();

        // 0x247ac20: ring_page_table_init (3 pages of 0x40000)
        reset_mocks();
        let mut table_mem = vec![0x5555_5555_5555_5555u64; 3 * 0x58 / 8];
        let table_ptr = table_mem.as_mut_ptr() as u64;
        // Write canary at +0x40 of each page entry to verify +0x40 is NOT overwritten.
        for i in 0..3usize {
            unsafe { *(table_ptr.wrapping_add((i * 0x58 + 0x40) as u64) as *mut u64) = 0x1234 + i as u64 };
        }
        MOCK_STATE.with(|s| s.borrow_mut().alloc_page_table_ret = table_ptr);
        unsafe { rt.ring_page_table_init(0x2000_0000, 3, 0x4_0000) };
        assert_eq!(unsafe { *(rt.at.ring_base as *const u64) }, 0x2000_0000);
        assert_eq!(unsafe { *(rt.at.ring_page_count as *const u32) }, 3);
        assert_eq!(unsafe { *(rt.at.ring_page_size as *const u32) }, 0x4_0000);
        assert_eq!(unsafe { *(rt.at.ring_total_size as *const u64) }, 0xc_0000);
        assert_eq!(unsafe { *(rt.at.ring_page_table as *const u64) }, table_ptr);
        assert_eq!(unsafe { *(rt.at.ring_free_head as *const u64) }, table_ptr);
        let sentinel = rt.at.ring_free_sentinel as u64;
        assert_eq!(unsafe { *(sentinel as *const u64) }, table_ptr + 2 * 0x58);
        for i in 0..11u32 {
            let w = unsafe { *((rt.at.ring_sentinel_words + (i as usize) * 4) as *const u32) };
            assert_eq!(w, 0xff00_ffff | (i << 16));
        }
        // Check doubly-linked list pointers + preserved +0x40 owner slots.
        for i in 0..3usize {
            let cur = table_ptr + (i * 0x58) as u64;
            let exp_prev = if i == 0 { sentinel } else { table_ptr + ((i - 1) * 0x58) as u64 };
            let exp_next = if i == 2 { sentinel } else { table_ptr + ((i + 1) * 0x58) as u64 };
            assert_eq!(unsafe { *(cur as *const u64) }, exp_prev);
            assert_eq!(unsafe { *(cur.wrapping_add(0x08) as *const u64) }, exp_next);
            assert_eq!(unsafe { *(cur.wrapping_add(0x10) as *const u64) }, 0x2000_0000 + (i as u64) * 0x4_0000);
            assert_eq!(unsafe { *(cur.wrapping_add(0x18) as *const u64) }, u64::MAX);
            assert_eq!(unsafe { *(cur.wrapping_add(0x28) as *const u32) }, u32::MAX);
            assert_eq!(unsafe { *(cur.wrapping_add(0x40) as *const u64) }, 0x1234 + i as u64);
            assert_eq!(unsafe { *(cur.wrapping_add(0x50) as *const u32) }, u32::MAX);
        }

        // 0x2472e80: ring_check_and_release_ptr (page 1 hit + out-of-range miss)
        reset_mocks();
        let owner_buf = vec![0u8; 0x12300];
        let owner_ptr = owner_buf.as_ptr() as u64;
        unsafe { *(table_ptr.wrapping_add(0x58 + 0x40) as *mut u64) = owner_ptr };
        assert_eq!(unsafe { rt.ring_check_and_release_ptr(0x2004_1234) }, 1);
        assert_eq!(take_log(), vec![format!("ring_release_page:{owner_ptr:#x},0x20041234")]);
        assert_eq!(unsafe { rt.ring_check_and_release_ptr(0x1fff_ffff) }, 0);
        assert_eq!(unsafe { rt.ring_check_and_release_ptr(0x200c_0000) }, 0);
        assert!(take_log().is_empty());

        // 0x50b8970 (CMP) & 0x4e9b480 (GFX): acquire page (drain 2 nodes + attach trailer vs null fence)
        reset_mocks();
        let mut page_backing = [0u64; 0x200 / 8];
        let mut node2 = [0u64, 0x2222, 0x22];
        let mut node1 = [node2.as_mut_ptr() as u64, 0x1111, 0x11];
        let mut page_desc = [0u64; 0x58 / 8];
        let page_ptr = page_desc.as_mut_ptr() as u64;
        unsafe {
            *(page_ptr.wrapping_add(0x10) as *mut u64) = page_backing.as_mut_ptr() as u64;
            *(page_ptr.wrapping_add(0x48) as *mut u64) = node1.as_mut_ptr() as u64;
            *(rt.at.ring_page_size as *mut u32) = 0x200;
        }
        let mut ctx_mem = [0u64; 24];
        ctx_mem[1] = 0xfefe_0001; // fence_obj at ctx+8
        let mut out_base = 0u64;
        let mut out_avail = 0u64;
        MOCK_STATE.with(|s| {
            let mut m = s.borrow_mut();
            m.ring_pop_return = page_ptr;
            m.ring_node_tok = 0x777;
        });
        let got = unsafe { rt.cmp_ring_acquire_page(ctx_mem.as_ptr() as u64, &mut out_base, &mut out_avail) };
        assert_eq!(got, page_ptr);
        assert_eq!(out_base, page_backing.as_mut_ptr() as u64);
        assert_eq!(out_avail, 0x200 - 0x18);
        let expected_hdr = (page_backing.as_mut_ptr() as u64) + 0x200 - 0x18;
        assert_eq!(unsafe { *(page_ptr.wrapping_add(0x48) as *const u64) }, expected_hdr);
        assert_eq!(unsafe { *(expected_hdr as *const u64) }, 0);
        assert_eq!(unsafe { *(expected_hdr.wrapping_add(8) as *const u64) }, 0xfefe_0001);
        assert_eq!(unsafe { *(expected_hdr.wrapping_add(0x10) as *const u32) }, 0x777);
        assert_eq!(
            take_log(),
            vec![
                format!("pop_free_page:{:#x}", (ctx_mem.as_ptr() as u64).wrapping_sub(0x12300)),
                "node_release:0x1111,0x11".to_string(),
                "node_release:0x2222,0x22".to_string(),
                "node_acquire:0xfefe0001".to_string(),
            ]
        );

        // GFX mirror 0x4e9b480 with fence_obj == 0 -> full avail, head == 0
        reset_mocks();
        MOCK_STATE.with(|s| s.borrow_mut().ring_pop_return = page_ptr);
        ctx_mem[1] = 0;
        unsafe { *(page_ptr.wrapping_add(0x48) as *mut u64) = 0 };
        let got_gfx = unsafe { rt.gfx_ring_acquire_page(ctx_mem.as_ptr() as u64, &mut out_base, &mut out_avail) };
        assert_eq!(got_gfx, page_ptr);
        assert_eq!(out_avail, 0x200);
        assert_eq!(unsafe { *(page_ptr.wrapping_add(0x48) as *const u64) }, 0);
        assert_eq!(
            take_log(),
            vec![format!("pop_free_page:{:#x}", (ctx_mem.as_ptr() as u64).wrapping_sub(0x12780))]
        );

        reset_mocks();
        let mut bytes = [0xccu8; 512];
        let start = bytes.as_mut_ptr() as u64;
        let ctx_addr = ctx_mem.as_mut_ptr() as u64;
        unsafe {
            *(rt.at.ring_base as *mut u64) = start;
            *(ctx_addr.wrapping_add(0x90) as *mut u64) = start + 256;
            *(ctx_addr.wrapping_add(0x98) as *mut u32) = 256;
        }
        assert_eq!(unsafe { rt.gfx_ring_alloc_slow(ctx_addr, 64, 16) }, start + 176);
        assert_eq!(&bytes[240..256], &[0; 16]);
        assert!(take_log().is_empty());

        reset_mocks();
        unsafe {
            *(ctx_addr.wrapping_add(0x88) as *mut u64) = 0x1111_0000;
            *(ctx_addr.wrapping_add(0x90) as *mut u64) = start + 32;
            *(ctx_addr.wrapping_add(0x98) as *mut u32) = 32;
        }
        MOCK_STATE.with(|s| {
            let mut m = s.borrow_mut();
            m.ring_refill_ret = 0x2222_0000;
            m.ring_refill_base = start + 256;
            m.ring_refill_avail = 232;
        });
        assert_eq!(unsafe { rt.gfx_ring_alloc_slow(ctx_addr, 128, 32) }, start + 320);
        assert_eq!(unsafe { *(ctx_addr.wrapping_add(0x88) as *const u64) }, 0x2222_0000);
        assert_eq!(unsafe { *(ctx_addr.wrapping_add(0x98) as *const u32) }, 64);
        assert_eq!(&bytes[448..464], &[0; 16]);
        let base_ctx = ctx_addr.wrapping_sub(0x12780);
        assert_eq!(
            take_log(),
            vec![format!("ring_refill_page:{base_ctx:#x}"), format!("ring_retire_page:{base_ctx:#x},0x11110000")]
        );
    }

    fn retail_bump_4d9d9a0(top: u64, avail: u32, ring_base: u64, size: u32, align: u32) -> (u64, u64, u32) {
        let mask = u64::from(align.wrapping_sub(1));
        let below = top.wrapping_sub(u64::from(size).wrapping_add(ring_base));
        let at = (!mask & below).wrapping_add(ring_base);
        let used = (top as u32).wrapping_sub(at as u32);
        match avail.checked_sub(used) {
            Some(left) => (at, at, left),
            None => (0, top, avail),
        }
    }

    #[test]
    fn the_inlined_ring_bump_matches_retail_4d9d9a0_on_every_hit_and_miss() {
        let bases = [0, 0x1000_0000, 0x7fff_ffff_f000, u64::MAX - 0xfff];
        let tops = [0, 0x20, 0x1000_0020, 0x1000_8000, 0x3003_ffe8, 0xffff_ffff, 0x1_0000_0010, u64::MAX];
        let avails = [0, 0x1f, 0x20, 0x80, 0x8000, u32::MAX];
        let sizes = [0, 1, 64, 128, 0x100, 0x4_0000, u32::MAX];
        let aligns = [0, 1, 16, 32, 256, 0x1_0000, 0x8000_0000];
        let mut ring = [0u64; 20];
        let (mut hits, mut misses) = (0, 0);
        for &base in &bases {
            for &top in &tops {
                for &avail in &avails {
                    for &size in &sizes {
                        for &align in &aligns {
                            ring[0x90 / 8] = top;
                            ring[0x98 / 8] = u64::from(avail) | 0xdead_beef_0000_0000;
                            let ctx = ring.as_mut_ptr() as u64;
                            let got = unsafe { crate::ring::bump_alloc_fast_inner(ctx as *mut u8, size, align, base) } as u64;
                            let (want, want_top, want_avail) = retail_bump_4d9d9a0(top, avail, base, size, align);
                            assert_eq!((got, ring[0x90 / 8], ring[0x98 / 8] as u32), (want, want_top, want_avail));
                            assert_eq!(ring[0x98 / 8] >> 32, 0xdead_beef);
                            if want_top != top || want_avail != avail || want != 0 { hits += 1 } else { misses += 1 }
                        }
                    }
                }
            }
        }
        assert!(hits > 0 && misses > 0);
    }

    #[test]
    fn the_native_entry_reads_its_published_runtime_and_bumps_without_a_title_call() {
        let _g = TEST_LOCK.lock().unwrap();
        let fx = TestFixture::new();
        let rt = fx.runtime();
        reset_mocks();
        let mut ctx_mem = [0u64; 24];
        let ctx = ctx_mem.as_mut_ptr() as u64;
        let mut bytes = [0xccu8; 256];
        let base = bytes.as_mut_ptr() as u64;
        unsafe {
            *(rt.at.ring_base as *mut u64) = base;
            *(ctx.wrapping_add(0x90) as *mut u64) = base + 256;
            *(ctx.wrapping_add(0x98) as *mut u32) = 256;
        }
        let before = RUNTIME.swap(std::ptr::from_ref(&rt).cast_mut());
        let got = unsafe { entry::gfx_ring_alloc_slow(ctx, 64, 16) };
        RUNTIME.swap(before);
        assert_eq!(got, base + 176);
        assert_eq!(ctx_mem[0x98 / 8] as u32, 176);
        assert_eq!(&bytes[240..256], &[0; 16]);
        assert!(take_log().is_empty());
    }

    #[test]
    fn device_bvh_ctx_and_xg_24845b0_2480050_56ac100_1a0dc40_2475030_24753f0_bd96a0_24908f0_979c40() {
        let _g = TEST_LOCK.lock().unwrap();
        let fx = TestFixture::new();
        let rt = fx.runtime();

        // 0x24845b0: frame_wait_event_sync
        reset_mocks();
        // Slot 3 (idx = 0x13 -> 0x13 & 0xf = 3): kind = 2, val = 0x55
        let slot3 = rt.at.frame_slots + 3 * 0x90;
        unsafe {
            *(slot3.wrapping_add(0x1c) as *mut u32) = 0x55;
            *(slot3.wrapping_add(0x20) as *mut u8) = 2;
            *(rt.at.frame_sync_flag as *mut u8) = 0;
        }
        MOCK_STATE.with(|s| {
            let mut m = s.borrow_mut();
            m.wait_frame_hr = 0;
            m.wait_frame_token = 0x9876_5432;
        });
        assert_eq!(unsafe { rt.frame_wait_event_sync(0x13) }, 0x9876_5432);
        assert_eq!(traps(), 0);
        assert_eq!(
            take_log(),
            vec![
                format!("frame_sync_notify:{:#x}", rt.at.frame_sync_state),
                "bridge_wait_frame:0xdead0001,0,0xffffffff,0x0,0".to_string(),
            ]
        );
        // Second call with unchanged state skips frame_sync_notify and directly waits!
        assert_eq!(unsafe { rt.frame_wait_event_sync(3) }, 0x9876_5432);
        assert_eq!(take_log(), vec!["bridge_wait_frame:0xdead0001,0,0xffffffff,0x0,0"]);
        // Negative HR traps!
        MOCK_STATE.with(|s| s.borrow_mut().wait_frame_hr = -1);
        assert_eq!(unsafe { rt.frame_wait_event_sync(3) }, 0x9876_5432);
        assert_eq!(traps(), 1);
        // Non-kind-2 slot updates and returns 0 without waiting.
        reset_mocks();
        unsafe { *(slot3.wrapping_add(0x20) as *mut u8) = 1 };
        assert_eq!(unsafe { rt.frame_wait_event_sync(3) }, 0);
        assert_eq!(take_log(), vec![format!("frame_sync_notify:{:#x}", rt.at.frame_sync_state)]);

        // 0x2480050: pipeline_library_load_218 (collision walk, miss, hit, negative hr)
        reset_mocks();
        let end_node = [0u64; 4];
        let mut node_b = [0u64, end_node.as_ptr() as u64, 0x2222, 0];
        let node_a = [0u64, node_b.as_mut_ptr() as u64, 0x1111, 0];
        // Bucket 1: { last = node_b, first = node_a }
        let buckets: [[u64; 2]; 2] = [
            [end_node.as_ptr() as u64, end_node.as_ptr() as u64],
            [node_b.as_mut_ptr() as u64, node_a.as_ptr() as u64],
        ];
        let mut lib = [0u64; 0x160 / 8];
        let lib_ptr = lib.as_mut_ptr() as u64;
        unsafe {
            *(lib_ptr.wrapping_add(0x128) as *mut u64) = end_node.as_ptr() as u64;
            *(lib_ptr.wrapping_add(0x138) as *mut u64) = buckets.as_ptr() as u64;
            *(lib_ptr.wrapping_add(0x150) as *mut u64) = 1; // mask
        }
        MOCK_STATE.with(|s| {
            let mut m = s.borrow_mut();
            m.fnv_hash = 0x101; // bucket 1
            m.pso_hr = 0;
            m.pso_out = 0x5555_aaaa;
        });
        assert_eq!(unsafe { rt.pipeline_library_load_218(lib_ptr, 0x2222, 0x7777) }, 0x5555_aaaa);
        assert_eq!(node_b[3], 0x7777);
        // Miss in bucket 1
        assert_eq!(unsafe { rt.pipeline_library_load_218(lib_ptr, 0x3333, 0x8888) }, 0);
        // Negative HR returns 0
        MOCK_STATE.with(|s| s.borrow_mut().pso_hr = -0x7fff_bffb);
        assert_eq!(unsafe { rt.pipeline_library_load_218(lib_ptr, 0x2222, 0x9999) }, 0);

        // 0x56ac100: bvh_get_prebuild_info (all 4 mode_bits values via live IAT!)
        assert_eq!(bvh_prebuild_flags(0), 8);
        assert_eq!(bvh_prebuild_flags(1), 0);
        assert_eq!(bvh_prebuild_flags(2), 4);
        assert_eq!(bvh_prebuild_flags(3), 0);
        for (mode, exp_flags) in [(0u32, 8u32), (1, 0), (2, 4), (3, 0)] {
            reset_mocks();
            let mut desc_obj = [0u32; 8];
            desc_obj[4] = (mode << 26) | 0x1234;
            let mut out_res = 0u64;
            let mut out_scr = 0u64;
            MOCK_STATE.with(|s| s.borrow_mut().bvh_prebuild_out = [0x10000, 0x2000, 0x500]);
            unsafe { rt.bvh_get_prebuild_info(desc_obj.as_ptr() as u64, &mut out_res, &mut out_scr) };
            assert_eq!((out_res, out_scr), (0x10000, 0x2000));
            assert_eq!(
                take_log(),
                vec![
                    "bvh_set_morton:0xb7b70001,1".to_string(),
                    format!("bvh_prebuild:0xb7b70001,type=0,flags={exp_flags},count=4660,stream=0x0"),
                    "bvh_set_morton:0xb7b70001,0".to_string(),
                ]
            );
        }

        // 0x1a0dc40: buffer_get_alloc_info (rounding when flags&7 != 0 + UAV bit (flags>>5)&4)
        reset_mocks();
        MOCK_STATE.with(|s| s.borrow_mut().alloc_info_out = [0x800, 0x100]);
        let mut sz = 0u32;
        let mut al = 0u32;
        unsafe { rt.buffer_get_alloc_info(5, 6, 0x81, 0x27, &mut sz, &mut al) };
        assert_eq!((sz, al), (0x800, 0x100));
        // 5*6 = 30 -> rounded up to 32 because flags&7=1 != 0; (0x81 >> 5) & 4 = 4
        assert_eq!(
            take_log(),
            vec!["bridge_alloc_info:0xdead0001,1,1,dim=1,w=32,h=1,dm=0x10001,fmt=0,sc=1,sq=0,lay=1,flags=4"]
        );

        // 0x2475030 (GFX) & 0x24753f0 (CMP): ctx teardown/reset with boundary falsification
        reset_mocks();
        let mut ctx_arena = vec![0u64; 0x40000 / 8];
        let ctx_base = ctx_arena.as_mut_ptr() as u64 + 0x10000;
        unsafe {
            *(rt.at.ring_resource as *mut u64) = 0x5555_7777;
            *(ctx_base.wrapping_sub(0xb320) as *mut u64) = 0x5555_7777; // slot 0 -> cleared
            *(ctx_base.wrapping_sub(0xb320).wrapping_add(407 * 0x40) as *mut u64) = 0x5555_7777; // slot 407 -> cleared
            *(ctx_base.wrapping_sub(0xb320).wrapping_add(408 * 0x40) as *mut u64) = 0x5555_7777; // out of range -> kept
            *(ctx_base.wrapping_sub(0xb320).wrapping_add(0x40) as *mut u64) = 0x9999_8888; // non-matching -> kept
            *(ctx_base.wrapping_add(0x1f9d8) as *mut u64) = 0x1111_aaaa;
            *(ctx_base.wrapping_add(0x28) as *mut u64) = 0x2222_bbbb;
            *(ctx_base.wrapping_add(0x1fa00) as *mut u64) = 0xdead_beef; // 1 slot BEFORE 0x1fa20 -> kept
            *(ctx_base.wrapping_add(0x2e020) as *mut u64) = 0xdead_cafe; // 1 slot AFTER 0x2e000 -> kept
            rt.gfx_ctx_teardown_reset(ctx_base);
        }
        assert_eq!(unsafe { *(ctx_base.wrapping_sub(0xb320) as *const u64) }, 0);
        assert_eq!(unsafe { *(ctx_base.wrapping_sub(0xb320).wrapping_add(407 * 0x40) as *const u64) }, 0);
        assert_eq!(unsafe { *(ctx_base.wrapping_sub(0xb320).wrapping_add(408 * 0x40) as *const u64) }, 0x5555_7777);
        assert_eq!(unsafe { *(ctx_base.wrapping_sub(0xb320).wrapping_add(0x40) as *const u64) }, 0x9999_8888);
        assert_eq!(unsafe { *(ctx_base.wrapping_add(0x1fa00) as *const u64) }, 0xdead_beef);
        assert_eq!(unsafe { *(ctx_base.wrapping_add(0x1fa20) as *const u64) }, rt.at.ctx_slot_vtable as u64);
        assert_eq!(unsafe { *(ctx_base.wrapping_add(0x2e000) as *const u64) }, rt.at.ctx_slot_vtable as u64);
        assert_eq!(unsafe { *(ctx_base.wrapping_add(0x2e020) as *const u64) }, 0xdead_cafe);
        assert_eq!(take_log(), vec!["ctx_free:0x1111aaaa", "ctx_release_array:0x2222bbbb"]);

        // CMP mirror 0x24753f0 scans from -0xaea0
        reset_mocks();
        unsafe {
            *(ctx_base.wrapping_sub(0xaea0) as *mut u64) = 0x5555_7777;
            rt.cmp_ctx_teardown_reset(ctx_base);
        }
        assert_eq!(unsafe { *(ctx_base.wrapping_sub(0xaea0) as *const u64) }, 0);

        // 0xbd96a0 (CMP) & 0x24908f0 (GFX): batch BVH copy + wait loop + UAV barrier
        reset_mocks();
        let mut bvh_ctx_buf = vec![0u64; 0x1000 / 8];
        let bvh_ctx = bvh_ctx_buf.as_mut_ptr() as u64 + 0x800;
        let mut state_word: u32 = 0; // (state & 0x0c00_0000) == 0 -> triggers sync
        let dsts = [0xd001u64, 0xd002];
        let srcs = [0x5001u64, 0x5002];
        // count == 0 -> early out, zero calls!
        unsafe { rt.cmp_bvh_copy_batch_uav_barrier(bvh_ctx, dsts.as_ptr(), srcs.as_ptr(), 0) };
        assert!(take_log().is_empty());

        unsafe {
            *(bvh_ctx.wrapping_add(0x48) as *mut u64) = 0; // forces open_cmp_list
            *(bvh_ctx.wrapping_sub(0x168) as *mut u64) = &mut state_word as *mut u32 as u64;
        }
        MOCK_STATE.with(|s| {
            let mut m = s.borrow_mut();
            m.open_list_write_val = 0x1157_0001;
            m.bvh_need_sync = 1;
            m.bvh_wait_target_ptr = &mut state_word as *mut u32 as usize;
            m.bvh_wait_ticks_to_ready = 2;
        });
        unsafe { rt.cmp_bvh_copy_batch_uav_barrier(bvh_ctx, dsts.as_ptr(), srcs.as_ptr(), 2) };
        let l = take_log();
        assert_eq!(l[0], format!("open_cmp_list:{bvh_ctx:#x}"));
        assert_eq!(l[1], "bvh_copy:0xb7b70001,0x11570001,0x5001,0xd001,1");
        assert!(l.contains(&format!("cmp_post_sync:{:#x}", bvh_ctx.wrapping_sub(0x12300))));
        assert_eq!(l.last().unwrap(), "bridge_barrier:0x11570001,1,[2,0,0,0]");

        // GFX mirror 0x24908f0
        reset_mocks();
        state_word = 0x0400_0000; // bit 26 set -> skips need_sync
        unsafe {
            *(bvh_ctx.wrapping_add(0x48) as *mut u64) = 0;
            *(bvh_ctx.wrapping_sub(0x5e8) as *mut u64) = &mut state_word as *mut u32 as u64;
        }
        MOCK_STATE.with(|s| s.borrow_mut().open_list_write_val = 0x1157_0002);
        unsafe { rt.gfx_bvh_copy_batch_uav_barrier(bvh_ctx, dsts.as_ptr(), srcs.as_ptr(), 1) };
        assert_eq!(
            take_log(),
            vec![
                format!("open_gfx_list:{bvh_ctx:#x}"),
                "bvh_copy:0xb7b70001,0x11570002,0x5001,0xd001,1".to_string(),
                "bridge_barrier:0x11570002,1,[2,0,0,0]".to_string(),
            ]
        );

        // 0x979c40: tex_init_xg_layout (COM vtable +0x10, BC boundary falsification, negative HR)
        for &(fmt, expected_bc) in &[
            (0x45, false), (0x46, true), (0x54, true), (0x55, false),
            (0x5d, false), (0x5e, true), (0x63, true), (0x64, false),
            (0x78, false), (0x79, true), (0x7c, true), (0x7d, false),
        ] {
            assert_eq!(tex_is_bc_format(fmt), expected_bc, "fmt={fmt:#x}");
        }
        reset_mocks();
        let xg_vtable: [usize; 4] = [0, 0, mock_xg_get_layout as *const () as usize, 0];
        let xg_obj: usize = xg_vtable.as_ptr() as usize;
        let mut tex_desc = [0u8; 16];
        tex_desc[0..2].copy_from_slice(&256u16.to_le_bytes());
        tex_desc[2..4].copy_from_slice(&128u16.to_le_bytes());
        tex_desc[4..6].copy_from_slice(&1u16.to_le_bytes());
        tex_desc[6] = 2; // dim
        tex_desc[7] = 0x47; // BC format -> shift = 2
        tex_desc[10] = 6; // mip_count
        let mut out_info = [0u64; 0x50 / 8];
        MOCK_STATE.with(|s| {
            let mut m = s.borrow_mut();
            m.xg_create_hr = 0;
            m.xg_computer_ptr = (&xg_obj as *const usize) as u64;
            m.xg_layout_mip = 2;
            m.xg_layout_u32_6c = 0x333;
            m.xg_layout_u64_50 = 0x4444_0000;
            m.xg_layout_u64_60 = 0x5555_0000;
            m.tex_w = 16;
            m.tex_pitch = 512;
            m.tex_h = 64;
            m.tex_depth = 1;
            m.tex_bits = 64;
        });
        let ok = unsafe { rt.tex_init_xg_layout(out_info.as_mut_ptr() as u64, tex_desc.as_ptr() as u64, 0x99, 2, 3) };
        assert_eq!(ok, 1);
        let op = out_info.as_ptr() as u64;
        assert_eq!(unsafe { *(op.wrapping_add(0x10) as *const u32) }, 0x333);
        assert_eq!(unsafe { *(op.wrapping_add(0x14) as *const u32) }, 2);
        assert_eq!(unsafe { *(op.wrapping_add(0x18) as *const u32) }, 6 * 3 + 2);
        assert_eq!(unsafe { *(op.wrapping_add(0x20) as *const u32) }, 16 << 2);
        assert_eq!(unsafe { *(op.wrapping_add(0x24) as *const u32) }, 512);
        assert_eq!(unsafe { *(op.wrapping_add(0x28) as *const u32) }, 64 >> 2);
        assert_eq!(unsafe { *(op.wrapping_add(0x2c) as *const u32) }, 1);
        assert_eq!(unsafe { *(op.wrapping_add(0x30) as *const u32) }, 8);
        assert_eq!(unsafe { *(op.wrapping_add(0x38) as *const u64) }, 0x4444_0000);
        assert_eq!(unsafe { *(op.wrapping_add(0x40) as *const u64) }, 0x5555_0000);

        // Negative HR returns 0 and does NOT call GetResourceLayout.
        reset_mocks();
        MOCK_STATE.with(|s| s.borrow_mut().xg_create_hr = -1);
        assert_eq!(unsafe { rt.tex_init_xg_layout(out_info.as_mut_ptr() as u64, tex_desc.as_ptr() as u64, 0, 0, 0) }, 0);
        assert!(!take_log().iter().any(|e| e.starts_with("xg_get_layout")));
    }

    #[test]
    fn check_mode_verify_state_matches_and_detects_drift() {
        let _g = TEST_LOCK.lock().unwrap();
        let fx = TestFixture::new();
        let at = fx.addresses();
        let mem = unsafe { ProcessMemory::new() };

        // Positive match for RingBufferReleaseResources
        unsafe {
            *(at.region_flags as *mut u16) = 0x10;
            *(at.ring_res_a as *mut u64) = 0x123;
        }
        let before = snapshot(&mem, &at, Step5B3Kind::RingBufferReleaseResources, &[]);
        unsafe {
            *(at.ring_res_a as *mut u64) = 0;
            *(at.ring_res_b as *mut u64) = 0;
            *(at.ring_resource as *mut u64) = 0;
            *(at.region_flags as *mut u16) = 0x14;
        }
        assert_eq!(
            verify_state(&mem, &at, Step5B3Kind::RingBufferReleaseResources, &[], &before, 0),
            StateCheck::Matched
        );

        // Falsification: forget to set bit 2 in region_flags -> must report drift!
        unsafe { *(at.region_flags as *mut u16) = 0x10 };
        match verify_state(&mem, &at, Step5B3Kind::RingBufferReleaseResources, &[], &before, 0) {
            StateCheck::Mismatched(drifts) => {
                assert_eq!(drifts.len(), 1);
                assert_eq!(drifts[0].field, "region_flags");
                assert_eq!(drifts[0].native, 0x14);
                assert_eq!(drifts[0].xbox, 0x10);
            }
            other => panic!("expected Mismatched, got {other:?}"),
        }

        // Falsification for RingCheckAndReleasePtr: wrong return bit
        unsafe {
            *(at.ring_base as *mut u64) = 0x1000;
            *(at.ring_total_size as *mut u64) = 0x400;
        }
        let b2 = snapshot(&mem, &at, Step5B3Kind::RingCheckAndReleasePtr, &[0x1100]);
        assert_eq!(
            verify_state(&mem, &at, Step5B3Kind::RingCheckAndReleasePtr, &[0x1100], &b2, 1),
            StateCheck::Matched
        );
        assert!(matches!(
            verify_state(&mem, &at, Step5B3Kind::RingCheckAndReleasePtr, &[0x1100], &b2, 0),
            StateCheck::Mismatched(_)
        ));
    }

    #[cfg(windows)]
    #[test]
    fn apply_off_is_noop_and_native_fails_closed_on_mismatched_image() {
        let _g = TEST_LOCK.lock().unwrap();
        let mut fake_img = vec![0x90u8; 64];
        let base = fake_img.as_mut_ptr() as usize;
        let off = unsafe { apply(SgaStep4Mode::Off, base, fake_img.len(), None) };
        assert_eq!(off.mode, SgaStep4Mode::Off);
        assert_eq!(off.verified, 0);
        assert_eq!(off.mismatched, 0);
        assert_eq!(off.installed, 0);
        assert_eq!(off.refused, 0);

        let native = unsafe {
            apply(SgaStep4Mode::Native, base, fake_img.len(), Some(Step5B3Bridge::vtable_direct()))
        };
        assert_eq!(native.verified, 0);
        assert_eq!(native.mismatched, TARGET_COUNT);
        assert_eq!(native.installed, 0);
    }
}
