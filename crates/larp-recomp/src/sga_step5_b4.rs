//! Step 5 Batch 4 native `sga` rip-out (15 of 20 medium `callers<=1` `sga_core` entries;
//! 2 host-owned/host-patched skips + 3 deferred mega-inits).
//!
//! All 15 implemented entries are instruction-verified against `scarlett.exe` (`8f19f8b`
//! baseline), have zero host-hook collisions, and are 100% TLS-independent:
//! - `0x28f0610` (`88 B`)  — `fsr_query_vram_usage`: `ffxQuery(0x10008)` + VRAM sum
//! - `0x2678250` (`89 B`)  — `xmem_cache_writeback_gpu_pools`: 4x writeback + finish
//! - `0x2490080` (`126 B`) — `gfx_device_flush_and_suspend`: flush/quiesce + `dev[0x278]`
//! - `0x28ef470` (`188 B`) — `fsr_destroy_context`: 5x resource release + `ffxDestroyContext`
//! - `0x28ef560` (`280 B`) — `fsr_update_jitter`: R2 quasi-random or `ffxQuery(0x10005)`
//! - `0x3441f0`  (`434 B`) — `tex_build_subresource_tile_info`: `XGCreateTextureComputer` pack
//! - `0x2481ca0` (`467 B`) — `display_query_120hz_support`: DXGI QI/adapter/output 120Hz probe
//! - `0x1d6bdf0` (`626 B`) — `xmem_page_pair_pool_init`: `XMemAlloc(0x60000)` + 8+40 page pairs
//! - `0x28ef1d0` (`660 B`) — `fsr_init_context`: `ffxCreateContext` + shader-pack XOR path
//! - `0xea6c60`  (`689 B`) — `rtas_rehydrate_batched_a`: batched (16) RTAS rehydrate (ctx A)
//! - `0x2490a20` (`689 B`) — `rtas_rehydrate_batched_b`: batched (16) RTAS rehydrate (ctx B)
//! - `0x22163d0` (`1392 B`) — `phys_page_pool_init`: `VirtualAlloc` + `XMemAllocatePhysicalPages` + freelist
//! - `0x55ac630` (`1582 B`) — `root_sig_unpack_and_serialize`: compact RS 1.1 unpack -> serialize
//! - `0x2479f40` (`1713 B`) — `pso_cache_lookup_or_clone`: RW-locked PSO hash hit or variant clone
//! - `0xfe4e50`  (`1993 B`) — `rtas_build_batched`: batched RTAS build/update + compacted-size copy
//!
//! Skipped (2 host-owned/host-patched at boot; never double-detour):
//! - `0x1e6c110` (`951 B`, `xmem_pager_init`): replaced at boot by `apps/larp/src/hooks.rs::stream_pager`.
//! - `0x2473e20` (`1297 B`, `alias_pool_place_resources`): 3 inline `lea r11` site patches at
//!   `0x2473fa1`/`0x2474079`/`0x24740ec` (`hooks::capacities::alias_page_table_uses[0..3]`).
//!
//! Deferred (3 boot/reverse-address mega-inits; documented in [`DEFERRED`]):
//! - `0x1e86440` (`1200 B`, `desc_region_init`): already in `sga_step4::DEFERRED` (32-bit reverse-address owner).
//! - `0x247af60` (`1440 B`, `gfx_subsystem_startup_init`): 15 non-`sga` callees, 70 globals, raw TLS write.
//! - `0x1e1cf60` (`1677 B`, `xmem_vm_heaps_boot_init`): 13 callees (CRT thread-safe init/atexit), 116 globals,
//!   coupled to host `stream_pager` prereserved windows and `capacities` WC-heap patches.
//!
//! Strictly default-OFF (`LARP_SGA_STEP5=off|check|native`, default `off`).

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use super::runtime_cell::RuntimeCell;
use super::sga_record::Baked;
use super::sga_step3::{Deferred, prologue};
use super::sga_step4::{Report, SgaStep4Mode};

/// Environment variable selecting `off`, `check`, or `native` (default `off`).
pub const ENV: &str = "LARP_SGA_STEP5";

pub fn mode_from_env() -> SgaStep4Mode {
    SgaStep4Mode::parse(std::env::var(ENV).ok().as_deref())
}

pub mod title_rva {
    // ── 15 Batch 4 native targets ───────────────────────────────────────────
    pub const FSR_QUERY_VRAM_USAGE: usize = 0x28f_0610;
    pub const XMEM_CACHE_WRITEBACK_GPU_POOLS: usize = 0x267_8250;
    pub const GFX_DEVICE_FLUSH_AND_SUSPEND: usize = 0x249_0080;
    pub const FSR_DESTROY_CONTEXT: usize = 0x28e_f470;
    pub const FSR_UPDATE_JITTER: usize = 0x28e_f560;
    pub const TEX_BUILD_SUBRESOURCE_TILE_INFO: usize = 0x034_41f0;
    pub const DISPLAY_QUERY_120HZ_SUPPORT: usize = 0x248_1ca0;
    pub const XMEM_PAGE_PAIR_POOL_INIT: usize = 0x1d6_bdf0;
    pub const FSR_INIT_CONTEXT: usize = 0x28e_f1d0;
    pub const RTAS_REHYDRATE_BATCHED_A: usize = 0x0ea_6c60;
    pub const RTAS_REHYDRATE_BATCHED_B: usize = 0x249_0a20;
    pub const PHYS_PAGE_POOL_INIT: usize = 0x221_63d0;
    pub const ROOT_SIG_UNPACK_AND_SERIALIZE: usize = 0x55a_c630;
    pub const PSO_CACHE_LOOKUP_OR_CLONE: usize = 0x247_9f40;
    pub const RTAS_BUILD_BATCHED: usize = 0x0fe_4e50;

    // ── Direct title helper & import thunk callees ──────────────────────────
    pub const FFX_INIT_HEADER: usize = 0x0df_e240;
    pub const FSR_PRE_QUERY: usize = 0x28f_0710;
    pub const FFX_CREATE_CONTEXT: usize = 0x5f3_ff90;
    pub const FFX_DESTROY_CONTEXT: usize = 0x5f3_ffa0;
    pub const FFX_QUERY: usize = 0x5f3_ffc0;
    pub const XMEM_CACHE_WRITEBACK_RANGE: usize = 0x4e4_b670;
    pub const GPU_POOL_FLUSH_FINISH: usize = 0x044_b6a0;
    pub const FLUSH_HOOK_A: usize = 0x221_8920;
    pub const FLUSH_HOOK_B: usize = 0x248_b3f0;
    pub const FLUSH_HOOK_C: usize = 0x248_9e80;
    pub const FLUSH_HOOK_D: usize = 0x221_88b0;
    pub const FLUSH_STATE_RESET: usize = 0x247_ab10;
    pub const FLUSH_HOOK_E: usize = 0x221_8950;
    pub const FSR_TEARDOWN_BEGIN: usize = 0x28f_1a00;
    pub const FSR_TEARDOWN_END: usize = 0x28f_1a70;
    pub const FSR_RELEASE_KIND_A: usize = 0x1b7_8860;
    pub const FSR_RELEASE_KIND_B: usize = 0x529_c130;
    pub const FSR_APPLY_JITTER: usize = 0x06e_3250;
    pub const TEX_DESC_TO_D3D_DESC: usize = 0x4ec_c7f0;
    pub const XG_CREATE_TEXTURE_COMPUTER: usize = 0x5f3_ff40;
    pub const RDEV_CHECK_HRESULT_FATAL: usize = 0x4e9_b660;
    pub const DISPLAY_MODE_PRE_QUERY: usize = 0x55d_cdfc;
    pub const XMEM_ALLOC: usize = 0x5f3_fd90;
    pub const MEMSET_THUNK: usize = 0x5f4_0580;
    pub const FSR_CONFIG_RESOLUTIONS: usize = 0x575_a260;
    pub const SHADER_PARAM_LOOKUP: usize = 0x08e_8930;
    pub const FFX_CHAIN_DESCS: usize = 0x28f_1b60;
    pub const FSR_SET_PHASE_DIMS: usize = 0x13f_44a0;
    pub const SHADER_PACK_MGR: usize = 0x064_3cd0;
    pub const SHADER_PACK_PUSH_PATH: usize = 0x071_5f40;
    pub const SHADER_LOAD_BY_NAME: usize = 0x1ad_cc20;
    pub const SHADER_PACK_POP_PATH: usize = 0x070_4900;
    pub const SHADER_TECHNIQUE_FIND: usize = 0x4f2_8cd0;
    pub const CMDLIST_OPEN_A: usize = 0x247_4a90;
    pub const CMDLIST_OPEN_B: usize = 0x018_8430;
    pub const CMDLIST_NEED_FLUSH_A: usize = 0x4f2_5d00;
    pub const CMDLIST_NEED_FLUSH_B: usize = 0x4e8_8f60;
    pub const CMDLIST_SUBMIT_A: usize = 0x56a_4940;
    pub const CMDLIST_SUBMIT_B: usize = 0x005_6cb0;
    pub const CMDLIST_WAIT_FLAG: usize = 0x003_7a50;
    pub const XMEM_ALLOC_PHYS_PAGES: usize = 0x5f3_fcd0;
    pub const D3D12_SERIALIZE_VERSIONED_RS: usize = 0x5f3_fdb0;
    pub const RWLOCK_WAIT: usize = 0x000_6180;
    pub const PSO_HASH_KEY: usize = 0x4ef_d510;
    pub const DS_STENCIL_ACTIVE: usize = 0x11b_c9b0;
    pub const RWLOCK_RELEASE_READ: usize = 0x032_3580;
    pub const RTAS_FLUSH_BARRIERS: usize = 0x4da_6190;
    pub const RTAS_TRANSITION_BUF: usize = 0x4dc_0070;

    // ── Globals & IAT slots ─────────────────────────────────────────────────
    pub const FSR_VRAM_TOTAL: usize = 0x7bb_4908;
    pub const WRITEBACK_PTR_0: usize = 0x77a_e318;
    pub const WRITEBACK_PTR_1: usize = 0x77a_e320;
    pub const WRITEBACK_PTR_2: usize = 0x77a_e328;
    pub const WRITEBACK_LEN_0: usize = 0x77a_e348;
    pub const WRITEBACK_LEN_1: usize = 0x77a_e350;
    pub const WRITEBACK_LEN_2: usize = 0x77a_e358;
    pub const WRITEBACK_PTR_3: usize = 0x77a_e390;
    pub const WRITEBACK_LEN_3: usize = 0x77a_e398;
    pub const FLUSH_OBJ: usize = 0x875_9ff8;
    pub const FLUSH_STATE_STRUCT: usize = 0x75e_0e90;
    pub const DEVICE: usize = 0x875_9d00;
    pub const DEVICE_ACTIVE_FLAG: usize = 0x75d_f0d8;
    pub const VIEWPORT_INDEX: usize = 0xa21_0d10;
    pub const DISPLAY_IID: usize = 0x61e_ce88;
    pub const DISPLAY_120HZ_FLAG: usize = 0x760_e660;
    pub const DISPLAY_REFRESH_PACKED: usize = 0xa94_38d4;
    pub const XMEM_POOL_ATTR_FLAG: usize = 0x9ae_a508;
    pub const STR_FSR_CREATE_MASKS: usize = 0x677_bdcd;
    pub const BVH_BUILDER: usize = 0x75d_f0a8;
    pub const WINDOW_A: usize = 0x9e1_dac0;
    pub const WINDOW_SIZE: usize = 0x9e1_dac8;
    pub const WINDOW_B: usize = 0x9e1_dad0;
    pub const PHYS_POOL_TOTAL_PAGES: usize = 0x71b_63d8;
    pub const PHYS_POOL_FREE_PAGES: usize = 0x71b_63e0;
    pub const PHYS_POOL_PAGES_PTR: usize = 0x71b_63e8;
    pub const PHYS_POOL_SLOT_A_PTR: usize = 0x71b_63f0;
    pub const PHYS_POOL_SLOT_B_PTR: usize = 0x71b_63f8;
    pub const PHYS_POOL_FREELIST_PTR: usize = 0x71b_6400;
    pub const PHYS_POOL_FREELIST_HEAD: usize = 0x71b_6408;
    pub const PSO_RAST_TABLE: usize = 0x75a_5070;
    pub const PSO_DS_TABLE: usize = 0x75a_58c0;
    pub const PSO_BLEND_TABLE: usize = 0x75a_7ed0;
    pub const IID_PIPELINE_STATE: usize = 0x61e_06b8;
    pub const RTAS_TLAS_SLOTS: usize = 0x75a_4810;
    pub const RTAS_TLAS_TOGGLE: usize = 0x75a_4824;
    pub const RTAS_POSTBUILD_BUF: usize = 0x75e_7628;

    // IAT slots (each holds a resolved `usize` function pointer)
    pub const IAT_VIRTUAL_ALLOC: usize = 0x679_3a68;
    pub const IAT_BVH_BUILD_BATCHED: usize = 0x679_3f88;
    pub const IAT_BVH_REHYDRATE_BATCHED: usize = 0x679_3fa0;
    pub const IAT_BVH_SET_64BIT_MORTON: usize = 0x679_3fa8;
}

/// Resolved global & IAT addresses for one mapped title image (or synthetic test buffer).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Addresses {
    pub fsr_vram_total: usize,
    pub writeback_ptr_0: usize,
    pub writeback_ptr_1: usize,
    pub writeback_ptr_2: usize,
    pub writeback_len_0: usize,
    pub writeback_len_1: usize,
    pub writeback_len_2: usize,
    pub writeback_ptr_3: usize,
    pub writeback_len_3: usize,
    pub flush_obj: usize,
    pub flush_state_struct: usize,
    pub device: usize,
    pub device_active_flag: usize,
    pub viewport_index: usize,
    pub display_iid: usize,
    pub display_120hz_flag: usize,
    pub display_refresh_packed: usize,
    pub xmem_pool_attr_flag: usize,
    pub str_fsr_create_masks: usize,
    pub bvh_builder: usize,
    pub window_a: usize,
    pub window_size: usize,
    pub window_b: usize,
    pub phys_pool_total_pages: usize,
    pub phys_pool_free_pages: usize,
    pub phys_pool_pages_ptr: usize,
    pub phys_pool_slot_a_ptr: usize,
    pub phys_pool_slot_b_ptr: usize,
    pub phys_pool_freelist_ptr: usize,
    pub phys_pool_freelist_head: usize,
    pub pso_rast_table: usize,
    pub pso_ds_table: usize,
    pub pso_blend_table: usize,
    pub iid_pipeline_state: usize,
    pub rtas_tlas_slots: usize,
    pub rtas_tlas_toggle: usize,
    pub rtas_postbuild_buf: usize,
    pub iat_virtual_alloc: usize,
    pub iat_bvh_build_batched: usize,
    pub iat_bvh_rehydrate_batched: usize,
    pub iat_bvh_set_64bit_morton: usize,
}

impl Addresses {
    pub const fn from_image(base: usize) -> Self {
        Self {
            fsr_vram_total: base + title_rva::FSR_VRAM_TOTAL,
            writeback_ptr_0: base + title_rva::WRITEBACK_PTR_0,
            writeback_ptr_1: base + title_rva::WRITEBACK_PTR_1,
            writeback_ptr_2: base + title_rva::WRITEBACK_PTR_2,
            writeback_len_0: base + title_rva::WRITEBACK_LEN_0,
            writeback_len_1: base + title_rva::WRITEBACK_LEN_1,
            writeback_len_2: base + title_rva::WRITEBACK_LEN_2,
            writeback_ptr_3: base + title_rva::WRITEBACK_PTR_3,
            writeback_len_3: base + title_rva::WRITEBACK_LEN_3,
            flush_obj: base + title_rva::FLUSH_OBJ,
            flush_state_struct: base + title_rva::FLUSH_STATE_STRUCT,
            device: base + title_rva::DEVICE,
            device_active_flag: base + title_rva::DEVICE_ACTIVE_FLAG,
            viewport_index: base + title_rva::VIEWPORT_INDEX,
            display_iid: base + title_rva::DISPLAY_IID,
            display_120hz_flag: base + title_rva::DISPLAY_120HZ_FLAG,
            display_refresh_packed: base + title_rva::DISPLAY_REFRESH_PACKED,
            xmem_pool_attr_flag: base + title_rva::XMEM_POOL_ATTR_FLAG,
            str_fsr_create_masks: base + title_rva::STR_FSR_CREATE_MASKS,
            bvh_builder: base + title_rva::BVH_BUILDER,
            window_a: base + title_rva::WINDOW_A,
            window_size: base + title_rva::WINDOW_SIZE,
            window_b: base + title_rva::WINDOW_B,
            phys_pool_total_pages: base + title_rva::PHYS_POOL_TOTAL_PAGES,
            phys_pool_free_pages: base + title_rva::PHYS_POOL_FREE_PAGES,
            phys_pool_pages_ptr: base + title_rva::PHYS_POOL_PAGES_PTR,
            phys_pool_slot_a_ptr: base + title_rva::PHYS_POOL_SLOT_A_PTR,
            phys_pool_slot_b_ptr: base + title_rva::PHYS_POOL_SLOT_B_PTR,
            phys_pool_freelist_ptr: base + title_rva::PHYS_POOL_FREELIST_PTR,
            phys_pool_freelist_head: base + title_rva::PHYS_POOL_FREELIST_HEAD,
            pso_rast_table: base + title_rva::PSO_RAST_TABLE,
            pso_ds_table: base + title_rva::PSO_DS_TABLE,
            pso_blend_table: base + title_rva::PSO_BLEND_TABLE,
            iid_pipeline_state: base + title_rva::IID_PIPELINE_STATE,
            rtas_tlas_slots: base + title_rva::RTAS_TLAS_SLOTS,
            rtas_tlas_toggle: base + title_rva::RTAS_TLAS_TOGGLE,
            rtas_postbuild_buf: base + title_rva::RTAS_POSTBUILD_BUF,
            iat_virtual_alloc: base + title_rva::IAT_VIRTUAL_ALLOC,
            iat_bvh_build_batched: base + title_rva::IAT_BVH_BUILD_BATCHED,
            iat_bvh_rehydrate_batched: base + title_rva::IAT_BVH_REHYDRATE_BATCHED,
            iat_bvh_set_64bit_morton: base + title_rva::IAT_BVH_SET_64BIT_MORTON,
        }
    }
}

// ── Win64 ABI function pointer typedefs ─────────────────────────────────────

pub type VoidFn = unsafe extern "win64" fn();
pub type PtrFn = unsafe extern "win64" fn(u64);
pub type PtrRetU64Fn = unsafe extern "win64" fn(u64) -> u64;
pub type PtrRetU8Fn = unsafe extern "win64" fn(u64) -> u8;
pub type VoidRetU64Fn = unsafe extern "win64" fn() -> u64;
pub type PtrPtrFn = unsafe extern "win64" fn(u64, u64);
pub type PtrU32RetU64Fn = unsafe extern "win64" fn(u64, u32) -> u64;
pub type PtrU32U32Fn = unsafe extern "win64" fn(u64, u32, u32);
pub type FfxCreateCtxFn = unsafe extern "win64" fn(u64, u64, u64) -> u32;
pub type FfxDestroyCtxFn = unsafe extern "win64" fn(u64, u64) -> u32;
pub type FfxQueryFn = unsafe extern "win64" fn(u64, u64) -> u32;
pub type FfxChainDescsFn = unsafe extern "win64" fn(u64, u64, u64) -> u64;
pub type TexDescToD3dFn = unsafe extern "win64" fn(u64, u64, u32, u8);
pub type XgCreateComputerFn = unsafe extern "win64" fn(u64, *mut u64) -> i32;
pub type CheckHresultFn = unsafe extern "win64" fn(i32) -> i32;
pub type DisplayPreQueryFn = unsafe extern "win64" fn(u32, u64) -> u32;
pub type XMemAllocFn = unsafe extern "win64" fn(u64, u64) -> u64;
pub type MemsetFn = unsafe extern "win64" fn(u64, i32, u64) -> u64;
pub type FsrConfigResFn = unsafe extern "win64" fn(u32, u32, u32, u32);
pub type ShaderParamLookupFn = unsafe extern "win64" fn(u32, u8) -> u16;
pub type ShaderTechniqueFindFn = unsafe extern "win64" fn(u64, u16, u32) -> u8;
pub type CmdlistWaitFlagFn = unsafe extern "win64" fn(u64, u8, u8);
pub type XMemAllocPhysFn = unsafe extern "win64" fn(u32, *mut u64, u64) -> i32;
pub type SerializeVersionedRsFn = unsafe extern "win64" fn(*const c_void, *mut *mut c_void, *mut *mut c_void) -> i32;
pub type RwlockWaitFn = unsafe extern "win64" fn(u64, u32, *mut u64) -> u8;
pub type RtasTransitionBufFn = unsafe extern "win64" fn(u64, u64, u32, u32, *const [u8; 6]);

// IAT function pointer types
pub type VirtualAllocFn = unsafe extern "win64" fn(u64, u64, u32, u32) -> u64;
pub type BvhRehydrateBatchedFn = unsafe extern "win64" fn(u64, u64, u32, *const c_void, *const u64) -> i32;
pub type BvhBuildBatchedFn = unsafe extern "win64" fn(u64, u64, u32, *const c_void);
pub type BvhSet64BitMortonFn = unsafe extern "win64" fn(u64, u8);

// COM vtable call types
type ComQiFn = unsafe extern "win64" fn(u64, u64, *mut u64) -> i32;
type ComAddRefReleaseFn = unsafe extern "win64" fn(u64) -> u32;
type ComGetAdapterFn = unsafe extern "win64" fn(u64, *mut u64) -> i32;
type ComEnumOutputsFn = unsafe extern "win64" fn(u64, u32, *mut u64) -> i32;
type ComGetDisplayModesFn = unsafe extern "win64" fn(u64, u32, u32, *mut u32, *mut [u8; 32]) -> i32;
type ComFlushObjB8Fn = unsafe extern "win64" fn(u64, u32);
type ComFlushObjC0Fn = unsafe extern "win64" fn(u64);
type ComDev278Fn = unsafe extern "win64" fn(u64, u32, u32, u32, u32) -> i32;
type ComXgTilingFn = unsafe extern "win64" fn(u64, *mut u32, *mut [u8; 12], *mut [u8; 12], *mut u32, u32, *mut [u8; 12]);
type ComResourceBarrierFn = unsafe extern "win64" fn(u64, u32, *const [u64; 4]);
type ComCopyBufferRegionFn = unsafe extern "win64" fn(u64, u64, u64, u64, u64, u64);
type ComClonePsoFn = unsafe extern "win64" fn(u64, u64, u32, *const c_void, u64, *mut u64) -> i32;

/// Title helper entry points still invoked by Step 5 Batch 4 native bodies.
#[derive(Clone, Copy)]
pub struct Step5B4Title {
    pub ffx_init_header: PtrRetU64Fn,
    pub fsr_pre_query: PtrFn,
    pub ffx_create_context: FfxCreateCtxFn,
    pub ffx_destroy_context: FfxDestroyCtxFn,
    pub ffx_query: FfxQueryFn,
    pub xmem_cache_writeback_range: PtrPtrFn,
    pub gpu_pool_flush_finish: VoidFn,
    pub flush_hook_a: VoidFn,
    pub flush_hook_b: VoidFn,
    pub flush_hook_c: VoidFn,
    pub flush_hook_d: VoidFn,
    pub flush_state_reset: PtrFn,
    pub flush_hook_e: VoidFn,
    pub fsr_teardown_begin: PtrFn,
    pub fsr_teardown_end: VoidFn,
    pub fsr_release_kind_a: PtrFn,
    pub fsr_release_kind_b: PtrFn,
    pub fsr_apply_jitter: PtrPtrFn,
    pub tex_desc_to_d3d_desc: TexDescToD3dFn,
    pub xg_create_texture_computer: XgCreateComputerFn,
    pub rdev_check_hresult_fatal: CheckHresultFn,
    pub display_mode_pre_query: DisplayPreQueryFn,
    pub xmem_alloc: XMemAllocFn,
    pub memset_thunk: MemsetFn,
    pub fsr_config_resolutions: FsrConfigResFn,
    pub shader_param_lookup: ShaderParamLookupFn,
    pub ffx_chain_descs: FfxChainDescsFn,
    pub fsr_set_phase_dims: PtrU32U32Fn,
    pub shader_pack_mgr: VoidRetU64Fn,
    pub shader_pack_push_path: PtrPtrFn,
    pub shader_load_by_name: PtrU32RetU64Fn,
    pub shader_pack_pop_path: PtrFn,
    pub shader_technique_find: ShaderTechniqueFindFn,
    pub cmdlist_open_a: PtrFn,
    pub cmdlist_open_b: PtrFn,
    pub cmdlist_need_flush_a: PtrRetU8Fn,
    pub cmdlist_need_flush_b: PtrRetU8Fn,
    pub cmdlist_submit_a: PtrFn,
    pub cmdlist_submit_b: PtrFn,
    pub cmdlist_wait_flag: CmdlistWaitFlagFn,
    pub xmem_alloc_phys_pages: XMemAllocPhysFn,
    pub d3d12_serialize_versioned_rs: SerializeVersionedRsFn,
    pub rwlock_wait: RwlockWaitFn,
    pub pso_hash_key: PtrRetU64Fn,
    pub ds_stencil_active: PtrRetU8Fn,
    pub rwlock_release_read: PtrFn,
    pub rtas_flush_barriers: PtrFn,
    pub rtas_transition_buf: RtasTransitionBufFn,
}

impl Step5B4Title {
    /// Resolves every title helper address relative to a mapped `scarlett.exe` image at `base`.
    ///
    /// # Safety
    /// `base` must point to the verified `scarlett.exe` image whose prologues matched.
    pub unsafe fn from_image(base: usize) -> Self {
        use std::mem::transmute as f;
        unsafe {
            Self {
                ffx_init_header: f::<usize, PtrRetU64Fn>(base + title_rva::FFX_INIT_HEADER),
                fsr_pre_query: f::<usize, PtrFn>(base + title_rva::FSR_PRE_QUERY),
                ffx_create_context: f::<usize, FfxCreateCtxFn>(base + title_rva::FFX_CREATE_CONTEXT),
                ffx_destroy_context: f::<usize, FfxDestroyCtxFn>(base + title_rva::FFX_DESTROY_CONTEXT),
                ffx_query: f::<usize, FfxQueryFn>(base + title_rva::FFX_QUERY),
                xmem_cache_writeback_range: f::<usize, PtrPtrFn>(base + title_rva::XMEM_CACHE_WRITEBACK_RANGE),
                gpu_pool_flush_finish: f::<usize, VoidFn>(base + title_rva::GPU_POOL_FLUSH_FINISH),
                flush_hook_a: f::<usize, VoidFn>(base + title_rva::FLUSH_HOOK_A),
                flush_hook_b: f::<usize, VoidFn>(base + title_rva::FLUSH_HOOK_B),
                flush_hook_c: f::<usize, VoidFn>(base + title_rva::FLUSH_HOOK_C),
                flush_hook_d: f::<usize, VoidFn>(base + title_rva::FLUSH_HOOK_D),
                flush_state_reset: f::<usize, PtrFn>(base + title_rva::FLUSH_STATE_RESET),
                flush_hook_e: f::<usize, VoidFn>(base + title_rva::FLUSH_HOOK_E),
                fsr_teardown_begin: f::<usize, PtrFn>(base + title_rva::FSR_TEARDOWN_BEGIN),
                fsr_teardown_end: f::<usize, VoidFn>(base + title_rva::FSR_TEARDOWN_END),
                fsr_release_kind_a: f::<usize, PtrFn>(base + title_rva::FSR_RELEASE_KIND_A),
                fsr_release_kind_b: f::<usize, PtrFn>(base + title_rva::FSR_RELEASE_KIND_B),
                fsr_apply_jitter: f::<usize, PtrPtrFn>(base + title_rva::FSR_APPLY_JITTER),
                tex_desc_to_d3d_desc: f::<usize, TexDescToD3dFn>(base + title_rva::TEX_DESC_TO_D3D_DESC),
                xg_create_texture_computer: f::<usize, XgCreateComputerFn>(base + title_rva::XG_CREATE_TEXTURE_COMPUTER),
                rdev_check_hresult_fatal: f::<usize, CheckHresultFn>(base + title_rva::RDEV_CHECK_HRESULT_FATAL),
                display_mode_pre_query: f::<usize, DisplayPreQueryFn>(base + title_rva::DISPLAY_MODE_PRE_QUERY),
                xmem_alloc: f::<usize, XMemAllocFn>(base + title_rva::XMEM_ALLOC),
                memset_thunk: f::<usize, MemsetFn>(base + title_rva::MEMSET_THUNK),
                fsr_config_resolutions: f::<usize, FsrConfigResFn>(base + title_rva::FSR_CONFIG_RESOLUTIONS),
                shader_param_lookup: f::<usize, ShaderParamLookupFn>(base + title_rva::SHADER_PARAM_LOOKUP),
                ffx_chain_descs: f::<usize, FfxChainDescsFn>(base + title_rva::FFX_CHAIN_DESCS),
                fsr_set_phase_dims: f::<usize, PtrU32U32Fn>(base + title_rva::FSR_SET_PHASE_DIMS),
                shader_pack_mgr: f::<usize, VoidRetU64Fn>(base + title_rva::SHADER_PACK_MGR),
                shader_pack_push_path: f::<usize, PtrPtrFn>(base + title_rva::SHADER_PACK_PUSH_PATH),
                shader_load_by_name: f::<usize, PtrU32RetU64Fn>(base + title_rva::SHADER_LOAD_BY_NAME),
                shader_pack_pop_path: f::<usize, PtrFn>(base + title_rva::SHADER_PACK_POP_PATH),
                shader_technique_find: f::<usize, ShaderTechniqueFindFn>(base + title_rva::SHADER_TECHNIQUE_FIND),
                cmdlist_open_a: f::<usize, PtrFn>(base + title_rva::CMDLIST_OPEN_A),
                cmdlist_open_b: f::<usize, PtrFn>(base + title_rva::CMDLIST_OPEN_B),
                cmdlist_need_flush_a: f::<usize, PtrRetU8Fn>(base + title_rva::CMDLIST_NEED_FLUSH_A),
                cmdlist_need_flush_b: f::<usize, PtrRetU8Fn>(base + title_rva::CMDLIST_NEED_FLUSH_B),
                cmdlist_submit_a: f::<usize, PtrFn>(base + title_rva::CMDLIST_SUBMIT_A),
                cmdlist_submit_b: f::<usize, PtrFn>(base + title_rva::CMDLIST_SUBMIT_B),
                cmdlist_wait_flag: f::<usize, CmdlistWaitFlagFn>(base + title_rva::CMDLIST_WAIT_FLAG),
                xmem_alloc_phys_pages: f::<usize, XMemAllocPhysFn>(base + title_rva::XMEM_ALLOC_PHYS_PAGES),
                d3d12_serialize_versioned_rs: f::<usize, SerializeVersionedRsFn>(
                    base + title_rva::D3D12_SERIALIZE_VERSIONED_RS,
                ),
                rwlock_wait: f::<usize, RwlockWaitFn>(base + title_rva::RWLOCK_WAIT),
                pso_hash_key: f::<usize, PtrRetU64Fn>(base + title_rva::PSO_HASH_KEY),
                ds_stencil_active: f::<usize, PtrRetU8Fn>(base + title_rva::DS_STENCIL_ACTIVE),
                rwlock_release_read: f::<usize, PtrFn>(base + title_rva::RWLOCK_RELEASE_READ),
                rtas_flush_barriers: f::<usize, PtrFn>(base + title_rva::RTAS_FLUSH_BARRIERS),
                rtas_transition_buf: f::<usize, RtasTransitionBufFn>(base + title_rva::RTAS_TRANSITION_BUF),
            }
        }
    }
}

fn default_trap() {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::asm!("int3", options(nostack, nomem));
    }
    #[cfg(not(target_arch = "x86_64"))]
    std::process::abort();
}

/// D3D12 Versioned Root Signature 1.1 structures matching Win64 ABI layout byte-for-byte.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DescriptorRange1 {
    pub range_type: u32,
    pub num_descriptors: u32,
    pub base_shader_register: u32,
    pub register_space: u32,
    pub flags: u32,
    pub offset_in_descriptors_from_table_start: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RootParameter1 {
    pub parameter_type: u32,
    pub _pad0: u32,
    /// Union payload (16 bytes):
    /// - DescriptorTable (0): `u32 num_ranges`, `u32 pad`, `*const DescriptorRange1`
    /// - Constants (1): `u32 shader_register`, `u32 register_space`, `u32 num_32bit_values`, `u32 pad`
    /// - SRV (3) / UAV (4): `u32 shader_register`, `u32 register_space`, `u32 flags`, `u32 pad`
    pub u0: u32,
    pub u1: u32,
    pub u2: u64,
    pub shader_visibility: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StaticSamplerDesc {
    pub filter: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison_func: u32,
    pub border_color: u32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub shader_register: u32,
    pub register_space: u32,
    pub shader_visibility: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VersionedRootSignatureDesc11 {
    pub version: u32,
    pub _pad0: u32,
    pub num_parameters: u32,
    pub _pad1: u32,
    pub parameters: *const RootParameter1,
    pub num_static_samplers: u32,
    pub _pad2: u32,
    pub static_samplers: *const StaticSamplerDesc,
    pub flags: u32,
    pub _pad3: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct RtasRehydrateDesc {
    dest_va: u64,
    inputs_0: u64,
    inputs_1: u64,
    inputs_2: u64,
    source_va: u64,
    scratch_va: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct RtasBuildDesc {
    dest_va: u64,
    inputs_0: u64,
    inputs_1: u64,
    inputs_2: u64,
    source_va: u64,
    scratch_va: u64,
    num_postbuild_descs: u32,
    _pad0: u32,
    postbuild_descs: u64,
    _reserved: [u64; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct RtasPostbuildInfoDesc {
    dest_va: u64,
    info_type: u32,
    _pad0: u32,
}

const _: () = assert!(std::mem::size_of::<DescriptorRange1>() == 0x18);
const _: () = assert!(std::mem::size_of::<RootParameter1>() == 0x20);
const _: () = assert!(std::mem::size_of::<StaticSamplerDesc>() == 0x34);
const _: () = assert!(std::mem::size_of::<VersionedRootSignatureDesc11>() == 0x30);
const _: () = assert!(std::mem::size_of::<RtasRehydrateDesc>() == 0x30);
const _: () = assert!(std::mem::size_of::<RtasBuildDesc>() == 0x50);
const _: () = assert!(std::mem::size_of::<RtasPostbuildInfoDesc>() == 0x10);

/// Decodes the 21-byte XOR-obfuscated shader-pack path used by `0x28ef1d0`
/// (`"platform:/shaders/v2\0"`).
pub fn decode_fsr_shader_pack_path() -> [u8; 21] {
    const ENC: [u8; 21] = [
        0x26, 0x3b, 0x39, 0x2d, 0x3c, 0x34, 0x2e, 0x30,
        0x64, 0x70, 0x13, 0x09, 0x03, 0x07, 0x01, 0x17,
        0x15, 0x48, 0x1e, 0x5b, 0x6a,
    ];
    let mut out = [0u8; 21];
    for (i, (&b, dst)) in ENC.iter().zip(out.iter_mut()).enumerate() {
        *dst = b ^ (i as u8).wrapping_add(0x56);
    }
    out
}

/// Computes the exact R2 quasi-random jitter pair matching `0x28ef560` (`flag == 1` path).
pub fn fsr_r2_jitter(frame_index: u32) -> (f32, f32) {
    let u = (frame_index as u64) as f32;
    let c_x = f32::from_bits(0x3f41_3fa9); // 0.7548776268959045
    let c_y = f32::from_bits(0x3f11_e10d); // 0.5698402523994446
    let fx = c_x.mul_add(u, 0.5f32);
    let fy = u.mul_add(c_y, 0.5f32);
    let jx = (fx - fx.trunc()) + (-0.5f32);
    let jy = (fy - fy.trunc()) + (-0.5f32);
    (jx, jy)
}

#[inline]
unsafe fn read_u8(addr: usize) -> u8 {
    unsafe { std::ptr::read(addr as *const u8) }
}
#[inline]
unsafe fn write_u8(addr: usize, val: u8) {
    unsafe { std::ptr::write(addr as *mut u8, val) };
}
#[inline]
unsafe fn read_u16(addr: usize) -> u16 {
    unsafe { std::ptr::read_unaligned(addr as *const u16) }
}
#[inline]
unsafe fn write_u16(addr: usize, val: u16) {
    unsafe { std::ptr::write_unaligned(addr as *mut u16, val) };
}
#[inline]
unsafe fn read_u32(addr: usize) -> u32 {
    unsafe { std::ptr::read_unaligned(addr as *const u32) }
}
#[inline]
unsafe fn write_u32(addr: usize, val: u32) {
    unsafe { std::ptr::write_unaligned(addr as *mut u32, val) };
}
#[inline]
unsafe fn read_i32(addr: usize) -> i32 {
    unsafe { std::ptr::read_unaligned(addr as *const i32) }
}
#[inline]
unsafe fn write_f32(addr: usize, val: f32) {
    unsafe { std::ptr::write_unaligned(addr as *mut f32, val) };
}
#[inline]
unsafe fn read_u64(addr: usize) -> u64 {
    unsafe { std::ptr::read_unaligned(addr as *const u64) }
}
#[inline]
unsafe fn write_u64(addr: usize, val: u64) {
    unsafe { std::ptr::write_unaligned(addr as *mut u64, val) };
}

#[inline]
unsafe fn vtable_fn<T: Copy>(obj: u64, slot_byte_off: usize) -> T {
    let vtbl = unsafe { read_u64(obj as usize) } as usize;
    let fp = unsafe { read_u64(vtbl + slot_byte_off) } as usize;
    unsafe { std::mem::transmute_copy(&fp) }
}

#[inline]
unsafe fn iat_fn<T: Copy>(iat_slot_addr: usize) -> T {
    let fp = unsafe { read_u64(iat_slot_addr) } as usize;
    unsafe { std::mem::transmute_copy(&fp) }
}

/// Optional host hook for `0x2678250` (`xmem_cache_writeback_gpu_pools`), wired
/// only when `LARP_WRITEBACK_TIMING=1` or `LARP_WRITEBACK_FAST=1` (zero cost when `None`).
pub type WritebackGpuPoolsFn = unsafe extern "system" fn(
    pools: *const (u64, u64),
    count: usize,
    fallback_writeback: PtrPtrFn,
    finish: VoidFn,
);

/// Live runtime state backing all 15 Batch 4 native entries.
#[derive(Clone, Copy)]
pub struct Step5B4Runtime {
    pub title: Step5B4Title,
    pub at: Addresses,
    pub trap: fn(),
    pub writeback_gpu_pools: Option<WritebackGpuPoolsFn>,
}

static RUNTIME: RuntimeCell<Step5B4Runtime> = RuntimeCell::new();

impl Step5B4Runtime {
    pub fn new(title: Step5B4Title, at: Addresses) -> Self {
        Self { title, at, trap: default_trap, writeback_gpu_pools: None }
    }

    /// `0x28f0610` (`88 B`): queries FSR3 VRAM usage (`0x10008`) and adds it to `g_fsr_vram_total`.
    pub unsafe fn run_fsr_query_vram_usage(&self, fsr_ctx: u64) {
        unsafe {
            (self.title.fsr_pre_query)(fsr_ctx);
            let mut out_vram = [0u64; 2];
            let mut query: [u64; 3] = [0x10008, 0, out_vram.as_mut_ptr() as u64];
            (self.title.ffx_init_header)(query.as_mut_ptr() as u64);
            (self.title.ffx_query)(fsr_ctx.wrapping_add(0x128), query.as_mut_ptr() as u64);
            let prev = read_u64(self.at.fsr_vram_total);
            write_u64(self.at.fsr_vram_total, prev.wrapping_add(out_vram[0]));
        }
    }

    /// `0x2678250` (`89 B`): flushes 4 GPU pool cache ranges via `xmem_cache_writeback_range`
    /// and calls `0x44b6a0`, returning `1`.
    pub unsafe fn run_xmem_cache_writeback_gpu_pools(&self) -> u8 {
        unsafe {
            let pools: [(u64, u64); 4] = [
                (read_u64(self.at.writeback_ptr_0), read_u32(self.at.writeback_len_0) as u64),
                (read_u64(self.at.writeback_ptr_1), read_u32(self.at.writeback_len_1) as u64),
                (read_u64(self.at.writeback_ptr_2), read_u32(self.at.writeback_len_2) as u64),
                (read_u64(self.at.writeback_ptr_3), read_u64(self.at.writeback_len_3)),
            ];
            if let Some(hook) = self.writeback_gpu_pools {
                hook(
                    pools.as_ptr(),
                    pools.len(),
                    self.title.xmem_cache_writeback_range,
                    self.title.gpu_pool_flush_finish,
                );
            } else {
                for (ptr, len) in pools {
                    (self.title.xmem_cache_writeback_range)(ptr, len);
                }
                (self.title.gpu_pool_flush_finish)();
            }
        }
        1
    }

    /// `0x2490080` (`126 B`): flushes queues, invokes `flush_obj` slots `0xb8`/`0xc0`,
    /// resets state struct `0x75e0e90`, calls `device->vtable[0x278](2, 0, 0, 0)`, clears
    /// active flag `0x75df0d8`, and tail-calls `0x2218950`.
    pub unsafe fn run_gfx_device_flush_and_suspend(&self) {
        unsafe {
            (self.title.flush_hook_a)();
            (self.title.flush_hook_b)();
            (self.title.flush_hook_c)();
            let obj0 = read_u64(self.at.flush_obj);
            let fn_b8: ComFlushObjB8Fn = vtable_fn(obj0, 0xb8);
            fn_b8(obj0, 0);
            (self.title.flush_hook_d)();
            let obj1 = read_u64(self.at.flush_obj);
            let fn_c0: ComFlushObjC0Fn = vtable_fn(obj1, 0xc0);
            fn_c0(obj1);
            (self.title.flush_state_reset)(self.at.flush_state_struct as u64);
            let dev = read_u64(self.at.device);
            let fn_278: ComDev278Fn = vtable_fn(dev, 0x278);
            let hr = fn_278(dev, 2, 0, 0, 0);
            if hr < 0 {
                (self.trap)();
            }
            write_u8(self.at.device_active_flag, 0);
            (self.title.flush_hook_e)();
        }
    }

    /// `0x28ef470` (`188 B`): releases 5 optional FSR3 sub-objects, destroys the FFX context,
    /// and invokes teardown begin/end helpers.
    pub unsafe fn run_fsr_destroy_context(&self, fsr_ctx: u64) {
        unsafe {
            (self.title.fsr_teardown_begin)(fsr_ctx);
            let base = fsr_ctx as usize;
            let p_b8 = read_u64(base + 0xb8);
            if p_b8 != 0 {
                (self.title.fsr_release_kind_a)(p_b8);
                write_u64(base + 0xb8, 0);
            }
            let p_b0 = read_u64(base + 0xb0);
            if p_b0 != 0 {
                (self.title.fsr_release_kind_b)(p_b0);
                write_u64(base + 0xb0, 0);
            }
            let p_d0 = read_u64(base + 0xd0);
            if p_d0 != 0 {
                (self.title.fsr_release_kind_a)(p_d0);
                write_u64(base + 0xd0, 0);
            }
            let p_c8 = read_u64(base + 0xc8);
            if p_c8 != 0 {
                (self.title.fsr_release_kind_b)(p_c8);
                write_u64(base + 0xc8, 0);
            }
            let p_150 = read_u64(base + 0x150);
            if p_150 != 0 {
                (self.title.fsr_release_kind_b)(p_150);
                write_u64(base + 0x150, 0);
            }
            (self.title.ffx_destroy_context)(fsr_ctx.wrapping_add(0x128), 0);
            write_u64(base + 0x128, 0);
            (self.title.fsr_teardown_end)();
        }
    }

    /// `0x28ef560` (`280 B`): computes FSR3 jitter (R2 formula when `flag == 1`, else
    /// `ffxQuery(0x10005)`), stores `(jx, jy)` into viewport slot, and calls `0x6e3250`.
    pub unsafe fn run_fsr_update_jitter(&self, fsr_ctx: u64) {
        unsafe {
            let vp = read_i32(self.at.viewport_index) as isize;
            let base = fsr_ctx as usize;
            let slot_off = vp.wrapping_mul(4);
            let frame_idx = read_u32((base as isize).wrapping_add(slot_off).wrapping_add(0x110) as usize);
            let (jx, jy) = if read_u8(base + 0x149) == 1 {
                fsr_r2_jitter(frame_idx)
            } else {
                let mut out_x = 0.0f32;
                let mut out_y = 0.0f32;
                let phase_count = read_u32(base + 0x10c);
                #[repr(C)]
                struct FfxJitterQuery {
                    qtype: u64,
                    pnext: u64,
                    index: u32,
                    phase_count: u32,
                    out_x: *mut f32,
                    out_y: *mut f32,
                }
                let mut q = FfxJitterQuery {
                    qtype: 0x10005,
                    pnext: 0,
                    index: frame_idx,
                    phase_count,
                    out_x: &mut out_x,
                    out_y: &mut out_y,
                };
                (self.title.ffx_init_header)(&mut q as *mut FfxJitterQuery as u64);
                (self.title.ffx_query)(fsr_ctx.wrapping_add(0x128), &mut q as *mut FfxJitterQuery as u64);
                (out_x, out_y)
            };
            write_f32((base as isize).wrapping_add(slot_off).wrapping_add(0x118) as usize, jx);
            write_f32((base as isize).wrapping_add(slot_off).wrapping_add(0x120) as usize, jy);
            let scaled = [jx + jx, jy * -2.0f32];
            (self.title.fsr_apply_jitter)(fsr_ctx, scaled.as_ptr() as u64);
        }
    }

    /// `0x3441f0` (`434 B`): builds packed 32-byte subresource tile info via
    /// `tex_desc_to_d3d_desc_thunk` + `XGCreateTextureComputer` + `computer->vtable[0x50]`.
    pub unsafe fn run_tex_build_subresource_tile_info(&self, tex_desc: u64, out_info: u64) -> u32 {
        unsafe {
            let desc_addr = tex_desc as usize;
            if (read_u8(desc_addr + 0xc) & 0x10) == 0 {
                return 0;
            }
            let mut d3d_desc = [0u8; 64];
            (self.title.tex_desc_to_d3d_desc)(d3d_desc.as_mut_ptr() as u64, tex_desc, 8, 1);
            let mut computer: u64 = 0;
            (self.title.xg_create_texture_computer)(d3d_desc.as_ptr() as u64, &mut computer);

            let mut num_tiles_total: u32 = 0;
            let mut num_subres: u32 = 16;
            let mut packed_mip_info = [0u8; 12];
            let mut tile_shape = [0u8; 12];
            let mut tilings = [[0u8; 12]; 16];

            let get_tiling: ComXgTilingFn = vtable_fn(computer, 0x50);
            get_tiling(
                computer,
                &mut num_tiles_total,
                &mut packed_mip_info,
                &mut tile_shape,
                &mut num_subres,
                0,
                tilings.as_mut_ptr(),
            );
            let release: ComAddRefReleaseFn = vtable_fn(computer, 0x08);
            release(computer);

            let out = out_info as usize;
            std::ptr::write_bytes(out as *mut u8, 0, 32);

            let std_mips = packed_mip_info[0];
            let packed_mips = packed_mip_info[1];
            let total_mips = std_mips.wrapping_add(packed_mips);
            write_u8(out + 0x18, total_mips);
            write_u8(out + 0x19, std_mips);

            let needed = (std_mips as u32) + u32::from(std_mips < total_mips);
            if needed >= 7 {
                return 0;
            }

            let mut sum_tiles: u32 = 0;
            for i in 0..(std_mips as usize) {
                let t = tilings[i];
                let w = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                let h = u16::from_le_bytes([t[4], t[5]]) as u32;
                let start = u16::from_le_bytes([t[8], t[9]]) as u32;
                sum_tiles = sum_tiles.wrapping_add((h & 0xff).wrapping_mul(w));
                let packed = (h << 24) | ((w & 0xff) << 16) | start;
                write_u32(out + i * 4, packed);
            }

            let final_total = read_u8(out + 0x18);
            let final_std = read_u8(out + 0x19);
            write_u16(out + 0x1a, num_tiles_total as u16);

            let dim_kind = read_u8(desc_addr + 6);
            let array_or_depth = read_u16(desc_addr + 4);
            let slices: u32 = if dim_kind == 3 { 1 } else { array_or_depth as u32 };
            let tiles_per_slice = num_tiles_total / slices;
            write_u16(out + 0x1c, tiles_per_slice as u16);
            write_u16(out + 0x1e, if dim_kind == 3 { 1 } else { array_or_depth });

            if final_total > final_std {
                let rem = tiles_per_slice.wrapping_sub(sum_tiles) as u8;
                write_u8(out + (final_std as usize) * 4 + 2, rem);
                let cur_std = read_u8(out + 0x19) as usize;
                write_u8(out + cur_std * 4 + 3, 1);
            }
            1
        }
    }

    /// `0x2481ca0` (`467 B`): queries DXGI adapter/output display modes for 120 Hz (`0x78`),
    /// updates `0x760e660` and `0xa9438d4`, and releases all acquired COM objects.
    pub unsafe fn run_display_query_120hz_support(&self) {
        unsafe {
            write_u8(self.at.display_120hz_flag, 0);
            let dev = read_u64(self.at.device);
            let mut dxgi_dev: u64 = 0;
            let qi: ComQiFn = vtable_fn(dev, 0x00);
            let hr = qi(dev, self.at.display_iid as u64, &mut dxgi_dev);
            (self.title.rdev_check_hresult_fatal)(hr);
            if hr < 0 {
                return;
            }

            let mut adapter: u64 = 0;
            let get_adapter: ComGetAdapterFn = vtable_fn(dxgi_dev, 0x38);
            let hr = get_adapter(dxgi_dev, &mut adapter);
            (self.title.rdev_check_hresult_fatal)(hr);
            if hr >= 0 {
                let mut output: u64 = 0;
                let enum_outputs: ComEnumOutputsFn = vtable_fn(adapter, 0x38);
                let hr = enum_outputs(adapter, 0, &mut output);
                (self.title.rdev_check_hresult_fatal)(hr);
                if hr >= 0 {
                    (self.title.display_mode_pre_query)(0, 0);
                    let mut mode_count: u32 = 0;
                    let get_modes: ComGetDisplayModesFn = vtable_fn(output, 0xa8);
                    let _ = get_modes(output, 0, 0, &mut mode_count, std::ptr::null_mut());
                    if mode_count != 0 {
                        let mut modes = vec![[0u8; 32]; mode_count as usize];
                        let get_modes2: ComGetDisplayModesFn = vtable_fn(output, 0xa8);
                        let hr2 = get_modes2(output, 0, 0, &mut mode_count, modes.as_mut_ptr());
                        (self.title.rdev_check_hresult_fatal)(hr2);
                        if hr2 >= 0 {
                            let n = (mode_count as usize).min(modes.len());
                            for m in &modes[..n] {
                                let hz = u32::from_le_bytes([m[8], m[9], m[10], m[11]]);
                                if hz == 0x78 {
                                    write_u8(self.at.display_120hz_flag, 1);
                                    break;
                                }
                            }
                        }
                    }
                    let packed = if read_u8(self.at.display_120hz_flag) != 0 {
                        0x1_0000_0078u64
                    } else {
                        0x1_0000_003cu64
                    };
                    write_u64(self.at.display_refresh_packed, packed);
                    let rel_out: ComAddRefReleaseFn = vtable_fn(output, 0x10);
                    rel_out(output);
                }
                let rel_adp: ComAddRefReleaseFn = vtable_fn(adapter, 0x10);
                rel_adp(adapter);
            }
            let rel_dev: ComAddRefReleaseFn = vtable_fn(dxgi_dev, 0x10);
            rel_dev(dxgi_dev);
        }
    }

    /// `0x1d6bdf0` (`626 B`): allocates a `0x60000`-byte pool via `XMemAlloc`, zeroes and wires
    /// 8 primary (`+0x00..+0xb8`, counter `+0x480`) and 40 secondary (`+0xc0..+0x478`, counter
    /// `+0x484`) 4 KiB page pairs, returning `0x301` on success or `0` on already-init / OOM.
    pub unsafe fn run_xmem_page_pair_pool_init(&self, pool: u64) -> u32 {
        unsafe {
            let base = pool as usize;
            if read_u64(base + 0x490) != 0 {
                return 0;
            }
            write_u32(base + 0x498, 0x6_0000);
            let attr = if read_u8(self.at.xmem_pool_attr_flag) != 0 {
                0xf081_4000u64
            } else {
                0u64
            };
            let mem = (self.title.xmem_alloc)(0x6_0000, attr);
            write_u64(base + 0x490, mem);
            if mem == 0 {
                return 0;
            }
            for i in 0..8usize {
                let p0 = mem.wrapping_add((i * 0x2000) as u64);
                let p1 = p0.wrapping_add(0x1000);
                write_u64(base + i * 0x18, p0);
                (self.title.memset_thunk)(p0, 0, 0x1000);
                write_u64(base + i * 0x18 + 8, p1);
                (self.title.memset_thunk)(p1, 0, 0x1000);
                let c = read_u32(base + 0x480);
                write_u32(base + 0x480, c.wrapping_add(1));
            }
            let mut cur = mem.wrapping_add(0x1_0000);
            for i in 0..40usize {
                let p0 = cur;
                let p1 = cur.wrapping_add(0x1000);
                write_u64(base + 0xc0 + i * 0x18, p0);
                (self.title.memset_thunk)(p0, 0, 0x1000);
                write_u64(base + 0xc8 + i * 0x18, p1);
                (self.title.memset_thunk)(p1, 0, 0x1000);
                let c = read_u32(base + 0x484);
                write_u32(base + 0x484, c.wrapping_add(1));
                cur = cur.wrapping_add(0x2000);
            }
            // Mirrors `mov bl, 1; mov eax, ebx` after `ebx` exits loop at `0x3c0`: `eax == 0x301`.
            0x301
        }
    }

    /// `0x28ef1d0` (`660 B`): initializes FSR3 context, queries jitter phase count, loads
    /// `"FSRCreateMasks"` from the XOR-decoded shader pack path, and resolves 7 shader params.
    pub unsafe fn run_fsr_init_context(&self, fsr_ctx: u64) {
        unsafe {
            let base = fsr_ctx as usize;
            write_u32(base + 0x108, 0);
            (self.title.fsr_pre_query)(fsr_ctx);

            let rw = read_u32(base + 0xf8);
            let rh = read_u32(base + 0xfc);
            let dw = read_u32(base + 0x100);
            let dh = read_u32(base + 0x104);
            (self.title.fsr_config_resolutions)(rw, rh, dw, dh);

            write_u16(base + 0x228, (self.title.shader_param_lookup)(0xe4eb_dc92, 3));

            let f145 = read_u8(base + 0x145) as u32;
            let f146 = read_u8(base + 0x146) as u32;
            let f147 = read_u8(base + 0x147) as u32;
            let f148 = read_u8(base + 0x148) as u32;
            let flags = ((f146 << 5) | f145).wrapping_add(f147.wrapping_mul(8)) | (f148 << 4);

            #[repr(C)]
            struct FfxCreateCtxDesc {
                ctype: u64,
                pnext: u64,
                flags: u32,
                dims: [u32; 4],
                fp_message: u64,
            }
            #[repr(C)]
            struct FfxBackendDesc {
                ctype: u64,
                pnext: u64,
                device: u64,
            }
            #[repr(C)]
            struct FfxVerOverride {
                ctype: u64,
                pnext: u64,
                version_id: u32,
                pad: u32,
            }
            let mut create_desc = FfxCreateCtxDesc {
                ctype: 0x10000,
                pnext: 0,
                flags,
                dims: [
                    read_u32(base + 0xf8),
                    read_u32(base + 0xfc),
                    read_u32(base + 0x100),
                    read_u32(base + 0x104),
                ],
                fp_message: 0,
            };
            let mut backend_desc = FfxBackendDesc {
                ctype: 0x100_0002,
                pnext: 0,
                device: read_u64(self.at.device),
            };
            let mut ver_override = FfxVerOverride {
                ctype: 0x1000b,
                pnext: 0,
                version_id: 0x100_1001,
                pad: 0,
            };
            (self.title.ffx_chain_descs)(
                &mut create_desc as *mut _ as u64,
                &mut backend_desc as *mut _ as u64,
                &mut ver_override as *mut _ as u64,
            );
            (self.title.ffx_create_context)(
                fsr_ctx.wrapping_add(0x128),
                &create_desc as *const _ as u64,
                0,
            );

            #[repr(C)]
            struct FfxPhaseCountQuery {
                qtype: u64,
                pnext: u64,
                render_w: u32,
                display_w: u32,
                out_count: u64,
            }
            let mut phase_q = FfxPhaseCountQuery {
                qtype: 0x10004,
                pnext: 0,
                render_w: read_u32(base + 0xf8),
                display_w: read_u32(base + 0x100),
                out_count: fsr_ctx.wrapping_add(0x10c),
            };
            (self.title.ffx_init_header)(&mut phase_q as *mut _ as u64);
            (self.title.ffx_query)(fsr_ctx.wrapping_add(0x128), &mut phase_q as *mut _ as u64);

            let override_phase = read_i32(base + 0x22c);
            if override_phase != -1 {
                write_u32(base + 0x10c, override_phase as u32);
            }
            (self.title.fsr_set_phase_dims)(
                fsr_ctx.wrapping_add(0x134),
                read_u32(base + 0xf8),
                read_u32(base + 0x100),
            );

            let mgr = (self.title.shader_pack_mgr)();
            let mut path = decode_fsr_shader_pack_path();
            (self.title.shader_pack_push_path)(mgr, path.as_ptr() as u64);
            path.fill(0);

            let shader = (self.title.shader_load_by_name)(self.at.str_fsr_create_masks as u64, 0);
            write_u64(base + 0xe8, shader);
            let mgr2 = (self.title.shader_pack_mgr)();
            (self.title.shader_pack_pop_path)(mgr2);

            let shader_live = read_u64(base + 0xe8) as usize;
            let tech_table = read_u64(shader_live + 0xc80);
            let tech_count = read_u16(shader_live + 0xcf8);
            let tech_idx = (self.title.shader_technique_find)(tech_table, tech_count, 0x5280_4976);
            write_u8(base + 0xf0, tech_idx);

            write_u16(base + 0xac, (self.title.shader_param_lookup)(0x5d50_c0bd, 3));
            write_u16(base + 0xc0, (self.title.shader_param_lookup)(0x1836_4885, 1));
            write_u16(base + 0xd8, (self.title.shader_param_lookup)(0xb213_3a1f, 1));
            write_u16(base + 0xda, (self.title.shader_param_lookup)(0x62a0_2d56, 0));
            write_u16(base + 0xdc, (self.title.shader_param_lookup)(0xcd7f_345e, 0));
            write_u16(base + 0xde, (self.title.shader_param_lookup)(0xd8c1_3e75, 0));
        }
    }

    /// Shared core for `0xea6c60` (ctx A) and `0x2490a20` (ctx B) batched RTAS rehydration.
    unsafe fn run_rtas_rehydrate_batched_impl(
        &self,
        cmdbuf: u64,
        src_vas: u64,
        dst_vas: u64,
        descs: u64,
        count: u32,
        ctx_back_off: u64,
        flag_back_off: u64,
        open_fn: PtrFn,
        need_flush_fn: PtrRetU8Fn,
        submit_fn: PtrFn,
    ) {
        if count == 0 {
            return;
        }
        unsafe {
            let uav_barrier: [u64; 4] = [2, 0, 0, 0];
            let mut list = read_u64((cmdbuf as usize) + 0x48);
            if list == 0 {
                open_fn(cmdbuf);
                list = read_u64((cmdbuf as usize) + 0x48);
            }
            let ctx = cmdbuf.wrapping_sub(ctx_back_off);
            let mut batch_descs = [RtasRehydrateDesc::default(); 16];
            let mut batch_cpu_ptrs = [0u64; 16];
            let mut batch_len: usize = 0;

            let flush_if_needed = |cmdbuf: u64, ctx: u64| {
                let flag_ptr = read_u64(cmdbuf.wrapping_sub(flag_back_off) as usize) as usize;
                if (read_u32(flag_ptr) & 0x0c00_0000) == 0 && need_flush_fn(ctx) != 0 {
                    let fp = read_u64(cmdbuf.wrapping_sub(flag_back_off) as usize);
                    while (read_u32(fp as usize) & 0x0e00_0000) != 0x0200_0000 {
                        (self.title.cmdlist_wait_flag)(fp, 0, 1);
                    }
                    submit_fn(ctx);
                }
            };

            let win_b = read_u64(self.at.window_b);
            let win_sz = read_u64(self.at.window_size);
            let win_a = read_u64(self.at.window_a);

            for i in 0..(count as usize) {
                let gpu_src = read_u64((src_vas as usize) + i * 8);
                if gpu_src == 0 {
                    continue;
                }
                let mut dst_va = read_u64((dst_vas as usize) + i * 8);
                if dst_va == 0 {
                    continue;
                }
                let cpu_src = if gpu_src >= win_b && gpu_src < win_b.wrapping_add(win_sz) {
                    gpu_src.wrapping_sub(win_b).wrapping_add(win_a)
                } else {
                    gpu_src
                };
                let v20 = read_u64((cpu_src as usize) + 0x20);
                let v28 = read_u64((cpu_src as usize) + 0x28);
                let hdr_off = if v20 < v28 { 0x38u64 } else { v20.wrapping_sub(v28) };
                if (read_u8((cpu_src.wrapping_add(hdr_off) as usize) + 3) & 1) == 0 {
                    continue;
                }
                if batch_len >= 16 {
                    let builder = read_u64(self.at.bvh_builder);
                    let rehydrate: BvhRehydrateBatchedFn = iat_fn(self.at.iat_bvh_rehydrate_batched);
                    let _ = rehydrate(
                        builder,
                        list,
                        batch_len as u32,
                        batch_descs.as_ptr() as *const c_void,
                        batch_cpu_ptrs.as_ptr(),
                    );
                    flush_if_needed(cmdbuf, ctx);
                    list = read_u64((cmdbuf as usize) + 0x48);
                    if list == 0 {
                        open_fn(cmdbuf);
                        list = read_u64((cmdbuf as usize) + 0x48);
                    }
                    dst_va = read_u64((dst_vas as usize) + i * 8);
                    batch_len = 0;
                }
                let dptr = read_u64((descs as usize) + i * 8) as usize;
                batch_cpu_ptrs[batch_len] = cpu_src.wrapping_add(hdr_off);
                batch_descs[batch_len] = RtasRehydrateDesc {
                    dest_va: dst_va,
                    inputs_0: read_u64(dptr + 0x28),
                    inputs_1: read_u64(dptr + 0x30),
                    inputs_2: read_u64(dptr + 0x38),
                    source_va: gpu_src.wrapping_add(hdr_off),
                    scratch_va: 0,
                };
                batch_len += 1;
            }

            if batch_len != 0 {
                let builder = read_u64(self.at.bvh_builder);
                let rehydrate: BvhRehydrateBatchedFn = iat_fn(self.at.iat_bvh_rehydrate_batched);
                let _ = rehydrate(
                    builder,
                    list,
                    batch_len as u32,
                    batch_descs.as_ptr() as *const c_void,
                    batch_cpu_ptrs.as_ptr(),
                );
                flush_if_needed(cmdbuf, ctx);
                let mut barrier_list = read_u64((cmdbuf as usize) + 0x48);
                if barrier_list == 0 {
                    open_fn(cmdbuf);
                    barrier_list = read_u64((cmdbuf as usize) + 0x48);
                }
                let barrier_fn: ComResourceBarrierFn = vtable_fn(barrier_list, 0xd0);
                barrier_fn(barrier_list, 1, &uav_barrier);
            }
        }
    }

    /// `0xea6c60` (`689 B`): batched RTAS rehydration (context A, `-0x12300` / `-0x168`).
    pub unsafe fn run_rtas_rehydrate_batched_a(
        &self,
        cmdbuf: u64,
        src_vas: u64,
        dst_vas: u64,
        descs: u64,
        count: u32,
    ) {
        unsafe {
            self.run_rtas_rehydrate_batched_impl(
                cmdbuf,
                src_vas,
                dst_vas,
                descs,
                count,
                0x12300,
                0x168,
                self.title.cmdlist_open_a,
                self.title.cmdlist_need_flush_a,
                self.title.cmdlist_submit_a,
            );
        }
    }

    /// `0x2490a20` (`689 B`): batched RTAS rehydration (context B, `-0x12780` / `-0x5e8`).
    pub unsafe fn run_rtas_rehydrate_batched_b(
        &self,
        cmdbuf: u64,
        src_vas: u64,
        dst_vas: u64,
        descs: u64,
        count: u32,
    ) {
        unsafe {
            self.run_rtas_rehydrate_batched_impl(
                cmdbuf,
                src_vas,
                dst_vas,
                descs,
                count,
                0x12780,
                0x5e8,
                self.title.cmdlist_open_b,
                self.title.cmdlist_need_flush_b,
                self.title.cmdlist_submit_b,
            );
        }
    }

    /// `0x22163d0` (`1392 B`): allocates physical-page tracking arrays via `VirtualAlloc` +
    /// `XMemAllocatePhysicalPages(0x180)` and initializes the `u16` freelist `[1..=pages]`
    /// with head `0` (replaces the title's 1.1 KB AVX2-unrolled freelist fill loop).
    pub unsafe fn run_phys_page_pool_init(&self, byte_size: u64) {
        if byte_size == 0 {
            return;
        }
        unsafe {
            let rounded = byte_size.wrapping_add(0xffff);
            let pages = rounded >> 16;
            write_u64(self.at.phys_pool_total_pages, pages);
            write_u64(self.at.phys_pool_free_pages, pages);

            let alloc_bytes = pages.wrapping_mul(18);
            let valloc: VirtualAllocFn = iat_fn(self.at.iat_virtual_alloc);
            let base_ptr = valloc(0, alloc_bytes, 0x3000, 4);
            let slot_ptr = base_ptr.wrapping_add(pages.wrapping_mul(8));
            let freelist_ptr = slot_ptr.wrapping_add(pages.wrapping_mul(8));

            write_u64(self.at.phys_pool_pages_ptr, base_ptr);
            write_u64(self.at.phys_pool_slot_a_ptr, slot_ptr);
            write_u64(self.at.phys_pool_slot_b_ptr, slot_ptr);
            write_u64(self.at.phys_pool_freelist_ptr, freelist_ptr);

            let mut count = pages;
            let ok = (self.title.xmem_alloc_phys_pages)(0x180, &mut count, base_ptr);
            if ok == 0 || count != pages {
                (self.trap)();
            }
            if rounded >= 0x10000 {
                let fl = read_u64(self.at.phys_pool_freelist_ptr) as usize;
                for i in 0..pages {
                    write_u16(fl + (i as usize) * 2, i.wrapping_add(1) as u16);
                }
            }
            write_u16(self.at.phys_pool_freelist_head, 0);
        }
    }

    /// `0x55ac630` (`1582 B`): unpacks a compact binary root signature (`1.1`) into
    /// `D3D12_VERSIONED_ROOT_SIGNATURE_DESC`, serializes via `D3D12SerializeVersionedRootSignature`,
    /// and releases any returned error blob.
    pub unsafe fn run_root_sig_unpack_and_serialize(
        &self,
        data: *const u8,
        data_end: *const u8,
        out_blob: *mut *mut c_void,
    ) -> i32 {
        unsafe {
            let num_params = *data as usize;
            let flags = u16::from_le_bytes([*data.add(1), *data.add(2)]) as u32;
            let num_samplers = *data.add(5) as usize;
            let mut p = data.add(6);

            let mut params = vec![RootParameter1::default(); num_params];
            let mut table_ranges: Vec<Vec<DescriptorRange1>> = Vec::new();

            for param in &mut params {
                param.shader_visibility = 0;
                let tag = *p & 3;
                match tag {
                    0 => {
                        // Descriptor table with 4 bit-packed range groups (SRV, UAV, CBV, Sampler)
                        param.parameter_type = 0;
                        let space = ((*p >> 2) & 3) as u32;
                        let num_ranges = ((*p >> 4) as usize) | ((*p.add(1) as usize) << 4);
                        p = p.add(2);
                        let mut ranges = vec![DescriptorRange1::default(); num_ranges];
                        let mut out_idx = 0usize;

                        for range_type in 0..4u32 {
                            let hdr = *p;
                            p = p.add(1);
                            if hdr == 0 {
                                continue;
                            }
                            let hi = *p;
                            p = p.add(1);
                            let count = ((hdr >> 4) as usize) | ((hi as usize) << 4);
                            if count == 0 {
                                continue;
                            }
                            let bits = ((hdr & 0xf) + 3) as u32;
                            let rshift = 32 - bits;
                            let mut bitbuf: u32 = 0;
                            let mut avail: u32 = 0;
                            for _ in 0..count {
                                while avail < bits {
                                    let b = *p as u32;
                                    p = p.add(1);
                                    bitbuf |= b << (24 - avail);
                                    avail += 8;
                                }
                                let reg = bitbuf >> rshift;
                                avail -= bits;
                                bitbuf = bitbuf.wrapping_shl(bits);
                                if out_idx < ranges.len() {
                                    ranges[out_idx] = DescriptorRange1 {
                                        range_type,
                                        num_descriptors: 1,
                                        base_shader_register: reg,
                                        register_space: space,
                                        flags: 1,
                                        offset_in_descriptors_from_table_start: 0xffff_ffff,
                                    };
                                }
                                out_idx += 1;
                            }
                        }
                        param.u0 = num_ranges as u32;
                        param.u2 = ranges.as_ptr() as u64;
                        table_ranges.push(ranges);
                    }
                    1 => {
                        // 32-bit root constants
                        param.parameter_type = 1;
                        let b0 = *p;
                        let b1 = *p.add(1);
                        p = p.add(2);
                        param.u0 = ((b0 >> 7) as u32) | ((b1 as u32) << 1);
                        param.u1 = 0;
                        param.u2 = (((b0 >> 2) & 0x1f) as u32) as u64;
                    }
                    2 | 3 => {
                        // Root SRV (3) or Root UAV (4)
                        param.parameter_type = if tag == 2 { 3 } else { 4 };
                        let b0 = *p;
                        let b1 = *p.add(1);
                        p = p.add(2);
                        param.u0 = ((b0 >> 6) as u32) | ((b1 as u32) << 2);
                        param.u1 = ((b0 >> 4) & 3) as u32;
                        param.u2 = 0;
                    }
                    _ => unreachable!(),
                }
            }

            let read_lod = |cur: &mut *const u8| -> f32 {
                let b = **cur;
                if b == 0xff {
                    let bytes = [*cur.add(1), *cur.add(2), *cur.add(3), *cur.add(4)];
                    *cur = cur.add(5);
                    f32::from_le_bytes(bytes)
                } else {
                    *cur = cur.add(1);
                    (b as f32).mul_add(0.125f32, -3.0f32)
                }
            };

            let mut samplers = Vec::with_capacity(num_samplers);
            for _ in 0..num_samplers {
                let filter = u16::from_le_bytes([*p, *p.add(1)]) as u32;
                let b2 = *p.add(2);
                let b3 = *p.add(3);
                let b4 = *p.add(4);
                p = p.add(5);
                let mip_lod_bias = read_lod(&mut p);
                let min_lod = read_lod(&mut p);
                let max_lod = read_lod(&mut p);
                let reg_byte = *p;
                p = p.add(1);
                samplers.push(StaticSamplerDesc {
                    filter,
                    address_u: (b2 & 0xf) as u32,
                    address_v: (b2 >> 4) as u32,
                    address_w: (b3 & 0xf) as u32,
                    mip_lod_bias,
                    max_anisotropy: (b4 & 0x1f) as u32,
                    comparison_func: (b3 >> 4) as u32,
                    border_color: (b4 >> 5) as u32,
                    min_lod,
                    max_lod,
                    shader_register: (reg_byte & 0x3f) as u32,
                    register_space: (reg_byte >> 6) as u32,
                    shader_visibility: 0,
                });
            }

            if (p as usize) > (data_end as usize) || (p as usize).wrapping_add(3) < (data_end as usize) {
                (self.trap)();
            }

            let desc = VersionedRootSignatureDesc11 {
                version: 2,
                _pad0: 0,
                num_parameters: num_params as u32,
                _pad1: 0,
                parameters: params.as_ptr(),
                num_static_samplers: num_samplers as u32,
                _pad2: 0,
                static_samplers: samplers.as_ptr(),
                flags,
                _pad3: 0,
            };

            let mut err_blob: *mut c_void = std::ptr::null_mut();
            let hr = (self.title.d3d12_serialize_versioned_rs)(
                &desc as *const _ as *const c_void,
                out_blob,
                &mut err_blob,
            );
            // Keep table_ranges alive until after serialization completes.
            drop(table_ranges);

            if !err_blob.is_null() {
                let rel: ComAddRefReleaseFn = vtable_fn(err_blob as u64, 0x10);
                rel(err_blob as u64);
            }
            hr
        }
    }

    /// `0x2479f40` (`1713 B`): acquires reader lock on `cache+0x2c8`, looks up `key` in
    /// the chained hash map, AddRefs on exact `state_hash` match, or constructs up to 4
    /// state-delta subobjects (`0x14c` B each) and invokes `device->vtable[0x1b8]`.
    pub unsafe fn run_pso_cache_lookup_or_clone(
        &self,
        cache: u64,
        state_hash: u64,
        key: u64,
        state_indices: u64,
    ) -> u64 {
        unsafe {
            let lock_addr = (cache as usize) + 0x2c8;
            let wait_addr = (cache as usize) + 0x2d0;
            let lock_state = &*(lock_addr as *const AtomicU32);
            let wait_word = &*(wait_addr as *const AtomicU64);

            // Reader-lock acquisition matching 0x2479f8a..0x247a02b
            let mut cur = lock_state.load(Ordering::Relaxed);
            loop {
                while (cur & 0x01ff_0000) != 0 {
                    match lock_state.compare_exchange_weak(
                        cur,
                        cur.wrapping_add(0x100),
                        Ordering::AcqRel,
                        Ordering::Relaxed,
                    ) {
                        Err(actual) => {
                            cur = actual;
                            continue;
                        }
                        Ok(_) => {
                            let mut spins = ((wait_word.load(Ordering::Relaxed) >> 7) & 0x00ff_ffff) as u32;
                            let mut w = wait_word.load(Ordering::Relaxed);
                            let mut woke = false;
                            while spins != 0 {
                                if (w as i64) < 0x1_0000_0000 {
                                    std::hint::spin_loop();
                                    w = wait_word.load(Ordering::Relaxed);
                                } else {
                                    match wait_word.compare_exchange_weak(
                                        w,
                                        w.wrapping_sub(0x1_0000_0000),
                                        Ordering::AcqRel,
                                        Ordering::Relaxed,
                                    ) {
                                        Ok(_) => {
                                            woke = true;
                                            break;
                                        }
                                        Err(actual) => w = actual,
                                    }
                                }
                                spins -= 1;
                            }
                            if !woke {
                                let mut expected = wait_word.load(Ordering::Relaxed);
                                loop {
                                    while (expected as i64) < 0x1_0000_0000 {
                                        if (self.title.rwlock_wait)(wait_addr as u64, 1, &mut expected) != 0 {
                                            woke = true;
                                            break;
                                        }
                                    }
                                    if woke {
                                        break;
                                    }
                                    match wait_word.compare_exchange_weak(
                                        expected,
                                        expected.wrapping_sub(0x1_0000_0000),
                                        Ordering::AcqRel,
                                        Ordering::Relaxed,
                                    ) {
                                        Ok(_) => break,
                                        Err(actual) => expected = actual,
                                    }
                                }
                            }
                            cur = lock_state.load(Ordering::Relaxed);
                        }
                    }
                }
                match lock_state.compare_exchange_weak(
                    cur,
                    cur.wrapping_add(1),
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(actual) => cur = actual,
                }
            }

            let cbase = cache as usize;
            let key_box = key;
            let bucket = ((self.title.pso_hash_key)(&key_box as *const u64 as u64)
                & read_u64(cbase + 0x90)) as usize;
            let buckets = read_u64(cbase + 0x78) as usize;
            let sentinel = read_u64(cbase + 0x68);

            let mut node = read_u64(buckets + bucket * 16 + 8);
            let mut result: u64 = 0;

            if node != sentinel {
                let mut found = true;
                if key != read_u64((node as usize) + 0x10) {
                    let tail = read_u64(buckets + bucket * 16);
                    loop {
                        if node == tail {
                            found = false;
                            break;
                        }
                        node = read_u64((node as usize) + 8);
                        if key == read_u64((node as usize) + 0x10) {
                            break;
                        }
                    }
                }
                if found && node != sentinel {
                    let nbase = node as usize;
                    let base_pso = read_u64(nbase + 0x40).wrapping_shl(1);
                    if read_u64(nbase + 0x20) == state_hash {
                        let add_ref: ComAddRefReleaseFn = vtable_fn(base_pso, 0x08);
                        add_ref(base_pso);
                        result = read_u64(nbase + 0x40).wrapping_shl(1);
                    } else {
                        let mut subobjects = [[0u8; 0x14c]; 4];
                        let mut sub_count: u32 = 0;
                        let sidx = state_indices as usize;

                        // 1. Rasterizer subobject (type = 1)
                        let rast_idx = read_u8(sidx + 0x14) as usize;
                        let rast_tbl = self.at.pso_rast_table;
                        let rast_entry = read_u64(rast_tbl + rast_idx * 8 + 0x10) as usize;
                        if read_u64(nbase + 0x30) != read_u64(rast_entry + 8) {
                            let sub = &mut subobjects[sub_count as usize];
                            sub_count += 1;
                            let rsrc = rast_tbl + rast_idx * 16 + 0x36c;
                            sub[0x00..0x04].copy_from_slice(&1u32.to_le_bytes());
                            sub[0x04..0x08].copy_from_slice(&(read_u8(rsrc) as u32).to_le_bytes());
                            sub[0x08..0x0c].copy_from_slice(&(read_u8(rsrc + 1) as u32).to_le_bytes());
                            sub[0x0c..0x10].copy_from_slice(&(read_u8(rsrc + 2) as u32).to_le_bytes());
                            let signed_bias = (read_u8(rsrc + 3) as i8) as i32 as u32;
                            sub[0x10..0x14].copy_from_slice(&signed_bias.to_le_bytes());
                            sub[0x14..0x1c].copy_from_slice(&read_u64(rsrc + 4).to_le_bytes());
                            sub[0x1c..0x20].copy_from_slice(&(read_u8(rsrc + 0xc) as u32).to_le_bytes());
                            sub[0x20..0x24].copy_from_slice(&(read_u8(rsrc + 0xe) as u32).to_le_bytes());
                            let rflags = read_u8(rsrc + 0xf);
                            sub[0x24..0x28].copy_from_slice(&((rflags & 1) as u32).to_le_bytes());
                            sub[0x28..0x2c].copy_from_slice(&0u32.to_le_bytes());
                            sub[0x2c..0x30].copy_from_slice(&(((rflags >> 1) & 1) as u32).to_le_bytes());
                        }

                        // 2. DepthStencil subobject (type = 0) + optional DepthBounds/extra (type = 5)
                        let ds_idx = read_u16(sidx + 0x12) as usize;
                        let ds_tbl = self.at.pso_ds_table;
                        let ds_entry = read_u64(ds_tbl + ds_idx * 8 + 0x10) as usize;
                        if read_u64(nbase + 0x28) != read_u64(ds_entry + 8) {
                            let dsrc = ds_tbl + ds_idx * 24 + 0xcba;
                            let depth_en = read_u8(dsrc) as u32;
                            let depth_mask = if depth_en == 0 { 0 } else { read_u8(dsrc + 1) as u32 };
                            let b4 = read_u8(dsrc + 4);
                            let b5 = read_u8(dsrc + 5);
                            {
                                let sub = &mut subobjects[sub_count as usize];
                                sub[0x00..0x04].copy_from_slice(&0u32.to_le_bytes());
                                sub[0x04..0x08].copy_from_slice(&depth_en.to_le_bytes());
                                sub[0x08..0x0c].copy_from_slice(&depth_mask.to_le_bytes());
                                sub[0x0c..0x10].copy_from_slice(&(read_u8(dsrc + 2) as u32).to_le_bytes());
                                sub[0x10..0x14].copy_from_slice(&(read_u8(dsrc + 3) as u32).to_le_bytes());
                                sub[0x14] = b4;
                                sub[0x15] = b5;
                                for k in 0..8usize {
                                    let v = read_u8(dsrc + 6 + k) as u32;
                                    sub[0x18 + k * 4..0x1c + k * 4].copy_from_slice(&v.to_le_bytes());
                                }
                                if (self.title.ds_stencil_active)(dsrc as u64) == 0 {
                                    sub[0x15] = 0;
                                }
                            }
                            sub_count += 1;
                            if read_u8(dsrc + 0xf) == 1 {
                                let sub2 = &mut subobjects[sub_count as usize];
                                sub_count += 1;
                                sub2[0x00..0x04].copy_from_slice(&5u32.to_le_bytes());
                                sub2[0x04..0x14].fill(0);
                                sub2[0x14] = b4;
                                sub2[0x15] = b5;
                                sub2[0x16..0x1a].fill(0);
                            }
                        }

                        // 3. Blend subobject (type = 2, 8 RenderTargetBlendDescs)
                        let bl_idx = read_u16(sidx + 0x10) as usize;
                        let bl_tbl = self.at.pso_blend_table;
                        let bl_entry = read_u64(bl_tbl + bl_idx * 8 + 0x10) as usize;
                        if read_u64(nbase + 0x38) != read_u64(bl_entry + 8) {
                            let bsrc = bl_tbl + bl_idx * 68 + 0x1812;
                            let sub = &mut subobjects[sub_count as usize];
                            sub_count += 1;
                            sub[0x00..0x04].copy_from_slice(&2u32.to_le_bytes());
                            sub[0x04..0x08].copy_from_slice(&(read_u8(bsrc) as u32).to_le_bytes());
                            sub[0x08..0x0c].copy_from_slice(&(read_u8(bsrc + 1) as u32).to_le_bytes());
                            for rt in 0..8usize {
                                let rs = bsrc + 4 + rt * 8;
                                let ro = 0x0c + rt * 0x28;
                                sub[ro..ro + 4].copy_from_slice(&(read_u8(rs) as u32).to_le_bytes());
                                sub[ro + 4..ro + 8].copy_from_slice(&0u32.to_le_bytes());
                                sub[ro + 8..ro + 12].copy_from_slice(&(read_u8(rs + 1) as u32).to_le_bytes());
                                sub[ro + 12..ro + 16].copy_from_slice(&(read_u8(rs + 2) as u32).to_le_bytes());
                                sub[ro + 16..ro + 20].copy_from_slice(&(read_u8(rs + 3) as u32).to_le_bytes());
                                sub[ro + 20..ro + 24].copy_from_slice(&(read_u8(rs + 4) as u32).to_le_bytes());
                                sub[ro + 24..ro + 28].copy_from_slice(&(read_u8(rs + 5) as u32).to_le_bytes());
                                sub[ro + 28..ro + 32].copy_from_slice(&(read_u8(rs + 6) as u32).to_le_bytes());
                                sub[ro + 32..ro + 36].copy_from_slice(&4u32.to_le_bytes());
                                sub[ro + 36] = read_u8(rs + 7);
                            }
                        }

                        let dev = read_u64(self.at.device);
                        let clone_pso: ComClonePsoFn = vtable_fn(dev, 0x1b8);
                        let mut out_pso: u64 = 0;
                        let hr = clone_pso(
                            dev,
                            base_pso,
                            sub_count,
                            subobjects.as_ptr() as *const c_void,
                            self.at.iid_pipeline_state as u64,
                            &mut out_pso,
                        );
                        (self.title.rdev_check_hresult_fatal)(hr);
                        result = out_pso;
                    }
                }
            }

            (self.title.rwlock_release_read)(lock_addr as u64);
            result
        }
    }

    /// `0xfe4e50` (`1993 B`): batched RTAS build (`mode_flag == 0`: 64-bit Morton build;
    /// `mode_flag != 0`: BLAS build/update with scratch-cap splitting, optional compacted-size
    /// postbuild info + `CopyBufferRegion` + transitions).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_rtas_build_batched(
        &self,
        cmdbuf: u64,
        descs: u64,
        dst_vas: u64,
        is_update: u64,
        count: u32,
        scratch_base: u64,
        scratch_cap: u64,
        mode_flag: u8,
    ) {
        if count == 0 {
            return;
        }
        unsafe {
            let uav_barrier: [u64; 4] = [2, 0, 0, 0];
            (self.title.rtas_flush_barriers)(cmdbuf);

            if mode_flag == 0 {
                let next_toggle = (!read_u32(self.at.rtas_tlas_toggle)) & 1;
                write_u32(self.at.rtas_tlas_toggle, next_toggle);
                write_u64(self.at.rtas_tlas_slots + (next_toggle as usize) * 8, 0);
            } else {
                let mut l0 = read_u64((cmdbuf as usize) + 0x48);
                if l0 == 0 {
                    (self.title.cmdlist_open_a)(cmdbuf);
                    l0 = read_u64((cmdbuf as usize) + 0x48);
                }
                let barrier_fn: ComResourceBarrierFn = vtable_fn(l0, 0xd0);
                barrier_fn(l0, 1, &uav_barrier);
            }

            let mut list = read_u64((cmdbuf as usize) + 0x48);
            if list == 0 {
                (self.title.cmdlist_open_a)(cmdbuf);
                list = read_u64((cmdbuf as usize) + 0x48);
            }
            let ctx = cmdbuf.wrapping_sub(0x12300);
            let mut batch = [RtasBuildDesc::default(); 16];

            let flush_if_needed = |cmdbuf: u64, ctx: u64| {
                let flag_ptr = read_u64(cmdbuf.wrapping_sub(0x168) as usize) as usize;
                if (read_u32(flag_ptr) & 0x0c00_0000) == 0 && (self.title.cmdlist_need_flush_a)(ctx) != 0 {
                    let fp = read_u64(cmdbuf.wrapping_sub(0x168) as usize);
                    while (read_u32(fp as usize) & 0x0e00_0000) != 0x0200_0000 {
                        (self.title.cmdlist_wait_flag)(fp, 0, 1);
                    }
                    (self.title.cmdlist_submit_a)(ctx);
                }
            };

            if mode_flag == 0 {
                let set_morton: BvhSet64BitMortonFn = iat_fn(self.at.iat_bvh_set_64bit_morton);
                set_morton(read_u64(self.at.bvh_builder), 1);

                let build_fn: BvhBuildBatchedFn = iat_fn(self.at.iat_bvh_build_batched);
                let mut batch_len: usize = 0;
                let mut scratch_off: u64 = 0;

                for i in 0..(count as usize) {
                    if batch_len >= 16 {
                        build_fn(
                            read_u64(self.at.bvh_builder),
                            list,
                            batch_len as u32,
                            batch.as_ptr() as *const c_void,
                        );
                        flush_if_needed(cmdbuf, ctx);
                        list = read_u64((cmdbuf as usize) + 0x48);
                        if list == 0 {
                            (self.title.cmdlist_open_a)(cmdbuf);
                            list = read_u64((cmdbuf as usize) + 0x48);
                        }
                        batch_len = 0;
                    }
                    let dptr = read_u64((descs as usize) + i * 8) as usize;
                    let dst = read_u64((dst_vas as usize) + i * 8);
                    batch[batch_len] = RtasBuildDesc {
                        dest_va: dst,
                        inputs_0: read_u64(dptr + 0x28),
                        inputs_1: read_u64(dptr + 0x30),
                        inputs_2: read_u64(dptr + 0x38),
                        source_va: 0,
                        scratch_va: scratch_base.wrapping_add(scratch_off),
                        num_postbuild_descs: 0,
                        _pad0: 0,
                        postbuild_descs: 0,
                        _reserved: [0; 2],
                    };
                    let scratch_sz = (read_u64(dptr + 8).wrapping_add(0xff)) & !0xffu64;
                    scratch_off = scratch_off.wrapping_add(scratch_sz);
                    batch_len += 1;
                }

                build_fn(
                    read_u64(self.at.bvh_builder),
                    list,
                    batch_len as u32,
                    batch.as_ptr() as *const c_void,
                );
                flush_if_needed(cmdbuf, ctx);
                let mut blist = read_u64((cmdbuf as usize) + 0x48);
                if blist == 0 {
                    (self.title.cmdlist_open_a)(cmdbuf);
                    blist = read_u64((cmdbuf as usize) + 0x48);
                }
                let barrier_fn: ComResourceBarrierFn = vtable_fn(blist, 0xd0);
                barrier_fn(blist, 1, &uav_barrier);
                let set_morton_off: BvhSet64BitMortonFn = iat_fn(self.at.iat_bvh_set_64bit_morton);
                set_morton_off(read_u64(self.at.bvh_builder), 0);
                return;
            }

            // mode_flag != 0: BLAS batched build/update + compacted-size postbuild info
            let mut post_descs = vec![RtasPostbuildInfoDesc::default(); count as usize];
            let mut post_alloc_idx: usize = 0;
            let mut post_count: u32 = 0;
            let mut batch_len: usize = 0;
            let mut scratch_off: u64 = 0;

            for i in 0..(count as usize) {
                let dptr = read_u64((descs as usize) + i * 8) as usize;
                let upd = read_u8((is_update as usize) + i);
                let raw_sz = read_u64(dptr + (upd as usize) * 8 + 8);
                let scratch_sz = (raw_sz.wrapping_add(0xff)) & !0xffu64;
                let desc_flags = read_u32(dptr + 0x2c);
                let next_off = scratch_off.wrapping_add(scratch_sz);

                if batch_len > 15 || next_off > scratch_cap {
                    let build_fn: BvhBuildBatchedFn = iat_fn(self.at.iat_bvh_build_batched);
                    build_fn(
                        read_u64(self.at.bvh_builder),
                        list,
                        batch_len as u32,
                        batch.as_ptr() as *const c_void,
                    );
                    if next_off > scratch_cap {
                        let barrier_fn: ComResourceBarrierFn = vtable_fn(list, 0xd0);
                        barrier_fn(list, 1, &uav_barrier);
                        scratch_off = 0;
                    }
                    flush_if_needed(cmdbuf, ctx);
                    list = read_u64((cmdbuf as usize) + 0x48);
                    if list == 0 {
                        (self.title.cmdlist_open_a)(cmdbuf);
                        list = read_u64((cmdbuf as usize) + 0x48);
                    }
                    batch_len = 0;
                }

                let dst = read_u64((dst_vas as usize) + i * 8);
                let upd_live = read_u8((is_update as usize) + i);
                let mut inputs_0 = read_u64(dptr + 0x28);
                let hi_flags = ((inputs_0 >> 32) as u32) | ((upd_live as u32) << 5);
                inputs_0 = (inputs_0 & 0xffff_ffff) | ((hi_flags as u64) << 32);

                let (num_post, post_ptr) = if upd_live == 0 && (desc_flags & 2) != 0 {
                    let pb_buf = read_u64(self.at.rtas_postbuild_buf) as usize;
                    let stride = (read_u16(pb_buf + 0xc) & 0xfff) as u32;
                    let pb_va = read_u64(pb_buf + 0x18)
                        .wrapping_add(stride.wrapping_mul(post_count) as u64);
                    post_count = post_count.wrapping_add(1);
                    let slot = post_alloc_idx;
                    post_alloc_idx += 1;
                    post_descs[slot] = RtasPostbuildInfoDesc {
                        dest_va: pb_va,
                        info_type: 0,
                        _pad0: 0,
                    };
                    (1u32, &post_descs[slot] as *const RtasPostbuildInfoDesc as u64)
                } else {
                    (0u32, 0u64)
                };

                batch[batch_len] = RtasBuildDesc {
                    dest_va: dst,
                    inputs_0,
                    inputs_1: read_u64(dptr + 0x30),
                    inputs_2: read_u64(dptr + 0x38),
                    source_va: if upd_live != 0 { dst } else { 0 },
                    scratch_va: scratch_base.wrapping_add(scratch_off),
                    num_postbuild_descs: num_post,
                    _pad0: 0,
                    postbuild_descs: post_ptr,
                    _reserved: [0; 2],
                };
                scratch_off = scratch_off.wrapping_add(scratch_sz);
                batch_len += 1;
            }

            let build_fn: BvhBuildBatchedFn = iat_fn(self.at.iat_bvh_build_batched);
            build_fn(
                read_u64(self.at.bvh_builder),
                list,
                batch_len as u32,
                batch.as_ptr() as *const c_void,
            );
            flush_if_needed(cmdbuf, ctx);

            let mut blist = read_u64((cmdbuf as usize) + 0x48);
            if blist == 0 {
                (self.title.cmdlist_open_a)(cmdbuf);
                blist = read_u64((cmdbuf as usize) + 0x48);
            }

            if post_count != 0 {
                let all_subres = [0xffu8; 6];
                let pb_buf = read_u64(self.at.rtas_postbuild_buf);
                (self.title.rtas_transition_buf)(cmdbuf, pb_buf, 5, 0x18, &all_subres);
                (self.title.rtas_flush_barriers)(cmdbuf);
                let barrier_fn: ComResourceBarrierFn = vtable_fn(blist, 0xd0);
                barrier_fn(blist, 1, &uav_barrier);

                let pb_live = read_u64(self.at.rtas_postbuild_buf) as usize;
                let stride = (read_u16(pb_live + 0xc) & 0xfff) as u32;
                let src_res = read_u64(pb_live + 0x20);
                let mut copy_idx: u32 = 0;

                for i in 0..(count as usize) {
                    let dptr = read_u64((descs as usize) + i * 8) as usize;
                    if (read_u8(dptr + 0x2c) & 2) == 0 || read_u8((is_update as usize) + i) != 0 {
                        continue;
                    }
                    let dst_buf = read_u64(dptr + 0x20) as usize;
                    let dst_res = read_u64(dst_buf + 0x20);
                    let dst_off = if (read_u16(dst_buf + 0x10) & 0x2040) != 0 {
                        read_u32(dst_buf + 0x14) as u64
                    } else {
                        0
                    };
                    let src_off = copy_idx.wrapping_mul(stride) as u64;
                    let copy_fn: ComCopyBufferRegionFn = vtable_fn(blist, 0x78);
                    copy_fn(blist, dst_res, dst_off, src_res, src_off, stride as u64);
                    copy_idx = copy_idx.wrapping_add(1);
                }

                let pb_buf2 = read_u64(self.at.rtas_postbuild_buf);
                (self.title.rtas_transition_buf)(cmdbuf, pb_buf2, 0x18, 5, &all_subres);
            }

            let final_barrier: ComResourceBarrierFn = vtable_fn(blist, 0xd0);
            final_barrier(blist, 1, &uav_barrier);
        }
    }
}

// ── Native Win64 entry points ───────────────────────────────────────────────

pub mod entry {
    use super::*;

    #[inline(always)]
    fn rt() -> &'static Step5B4Runtime {
        unsafe { RUNTIME.get_unchecked() }
    }

    pub unsafe extern "win64" fn fsr_query_vram_usage(fsr_ctx: u64) {
        unsafe { rt().run_fsr_query_vram_usage(fsr_ctx) };
    }

    pub unsafe extern "win64" fn xmem_cache_writeback_gpu_pools() -> u8 {
        unsafe { rt().run_xmem_cache_writeback_gpu_pools() }
    }

    pub unsafe extern "win64" fn gfx_device_flush_and_suspend() {
        unsafe { rt().run_gfx_device_flush_and_suspend() };
    }

    pub unsafe extern "win64" fn fsr_destroy_context(fsr_ctx: u64) {
        unsafe { rt().run_fsr_destroy_context(fsr_ctx) };
    }

    pub unsafe extern "win64" fn fsr_update_jitter(fsr_ctx: u64) {
        unsafe { rt().run_fsr_update_jitter(fsr_ctx) };
    }

    pub unsafe extern "win64" fn tex_build_subresource_tile_info(tex_desc: u64, out_info: u64) -> u32 {
        unsafe { rt().run_tex_build_subresource_tile_info(tex_desc, out_info) }
    }

    pub unsafe extern "win64" fn display_query_120hz_support() {
        unsafe { rt().run_display_query_120hz_support() };
    }

    pub unsafe extern "win64" fn xmem_page_pair_pool_init(pool: u64) -> u32 {
        unsafe { rt().run_xmem_page_pair_pool_init(pool) }
    }

    pub unsafe extern "win64" fn fsr_init_context(fsr_ctx: u64) {
        unsafe { rt().run_fsr_init_context(fsr_ctx) };
    }

    pub unsafe extern "win64" fn rtas_rehydrate_batched_a(
        cmdbuf: u64,
        src_vas: u64,
        dst_vas: u64,
        descs: u64,
        count: u32,
    ) {
        unsafe { rt().run_rtas_rehydrate_batched_a(cmdbuf, src_vas, dst_vas, descs, count) };
    }

    pub unsafe extern "win64" fn rtas_rehydrate_batched_b(
        cmdbuf: u64,
        src_vas: u64,
        dst_vas: u64,
        descs: u64,
        count: u32,
    ) {
        unsafe { rt().run_rtas_rehydrate_batched_b(cmdbuf, src_vas, dst_vas, descs, count) };
    }

    pub unsafe extern "win64" fn phys_page_pool_init(byte_size: u64) {
        unsafe { rt().run_phys_page_pool_init(byte_size) };
    }

    pub unsafe extern "win64" fn root_sig_unpack_and_serialize(
        data: *const u8,
        data_end: *const u8,
        out_blob: *mut *mut c_void,
    ) -> i32 {
        unsafe { rt().run_root_sig_unpack_and_serialize(data, data_end, out_blob) }
    }

    pub unsafe extern "win64" fn pso_cache_lookup_or_clone(
        cache: u64,
        state_hash: u64,
        key: u64,
        state_indices: u64,
    ) -> u64 {
        unsafe { rt().run_pso_cache_lookup_or_clone(cache, state_hash, key, state_indices) }
    }

    pub unsafe extern "win64" fn rtas_build_batched(
        cmdbuf: u64,
        descs: u64,
        dst_vas: u64,
        is_update: u64,
        count: u32,
        scratch_base: u64,
        scratch_cap: u64,
        mode_flag: u8,
    ) {
        unsafe {
            rt().run_rtas_build_batched(
                cmdbuf,
                descs,
                dst_vas,
                is_update,
                count,
                scratch_base,
                scratch_cap,
                mode_flag,
            );
        }
    }
}

// ── Self-contained live `check` wrappers ────────────────────────────────────

/// Per-entry live-check telemetry for `LARP_SGA_STEP5=check`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CheckStats {
    pub calls: u64,
    pub drifts: u64,
}

static CHECK_AT: OnceLock<Addresses> = OnceLock::new();
static CHECK_ORIG: [AtomicUsize; 15] = [const { AtomicUsize::new(0) }; 15];
static CHECK_CALLS: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
static CHECK_DRIFTS: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];

pub fn check_stats(kind: Step5B4Kind) -> CheckStats {
    let idx = kind as usize;
    CheckStats {
        calls: CHECK_CALLS[idx].load(Ordering::Relaxed),
        drifts: CHECK_DRIFTS[idx].load(Ordering::Relaxed),
    }
}

/// Logs one line per Batch 4 `check` wrapper that ran; logs nothing when none ran.
pub fn log_check_summary() {
    for target in &NATIVE_TARGETS {
        let seen = check_stats(target.kind);
        if seen.calls != 0 {
            tracing::info!(
                site = target.baked.export,
                rva = format_args!("{:#x}", target.baked.rva),
                calls = seen.calls,
                drifts = seen.drifts,
                "sga step 5 b4 check summary"
            );
        }
    }
}

pub mod check {
    use super::*;

    #[inline]
    fn orig<T: Copy>(kind: Step5B4Kind) -> T {
        let p = CHECK_ORIG[kind as usize].load(Ordering::Acquire);
        debug_assert!(p != 0, "sga_step5_b4 check wrapper called without original trampoline");
        unsafe { std::mem::transmute_copy(&p) }
    }

    #[inline]
    fn record(kind: Step5B4Kind, ok: bool) {
        let idx = kind as usize;
        CHECK_CALLS[idx].fetch_add(1, Ordering::Relaxed);
        if !ok {
            CHECK_DRIFTS[idx].fetch_add(1, Ordering::Relaxed);
            tracing::warn!(?kind, "sga step 5 b4: live check invariant drift");
        }
    }

    pub unsafe extern "win64" fn fsr_query_vram_usage(fsr_ctx: u64) {
        let k = Step5B4Kind::FsrQueryVramUsage;
        let f: PtrFn = orig(k);
        let before = CHECK_AT.get().map(|at| unsafe { read_u64(at.fsr_vram_total) });
        unsafe { f(fsr_ctx) };
        let ok = CHECK_AT.get().zip(before).is_none_or(|(at, b)| unsafe { read_u64(at.fsr_vram_total) >= b });
        record(k, ok);
    }

    pub unsafe extern "win64" fn xmem_cache_writeback_gpu_pools() -> u8 {
        let k = Step5B4Kind::XmemCacheWritebackGpuPools;
        let f: unsafe extern "win64" fn() -> u8 = orig(k);
        let ret = unsafe { f() };
        record(k, ret == 1);
        ret
    }

    pub unsafe extern "win64" fn gfx_device_flush_and_suspend() {
        let k = Step5B4Kind::GfxDeviceFlushAndSuspend;
        let f: VoidFn = orig(k);
        unsafe { f() };
        let ok = CHECK_AT.get().is_none_or(|at| unsafe { read_u8(at.device_active_flag) == 0 });
        record(k, ok);
    }

    pub unsafe extern "win64" fn fsr_destroy_context(fsr_ctx: u64) {
        let k = Step5B4Kind::FsrDestroyContext;
        let f: PtrFn = orig(k);
        unsafe { f(fsr_ctx) };
        let b = fsr_ctx as usize;
        let ok = unsafe {
            read_u64(b + 0xb0) == 0
                && read_u64(b + 0xb8) == 0
                && read_u64(b + 0xc8) == 0
                && read_u64(b + 0xd0) == 0
                && read_u64(b + 0x128) == 0
                && read_u64(b + 0x150) == 0
        };
        record(k, ok);
    }

    pub unsafe extern "win64" fn fsr_update_jitter(fsr_ctx: u64) {
        let k = Step5B4Kind::FsrUpdateJitter;
        let f: PtrFn = orig(k);
        let expected_r2 = CHECK_AT.get().and_then(|at| unsafe {
            let b = fsr_ctx as usize;
            if read_u8(b + 0x149) == 1 {
                let vp = read_i32(at.viewport_index) as isize;
                let frame = read_u32((b as isize).wrapping_add(vp * 4).wrapping_add(0x110) as usize);
                Some((vp, fsr_r2_jitter(frame)))
            } else {
                None
            }
        });
        unsafe { f(fsr_ctx) };
        let ok = match expected_r2 {
            Some((vp, (ex, ey))) => unsafe {
                let b = fsr_ctx as usize;
                let ax = f32::from_bits(read_u32((b as isize).wrapping_add(vp * 4).wrapping_add(0x118) as usize));
                let ay = f32::from_bits(read_u32((b as isize).wrapping_add(vp * 4).wrapping_add(0x120) as usize));
                ax.to_bits() == ex.to_bits() && ay.to_bits() == ey.to_bits()
            },
            None => true,
        };
        record(k, ok);
    }

    pub unsafe extern "win64" fn tex_build_subresource_tile_info(tex_desc: u64, out_info: u64) -> u32 {
        let k = Step5B4Kind::TexBuildSubresourceTileInfo;
        let f: unsafe extern "win64" fn(u64, u64) -> u32 = orig(k);
        let flag_set = unsafe { (read_u8((tex_desc as usize) + 0xc) & 0x10) != 0 };
        let ret = unsafe { f(tex_desc, out_info) };
        let ok = if !flag_set { ret == 0 } else { ret <= 1 };
        record(k, ok);
        ret
    }

    pub unsafe extern "win64" fn display_query_120hz_support() {
        let k = Step5B4Kind::DisplayQuery120HzSupport;
        let f: VoidFn = orig(k);
        unsafe { f() };
        let ok = CHECK_AT.get().is_none_or(|at| unsafe {
            let flag = read_u8(at.display_120hz_flag);
            let packed = read_u64(at.display_refresh_packed);
            flag <= 1 && (packed == 0 || packed == 0x1_0000_0078 || packed == 0x1_0000_003c)
        });
        record(k, ok);
    }

    pub unsafe extern "win64" fn xmem_page_pair_pool_init(pool: u64) -> u32 {
        let k = Step5B4Kind::XmemPagePairPoolInit;
        let f: unsafe extern "win64" fn(u64) -> u32 = orig(k);
        let already = unsafe { read_u64((pool as usize) + 0x490) != 0 };
        let ret = unsafe { f(pool) };
        let ok = if already {
            ret == 0
        } else {
            ret == 0 || (ret == 0x301 && unsafe { read_u32((pool as usize) + 0x498) == 0x6_0000 })
        };
        record(k, ok);
        ret
    }

    pub unsafe extern "win64" fn fsr_init_context(fsr_ctx: u64) {
        let k = Step5B4Kind::FsrInitContext;
        let f: PtrFn = orig(k);
        unsafe { f(fsr_ctx) };
        let ok = unsafe { read_u32((fsr_ctx as usize) + 0x108) == 0 };
        record(k, ok);
    }

    pub unsafe extern "win64" fn rtas_rehydrate_batched_a(
        cmdbuf: u64,
        src_vas: u64,
        dst_vas: u64,
        descs: u64,
        count: u32,
    ) {
        let k = Step5B4Kind::RtasRehydrateBatchedA;
        let f: unsafe extern "win64" fn(u64, u64, u64, u64, u32) = orig(k);
        unsafe { f(cmdbuf, src_vas, dst_vas, descs, count) };
        record(k, true);
    }

    pub unsafe extern "win64" fn rtas_rehydrate_batched_b(
        cmdbuf: u64,
        src_vas: u64,
        dst_vas: u64,
        descs: u64,
        count: u32,
    ) {
        let k = Step5B4Kind::RtasRehydrateBatchedB;
        let f: unsafe extern "win64" fn(u64, u64, u64, u64, u32) = orig(k);
        unsafe { f(cmdbuf, src_vas, dst_vas, descs, count) };
        record(k, true);
    }

    pub unsafe extern "win64" fn phys_page_pool_init(byte_size: u64) {
        let k = Step5B4Kind::PhysPagePoolInit;
        let f: PtrFn = orig(k);
        unsafe { f(byte_size) };
        let ok = if byte_size == 0 {
            true
        } else {
            let expected_pages = byte_size.wrapping_add(0xffff) >> 16;
            CHECK_AT.get().is_none_or(|at| unsafe {
                read_u64(at.phys_pool_total_pages) == expected_pages
                    && read_u16(at.phys_pool_freelist_head) == 0
            })
        };
        record(k, ok);
    }

    pub unsafe extern "win64" fn root_sig_unpack_and_serialize(
        data: *const u8,
        data_end: *const u8,
        out_blob: *mut *mut c_void,
    ) -> i32 {
        let k = Step5B4Kind::RootSigUnpackAndSerialize;
        let f: unsafe extern "win64" fn(*const u8, *const u8, *mut *mut c_void) -> i32 = orig(k);
        let hr = unsafe { f(data, data_end, out_blob) };
        record(k, true);
        hr
    }

    pub unsafe extern "win64" fn pso_cache_lookup_or_clone(
        cache: u64,
        state_hash: u64,
        key: u64,
        state_indices: u64,
    ) -> u64 {
        let k = Step5B4Kind::PsoCacheLookupOrClone;
        let f: unsafe extern "win64" fn(u64, u64, u64, u64) -> u64 = orig(k);
        let pso = unsafe { f(cache, state_hash, key, state_indices) };
        record(k, true);
        pso
    }

    pub unsafe extern "win64" fn rtas_build_batched(
        cmdbuf: u64,
        descs: u64,
        dst_vas: u64,
        is_update: u64,
        count: u32,
        scratch_base: u64,
        scratch_cap: u64,
        mode_flag: u8,
    ) {
        let k = Step5B4Kind::RtasBuildBatched;
        let f: unsafe extern "win64" fn(u64, u64, u64, u64, u32, u64, u64, u8) = orig(k);
        unsafe { f(cmdbuf, descs, dst_vas, is_update, count, scratch_base, scratch_cap, mode_flag) };
        record(k, true);
    }
}

// ── Target tables & manifest metadata ───────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum Step5B4Kind {
    FsrQueryVramUsage = 0,
    XmemCacheWritebackGpuPools = 1,
    GfxDeviceFlushAndSuspend = 2,
    FsrDestroyContext = 3,
    FsrUpdateJitter = 4,
    TexBuildSubresourceTileInfo = 5,
    DisplayQuery120HzSupport = 6,
    XmemPagePairPoolInit = 7,
    FsrInitContext = 8,
    RtasRehydrateBatchedA = 9,
    RtasRehydrateBatchedB = 10,
    PhysPagePoolInit = 11,
    RootSigUnpackAndSerialize = 12,
    PsoCacheLookupOrClone = 13,
    RtasBuildBatched = 14,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step5B4Target {
    pub baked: Baked,
    pub kind: Step5B4Kind,
    pub size: usize,
}

const fn target(rva: usize, size: usize, export: &'static str, hex: &str, kind: Step5B4Kind) -> Step5B4Target {
    Step5B4Target { baked: Baked { rva, export, prologue: prologue(hex) }, kind, size }
}

/// All 15 implemented Step 5 Batch 4 native targets (all `.pdata`-framed and TLS-independent).
pub static NATIVE_TARGETS: [Step5B4Target; 15] = [
    target(
        title_rva::FSR_QUERY_VRAM_USAGE,
        88,
        "nvi_sga_fsr_query_vram_usage_28f0610",
        "5657534883ec504889cee8f1000000488d7c2438488d5c24",
        Step5B4Kind::FsrQueryVramUsage,
    ),
    target(
        title_rva::XMEM_CACHE_WRITEBACK_GPU_POOLS,
        89,
        "nvi_sga_xmem_cache_writeback_gpu_pools_2678250",
        "4883ec288b15ee601305488b0db7601305e80a347d028b15",
        Step5B4Kind::XmemCacheWritebackGpuPools,
    ),
    target(
        title_rva::GFX_DEVICE_FLUSH_AND_SUSPEND,
        126,
        "nvi_sga_gfx_device_flush_and_suspend_2490080",
        "4883ec28e89788d8ffe862b3ffffe8ed9dffff488b0d5e9f",
        Step5B4Kind::GfxDeviceFlushAndSuspend,
    ),
    target(
        title_rva::FSR_DESTROY_CONTEXT,
        188,
        "nvi_sga_fsr_destroy_context_28ef470",
        "564883ec204889cee883250000488b8eb80000004885c974",
        Step5B4Kind::FsrDestroyContext,
    ),
    target(
        title_rva::FSR_UPDATE_JITTER,
        280,
        "nvi_sga_fsr_update_jitter_28ef560",
        "4157415641545657534883ec5848631d9c17920780b94901",
        Step5B4Kind::FsrUpdateJitter,
    ),
    target(
        title_rva::TEX_BUILD_SUBRESOURCE_TILE_INFO,
        434,
        "nvi_sga_tex_build_subresource_tile_info_3441f0",
        "41574156565755534881ec6801000031f6f6410c100f8477",
        Step5B4Kind::TexBuildSubresourceTileInfo,
    ),
    target(
        title_rva::DISPLAY_QUERY_120HZ_SUPPORT,
        467,
        "nvi_sga_display_query_120hz_support_2481ca0",
        "5556574883ec20488d6c2420488b0d4d802d064c8d45f0c6",
        Step5B4Kind::DisplayQuery120HzSupport,
    ),
    target(
        title_rva::XMEM_PAGE_PAIR_POOL_INIT,
        626,
        "nvi_sga_xmem_page_pair_pool_init_1d6bdf0",
        "5657534883ec204883b990040000000f8559020000c78198",
        Step5B4Kind::XmemPagePairPoolInit,
    ),
    target(
        title_rva::FSR_INIT_CONTEXT,
        660,
        "nvi_sga_fsr_init_context_28ef1d0",
        "41565657534881ecd80000004889cec78108010000000000",
        Step5B4Kind::FsrInitContext,
    ),
    target(
        title_rva::RTAS_REHYDRATE_BATCHED_A,
        689,
        "nvi_sga_rtas_rehydrate_batched_a_ea6c60",
        "4157415641554154565755534881ece80300008bbc245004",
        Step5B4Kind::RtasRehydrateBatchedA,
    ),
    target(
        title_rva::RTAS_REHYDRATE_BATCHED_B,
        689,
        "nvi_sga_rtas_rehydrate_batched_b_2490a20",
        "4157415641554154565755534881ece80300008bbc245004",
        Step5B4Kind::RtasRehydrateBatchedB,
    ),
    target(
        title_rva::PHYS_PAGE_POOL_INIT,
        1392,
        "nvi_sga_phys_page_pool_init_22163d0",
        "56574881ecc8000000c5797fb424b0000000c5797fac24a0",
        Step5B4Kind::PhysPagePoolInit,
    ),
    target(
        title_rva::ROOT_SIG_UNPACK_AND_SERIALIZE,
        1582,
        "nvi_sga_root_sig_unpack_and_serialize_55ac630",
        "5541574156415541545657534883ec68488d6c2460c745a8",
        Step5B4Kind::RootSigUnpackAndSerialize,
    ),
    target(
        title_rva::PSO_CACHE_LOOKUP_OR_CLONE,
        1713,
        "nvi_sga_pso_cache_lookup_or_clone_2479f40",
        "4157415641554154565755534881ecb80a00004c894c2438",
        Step5B4Kind::PsoCacheLookupOrClone,
    ),
    target(
        title_rva::RTAS_BUILD_BATCHED,
        1993,
        "nvi_sga_rtas_build_batched_fe4e50",
        "5541574156415541545657534881ec98000000488dac2480",
        Step5B4Kind::RtasBuildBatched,
    ),
];

/// The 5 Batch 4 candidates intentionally skipped (host-owned/patched) or deferred (boot mega-inits).
pub static DEFERRED: [Deferred; 5] = [
    Deferred {
        rva: 0x1e6_c110,
        name: "xmem_pager_init",
        size: 951,
        prologue: prologue("41574156415541545657534883ec4048833d9919fb070074"),
        d3d12: "device->vtable[0x250] / CreateCommandQueue (0x40), XMemVirtualAlloc/MapPhysicalPages",
        why: "SKIPPED (host-owned): replaced at boot by apps/larp/src/hooks.rs::stream_pager (larp_game::hooks::StreamPager::init -> pager_init)",
    },
    Deferred {
        rva: 0x247_3e20,
        name: "alias_pool_place_resources",
        size: 1297,
        prologue: prologue("5541574156415541545657534881ecb8000000488dac2480"),
        d3d12: "alias page table placement + resource overlap tracking",
        why: "SKIPPED (host-patched): apps/larp/src/hooks.rs::capacities patches 3 inline lea r11 instructions at 0x2473fa1/0x2474079/0x24740ec (alias_page_table_uses[0..3]) to redirect 0x75eaee0 to a dynamic near_data table",
    },
    Deferred {
        rva: 0x1e8_6440,
        name: "desc_region_init",
        size: 1200,
        prologue: prologue("5541574156415541545657534881ec98000000488dac2480"),
        d3d12: "device->vtable[0x428] placed memory mapping + 5x placeholder split XMemVirtualAlloc/VirtualFree",
        why: "DEFERRED (already in sga_step4::DEFERRED): places 32-bit addressed descriptor regions tightly coupled to reverse-address owner and hooks.rs FRAME_RING_MAX_POOL_BYTES",
    },
    Deferred {
        rva: 0x247_af60,
        name: "gfx_subsystem_startup_init",
        size: 1440,
        prologue: prologue("4156565755534881ec10010000c57829842400010000c5f9"),
        d3d12: "indirect command signatures (DispatchIndirectArgs / VertexCountPerInstance)",
        why: "DEFERRED (startup mega-init): 15 non-sga callees (0xbfb010..0x5eb2550), 70 RIP-relative globals, raw TLS write [tls+0x12a8], draw-pass registration",
    },
    Deferred {
        rva: 0x1e1_cf60,
        name: "xmem_vm_heaps_boot_init",
        size: 1677,
        prologue: prologue("4157415641554154565755534883ec58803d812a3a05000f"),
        d3d12: "D3D12ConfigureVirtualMemoryX, 6x XMemVirtualAlloc boot heaps",
        why: "DEFERRED (boot VM mega-init): 13 callees (CRT _Init_thread_header/_footer/atexit), 116 RIP-relative globals, coupled to host stream_pager prereserved windows and capacities WC-heap patches",
    },
];

pub fn entries() -> &'static [Step5B4Target] {
    &NATIVE_TARGETS
}

pub fn deferred() -> &'static [Deferred] {
    &DEFERRED
}

pub fn native_target(rva: usize) -> Option<&'static Step5B4Target> {
    NATIVE_TARGETS.iter().find(|t| t.baked.rva == rva)
}

pub fn is_tls_independent_rva(rva: usize) -> bool {
    native_target(rva).is_some()
}

pub fn native_entry(rva: usize) -> Option<usize> {
    let target = native_target(rva)?;
    Some(match target.kind {
        Step5B4Kind::FsrQueryVramUsage => entry::fsr_query_vram_usage as *const () as usize,
        Step5B4Kind::XmemCacheWritebackGpuPools => entry::xmem_cache_writeback_gpu_pools as *const () as usize,
        Step5B4Kind::GfxDeviceFlushAndSuspend => entry::gfx_device_flush_and_suspend as *const () as usize,
        Step5B4Kind::FsrDestroyContext => entry::fsr_destroy_context as *const () as usize,
        Step5B4Kind::FsrUpdateJitter => entry::fsr_update_jitter as *const () as usize,
        Step5B4Kind::TexBuildSubresourceTileInfo => entry::tex_build_subresource_tile_info as *const () as usize,
        Step5B4Kind::DisplayQuery120HzSupport => entry::display_query_120hz_support as *const () as usize,
        Step5B4Kind::XmemPagePairPoolInit => entry::xmem_page_pair_pool_init as *const () as usize,
        Step5B4Kind::FsrInitContext => entry::fsr_init_context as *const () as usize,
        Step5B4Kind::RtasRehydrateBatchedA => entry::rtas_rehydrate_batched_a as *const () as usize,
        Step5B4Kind::RtasRehydrateBatchedB => entry::rtas_rehydrate_batched_b as *const () as usize,
        Step5B4Kind::PhysPagePoolInit => entry::phys_page_pool_init as *const () as usize,
        Step5B4Kind::RootSigUnpackAndSerialize => entry::root_sig_unpack_and_serialize as *const () as usize,
        Step5B4Kind::PsoCacheLookupOrClone => entry::pso_cache_lookup_or_clone as *const () as usize,
        Step5B4Kind::RtasBuildBatched => entry::rtas_build_batched as *const () as usize,
    })
}

pub fn check_entry(rva: usize) -> Option<usize> {
    let target = native_target(rva)?;
    Some(match target.kind {
        Step5B4Kind::FsrQueryVramUsage => check::fsr_query_vram_usage as *const () as usize,
        Step5B4Kind::XmemCacheWritebackGpuPools => check::xmem_cache_writeback_gpu_pools as *const () as usize,
        Step5B4Kind::GfxDeviceFlushAndSuspend => check::gfx_device_flush_and_suspend as *const () as usize,
        Step5B4Kind::FsrDestroyContext => check::fsr_destroy_context as *const () as usize,
        Step5B4Kind::FsrUpdateJitter => check::fsr_update_jitter as *const () as usize,
        Step5B4Kind::TexBuildSubresourceTileInfo => check::tex_build_subresource_tile_info as *const () as usize,
        Step5B4Kind::DisplayQuery120HzSupport => check::display_query_120hz_support as *const () as usize,
        Step5B4Kind::XmemPagePairPoolInit => check::xmem_page_pair_pool_init as *const () as usize,
        Step5B4Kind::FsrInitContext => check::fsr_init_context as *const () as usize,
        Step5B4Kind::RtasRehydrateBatchedA => check::rtas_rehydrate_batched_a as *const () as usize,
        Step5B4Kind::RtasRehydrateBatchedB => check::rtas_rehydrate_batched_b as *const () as usize,
        Step5B4Kind::PhysPagePoolInit => check::phys_page_pool_init as *const () as usize,
        Step5B4Kind::RootSigUnpackAndSerialize => check::root_sig_unpack_and_serialize as *const () as usize,
        Step5B4Kind::PsoCacheLookupOrClone => check::pso_cache_lookup_or_clone as *const () as usize,
        Step5B4Kind::RtasBuildBatched => check::rtas_build_batched as *const () as usize,
    })
}

/// Applies `LARP_SGA_STEP5=off|check|native` from the environment for Batch 4.
///
/// # Safety
/// The mapped title image of `size` bytes at `base` must be live and idle.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) -> Report {
    unsafe { apply(mode_from_env(), base, size) }
}

#[cfg(windows)]
pub(crate) unsafe fn init_baked_state(
    base: usize,
    writeback_gpu_pools: Option<WritebackGpuPoolsFn>,
) -> Result<(), &'static str> {
    let mut runtime = Step5B4Runtime::new(unsafe { Step5B4Title::from_image(base) }, Addresses::from_image(base));
    runtime.writeback_gpu_pools = writeback_gpu_pools;
    RUNTIME.set(runtime).map_err(|_| "SGA Step 5 B4 runtime already initialized")
}

/// `Off` touches nothing. `Check` verifies all 15 prologues (fail-closed) and installs
/// self-contained live-check wrappers. `Native` verifies all 15 prologues (fail-closed)
/// and installs tail-jump detours onto [`Step5B4Runtime`].
///
/// # Safety
/// The title image of `size` bytes must be mapped at `base` with no title thread running yet.
#[cfg(windows)]
pub unsafe fn apply(mode: SgaStep4Mode, base: usize, size: usize) -> Report {
    use super::{FunctionTarget, RecompStatus};

    let mut report = Report { mode, ..Report::default() };
    if mode == SgaStep4Mode::Off {
        return report;
    }
    let function = |target: &'static Step5B4Target, replacement| FunctionTarget {
        name: target.baked.export,
        offset: target.baked.rva,
        prologue: &target.baked.prologue,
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
                    "sga step 5 b4: prologue differs"
                );
            }
        }
    }
    if report.mismatched != 0 {
        tracing::warn!(
            mismatched = report.mismatched,
            ?mode,
            "sga step 5 b4: refused, an entry prologue does not match scarlett.exe"
        );
        return report;
    }
    if mode.installs_checks() {
        let _ = CHECK_AT.set(Addresses::from_image(base));
        for target in &NATIVE_TARGETS {
            let Some(wrapper) = check_entry(target.baked.rva) else {
                report.refused += 1;
                continue;
            };
            let orig_slot = &CHECK_ORIG[target.kind as usize];
            match unsafe { super::install_wrapper(base, size, &function(target, wrapper), orig_slot) } {
                RecompStatus::Done => report.installed += 1,
                status => {
                    report.refused += 1;
                    tracing::warn!(
                        rva = target.baked.rva,
                        name = target.baked.export,
                        ?status,
                        "sga step 5 b4: check wrapper refused"
                    );
                }
            }
        }
        return report;
    }

    let Some(mut pool) = super::DetourPool::new(base) else {
        tracing::warn!("sga step 5 b4: native refused, no stub memory near the image");
        return report;
    };
    if unsafe { init_baked_state(base, None) }.is_err() {
        tracing::warn!("sga step 5 b4: native refused, already applied");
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
                    "sga step 5 b4: native detour refused"
                );
            }
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::BTreeSet;

    thread_local! {
        static LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
        static TRAPS: RefCell<u32> = const { RefCell::new(0) };
        static MOCK_U64: RefCell<u64> = const { RefCell::new(0) };
        static MOCK_U32: RefCell<u32> = const { RefCell::new(0) };
        static MOCK_I32: RefCell<i32> = const { RefCell::new(0) };
        static MOCK_U8: RefCell<u8> = const { RefCell::new(0) };
        static MOCK_MEM: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        static MOCK_RS_SNAPSHOT: RefCell<Option<SerializedRsSnap>> = const { RefCell::new(None) };
        static MOCK_PSO_SUBS: RefCell<Vec<Vec<u8>>> = const { RefCell::new(Vec::new()) };
    }

    #[derive(Debug, Clone)]
    struct SerializedRsSnap {
        version: u32,
        flags: u32,
        params: Vec<RootParameter1>,
        ranges: Vec<Vec<DescriptorRange1>>,
        samplers: Vec<StaticSamplerDesc>,
    }

    fn log(s: String) {
        LOG.with(|l| l.borrow_mut().push(s));
    }
    fn take_log() -> Vec<String> {
        LOG.with(|l| std::mem::take(&mut *l.borrow_mut()))
    }
    fn reset_traps() {
        TRAPS.with(|t| *t.borrow_mut() = 0);
    }
    fn traps() -> u32 {
        TRAPS.with(|t| *t.borrow())
    }
    fn mock_trap() {
        TRAPS.with(|t| *t.borrow_mut() += 1);
    }

    unsafe extern "win64" fn m_void_a() { log("hook_a".into()); }
    unsafe extern "win64" fn m_void_b() { log("hook_b".into()); }
    unsafe extern "win64" fn m_void_c() { log("hook_c".into()); }
    unsafe extern "win64" fn m_void_d() { log("hook_d".into()); }
    unsafe extern "win64" fn m_void_e() { log("hook_e".into()); }
    unsafe extern "win64" fn m_flush_finish() { log("gpu_pool_flush_finish".into()); }
    unsafe extern "win64" fn m_teardown_end() { log("fsr_teardown_end".into()); }
    unsafe extern "win64" fn m_ptr_pre_query(p: u64) { log(format!("pre_query:{p:#x}")); }
    unsafe extern "win64" fn m_ptr_reset(p: u64) { log(format!("reset:{p:#x}")); }
    unsafe extern "win64" fn m_ptr_td_begin(p: u64) { log(format!("td_begin:{p:#x}")); }
    unsafe extern "win64" fn m_ptr_rel_a(p: u64) { log(format!("rel_a:{p:#x}")); }
    unsafe extern "win64" fn m_ptr_rel_b(p: u64) { log(format!("rel_b:{p:#x}")); }
    unsafe extern "win64" fn m_ffx_init(p: u64) -> u64 {
        let t = unsafe { read_u64(p as usize) };
        log(format!("ffx_init:{t:#x}"));
        p
    }
    unsafe extern "win64" fn m_ffx_create(ctx: u64, desc: u64, alloc: u64) -> u32 {
        let flags = unsafe { read_u32((desc as usize) + 0x10) };
        let rw = unsafe { read_u32((desc as usize) + 0x14) };
        let dw = unsafe { read_u32((desc as usize) + 0x1c) };
        log(format!("ffx_create:{ctx:#x}:{flags:#x}:{rw}:{dw}:{alloc}"));
        unsafe { write_u64(ctx as usize, 0xdead_beef) };
        0
    }
    unsafe extern "win64" fn m_ffx_destroy(ctx: u64, alloc: u64) -> u32 {
        log(format!("ffx_destroy:{ctx:#x}:{alloc}"));
        0
    }
    unsafe extern "win64" fn m_ffx_query(ctx: u64, desc: u64) -> u32 {
        let qtype = unsafe { read_u64(desc as usize) };
        log(format!("ffx_query:{ctx:#x}:{qtype:#x}"));
        match qtype {
            0x10008 => {
                let out_ptr = unsafe { read_u64((desc as usize) + 0x10) } as usize;
                let v = MOCK_U64.with(|m| *m.borrow());
                unsafe { write_u64(out_ptr, v) };
            }
            0x10005 => {
                let idx = unsafe { read_u32((desc as usize) + 0x10) };
                let pc = unsafe { read_u32((desc as usize) + 0x14) };
                let ox = unsafe { read_u64((desc as usize) + 0x18) } as usize;
                let oy = unsafe { read_u64((desc as usize) + 0x20) } as usize;
                log(format!("ffx_jitter_args:{idx}:{pc}"));
                unsafe {
                    write_f32(ox, 0.25);
                    write_f32(oy, -0.125);
                }
            }
            0x10004 => {
                let rw = unsafe { read_u32((desc as usize) + 0x10) };
                let dw = unsafe { read_u32((desc as usize) + 0x14) };
                let out = unsafe { read_u64((desc as usize) + 0x18) } as usize;
                log(format!("ffx_phase_args:{rw}:{dw}"));
                unsafe { write_u32(out, 16) };
            }
            _ => {}
        }
        0
    }
    unsafe extern "win64" fn m_writeback(ptr: u64, len: u64) {
        log(format!("wb:{ptr:#x}:{len:#x}"));
    }
    unsafe extern "win64" fn m_apply_jitter(ctx: u64, pair_ptr: u64) {
        let x = f32::from_bits(unsafe { read_u32(pair_ptr as usize) });
        let y = f32::from_bits(unsafe { read_u32((pair_ptr as usize) + 4) });
        log(format!("apply_jitter:{ctx:#x}:{x:.6}:{y:.6}"));
    }
    unsafe extern "win64" fn m_tex_desc_to_d3d(dst: u64, src: u64, flag: u32, b: u8) {
        log(format!("tex2d3d:{src:#x}:{flag}:{b}"));
        unsafe { write_u32(dst as usize, 0x1234_5678) };
    }
    unsafe extern "win64" fn m_xg_create(_desc: u64, out: *mut u64) -> i32 {
        unsafe { *out = MOCK_U64.with(|m| *m.borrow()) };
        0
    }
    unsafe extern "win64" fn m_check_hr(hr: i32) -> i32 {
        log(format!("check_hr:{hr:#x}"));
        hr
    }
    unsafe extern "win64" fn m_display_pre(a: u32, b: u64) -> u32 {
        log(format!("disp_pre:{a}:{b}"));
        0
    }
    unsafe extern "win64" fn m_xmem_alloc(size: u64, attr: u64) -> u64 {
        log(format!("xmem_alloc:{size:#x}:{attr:#x}"));
        MOCK_U64.with(|m| *m.borrow())
    }
    unsafe extern "win64" fn m_memset(dst: u64, val: i32, len: u64) -> u64 {
        unsafe { std::ptr::write_bytes(dst as *mut u8, val as u8, len as usize) };
        dst
    }
    unsafe extern "win64" fn m_fsr_cfg(rw: u32, rh: u32, dw: u32, dh: u32) {
        log(format!("fsr_cfg:{rw}x{rh}->{dw}x{dh}"));
    }
    unsafe extern "win64" fn m_param_lookup(hash: u32, kind: u8) -> u16 {
        log(format!("param:{hash:#x}:{kind}"));
        ((hash & 0xff) as u16) | ((kind as u16) << 8)
    }
    unsafe extern "win64" fn m_ffx_chain(a: u64, b: u64, c: u64) -> u64 {
        let bt = unsafe { read_u64(b as usize) };
        let vt = unsafe { read_u64(c as usize) };
        let vid = unsafe { read_u32((c as usize) + 0x10) };
        log(format!("ffx_chain:{bt:#x}:{vt:#x}:{vid:#x}"));
        a
    }
    unsafe extern "win64" fn m_fsr_phase_dims(p: u64, rw: u32, dw: u32) {
        log(format!("phase_dims:{p:#x}:{rw}:{dw}"));
    }
    unsafe extern "win64" fn m_pack_mgr() -> u64 { 0x5555 }
    unsafe extern "win64" fn m_pack_push(mgr: u64, path_ptr: u64) {
        let s = unsafe { std::ffi::CStr::from_ptr(path_ptr as *const i8) }.to_string_lossy().into_owned();
        log(format!("pack_push:{mgr:#x}:{s}"));
    }
    unsafe extern "win64" fn m_shader_load(name_ptr: u64, flags: u32) -> u64 {
        let s = unsafe { std::ffi::CStr::from_ptr(name_ptr as *const i8) }.to_string_lossy().into_owned();
        log(format!("shader_load:{s}:{flags}"));
        MOCK_U64.with(|m| *m.borrow())
    }
    unsafe extern "win64" fn m_pack_pop(mgr: u64) { log(format!("pack_pop:{mgr:#x}")); }
    unsafe extern "win64" fn m_tech_find(tbl: u64, cnt: u16, hash: u32) -> u8 {
        log(format!("tech_find:{tbl:#x}:{cnt}:{hash:#x}"));
        7
    }
    unsafe extern "win64" fn m_open_a(cb: u64) {
        log(format!("open_a:{cb:#x}"));
        let l = MOCK_U64.with(|m| *m.borrow());
        unsafe { write_u64((cb as usize) + 0x48, l) };
    }
    unsafe extern "win64" fn m_open_b(cb: u64) {
        log(format!("open_b:{cb:#x}"));
        let l = MOCK_U64.with(|m| *m.borrow());
        unsafe { write_u64((cb as usize) + 0x48, l) };
    }
    unsafe extern "win64" fn m_need_flush_a(ctx: u64) -> u8 {
        log(format!("need_flush_a:{ctx:#x}"));
        MOCK_U8.with(|m| *m.borrow())
    }
    unsafe extern "win64" fn m_need_flush_b(ctx: u64) -> u8 {
        log(format!("need_flush_b:{ctx:#x}"));
        MOCK_U8.with(|m| *m.borrow())
    }
    unsafe extern "win64" fn m_submit_a(ctx: u64) { log(format!("submit_a:{ctx:#x}")); }
    unsafe extern "win64" fn m_submit_b(ctx: u64) { log(format!("submit_b:{ctx:#x}")); }
    unsafe extern "win64" fn m_wait_flag(fp: u64, a: u8, b: u8) {
        log(format!("wait_flag:{a}:{b}"));
        unsafe { write_u32(fp as usize, 0x0200_0000) };
    }
    unsafe extern "win64" fn m_alloc_phys(flags: u32, count: *mut u64, ptr: u64) -> i32 {
        let want = unsafe { *count };
        log(format!("alloc_phys:{flags:#x}:{want}:{ptr:#x}"));
        let mode = MOCK_I32.with(|m| *m.borrow());
        if mode == 1 {
            return 0; // fail
        }
        if mode == 2 {
            unsafe { *count = want.saturating_sub(1) };
            return 1; // short count
        }
        1
    }
    unsafe extern "win64" fn m_serialize_rs(
        desc_ptr: *const c_void,
        out_blob: *mut *mut c_void,
        err_blob: *mut *mut c_void,
    ) -> i32 {
        let d = unsafe { &*(desc_ptr as *const VersionedRootSignatureDesc11) };
        let params = if d.num_parameters == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(d.parameters, d.num_parameters as usize) }.to_vec()
        };
        let mut ranges = Vec::new();
        for p in &params {
            if p.parameter_type == 0 {
                let s = if p.u0 == 0 {
                    Vec::new()
                } else {
                    unsafe { std::slice::from_raw_parts(p.u2 as *const DescriptorRange1, p.u0 as usize) }.to_vec()
                };
                ranges.push(s);
            }
        }
        let samplers = if d.num_static_samplers == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(d.static_samplers, d.num_static_samplers as usize) }.to_vec()
        };
        MOCK_RS_SNAPSHOT.with(|s| {
            *s.borrow_mut() = Some(SerializedRsSnap {
                version: d.version,
                flags: d.flags,
                params,
                ranges,
                samplers,
            });
        });
        unsafe {
            *out_blob = 0xCAFE_BABEu64 as *mut c_void;
            *err_blob = MOCK_U64.with(|m| *m.borrow()) as *mut c_void;
        }
        MOCK_I32.with(|m| *m.borrow())
    }
    unsafe extern "win64" fn m_rwlock_wait(waddr: u64, v: u32, exp: *mut u64) -> u8 {
        log(format!("rwlock_wait:{v}"));
        let cur = unsafe { read_u64(waddr as usize) };
        unsafe { *exp = cur };
        1
    }
    unsafe extern "win64" fn m_pso_hash(key_ptr: u64) -> u64 {
        unsafe { read_u64(key_ptr as usize) }
    }
    unsafe extern "win64" fn m_ds_stencil(_p: u64) -> u8 {
        MOCK_U8.with(|m| *m.borrow())
    }
    unsafe extern "win64" fn m_rwlock_rel(lock_addr: u64) {
        log(format!("rwlock_rel:{lock_addr:#x}"));
        let a = unsafe { &*(lock_addr as *const AtomicU32) };
        a.fetch_sub(1, Ordering::Release);
    }
    unsafe extern "win64" fn m_rtas_flush(cb: u64) { log(format!("rtas_flush:{cb:#x}")); }
    unsafe extern "win64" fn m_rtas_trans(cb: u64, buf: u64, from: u32, to: u32, sub: *const [u8; 6]) {
        let s = unsafe { *sub };
        assert_eq!(s, [0xff; 6]);
        log(format!("rtas_trans:{cb:#x}:{buf:#x}:{from}->{to}"));
    }
    unsafe extern "win64" fn m_valloc(_addr: u64, sz: u64, fl: u32, prot: u32) -> u64 {
        log(format!("valloc:{sz:#x}:{fl:#x}:{prot:#x}"));
        MOCK_MEM.with(|m| {
            let mut v = m.borrow_mut();
            v.clear();
            v.resize(sz as usize, 0);
            v.as_mut_ptr() as u64
        })
    }

    fn mock_title() -> Step5B4Title {
        Step5B4Title {
            ffx_init_header: m_ffx_init,
            fsr_pre_query: m_ptr_pre_query,
            ffx_create_context: m_ffx_create,
            ffx_destroy_context: m_ffx_destroy,
            ffx_query: m_ffx_query,
            xmem_cache_writeback_range: m_writeback,
            gpu_pool_flush_finish: m_flush_finish,
            flush_hook_a: m_void_a,
            flush_hook_b: m_void_b,
            flush_hook_c: m_void_c,
            flush_hook_d: m_void_d,
            flush_state_reset: m_ptr_reset,
            flush_hook_e: m_void_e,
            fsr_teardown_begin: m_ptr_td_begin,
            fsr_teardown_end: m_teardown_end,
            fsr_release_kind_a: m_ptr_rel_a,
            fsr_release_kind_b: m_ptr_rel_b,
            fsr_apply_jitter: m_apply_jitter,
            tex_desc_to_d3d_desc: m_tex_desc_to_d3d,
            xg_create_texture_computer: m_xg_create,
            rdev_check_hresult_fatal: m_check_hr,
            display_mode_pre_query: m_display_pre,
            xmem_alloc: m_xmem_alloc,
            memset_thunk: m_memset,
            fsr_config_resolutions: m_fsr_cfg,
            shader_param_lookup: m_param_lookup,
            ffx_chain_descs: m_ffx_chain,
            fsr_set_phase_dims: m_fsr_phase_dims,
            shader_pack_mgr: m_pack_mgr,
            shader_pack_push_path: m_pack_push,
            shader_load_by_name: m_shader_load,
            shader_pack_pop_path: m_pack_pop,
            shader_technique_find: m_tech_find,
            cmdlist_open_a: m_open_a,
            cmdlist_open_b: m_open_b,
            cmdlist_need_flush_a: m_need_flush_a,
            cmdlist_need_flush_b: m_need_flush_b,
            cmdlist_submit_a: m_submit_a,
            cmdlist_submit_b: m_submit_b,
            cmdlist_wait_flag: m_wait_flag,
            xmem_alloc_phys_pages: m_alloc_phys,
            d3d12_serialize_versioned_rs: m_serialize_rs,
            rwlock_wait: m_rwlock_wait,
            pso_hash_key: m_pso_hash,
            ds_stencil_active: m_ds_stencil,
            rwlock_release_read: m_rwlock_rel,
            rtas_flush_barriers: m_rtas_flush,
            rtas_transition_buf: m_rtas_trans,
        }
    }

    fn mock_rt(at: Addresses) -> Step5B4Runtime {
        Step5B4Runtime { title: mock_title(), at, trap: mock_trap, writeback_gpu_pools: None }
    }

    #[test]
    fn manifest_fragment_and_target_tables_are_disjoint_and_complete() {
        assert_eq!(entries().len(), 15);
        assert_eq!(deferred().len(), 5);

        let native_rvas: BTreeSet<usize> = entries().iter().map(|t| t.baked.rva).collect();
        let def_rvas: BTreeSet<usize> = deferred().iter().map(|d| d.rva).collect();
        assert_eq!(native_rvas.len(), 15);
        assert_eq!(def_rvas.len(), 5);
        assert!(native_rvas.is_disjoint(&def_rvas));

        // Ensure all 20 assigned RVAs are accounted for (15 implemented + 5 skipped/deferred).
        let expected_20 = BTreeSet::from([
            0x28f_0610, 0x267_8250, 0x249_0080, 0x28e_f470, 0x28e_f560,
            0x034_41f0, 0x248_1ca0, 0x1d6_bdf0, 0x28e_f1d0, 0x0ea_6c60,
            0x249_0a20, 0x1e6_c110, 0x1e8_6440, 0x247_3e20, 0x221_63d0,
            0x247_af60, 0x55a_c630, 0x1e1_cf60, 0x247_9f40, 0x0fe_4e50,
        ]);
        let union: BTreeSet<usize> = native_rvas.union(&def_rvas).copied().collect();
        assert_eq!(union, expected_20);

        // Verify unique native & check entry addresses for all 15 targets.
        let mut native_eps = BTreeSet::new();
        let mut check_eps = BTreeSet::new();
        for t in entries() {
            assert!(is_tls_independent_rva(t.baked.rva));
            assert!(native_eps.insert(native_entry(t.baked.rva).unwrap()));
            assert!(check_eps.insert(check_entry(t.baked.rva).unwrap()));
        }
        assert_eq!(native_eps.len(), 15);
        assert_eq!(check_eps.len(), 15);

        // Verify manifest fragment JSON matches NATIVE_TARGETS byte-for-byte.
        let manifest = include_str!("../testdata/sga_step5_b4_detours.json");
        for t in entries() {
            let rva_needle = format!("\"rva\": \"{:#x}\"", t.baked.rva);
            let exp_needle = format!("\"hal_export_name\": \"{}\"", t.baked.export);
            let hex: String = t.baked.prologue.iter().map(|b| format!("{b:02x}")).collect();
            let pro_needle = format!("\"expected_prologue_hex\": \"{hex}\"");
            assert!(manifest.contains(&rva_needle), "missing {rva_needle}");
            assert!(manifest.contains(&exp_needle), "missing {exp_needle}");
            assert!(manifest.contains(&pro_needle), "missing {pro_needle}");
        }
        // Host-owned / deferred RVAs must NOT appear in the detour manifest fragment.
        for d in deferred() {
            let rva_needle = format!("\"rva\": \"{:#x}\"", d.rva);
            assert!(!manifest.contains(&rva_needle), "host/deferred RVA leaked into manifest: {rva_needle}");
        }
    }

    #[test]
    fn fsr_query_vram_usage_accumulates_and_invokes_order() {
        take_log();
        let mut total = 100u64;
        let at = Addresses { fsr_vram_total: &mut total as *mut u64 as usize, ..Addresses::default() };
        let rt = mock_rt(at);
        MOCK_U64.with(|m| *m.borrow_mut() = 0x4000);
        unsafe { rt.run_fsr_query_vram_usage(0x1000) };
        assert_eq!(total, 100 + 0x4000);
        assert_eq!(take_log(), vec!["pre_query:0x1000", "ffx_init:0x10008", "ffx_query:0x1128:0x10008"]);
    }

    #[test]
    fn xmem_cache_writeback_gpu_pools_flushes_all_four_with_exact_widths() {
        take_log();
        let (mut p0, mut p1, mut p2, mut p3) = (0x1000u64, 0x2000u64, 0x3000u64, 0x4000u64);
        let (mut l0, mut l1, mut l2, mut l3) = (0x100u32, 0x200u32, 0x8000_0001u32, 0x1_0000_0040u64);
        let at = Addresses {
            writeback_ptr_0: &mut p0 as *mut _ as usize,
            writeback_ptr_1: &mut p1 as *mut _ as usize,
            writeback_ptr_2: &mut p2 as *mut _ as usize,
            writeback_ptr_3: &mut p3 as *mut _ as usize,
            writeback_len_0: &mut l0 as *mut _ as usize,
            writeback_len_1: &mut l1 as *mut _ as usize,
            writeback_len_2: &mut l2 as *mut _ as usize,
            writeback_len_3: &mut l3 as *mut _ as usize,
            ..Addresses::default()
        };
        let rt = mock_rt(at);
        let ret = unsafe { rt.run_xmem_cache_writeback_gpu_pools() };
        assert_eq!(ret, 1);
        assert_eq!(
            take_log(),
            vec![
                "wb:0x1000:0x100",
                "wb:0x2000:0x200",
                "wb:0x3000:0x80000001",
                "wb:0x4000:0x100000040",
                "gpu_pool_flush_finish",
            ]
        );
    }

    #[test]
    fn xmem_cache_writeback_gpu_pools_forwards_exact_four_ranges_to_host_hook() {
        unsafe extern "system" fn mock_hook(
            pools: *const (u64, u64),
            count: usize,
            fallback_writeback: PtrPtrFn,
            finish: VoidFn,
        ) {
            log(format!("hook:n={count}"));
            let slice = unsafe { std::slice::from_raw_parts(pools, count) };
            for &(p, l) in slice {
                unsafe { fallback_writeback(p, l) };
            }
            unsafe { finish() };
        }
        take_log();
        let (mut p0, mut p1, mut p2, mut p3) = (0x1100u64, 0x2200u64, 0x3300u64, 0x4400u64);
        let (mut l0, mut l1, mut l2, mut l3) = (0x10u32, 0x20u32, 0x30u32, 0x1_0000_0040u64);
        let at = Addresses {
            writeback_ptr_0: &mut p0 as *mut _ as usize,
            writeback_ptr_1: &mut p1 as *mut _ as usize,
            writeback_ptr_2: &mut p2 as *mut _ as usize,
            writeback_ptr_3: &mut p3 as *mut _ as usize,
            writeback_len_0: &mut l0 as *mut _ as usize,
            writeback_len_1: &mut l1 as *mut _ as usize,
            writeback_len_2: &mut l2 as *mut _ as usize,
            writeback_len_3: &mut l3 as *mut _ as usize,
            ..Addresses::default()
        };
        let mut rt = mock_rt(at);
        rt.writeback_gpu_pools = Some(mock_hook);
        let ret = unsafe { rt.run_xmem_cache_writeback_gpu_pools() };
        assert_eq!(ret, 1);
        assert_eq!(
            take_log(),
            vec![
                "hook:n=4",
                "wb:0x1100:0x10",
                "wb:0x2200:0x20",
                "wb:0x3300:0x30",
                "wb:0x4400:0x100000040",
                "gpu_pool_flush_finish",
            ]
        );
    }

    #[test]
    fn gfx_device_flush_and_suspend_happy_and_trap_paths() {
        unsafe extern "win64" fn obj_b8(_o: u64, arg: u32) { log(format!("obj_b8:{arg}")); }
        unsafe extern "win64" fn obj_c0(_o: u64) { log("obj_c0".into()); }
        unsafe extern "win64" fn dev_278(_d: u64, a: u32, b: u32, c: u32, d: u32) -> i32 {
            log(format!("dev_278:{a}:{b}:{c}:{d}"));
            MOCK_I32.with(|m| *m.borrow())
        }

        let mut obj_vtbl = [0u64; 0x30];
        obj_vtbl[0xb8 / 8] = obj_b8 as *const () as u64;
        obj_vtbl[0xc0 / 8] = obj_c0 as *const () as u64;
        let mut obj = obj_vtbl.as_ptr() as u64;
        let mut obj_ptr = &mut obj as *mut u64 as u64;

        let mut dev_vtbl = [0u64; 0x60];
        dev_vtbl[0x278 / 8] = dev_278 as *const () as u64;
        let mut dev = dev_vtbl.as_ptr() as u64;
        let mut dev_ptr = &mut dev as *mut u64 as u64;

        let mut active_flag = 1u8;
        let mut state_struct = [0u64; 2];
        let at = Addresses {
            flush_obj: &mut obj_ptr as *mut u64 as usize,
            flush_state_struct: state_struct.as_mut_ptr() as usize,
            device: &mut dev_ptr as *mut u64 as usize,
            device_active_flag: &mut active_flag as *mut u8 as usize,
            ..Addresses::default()
        };
        let rt = mock_rt(at);

        take_log();
        reset_traps();
        MOCK_I32.with(|m| *m.borrow_mut() = 0);
        unsafe { rt.run_gfx_device_flush_and_suspend() };
        assert_eq!(traps(), 0);
        assert_eq!(active_flag, 0);
        assert_eq!(
            take_log(),
            vec![
                "hook_a",
                "hook_b",
                "hook_c",
                "obj_b8:0",
                "hook_d",
                "obj_c0",
                &format!("reset:{:#x}", state_struct.as_ptr() as u64),
                "dev_278:2:0:0:0",
                "hook_e",
            ]
        );

        // Falsification: negative HRESULT triggers trap before clearing flag
        active_flag = 1;
        reset_traps();
        MOCK_I32.with(|m| *m.borrow_mut() = -1);
        unsafe { rt.run_gfx_device_flush_and_suspend() };
        assert_eq!(traps(), 1);
        assert_eq!(active_flag, 0);
    }

    #[test]
    fn fsr_destroy_context_releases_only_non_null_fields_in_order() {
        take_log();
        let mut buf = [0u64; 0x40];
        buf[0xb8 / 8] = 0x111;
        buf[0xb0 / 8] = 0; // null: must be skipped
        buf[0xd0 / 8] = 0x333;
        buf[0xc8 / 8] = 0x444;
        buf[0x150 / 8] = 0x555;
        buf[0x128 / 8] = 0x999;

        let rt = mock_rt(Addresses::default());
        let ptr = buf.as_mut_ptr() as u64;
        unsafe { rt.run_fsr_destroy_context(ptr) };

        assert_eq!(buf[0xb8 / 8], 0);
        assert_eq!(buf[0xd0 / 8], 0);
        assert_eq!(buf[0xc8 / 8], 0);
        assert_eq!(buf[0x150 / 8], 0);
        assert_eq!(buf[0x128 / 8], 0);
        assert_eq!(
            take_log(),
            vec![
                format!("td_begin:{ptr:#x}"),
                "rel_a:0x111".into(),
                "rel_a:0x333".into(),
                "rel_b:0x444".into(),
                "rel_b:0x555".into(),
                format!("ffx_destroy:{:#x}:0", ptr + 0x128),
                "fsr_teardown_end".into(),
            ]
        );
    }

    #[test]
    fn fsr_update_jitter_r2_and_ffx_query_paths() {
        let mut vp_idx = 1i32;
        let at = Addresses { viewport_index: &mut vp_idx as *mut i32 as usize, ..Addresses::default() };
        let rt = mock_rt(at);
        let mut ctx = vec![0u8; 0x200];
        let ptr = ctx.as_mut_ptr() as u64;

        // Path 1: R2 quasi-random (`flag == 1`)
        ctx[0x149] = 1;
        unsafe { write_u32((ptr as usize) + 0x114, 7) };
        take_log();
        unsafe { rt.run_fsr_update_jitter(ptr) };
        let (ex, ey) = fsr_r2_jitter(7);
        let gx = f32::from_bits(unsafe { read_u32((ptr as usize) + 0x11c) });
        let gy = f32::from_bits(unsafe { read_u32((ptr as usize) + 0x124) });
        assert_eq!(gx.to_bits(), ex.to_bits());
        assert_eq!(gy.to_bits(), ey.to_bits());
        assert_eq!(take_log(), vec![format!("apply_jitter:{ptr:#x}:{:.6}:{:.6}", ex + ex, ey * -2.0)]);

        // Path 2: ffxQuery (`flag == 0`)
        ctx[0x149] = 0;
        unsafe { write_u32((ptr as usize) + 0x10c, 16) };
        take_log();
        unsafe { rt.run_fsr_update_jitter(ptr) };
        assert_eq!(f32::from_bits(unsafe { read_u32((ptr as usize) + 0x11c) }), 0.25);
        assert_eq!(f32::from_bits(unsafe { read_u32((ptr as usize) + 0x124) }), -0.125);
        assert_eq!(
            take_log(),
            vec![
                "ffx_init:0x10005".into(),
                format!("ffx_query:{:#x}:0x10005", ptr + 0x128),
                "ffx_jitter_args:7:16".into(),
                format!("apply_jitter:{ptr:#x}:0.500000:0.250000"),
            ]
        );
    }

    #[test]
    fn tex_build_subresource_tile_info_packs_mips_slices_and_gates_flags() {
        unsafe extern "win64" fn xg_tiling(
            _c: u64,
            total_tiles: *mut u32,
            packed_mip: *mut [u8; 12],
            _shape: *mut [u8; 12],
            num_subres: *mut u32,
            first: u32,
            tilings: *mut [u8; 12],
        ) {
            assert_eq!(first, 0);
            assert_eq!(unsafe { *num_subres }, 16);
            let mode = MOCK_U32.with(|m| *m.borrow());
            if mode == 1 {
                // Falsification: std=6, packed=1 -> needed=7 -> must return 0
                unsafe {
                    (*packed_mip)[0] = 6;
                    (*packed_mip)[1] = 1;
                }
                return;
            }
            unsafe {
                *total_tiles = 40; // 2 array slices -> 20 tiles/slice
                (*packed_mip)[0] = 2; // 2 standard mips
                (*packed_mip)[1] = 3; // 3 packed mips -> total = 5
                // Mip 0: w=4, h=3, start=0 (12 tiles)
                let t0 = &mut *tilings.add(0);
                t0[0..4].copy_from_slice(&4u32.to_le_bytes());
                t0[4..6].copy_from_slice(&3u16.to_le_bytes());
                t0[8..10].copy_from_slice(&0u16.to_le_bytes());
                // Mip 1: w=2, h=2, start=12 (4 tiles; sum=16, rem=20-16=4)
                let t1 = &mut *tilings.add(1);
                t1[0..4].copy_from_slice(&2u32.to_le_bytes());
                t1[4..6].copy_from_slice(&2u16.to_le_bytes());
                t1[8..10].copy_from_slice(&12u16.to_le_bytes());
            }
        }
        unsafe extern "win64" fn xg_release(_c: u64) -> u32 {
            log("xg_release".into());
            0
        }

        let mut vtbl = [0u64; 0x10];
        vtbl[0x08 / 8] = xg_release as *const () as u64;
        vtbl[0x50 / 8] = xg_tiling as *const () as u64;
        let comp = vtbl.as_ptr() as u64;
        MOCK_U64.with(|m| *m.borrow_mut() = &comp as *const u64 as u64);

        let rt = mock_rt(Addresses::default());
        let mut desc = [0u8; 32];
        let mut out = [0xAAu8; 32];

        // Flag bit 4 clear -> returns 0 without touching out
        assert_eq!(unsafe { rt.run_tex_build_subresource_tile_info(desc.as_ptr() as u64, out.as_mut_ptr() as u64) }, 0);
        assert_eq!(out[0], 0xAA);

        // Happy path: 2D array with 2 slices (kind != 3)
        desc[0xc] = 0x10;
        desc[0x6] = 2; // not 3D
        desc[0x4..0x6].copy_from_slice(&2u16.to_le_bytes());
        MOCK_U32.with(|m| *m.borrow_mut() = 0);
        take_log();
        let ok = unsafe { rt.run_tex_build_subresource_tile_info(desc.as_ptr() as u64, out.as_mut_ptr() as u64) };
        assert_eq!(ok, 1);
        assert_eq!(u32::from_le_bytes(out[0..4].try_into().unwrap()), (3 << 24) | (4 << 16) | 0);
        assert_eq!(u32::from_le_bytes(out[4..8].try_into().unwrap()), (2 << 24) | (2 << 16) | 12);
        // Packed tail at index 2 (offset 8): byte+2 = rem (4), byte+3 = 1
        assert_eq!(out[10], 4);
        assert_eq!(out[11], 1);
        assert_eq!(out[0x18], 5);
        assert_eq!(out[0x19], 2);
        assert_eq!(u16::from_le_bytes(out[0x1a..0x1c].try_into().unwrap()), 40);
        assert_eq!(u16::from_le_bytes(out[0x1c..0x1e].try_into().unwrap()), 20);
        assert_eq!(u16::from_le_bytes(out[0x1e..0x20].try_into().unwrap()), 2);
        assert!(take_log().contains(&"xg_release".to_string()));

        // Overflow path: needed == 7 -> returns 0
        MOCK_U32.with(|m| *m.borrow_mut() = 1);
        assert_eq!(unsafe { rt.run_tex_build_subresource_tile_info(desc.as_ptr() as u64, out.as_mut_ptr() as u64) }, 0);
    }

    #[test]
    fn display_query_120hz_support_detects_120hz_and_60hz_and_releases_all() {
        unsafe extern "win64" fn dev_qi(_d: u64, _iid: u64, out: *mut u64) -> i32 {
            unsafe { *out = MOCK_U64.with(|m| *m.borrow()) };
            0
        }
        unsafe extern "win64" fn dxgi_adapter(obj: u64, out: *mut u64) -> i32 {
            unsafe { *out = read_u64((obj as usize) + 8) };
            0
        }
        unsafe extern "win64" fn adp_enum(obj: u64, idx: u32, out: *mut u64) -> i32 {
            assert_eq!(idx, 0);
            unsafe { *out = read_u64((obj as usize) + 8) };
            0
        }
        unsafe extern "win64" fn out_modes(_o: u64, _f: u32, _fl: u32, cnt: *mut u32, buf: *mut [u8; 32]) -> i32 {
            if buf.is_null() {
                unsafe { *cnt = 2 };
                return 0;
            }
            let has_120 = MOCK_U8.with(|m| *m.borrow()) != 0;
            unsafe {
                let m0 = &mut *buf.add(0);
                m0[8..12].copy_from_slice(&60u32.to_le_bytes());
                let m1 = &mut *buf.add(1);
                m1[8..12].copy_from_slice(&(if has_120 { 120u32 } else { 59u32 }).to_le_bytes());
            }
            0
        }
        unsafe extern "win64" fn com_rel(obj: u64) -> u32 {
            log(format!("rel:{:#x}", unsafe { read_u64((obj as usize) + 16) }));
            0
        }

        let mut dev_vtbl = [0u64; 8];
        dev_vtbl[0] = dev_qi as *const () as u64;
        let mut dxgi_vtbl = [0u64; 10];
        dxgi_vtbl[0x10 / 8] = com_rel as *const () as u64;
        dxgi_vtbl[0x38 / 8] = dxgi_adapter as *const () as u64;
        let mut adp_vtbl = [0u64; 10];
        adp_vtbl[0x10 / 8] = com_rel as *const () as u64;
        adp_vtbl[0x38 / 8] = adp_enum as *const () as u64;
        let mut out_vtbl = [0u64; 24];
        out_vtbl[0x10 / 8] = com_rel as *const () as u64;
        out_vtbl[0xa8 / 8] = out_modes as *const () as u64;

        let out_obj = [out_vtbl.as_ptr() as u64, 0, 3];
        let adp_obj = [adp_vtbl.as_ptr() as u64, out_obj.as_ptr() as u64, 2];
        let dxgi_obj = [dxgi_vtbl.as_ptr() as u64, adp_obj.as_ptr() as u64, 1];
        let dev_obj = [dev_vtbl.as_ptr() as u64];
        let mut dev_ptr = dev_obj.as_ptr() as u64;
        MOCK_U64.with(|m| *m.borrow_mut() = dxgi_obj.as_ptr() as u64);

        let mut flag = 0u8;
        let mut packed = 0u64;
        let iid = [0u8; 16];
        let at = Addresses {
            device: &mut dev_ptr as *mut u64 as usize,
            display_iid: iid.as_ptr() as usize,
            display_120hz_flag: &mut flag as *mut u8 as usize,
            display_refresh_packed: &mut packed as *mut u64 as usize,
            ..Addresses::default()
        };
        let rt = mock_rt(at);

        // 120Hz supported
        take_log();
        MOCK_U8.with(|m| *m.borrow_mut() = 1);
        unsafe { rt.run_display_query_120hz_support() };
        assert_eq!(flag, 1);
        assert_eq!(packed, 0x1_0000_0078);
        let l = take_log();
        assert_eq!(l.iter().filter(|s| s.starts_with("rel:")).cloned().collect::<Vec<_>>(), vec!["rel:0x3", "rel:0x2", "rel:0x1"]);

        // 60Hz fallback
        take_log();
        MOCK_U8.with(|m| *m.borrow_mut() = 0);
        unsafe { rt.run_display_query_120hz_support() };
        assert_eq!(flag, 0);
        assert_eq!(packed, 0x1_0000_003c);
    }

    #[test]
    fn xmem_page_pair_pool_init_wires_8_plus_40_pairs_and_guards_reinit_and_oom() {
        let mut attr_flag = 1u8;
        let at = Addresses { xmem_pool_attr_flag: &mut attr_flag as *mut u8 as usize, ..Addresses::default() };
        let rt = mock_rt(at);
        let mut pool = vec![0u8; 0x500];
        let mut backing = vec![0xCCu8; 0x6_0000];

        // OOM path returns 0
        MOCK_U64.with(|m| *m.borrow_mut() = 0);
        take_log();
        assert_eq!(unsafe { rt.run_xmem_page_pair_pool_init(pool.as_mut_ptr() as u64) }, 0);
        assert_eq!(take_log(), vec!["xmem_alloc:0x60000:0xf0814000"]);

        // Happy path with attr_flag == 0
        unsafe { write_u8(at.xmem_pool_attr_flag, 0) };
        MOCK_U64.with(|m| *m.borrow_mut() = backing.as_mut_ptr() as u64);
        take_log();
        let ret = unsafe { rt.run_xmem_page_pair_pool_init(pool.as_mut_ptr() as u64) };
        assert_eq!(ret, 0x301);
        assert_eq!(take_log(), vec!["xmem_alloc:0x60000:0x0"]);
        let pbase = pool.as_ptr() as usize;
        let bptr = backing.as_ptr() as u64;
        assert_eq!(unsafe { read_u64(pbase + 0x490) }, bptr);
        assert_eq!(unsafe { read_u32(pbase + 0x498) }, 0x6_0000);
        assert_eq!(unsafe { read_u32(pbase + 0x480) }, 8);
        assert_eq!(unsafe { read_u32(pbase + 0x484) }, 40);
        assert_eq!(unsafe { read_u64(pbase + 7 * 0x18 + 8) }, bptr + 0xf000);
        assert_eq!(unsafe { read_u64(pbase + 0xc0 + 39 * 0x18 + 8) }, bptr + 0x5f000);
        assert!(backing.iter().all(|&b| b == 0));

        // Already-init returns 0 immediately without calling XMemAlloc
        take_log();
        assert_eq!(unsafe { rt.run_xmem_page_pair_pool_init(pool.as_mut_ptr() as u64) }, 0);
        assert!(take_log().is_empty());
    }

    #[test]
    fn fsr_init_context_decodes_xor_path_and_populates_all_fields() {
        let decoded = decode_fsr_shader_pack_path();
        assert_eq!(&decoded, b"platform:/shaders/v2\0");

        let mut dev = 0x7777u64;
        let name = b"FSRCreateMasks\0";
        let mut shader_obj = vec![0u8; 0xd00];
        unsafe {
            write_u64(shader_obj.as_mut_ptr() as usize + 0xc80, 0xABCD);
            write_u16(shader_obj.as_mut_ptr() as usize + 0xcf8, 12);
        }
        MOCK_U64.with(|m| *m.borrow_mut() = shader_obj.as_ptr() as u64);

        let at = Addresses {
            device: &mut dev as *mut u64 as usize,
            str_fsr_create_masks: name.as_ptr() as usize,
            ..Addresses::default()
        };
        let rt = mock_rt(at);

        let mut ctx = vec![0u8; 0x240];
        let cptr = ctx.as_mut_ptr() as usize;
        unsafe {
            write_u32(cptr + 0xf8, 1920);
            write_u32(cptr + 0xfc, 1080);
            write_u32(cptr + 0x100, 3840);
            write_u32(cptr + 0x104, 2160);
            write_u32(cptr + 0x108, 99);
            write_u32(cptr + 0x22c, u32::MAX); // -1 => keep ffxQuery result (16)
            write_u8(cptr + 0x145, 1);
            write_u8(cptr + 0x146, 1);
            write_u8(cptr + 0x147, 1);
            write_u8(cptr + 0x148, 1);
        }

        take_log();
        unsafe { rt.run_fsr_init_context(cptr as u64) };
        let l = take_log();
        assert_eq!(unsafe { read_u32(cptr + 0x108) }, 0);
        assert_eq!(unsafe { read_u32(cptr + 0x10c) }, 16);
        assert_eq!(unsafe { read_u8(cptr + 0xf0) }, 7);
        assert_eq!(unsafe { read_u64(cptr + 0xe8) }, shader_obj.as_ptr() as u64);
        assert!(l.contains(&"pack_push:0x5555:platform:/shaders/v2".to_string()));
        assert!(l.contains(&"shader_load:FSRCreateMasks:0".to_string()));
        assert!(l.contains(&"ffx_chain:0x1000002:0x1000b:0x1001001".to_string()));
        // flags = ((1<<5)|1) + 1*8 | (1<<4) = 0x21 + 8 | 0x10 = 0x39
        assert!(l.iter().any(|s| s.contains(":0x39:1920:3840:0")));

        // Override phase_count when +0x22c != -1
        unsafe { write_u32(cptr + 0x22c, 32) };
        unsafe { rt.run_fsr_init_context(cptr as u64) };
        assert_eq!(unsafe { read_u32(cptr + 0x10c) }, 32);
    }

    #[test]
    fn rtas_rehydrate_batched_a_and_b_batch_16_remap_window_and_emit_barrier() {
        unsafe extern "win64" fn mock_rehydrate(
            b: u64,
            l: u64,
            n: u32,
            descs: *const c_void,
            ptrs: *const u64,
        ) -> i32 {
            let first = unsafe { *(descs as *const RtasRehydrateDesc) };
            let first_cpu = unsafe { *ptrs };
            log(format!("rehydrate:{b:#x}:{l:#x}:n={n}:dst={:#x}:cpu={:#x}", first.dest_va, first_cpu));
            0
        }
        unsafe extern "win64" fn mock_barrier(l: u64, n: u32, b: *const [u64; 4]) {
            let bar = unsafe { *b };
            log(format!("barrier:{l:#x}:{n}:{:?}", bar));
        }

        let mut list_vtbl = [0u64; 0x20];
        list_vtbl[0xd0 / 8] = mock_barrier as *const () as u64;
        let list_obj = [list_vtbl.as_ptr() as u64];
        let list_ptr = list_obj.as_ptr() as u64;

        let mut bvh = 0xB000u64;
        let mut iat_reh = mock_rehydrate as *const () as u64;
        let mut win_a = vec![0u8; 0x2000];
        let mut win_a_addr = win_a.as_ptr() as u64;
        let mut win_b_addr = 0x8000_0000u64;
        let mut win_sz = 0x2000u64;

        // Place 17 valid rehydrate items (each 0x80 bytes inside win_a, addressed via win_b)
        let mut src_vas = Vec::new();
        let mut dst_vas = Vec::new();
        let mut desc_blobs = vec![[0u64; 8]; 17];
        let mut desc_ptrs = Vec::new();
        for i in 0..17usize {
            let off = i * 0x80;
            unsafe {
                write_u64(win_a.as_mut_ptr() as usize + off + 0x20, 0x140);
                write_u64(win_a.as_mut_ptr() as usize + off + 0x28, 0x100); // hdr_off = 0x40
                write_u8(win_a.as_mut_ptr() as usize + off + 0x43, 1); // bit 0 set -> valid
            }
            src_vas.push(win_b_addr + off as u64);
            dst_vas.push(0x9000_0000 + (i as u64) * 0x100);
            desc_blobs[i][5] = 0x10 + i as u64;
            desc_ptrs.push(desc_blobs[i].as_ptr() as u64);
        }

        let at = Addresses {
            bvh_builder: &mut bvh as *mut u64 as usize,
            window_a: &mut win_a_addr as *mut u64 as usize,
            window_b: &mut win_b_addr as *mut u64 as usize,
            window_size: &mut win_sz as *mut u64 as usize,
            iat_bvh_rehydrate_batched: &mut iat_reh as *mut u64 as usize,
            ..Addresses::default()
        };
        let rt = mock_rt(at);

        // Test A (`-0x12300` / `-0x168`) and B (`-0x12780` / `-0x5e8`)
        let mut big = vec![0u8; 0x13000];
        let cmdbuf = big.as_mut_ptr() as usize + 0x12800;
        let mut flag_word = 0u32;
        unsafe {
            write_u64(cmdbuf - 0x168, &mut flag_word as *mut u32 as u64);
            write_u64(cmdbuf - 0x5e8, &mut flag_word as *mut u32 as u64);
            write_u64(cmdbuf + 0x48, 0); // force open_a / open_b
        }
        MOCK_U64.with(|m| *m.borrow_mut() = list_ptr);
        MOCK_U8.with(|m| *m.borrow_mut() = 1); // trigger flush path

        take_log();
        unsafe {
            rt.run_rtas_rehydrate_batched_a(
                cmdbuf as u64,
                src_vas.as_ptr() as u64,
                dst_vas.as_ptr() as u64,
                desc_ptrs.as_ptr() as u64,
                17,
            );
        }
        let la = take_log();
        assert!(la.iter().any(|s| s.contains("open_a:")));
        assert!(la.iter().any(|s| s.contains("n=16:")));
        assert!(la.iter().any(|s| s.contains("n=1:")));
        assert!(la.iter().any(|s| s.contains("submit_a:")));
        assert!(la.iter().any(|s| s.starts_with("barrier:")));

        // Reset flag_word and list for variant B
        unsafe {
            write_u32(&mut flag_word as *mut u32 as usize, 0);
            write_u64(cmdbuf + 0x48, 0);
        }
        take_log();
        unsafe {
            rt.run_rtas_rehydrate_batched_b(
                cmdbuf as u64,
                src_vas.as_ptr() as u64,
                dst_vas.as_ptr() as u64,
                desc_ptrs.as_ptr() as u64,
                17,
            );
        }
        let lb = take_log();
        assert!(lb.iter().any(|s| s.contains("open_b:")));
        assert!(lb.iter().any(|s| s.contains("submit_b:")));
        assert!(lb.iter().any(|s| s.contains("n=16:")));
        assert!(lb.iter().any(|s| s.contains("n=1:")));
    }

    #[test]
    fn phys_page_pool_init_populates_freelist_and_traps_on_failure() {
        let (mut total, mut free, mut pages_p, mut sa, mut sb, mut fl_p) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        let mut head = 0x1234u16;
        let mut iat_va = m_valloc as *const () as u64;
        let at = Addresses {
            phys_pool_total_pages: &mut total as *mut _ as usize,
            phys_pool_free_pages: &mut free as *mut _ as usize,
            phys_pool_pages_ptr: &mut pages_p as *mut _ as usize,
            phys_pool_slot_a_ptr: &mut sa as *mut _ as usize,
            phys_pool_slot_b_ptr: &mut sb as *mut _ as usize,
            phys_pool_freelist_ptr: &mut fl_p as *mut _ as usize,
            phys_pool_freelist_head: &mut head as *mut _ as usize,
            iat_virtual_alloc: &mut iat_va as *mut _ as usize,
            ..Addresses::default()
        };
        let rt = mock_rt(at);

        // Zero size is a no-op
        take_log();
        unsafe { rt.run_phys_page_pool_init(0) };
        assert!(take_log().is_empty());
        assert_eq!(head, 0x1234);

        // 19 pages (19*65536 - 100 bytes -> rounds up to 19 pages; tests non-multiple of 16!)
        reset_traps();
        MOCK_I32.with(|m| *m.borrow_mut() = 0);
        unsafe { rt.run_phys_page_pool_init(19 * 0x10000 - 100) };
        assert_eq!(traps(), 0);
        assert_eq!(total, 19);
        assert_eq!(free, 19);
        assert_eq!(sa, pages_p + 19 * 8);
        assert_eq!(sb, sa);
        assert_eq!(fl_p, sa + 19 * 8);
        assert_eq!(head, 0);
        for i in 0..19usize {
            assert_eq!(unsafe { read_u16(fl_p as usize + i * 2) }, (i + 1) as u16);
        }

        // Falsification: allocation failure triggers trap
        reset_traps();
        MOCK_I32.with(|m| *m.borrow_mut() = 1);
        unsafe { rt.run_phys_page_pool_init(0x20000) };
        assert_eq!(traps(), 1);

        // Falsification: short physical page count triggers trap
        reset_traps();
        MOCK_I32.with(|m| *m.borrow_mut() = 2);
        unsafe { rt.run_phys_page_pool_init(0x20000) };
        assert_eq!(traps(), 1);
    }

    #[test]
    fn root_sig_unpack_and_serialize_decodes_all_param_kinds_samplers_and_releases_err_blob() {
        unsafe extern "win64" fn err_rel(_o: u64) -> u32 {
            log("err_blob_release".into());
            0
        }
        let mut err_vtbl = [0u64; 4];
        err_vtbl[0x10 / 8] = err_rel as *const () as u64;
        let err_obj = [err_vtbl.as_ptr() as u64];

        // Construct a compact binary root signature containing all 4 param kinds + 1 static sampler:
        // Header (6 bytes): num_params=4, flags=0x0015 (u16), pad=0,0, num_samplers=1
        let mut bytes: Vec<u8> = vec![4, 0x15, 0x00, 0, 0, 1];
        // Param 0: DescriptorTable (tag=0), space=2, num_ranges=2 -> b0=(2<<4)|(2<<2)|0=0x28, b1=0
        bytes.extend_from_slice(&[0x28, 0x00]);
        //   Group 0 (SRV): count=1, bits=4 (low nibble = 1 => 1+3=4 bits) -> hdr=(1<<4)|1=0x11, hi=0x00, data=0x50 (reg=5)
        bytes.extend_from_slice(&[0x11, 0x00, 0x50]);
        //   Group 1 (UAV): 0
        bytes.push(0);
        //   Group 2 (CBV): count=1, bits=3 (low nibble = 0 => 3 bits) -> hdr=0x10, hi=0x00, data=0x60 (top 3 bits = 0b011 = 3)
        bytes.extend_from_slice(&[0x10, 0x00, 0x60]);
        //   Group 3 (Sampler): 0
        bytes.push(0);
        // Param 1: Constants (tag=1), num_32bit=6, reg=9 -> b0=((9&1)<<7)|(6<<2)|1=0x99, b1=(9>>1)=4
        bytes.extend_from_slice(&[0x99, 0x04]);
        // Param 2: Root SRV (tag=2), space=1, reg=11 -> b0=((11&3)<<6)|(1<<4)|2=0xd2, b1=(11>>2)=2
        bytes.extend_from_slice(&[0xd2, 0x02]);
        // Param 3: Root UAV (tag=3), space=3, reg=7 -> b0=((7&3)<<6)|(3<<4)|3=0xf3, b1=(7>>2)=1
        bytes.extend_from_slice(&[0xf3, 0x01]);
        // Static sampler 0:
        //   filter=0x0095 (u16), b2=addrU(1)|addrV(2<<4)=0x21, b3=addrW(3)|cmp(4<<4)=0x43, b4=aniso(8)|border(2<<5)=0x48
        bytes.extend_from_slice(&[0x95, 0x00, 0x21, 0x43, 0x48]);
        //   mip_lod_bias: quantized byte 24 -> 24*0.125 - 3.0 = 0.0
        bytes.push(24);
        //   min_lod: escape 0xff + f32(1.5)
        bytes.push(0xff);
        bytes.extend_from_slice(&1.5f32.to_le_bytes());
        //   max_lod: quantized byte 40 -> 40*0.125 - 3.0 = 2.0
        bytes.push(40);
        //   reg=5, space=1 -> (1<<6)|5 = 0x45
        bytes.push(0x45);
        // 2 bytes of 4-byte alignment padding at end (allowed: end - p in 0..=3)
        bytes.extend_from_slice(&[0, 0]);

        let rt = mock_rt(Addresses::default());
        MOCK_U64.with(|m| *m.borrow_mut() = err_obj.as_ptr() as u64);
        MOCK_I32.with(|m| *m.borrow_mut() = 0);
        take_log();
        reset_traps();

        let mut out_blob: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            rt.run_root_sig_unpack_and_serialize(
                bytes.as_ptr(),
                bytes.as_ptr().add(bytes.len()),
                &mut out_blob,
            )
        };
        assert_eq!(hr, 0);
        assert_eq!(traps(), 0);
        assert_eq!(out_blob as u64, 0xCAFE_BABE);
        assert_eq!(take_log(), vec!["err_blob_release"]);

        let snap = MOCK_RS_SNAPSHOT.with(|s| s.borrow().clone()).unwrap();
        assert_eq!(snap.version, 2);
        assert_eq!(snap.flags, 0x15);
        assert_eq!(snap.params.len(), 4);
        assert_eq!(snap.ranges[0].len(), 2);
        assert_eq!(snap.ranges[0][0], DescriptorRange1 { range_type: 0, num_descriptors: 1, base_shader_register: 5, register_space: 2, flags: 1, offset_in_descriptors_from_table_start: 0xffff_ffff });
        assert_eq!(snap.ranges[0][1], DescriptorRange1 { range_type: 2, num_descriptors: 1, base_shader_register: 3, register_space: 2, flags: 1, offset_in_descriptors_from_table_start: 0xffff_ffff });
        assert_eq!((snap.params[1].parameter_type, snap.params[1].u0, snap.params[1].u2), (1, 9, 6));
        assert_eq!((snap.params[2].parameter_type, snap.params[2].u0, snap.params[2].u1), (3, 11, 1));
        assert_eq!((snap.params[3].parameter_type, snap.params[3].u0, snap.params[3].u1), (4, 7, 3));
        assert_eq!(snap.samplers.len(), 1);
        let sm = snap.samplers[0];
        assert_eq!((sm.filter, sm.address_u, sm.address_v, sm.address_w, sm.comparison_func, sm.max_anisotropy, sm.border_color), (0x95, 1, 2, 3, 4, 8, 2));
        assert_eq!((sm.mip_lod_bias, sm.min_lod, sm.max_lod, sm.shader_register, sm.register_space), (0.0, 1.5, 2.0, 5, 1));

        // Falsification: excess trailing bytes (>3) triggers trap
        bytes.extend_from_slice(&[0, 0]);
        reset_traps();
        let _ = unsafe {
            rt.run_root_sig_unpack_and_serialize(
                bytes.as_ptr(),
                bytes.as_ptr().add(bytes.len()),
                &mut out_blob,
            )
        };
        assert_eq!(traps(), 1);
    }

    #[test]
    fn pso_cache_lookup_or_clone_handles_hit_miss_and_4_subobject_clone() {
        unsafe extern "win64" fn pso_addref(_p: u64) -> u32 {
            log("pso_addref".into());
            2
        }
        unsafe extern "win64" fn dev_clone(
            _d: u64,
            base_pso: u64,
            cnt: u32,
            subs: *const c_void,
            _iid: u64,
            out: *mut u64,
        ) -> i32 {
            log(format!("dev_clone:{base_pso:#x}:cnt={cnt}"));
            let mut captured = Vec::new();
            for i in 0..(cnt as usize) {
                let s = unsafe { std::slice::from_raw_parts((subs as *const u8).add(i * 0x14c), 0x14c) };
                captured.push(s.to_vec());
            }
            MOCK_PSO_SUBS.with(|m| *m.borrow_mut() = captured);
            unsafe { *out = 0x5555_6666 };
            0
        }

        let mut pso_vtbl = [0u64; 4];
        pso_vtbl[0x08 / 8] = pso_addref as *const () as u64;
        // Ensure 2-byte aligned object so `(base_pso >> 1) << 1 == base_pso`
        let pso_obj = [pso_vtbl.as_ptr() as u64];
        let base_pso = pso_obj.as_ptr() as u64;
        assert_eq!(base_pso & 1, 0);

        let mut dev_vtbl = [0u64; 0x40];
        dev_vtbl[0x1b8 / 8] = dev_clone as *const () as u64;
        let dev_obj = [dev_vtbl.as_ptr() as u64];
        let mut dev_ptr = dev_obj.as_ptr() as u64;

        // Build synthetic hash cache with 1 node in bucket 1 (mask = 3, key = 5 -> bucket 1)
        let mut cache = vec![0u64; 0x300 / 8];
        let mut buckets = vec![0u64; 8]; // 4 buckets * 2 u64s (tail, head)
        let sentinel = [0u64; 10];
        let mut node = [0u64; 10];
        node[0x10 / 8] = 5; // key
        node[0x20 / 8] = 0xAA; // state_hash
        node[0x28 / 8] = 0x1111; // ds hash
        node[0x30 / 8] = 0x2222; // rast hash
        node[0x38 / 8] = 0x3333; // blend hash
        node[0x40 / 8] = base_pso >> 1;
        buckets[1 * 2] = node.as_ptr() as u64;
        buckets[1 * 2 + 1] = node.as_ptr() as u64;
        buckets[0] = sentinel.as_ptr() as u64;
        buckets[1] = sentinel.as_ptr() as u64;

        let cbase = cache.as_mut_ptr() as usize;
        unsafe {
            write_u64(cbase + 0x68, sentinel.as_ptr() as u64);
            write_u64(cbase + 0x78, buckets.as_ptr() as u64);
            write_u64(cbase + 0x90, 3);
        }

        // Build global tables for Rast(idx=0), DS(idx=0), Blend(idx=0)
        let mut rast_tbl = vec![0u8; 0x400];
        let mut ds_tbl = vec![0u8; 0xd00];
        let mut bl_tbl = vec![0u8; 0x1900];
        let rast_entry = [0u64, 0x9999]; // differs from node 0x2222
        let ds_entry = [0u64, 0x8888]; // differs from node 0x1111
        let bl_entry = [0u64, 0x7777]; // differs from node 0x3333
        unsafe {
            write_u64(rast_tbl.as_mut_ptr() as usize + 0x10, rast_entry.as_ptr() as u64);
            rast_tbl[0x36c] = 3; // FillMode
            rast_tbl[0x36d] = 2; // CullMode
            rast_tbl[0x36e] = 1; // FrontCCW
            rast_tbl[0x36f] = 0xfe; // -2i8 -> sign-extended to -2i32!
            rast_tbl[0x378] = 1;
            rast_tbl[0x37a] = 1;
            rast_tbl[0x37b] = 0b11;

            write_u64(ds_tbl.as_mut_ptr() as usize + 0x10, ds_entry.as_ptr() as u64);
            ds_tbl[0xcba] = 1; // depth enable
            ds_tbl[0xcbb] = 1; // depth write mask
            ds_tbl[0xcbc] = 4; // depth func
            ds_tbl[0xcbd] = 1; // stencil enable
            ds_tbl[0xcbe] = 0xaa; // stencil read mask
            ds_tbl[0xcbf] = 0xbb; // stencil write mask (zeroed when ds_stencil_active==0)
            ds_tbl[0xcba + 0xf] = 1; // emit extra type-5 subobject!

            write_u64(bl_tbl.as_mut_ptr() as usize + 0x10, bl_entry.as_ptr() as u64);
            bl_tbl[0x1812] = 1; // alpha to coverage
            bl_tbl[0x1813] = 1; // independent blend
            // RT 7 write mask at 0x1812 + 4 + 7*8 + 7 = 0x1855
            bl_tbl[0x1855] = 0x0f;
        }

        let iid = [0u8; 16];
        let at = Addresses {
            device: &mut dev_ptr as *mut u64 as usize,
            pso_rast_table: rast_tbl.as_ptr() as usize,
            pso_ds_table: ds_tbl.as_ptr() as usize,
            pso_blend_table: bl_tbl.as_ptr() as usize,
            iid_pipeline_state: iid.as_ptr() as usize,
            ..Addresses::default()
        };
        let rt = mock_rt(at);
        let state_indices = [0u8; 0x20];

        // 1. Exact state_hash hit -> AddRef and return base_pso
        take_log();
        let hit = unsafe { rt.run_pso_cache_lookup_or_clone(cbase as u64, 0xAA, 5, state_indices.as_ptr() as u64) };
        assert_eq!(hit, base_pso);
        assert_eq!(unsafe { read_u32(cbase + 0x2c8) }, 0); // lock released
        assert_eq!(take_log()[0], "pso_addref");

        // 2. Hash miss -> returns 0 and releases lock
        let miss = unsafe { rt.run_pso_cache_lookup_or_clone(cbase as u64, 0xAA, 4, state_indices.as_ptr() as u64) };
        assert_eq!(miss, 0);
        assert_eq!(unsafe { read_u32(cbase + 0x2c8) }, 0);

        // 3. Variant clone with all 4 subobjects (Rast=1, DS=0, Extra=5, Blend=2) and ds_stencil_active=0
        MOCK_U8.with(|m| *m.borrow_mut() = 0);
        take_log();
        let cloned = unsafe { rt.run_pso_cache_lookup_or_clone(cbase as u64, 0xBB, 5, state_indices.as_ptr() as u64) };
        assert_eq!(cloned, 0x5555_6666);
        assert_eq!(unsafe { read_u32(cbase + 0x2c8) }, 0);
        let subs = MOCK_PSO_SUBS.with(|m| m.borrow().clone());
        assert_eq!(subs.len(), 4);
        assert_eq!(u32::from_le_bytes(subs[0][0..4].try_into().unwrap()), 1);
        assert_eq!(i32::from_le_bytes(subs[0][0x10..0x14].try_into().unwrap()), -2); // sign-extended!
        assert_eq!(u32::from_le_bytes(subs[1][0..4].try_into().unwrap()), 0);
        assert_eq!(subs[1][0x15], 0); // cleared because ds_stencil_active == 0!
        assert_eq!(u32::from_le_bytes(subs[2][0..4].try_into().unwrap()), 5);
        assert_eq!(subs[2][0x14], 0xaa);
        assert_eq!(subs[2][0x15], 0xbb);
        assert_eq!(u32::from_le_bytes(subs[3][0..4].try_into().unwrap()), 2);
        assert_eq!(subs[3][0x148], 0x0f); // RT 7 write mask
    }

    #[test]
    fn rtas_build_batched_covers_morton_mode_and_blas_postbuild_copy_mode() {
        unsafe extern "win64" fn mock_build(b: u64, l: u64, n: u32, descs: *const c_void) {
            let d0 = unsafe { *(descs as *const RtasBuildDesc) };
            log(format!("build:{b:#x}:{l:#x}:n={n}:dst={:#x}:src={:#x}:scr={:#x}:pb={}", d0.dest_va, d0.source_va, d0.scratch_va, d0.num_postbuild_descs));
        }
        unsafe extern "win64" fn mock_morton(b: u64, on: u8) { log(format!("morton:{b:#x}:{on}")); }
        unsafe extern "win64" fn mock_barrier(l: u64, n: u32, _b: *const [u64; 4]) { log(format!("barrier:{l:#x}:{n}")); }
        unsafe extern "win64" fn mock_copy(_l: u64, dr: u64, doff: u64, sr: u64, soff: u64, nb: u64) {
            log(format!("copy:{dr:#x}+{doff:#x}<-{sr:#x}+{soff:#x}:{nb:#x}"));
        }

        let mut list_vtbl = [0u64; 0x20];
        list_vtbl[0x78 / 8] = mock_copy as *const () as u64;
        list_vtbl[0xd0 / 8] = mock_barrier as *const () as u64;
        let list_obj = [list_vtbl.as_ptr() as u64];
        let list_ptr = list_obj.as_ptr() as u64;

        let mut bvh = 0xB100u64;
        let mut iat_build = mock_build as *const () as u64;
        let mut iat_morton = mock_morton as *const () as u64;
        let mut tlas_slots = [0x99u64, 0x88u64];
        let mut tlas_toggle = 0u32;

        // Postbuild buffer object: stride 8 at +0xc, base_va 0x40000 at +0x18, resource 0x7000 at +0x20
        let mut pb_obj = [0u8; 0x40];
        unsafe {
            write_u16(pb_obj.as_mut_ptr() as usize + 0xc, 8);
            write_u64(pb_obj.as_mut_ptr() as usize + 0x18, 0x4_0000);
            write_u64(pb_obj.as_mut_ptr() as usize + 0x20, 0x7000);
        }
        let mut pb_ptr = pb_obj.as_ptr() as u64;

        // Destination compacted-size buffer object for item 0
        let mut dst_buf_obj = [0u8; 0x40];
        unsafe {
            write_u16(dst_buf_obj.as_mut_ptr() as usize + 0x10, 0x2000); // bit set -> use +0x14 offset
            write_u32(dst_buf_obj.as_mut_ptr() as usize + 0x14, 0x100);
            write_u64(dst_buf_obj.as_mut_ptr() as usize + 0x20, 0x8000);
        }

        let mut desc0 = [0u8; 0x50];
        let mut desc1 = [0u8; 0x50];
        unsafe {
            write_u64(desc0.as_mut_ptr() as usize + 0x08, 0x150); // rounds to 0x200
            write_u64(desc0.as_mut_ptr() as usize + 0x20, dst_buf_obj.as_ptr() as u64);
            write_u32(desc0.as_mut_ptr() as usize + 0x2c, 2); // wants postbuild compacted size
            write_u64(desc1.as_mut_ptr() as usize + 0x10, 0x250); // update scratch rounds to 0x300
        }
        let desc_ptrs = [desc0.as_ptr() as u64, desc1.as_ptr() as u64];
        let dst_vas = [0x1_0000u64, 0x2_0000u64];
        let is_upd = [0u8, 1u8];

        let mut big = vec![0u8; 0x13000];
        let cmdbuf = big.as_mut_ptr() as usize + 0x12800;
        let mut flag_word = 0x0400_0000u32; // skip flush
        unsafe {
            write_u64(cmdbuf - 0x168, &mut flag_word as *mut u32 as u64);
            write_u64(cmdbuf + 0x48, list_ptr);
        }

        let at = Addresses {
            bvh_builder: &mut bvh as *mut u64 as usize,
            rtas_tlas_slots: tlas_slots.as_mut_ptr() as usize,
            rtas_tlas_toggle: &mut tlas_toggle as *mut u32 as usize,
            rtas_postbuild_buf: &mut pb_ptr as *mut u64 as usize,
            iat_bvh_build_batched: &mut iat_build as *mut u64 as usize,
            iat_bvh_set_64bit_morton: &mut iat_morton as *mut u64 as usize,
            ..Addresses::default()
        };
        let rt = mock_rt(at);

        // Mode 0: 64-bit Morton TLAS build
        take_log();
        unsafe {
            rt.run_rtas_build_batched(
                cmdbuf as u64,
                desc_ptrs.as_ptr() as u64,
                dst_vas.as_ptr() as u64,
                is_upd.as_ptr() as u64,
                2,
                0x50_0000,
                0x400,
                0,
            );
        }
        assert_eq!(tlas_toggle, 1);
        assert_eq!(tlas_slots[1], 0);
        let l0 = take_log();
        assert!(l0.contains(&"morton:0xb100:1".to_string()));
        assert!(l0.contains(&"morton:0xb100:0".to_string()));
        assert!(l0.iter().any(|s| s.contains("build:0xb100:") && s.contains("n=2:")));

        // Mode 1: BLAS build/update with scratch_cap=0x400 (0x200 + 0x300 > 0x400 -> splits into 2 batches!) + postbuild copy
        take_log();
        unsafe {
            rt.run_rtas_build_batched(
                cmdbuf as u64,
                desc_ptrs.as_ptr() as u64,
                dst_vas.as_ptr() as u64,
                is_upd.as_ptr() as u64,
                2,
                0x50_0000,
                0x400,
                1,
            );
        }
        let l1 = take_log();
        assert!(l1.iter().any(|s| s.contains("n=1:dst=0x10000:src=0x0:scr=0x500000:pb=1")));
        assert!(l1.iter().any(|s| s.contains("n=1:dst=0x20000:src=0x20000:scr=0x500000:pb=0")));
        assert!(l1.iter().any(|s| s == "copy:0x8000+0x100<-0x7000+0x0:0x8"));
        assert!(l1.iter().any(|s| s.ends_with(":5->24")));
        assert!(l1.iter().any(|s| s.ends_with(":24->5")));
    }

    #[cfg(windows)]
    fn with_function_table(code: &[u8]) -> Vec<u8> {
        let pdata_rva = (code.len() + 0xfff) & !0xfff;
        let mut entries: Vec<(u32, u32)> = NATIVE_TARGETS
            .iter()
            .map(|t| (t.baked.rva as u32, (t.baked.rva + 24) as u32))
            .collect();
        entries.sort_by_key(|&(start, _)| start);
        let pdata_size = entries.len() * 12;
        let mut img = vec![0u8; pdata_rva + pdata_size];
        img[..code.len()].copy_from_slice(code);
        img[0..2].copy_from_slice(b"MZ");
        img[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        let pe = 0x80usize;
        img[pe..pe + 4].copy_from_slice(b"PE\0\0");
        img[pe + 20..pe + 22].copy_from_slice(&0xf0u16.to_le_bytes());
        let opt = pe + 24;
        img[opt..opt + 2].copy_from_slice(&0x20bu16.to_le_bytes());
        img[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
        img[opt + 112 + 3 * 8..opt + 112 + 3 * 8 + 4].copy_from_slice(&(pdata_rva as u32).to_le_bytes());
        img[opt + 112 + 3 * 8 + 4..opt + 112 + 3 * 8 + 8].copy_from_slice(&(pdata_size as u32).to_le_bytes());
        for (i, (start, end)) in entries.into_iter().enumerate() {
            let at = pdata_rva + i * 12;
            img[at..at + 4].copy_from_slice(&start.to_le_bytes());
            img[at + 4..at + 8].copy_from_slice(&end.to_le_bytes());
        }
        img
    }

    #[cfg(windows)]
    #[test]
    fn apply_respects_default_off_fail_closed_mismatch_check_and_native_modes() {
        use SgaStep4Mode::{Check, Native, Off};

        let count = NATIVE_TARGETS.len();
        assert_eq!(count, 15);
        assert_eq!(SgaStep4Mode::parse(None), Off);

        let end = NATIVE_TARGETS.iter().map(|t| t.baked.rva + 24).max().unwrap();
        let mut pristine = vec![0u8; end + 64];
        for t in &NATIVE_TARGETS {
            pristine[t.baked.rva..t.baked.rva + 24].copy_from_slice(&t.baked.prologue);
        }

        let mut image = pristine.clone();
        let (base, size) = (image.as_mut_ptr() as usize, image.len());
        let checked = Report { verified: count, ..Report::default() };

        // 1. Default-OFF touches zero bytes
        assert_eq!(unsafe { apply(Off, base, size) }, Report { mode: Off, ..Report::default() });
        assert!(image == pristine);

        // 2. Single-byte mismatch fails closed in BOTH Check and Native modes
        image[title_rva::FSR_QUERY_VRAM_USAGE + 5] ^= 0xff;
        assert_eq!(
            unsafe { apply(Check, base, size) },
            Report { mode: Check, verified: count - 1, mismatched: 1, ..Report::default() }
        );
        assert_eq!(
            unsafe { apply(Native, base, size) },
            Report { mode: Native, verified: count - 1, mismatched: 1, ..Report::default() }
        );
        image[title_rva::FSR_QUERY_VRAM_USAGE + 5] ^= 0xff;
        assert!(image == pristine);

        // 3. Check mode installs all 15 wrappers on a synthetic PE with .pdata
        let mut tabled = with_function_table(&pristine);
        let wrapped = unsafe { apply(Check, tabled.as_mut_ptr() as usize, tabled.len()) };
        assert_eq!(wrapped, Report { mode: Check, installed: count, ..checked });
        for t in &NATIVE_TARGETS {
            assert_eq!(tabled[t.baked.rva], 0xe9, "check entry {:#x} should be wrapped", t.baked.rva);
            assert_ne!(CHECK_ORIG[t.kind as usize].load(Ordering::Acquire), 0);
        }

        // 4. Native mode installs all 15 TLS-independent detours cleanly
        let native_rep = unsafe { apply(Native, base, size) };
        assert_eq!(native_rep, Report { mode: Native, installed: count, ..checked });
        for t in &NATIVE_TARGETS {
            assert_eq!(image[t.baked.rva], 0xe9, "native entry {:#x} should be detoured", t.baked.rva);
        }
    }
}
