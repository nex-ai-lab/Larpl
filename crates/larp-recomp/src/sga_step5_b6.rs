//! Step 5 Batch 6 — FINAL `sga` native rip-out (last 22 of 213 `sga_cutlist.json` entries -> 213/213!).
//!
//! Covers all 7 remaining unhooked `sga` entries with instruction-verified native implementations,
//! exact 24-byte prologues, `=check` wrappers, and unit + falsification tests:
//! - `0x248d810` (`366 B`, `callers=1`, `sga_core_new`): `swapchain_hdr_rebuild_if_changed`
//!   (guarded at `+0x19..+0x1f` so `apps/larp/src/hud_virtual.rs`'s optional ultrawide `RECREATE_UI`
//!   inline stub is never bypassed when active)
//! - `0x247fd30` (`795 B`, `callers=2`, `sga_core`, TLS-dependent): `pso_create_compute_cached`
//! - `0x0fa09f0` (`1117 B`, `callers=4`, `sga_core`): `root_sig_create_from_dxbc_cached`
//! - `0x5121980` (`1040 B`, `callers=2`, `sga_core`): `tex_get_plane_layout_cached`
//! - `0x0075480` (`1416 B`, `callers=4`, `sga_core`): `rtas_prepare_prebuild_inputs`
//! - `0x193de10` (`1481 B`, `callers=3`, `sga_core`): `tex_create_d3d_resource`
//! - `0x50a5eb0` (`2808 B`, `callers=5`, `sga_core`): `gctx_clear_bound_targets`
//!
//! Skipped (15 entries already owned at boot by host detours or earlier `larp-recomp` modules —
//! never double-detour; documented in [`HOST_SKIPPED`]):
//! - 10 host-detoured in `apps/larp/src/`:
//!   - `0x4f80240` (`124 B`, `gctx_set_root_srv`): `apps/larp/src/pieces.rs::graphics_root_view`
//!   - `0x4ecc8f0` (`72 B`, `tex_get_gpu_address`): `apps/larp/src/mips.rs::gpu_address`
//!   - `0x501f530` (`976 B`, `desc_write_texture_srv`): `apps/larp/src/mips.rs::write_view`
//!   - `0x4fafdb0` (`90 B`, `gbuf_release`): `apps/larp/src/hooks.rs::wcheap`
//!   - `0x4fb0580` (`88 B`, `desc_view_pool_free`): `apps/larp/src/hooks.rs::view_pool_free`
//!   - `0x24959d0` (`239 B`, `gbuf_ring_fill`): `apps/larp/src/hooks.rs::wcheap`
//!   - `0x26784b0` (`300 B`, `frameheap_flip`): `apps/larp/src/heap_events.rs::flip`
//!   - `0x0031e30` (`684 B`, `vic_AllocLcmBump`): `apps/larp/src/hooks.rs::spin_fixes` & `larp-recomp/src/alloc.rs`
//!   - `0x532f140` (`393 B`, `tex_bink_writeback_frame_planes`): `apps/larp/src/hooks.rs::video_planes` & `larp-recomp/src/alloc.rs`
//!   - `0x4fb0ad0` (`948 B`, `fence_wait`): `apps/larp/src/hooks.rs::fence_wait_detour` (`mwaitx` spin replacement)
//! - 5 already natively recompiled in `crates/larp-recomp/src/{ring,mem}.rs`:
//!   - `0x4d9f3e0` (`30 B`, `vic_ConstantRingAllocGraphics`): `ring.rs::RING_ALLOC_GFX_RVA`
//!   - `0x4e32420` (`30 B`, `vic_ConstantRingAllocCompute`): `ring.rs::RING_ALLOC_CMP_RVA`
//!   - `0x4d9d9a0` (`69 B`, `vic_ConstantRingBumpAllocFast`): `ring.rs::RING_BUMP_FAST_RVA`
//!   - `0x01086b0` (`61 B`, `xmem_free_gpu_memory`): `mem.rs::FREE_HEAP0OR2_RVA`
//!   - `0x2474690` (`61 B`, `xmem_alloc_gpu_memory`): `mem.rs::ALLOC_HEAP0OR2_RVA`
//!
//! Deferred: `0` (all 22 remaining cutlist RVAs accounted for).
//!
//! Strictly default-OFF (`LARP_SGA_STEP5=off|check|native`, default `off`).

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use super::runtime_cell::RuntimeCell;
use super::sga_record::Baked;
use super::sga_step3::{Deferred, prologue};
use super::sga_step4::{Report, SgaStep4Mode};

/// Environment variable selecting `off`, `check`, or `native` (default `off`).
pub const ENV: &str = "LARP_SGA_STEP5";

pub fn mode_from_env() -> SgaStep4Mode {
    SgaStep4Mode::parse(std::env::var(ENV).ok().as_deref())
}

/// Retail instruction bytes at `0x248d810 + 0x19` (`0x248d829`): `cmp byte ptr [rip+0x84b60c5], al`.
/// When `apps/larp/src/hud_virtual.rs` installs its ultrawide `RECREATE_UI` stub, these 6 bytes
/// are patched to a `call rel32` + `nop`; Batch 6 refuses `0x248d810` whenever patched.
pub const HUD_VIRTUAL_COMPARE_OFFSET: usize = 0x19;
pub const HUD_VIRTUAL_COMPARE_RETAIL: [u8; 6] = [0x38, 0x05, 0xc5, 0x60, 0x4b, 0x08];

pub mod title_rva {
    // ── 7 Batch 6 native targets ────────────────────────────────────────────
    pub const SWAPCHAIN_HDR_REBUILD_IF_CHANGED: usize = 0x248_d810;
    pub const PSO_CREATE_COMPUTE_CACHED: usize = 0x247_fd30;
    pub const ROOT_SIG_CREATE_FROM_DXBC_CACHED: usize = 0x0fa_09f0;
    pub const TEX_GET_PLANE_LAYOUT_CACHED: usize = 0x512_1980;
    pub const RTAS_PREPARE_PREBUILD_INPUTS: usize = 0x007_5480;
    pub const TEX_CREATE_D3D_RESOURCE: usize = 0x193_de10;
    pub const GCTX_CLEAR_BOUND_TARGETS: usize = 0x50a_5eb0;

    // ── Direct title helper & import thunk callees ──────────────────────────
    // 0x248d810
    pub const SWAPCHAIN_PRE_CHECK: usize = 0x5eb_24f0;
    pub const RDEV_CHECK_HRESULT_FATAL: usize = 0x4e9_b660;
    pub const SWAPCHAIN_GET_MGR: usize = 0x4de_8620;
    pub const SWAPCHAIN_HOOK_BEGIN: usize = 0x5c8_fa00;
    pub const SWAPCHAIN_RELEASE_VIEW: usize = 0x1b7_8860;
    pub const SWAPCHAIN_RELEASE_RES: usize = 0x047_c8a0;
    pub const SWAPCHAIN_HOOK_END: usize = 0x221_a470;
    pub const SWAPCHAIN_RECREATE_TARGETS: usize = 0x247_ad10;
    pub const SWAPCHAIN_CALLBACK_TAG: usize = 0x248_d980;

    // 0x247fd30
    pub const INIT_TLS: usize = 0x55d_b994;
    pub const PSO_BUILD_COMPUTE_DESC: usize = 0x086_f8e0;
    pub const PSO_CACHE_FIND: usize = 0x248_0050;
    pub const PSO_RELEASE_ROOT_SIG: usize = 0x010_8660;
    pub const PSO_FINALIZE_OBJ: usize = 0x02a_1fb0;
    pub const TLS_SCRATCH_GET_ALLOC: usize = 0x4fc_99c0;
    pub const TLS_SCRATCH_FREE_NODE: usize = 0x009_3420;

    // 0xfa09f0 & 0x5121980
    pub const CS_LOCK: usize = 0x000_4b40;
    pub const CS_UNLOCK: usize = 0x4d9_dab0;
    pub const ROOT_SIG_UNPACK_AND_SERIALIZE: usize = 0x55a_c630;
    pub const XMEM_NEW16: usize = 0x4f9_7130;
    pub const XLENGTH_ERROR: usize = 0x221_58b0;
    pub const HASH_BYTES: usize = 0x4db_9180;
    pub const TEX_DESC_TO_D3D_DESC: usize = 0x4ec_c7f0;
    pub const XG_CREATE_TEXTURE_COMPUTER: usize = 0x5f3_ff40;

    // 0x75480
    pub const ALIGNED_ALLOC: usize = 0x4d9_c140;
    pub const RTAS_ALLOC_COMPACT_META: usize = 0x247_7fe0;
    pub const RTAS_WRITE_TRANSFORM_3X4: usize = 0x55a_ce30;
    pub const RTAS_ENCODE_INSTANCE_FLAGS: usize = 0x55a_ceb0;
    pub const GBUF_RING_LOCK_WRITE: usize = 0x4db_7900;
    pub const TEX_UNLOCK: usize = 0x4e8_abd0;
    pub const RING_ACTIVE_SLOT: usize = 0x4e6_cf90;

    // 0x193de10
    pub const TEX_INIT_EXTERNAL_STATE: usize = 0x048_d940;
    pub const TEX_CALC_STAGING_BYTES: usize = 0x583_7ec0;
    pub const TEX_DESC_TO_D3D_RESERVED: usize = 0x0c4_b010;
    pub const TEX_GET_ALLOC_INFO: usize = 0x0ab_fad0;
    pub const TEX_DESC_TO_D3D_ALIAS: usize = 0x4ec_c940;
    pub const TEX_GET_ALLOC_INFO_ALT: usize = 0x51f_bdd0;
    pub const XMEM_ALLOC_GPU_MEMORY: usize = 0x247_4690;
    pub const XMEM_FREE_GPU_MEMORY: usize = 0x010_86b0;
    pub const TEX_UPLOAD_INIT_DATA: usize = 0x16f_7100;
    pub const TEX_UPLOAD_INIT_DATA_THUNK: usize = 0x16f_70f0;
    pub const TEX_DESC_TO_D3D_FULL: usize = 0x0c4_b030;
    pub const TEX_INITIAL_STATE: usize = 0x1f7_5ba0;
    pub const XMEM_VIRTUAL_ALLOC: usize = 0x5f3_fcc0;

    // 0x50a5eb0
    pub const GCTX_CMDLIST_BEGIN: usize = 0x018_8430;
    pub const GCTX_FLUSH_BARRIERS: usize = 0x4e3_4010;
    pub const STATE_TRANSITION_TRACKED: usize = 0x4db_d6c0;
    pub const STATE_TRANSITION_FIRST: usize = 0x4db_d700;
    pub const STATE_TRANSITION_DSV: usize = 0x4db_ce00;
    pub const EXPAND_SUBRESOURCE_RANGE: usize = 0x4db_e170;
    pub const EXPAND_SUBRESOURCE_RANGE_ALT: usize = 0x4db_e210;
    pub const RECORD_POST_CLEAR_STATE: usize = 0x4da_9b00;
    pub const COMMIT_POST_CLEAR_STATE: usize = 0x4db_e2f0;

    // ── Title globals & IAT slots ───────────────────────────────────────────
    pub const DEVICE: usize = 0x875_9d00;
    pub const DEVICE_PRIMARY: usize = 0x75d_f040;
    pub const PLACING_DEVICE: usize = 0x75d_f048;
    pub const BVH_BUILDER_OBJ: usize = 0x75d_f0a8;
    pub const PSO_CACHE_PTR: usize = 0x75d_db90;
    pub const SWAPCHAIN_QUEUE_OBJ: usize = 0x875_9ff8;
    pub const SWAPCHAIN_HOOK_TOKEN: usize = 0x75e_6ff0;
    pub const SWAPCHAIN_BACKBUF_COUNT: usize = 0xa94_37b4;
    pub const SWAPCHAIN_HDR_FLAG: usize = 0xa94_38f4;
    pub const SWAPCHAIN_TARGET_COUNT: usize = 0xa94_390c;
    pub const SWAPCHAIN_UI_ARRAYS_A: usize = 0xa94_39a8;
    pub const SWAPCHAIN_UI_VIEWS_A: usize = 0xa94_39b0;
    pub const SWAPCHAIN_UI_ARRAYS_B: usize = 0xa94_39b8;
    pub const SWAPCHAIN_UI_VIEWS_B: usize = 0xa94_39c0;

    pub const RS_CACHE_LOCK: usize = 0x75e_7740;
    pub const RS_CACHE_HEAD: usize = 0x75e_7760;
    pub const RS_CACHE_SIZE: usize = 0x75e_7768;
    pub const RS_CACHE_HITS: usize = 0x75e_7770;
    pub const PLANE_CACHE_LOCK: usize = 0x75e_7798;
    pub const PLANE_CACHE_HEAD: usize = 0x75e_77b8;
    pub const PLANE_CACHE_SIZE: usize = 0x75e_77c0;

    pub const RTAS_SCRATCH_BASES: usize = 0x75a_4800;
    pub const RTAS_SCRATCH_OFFS: usize = 0x75a_4810;
    pub const RTAS_SCRATCH_ENABLED: usize = 0x75a_4820;
    pub const RTAS_SCRATCH_SLOT: usize = 0x75a_4824;
    pub const RTAS_COMPACT_POOL: usize = 0x75e_7630;

    pub const IID_PIPELINE_STATE: usize = 0x61e_06b8;
    pub const IID_ROOT_SIG: usize = 0x61e_06c8;
    pub const IID_RESOURCE: usize = 0x63f_a690;
    pub const IAT_BVH_PREBUILD_INFO: usize = 0x679_3f98;
    pub const IAT_BVH_SET_64BIT_MORTON: usize = 0x679_3fa8;

    pub const WINDOW_A: usize = 0x9e1_dac0;
    pub const WINDOW_SIZE: usize = 0x9e1_dac8;
    pub const WINDOW_B: usize = 0x9e1_dad0;
    pub const POOL_RESIDENT_COUNT: usize = 0xa94_3ab8;
    pub const POOL_TRACKERS: usize = 0xa94_3ac0;
}

pub mod tls_field {
    pub const INIT_FLAG: usize = 0x08;
    pub const SCRATCH_SIZE: usize = 0x770;
    pub const SCRATCH_PTR: usize = 0x778;
    pub const SCRATCH_DEPTH: usize = 0x780;
    pub const OVERFLOW_HEAD: usize = 0x788;
    pub const OVERFLOW_TAIL: usize = 0x790;
    pub const OVERFLOW_COUNT: usize = 0x798;
}

/// Resolved global addresses in one mapped title image (or synthetic test block).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Addresses {
    pub device: usize,
    pub device_primary: usize,
    pub placing_device: usize,
    pub bvh_builder_obj: usize,
    pub pso_cache_ptr: usize,
    pub swapchain_queue_obj: usize,
    pub swapchain_hook_token: usize,
    pub swapchain_backbuf_count: usize,
    pub swapchain_hdr_flag: usize,
    pub swapchain_target_count: usize,
    pub swapchain_ui_arrays_a: usize,
    pub swapchain_ui_views_a: usize,
    pub swapchain_ui_arrays_b: usize,
    pub swapchain_ui_views_b: usize,
    pub swapchain_callback_tag: usize,
    pub rs_cache_lock: usize,
    pub rs_cache_head: usize,
    pub rs_cache_size: usize,
    pub rs_cache_hits: usize,
    pub plane_cache_lock: usize,
    pub plane_cache_head: usize,
    pub plane_cache_size: usize,
    pub rtas_scratch_bases: usize,
    pub rtas_scratch_offs: usize,
    pub rtas_scratch_enabled: usize,
    pub rtas_scratch_slot: usize,
    pub rtas_compact_pool: usize,
    pub iid_pipeline_state: usize,
    pub iid_root_sig: usize,
    pub iid_resource: usize,
    pub iat_bvh_prebuild_info: usize,
    pub iat_bvh_set_64bit_morton: usize,
    pub window_a: usize,
    pub window_size: usize,
    pub window_b: usize,
    pub pool_resident_count: usize,
    pub pool_trackers: usize,
}

impl Addresses {
    pub const fn from_image(base: usize) -> Self {
        Self {
            device: base + title_rva::DEVICE,
            device_primary: base + title_rva::DEVICE_PRIMARY,
            placing_device: base + title_rva::PLACING_DEVICE,
            bvh_builder_obj: base + title_rva::BVH_BUILDER_OBJ,
            pso_cache_ptr: base + title_rva::PSO_CACHE_PTR,
            swapchain_queue_obj: base + title_rva::SWAPCHAIN_QUEUE_OBJ,
            swapchain_hook_token: base + title_rva::SWAPCHAIN_HOOK_TOKEN,
            swapchain_backbuf_count: base + title_rva::SWAPCHAIN_BACKBUF_COUNT,
            swapchain_hdr_flag: base + title_rva::SWAPCHAIN_HDR_FLAG,
            swapchain_target_count: base + title_rva::SWAPCHAIN_TARGET_COUNT,
            swapchain_ui_arrays_a: base + title_rva::SWAPCHAIN_UI_ARRAYS_A,
            swapchain_ui_views_a: base + title_rva::SWAPCHAIN_UI_VIEWS_A,
            swapchain_ui_arrays_b: base + title_rva::SWAPCHAIN_UI_ARRAYS_B,
            swapchain_ui_views_b: base + title_rva::SWAPCHAIN_UI_VIEWS_B,
            swapchain_callback_tag: base + title_rva::SWAPCHAIN_CALLBACK_TAG,
            rs_cache_lock: base + title_rva::RS_CACHE_LOCK,
            rs_cache_head: base + title_rva::RS_CACHE_HEAD,
            rs_cache_size: base + title_rva::RS_CACHE_SIZE,
            rs_cache_hits: base + title_rva::RS_CACHE_HITS,
            plane_cache_lock: base + title_rva::PLANE_CACHE_LOCK,
            plane_cache_head: base + title_rva::PLANE_CACHE_HEAD,
            plane_cache_size: base + title_rva::PLANE_CACHE_SIZE,
            rtas_scratch_bases: base + title_rva::RTAS_SCRATCH_BASES,
            rtas_scratch_offs: base + title_rva::RTAS_SCRATCH_OFFS,
            rtas_scratch_enabled: base + title_rva::RTAS_SCRATCH_ENABLED,
            rtas_scratch_slot: base + title_rva::RTAS_SCRATCH_SLOT,
            rtas_compact_pool: base + title_rva::RTAS_COMPACT_POOL,
            iid_pipeline_state: base + title_rva::IID_PIPELINE_STATE,
            iid_root_sig: base + title_rva::IID_ROOT_SIG,
            iid_resource: base + title_rva::IID_RESOURCE,
            iat_bvh_prebuild_info: base + title_rva::IAT_BVH_PREBUILD_INFO,
            iat_bvh_set_64bit_morton: base + title_rva::IAT_BVH_SET_64BIT_MORTON,
            window_a: base + title_rva::WINDOW_A,
            window_size: base + title_rva::WINDOW_SIZE,
            window_b: base + title_rva::WINDOW_B,
            pool_resident_count: base + title_rva::POOL_RESIDENT_COUNT,
            pool_trackers: base + title_rva::POOL_TRACKERS,
        }
    }
}

/// Direct title callees used by Batch 6 native bodies.
#[derive(Clone, Copy)]
pub struct Step5B6Title {
    pub swapchain_pre_check: unsafe extern "win64" fn(),
    pub rdev_check_hresult_fatal: unsafe extern "win64" fn(i32),
    pub swapchain_get_mgr: unsafe extern "win64" fn() -> u64,
    pub swapchain_hook_begin: unsafe extern "win64" fn(u64, u64, u64),
    pub swapchain_release_view: unsafe extern "win64" fn(u64),
    pub swapchain_release_res: unsafe extern "win64" fn(u64),
    pub swapchain_hook_end: unsafe extern "win64" fn(u64, u64),
    pub swapchain_recreate_targets: unsafe extern "win64" fn(),

    pub init_tls: unsafe extern "win64" fn(),
    pub pso_build_compute_desc: unsafe extern "win64" fn(u64, u64, u64, u64),
    pub pso_cache_find: unsafe extern "win64" fn(u64, u64, u64) -> u64,
    pub pso_release_root_sig: unsafe extern "win64" fn(u64),
    pub pso_finalize_obj: unsafe extern "win64" fn(u64),
    pub tls_scratch_get_alloc: unsafe extern "win64" fn(u64, u64) -> u64,
    pub tls_scratch_free_node: unsafe extern "win64" fn(u64, u64),

    pub cs_lock: unsafe extern "win64" fn(u64),
    pub cs_unlock: unsafe extern "win64" fn(u64),
    pub root_sig_unpack_and_serialize: unsafe extern "win64" fn(u64, u64, *mut u64) -> i32,
    pub xmem_new16: unsafe extern "win64" fn(u64) -> u64,
    pub xlength_error: unsafe extern "win64" fn(),
    pub hash_bytes: unsafe extern "win64" fn(u64, u64, u32) -> u64,
    pub tex_desc_to_d3d_desc: unsafe extern "win64" fn(u64, u64, u32, u8),
    pub xg_create_texture_computer: unsafe extern "win64" fn(u64, *mut u64) -> i32,

    pub aligned_alloc: unsafe extern "win64" fn(u64, u64) -> u64,
    pub rtas_alloc_compact_meta: unsafe extern "win64" fn(u64, u8, u32, u64) -> u64,
    pub rtas_write_transform_3x4: unsafe extern "win64" fn(u64, u64),
    pub rtas_encode_instance_flags: unsafe extern "win64" fn(u32) -> u8,
    pub gbuf_ring_lock_write: unsafe extern "win64" fn(u64, u64) -> u8,
    pub tex_unlock: unsafe extern "win64" fn(u64),
    pub ring_active_slot: unsafe extern "win64" fn(u64) -> u32,

    pub tex_init_external_state: unsafe extern "win64" fn(u64, u16),
    pub tex_calc_staging_bytes: unsafe extern "win64" fn(u64) -> u32,
    pub tex_desc_to_d3d_reserved: unsafe extern "win64" fn(u64, u64, u32, u8),
    pub tex_get_alloc_info: unsafe extern "win64" fn(u64, u64),
    pub tex_desc_to_d3d_alias: unsafe extern "win64" fn(u64, u64, u32, u8),
    pub tex_get_alloc_info_alt: unsafe extern "win64" fn(u64, u64),
    pub xmem_alloc_gpu_memory: unsafe extern "win64" fn(u64, u64, u64, u64) -> u64,
    pub xmem_free_gpu_memory: unsafe extern "win64" fn(u64, u64),
    pub tex_upload_init_data: unsafe extern "win64" fn(u64, u64, u64, u64),
    pub tex_upload_init_data_thunk: unsafe extern "win64" fn(u64, u64, u64, u64),
    pub tex_desc_to_d3d_full: unsafe extern "win64" fn(u64, u64, u32, u32, u8),
    pub tex_initial_state: unsafe extern "win64" fn(u32, u32) -> u32,
    pub xmem_virtual_alloc: unsafe extern "win64" fn(u64, u64, u32, u32, u32) -> u64,

    pub gctx_cmdlist_begin: unsafe extern "win64" fn(u64),
    pub gctx_flush_barriers: unsafe extern "win64" fn(u64),
    pub state_transition_tracked: unsafe extern "win64" fn(u64, u32, u64, *const [u16; 3], u16, u8),
    pub state_transition_first: unsafe extern "win64" fn(u64, u32, u64, *const [u16; 3], u16),
    pub state_transition_dsv: unsafe extern "win64" fn(u64, u32, u64, *const [u16; 3], u16),
    pub expand_subresource_range: unsafe extern "win64" fn(*const [u16; 3], *mut [u16; 3], u64),
    pub expand_subresource_range_alt: unsafe extern "win64" fn(*const [u16; 3], *mut [u16; 3], u64),
    pub record_post_clear_state: unsafe extern "win64" fn(u32, u32, u64, *const [u16; 3], u16),
    pub commit_post_clear_state: unsafe extern "win64" fn(u64, u64, *const [u16; 3], u16),
}

impl Step5B6Title {
    /// Resolves every direct title helper from a mapped title image base.
    ///
    /// # Safety
    /// `base` must be the mapped title image whose prologues matched `scarlett.exe`.
    pub unsafe fn from_image(base: usize) -> Self {
        use std::mem::transmute;
        unsafe {
            Self {
                swapchain_pre_check: transmute(base + title_rva::SWAPCHAIN_PRE_CHECK),
                rdev_check_hresult_fatal: transmute(base + title_rva::RDEV_CHECK_HRESULT_FATAL),
                swapchain_get_mgr: transmute(base + title_rva::SWAPCHAIN_GET_MGR),
                swapchain_hook_begin: transmute(base + title_rva::SWAPCHAIN_HOOK_BEGIN),
                swapchain_release_view: transmute(base + title_rva::SWAPCHAIN_RELEASE_VIEW),
                swapchain_release_res: transmute(base + title_rva::SWAPCHAIN_RELEASE_RES),
                swapchain_hook_end: transmute(base + title_rva::SWAPCHAIN_HOOK_END),
                swapchain_recreate_targets: transmute(base + title_rva::SWAPCHAIN_RECREATE_TARGETS),

                init_tls: transmute(base + title_rva::INIT_TLS),
                pso_build_compute_desc: transmute(base + title_rva::PSO_BUILD_COMPUTE_DESC),
                pso_cache_find: transmute(base + title_rva::PSO_CACHE_FIND),
                pso_release_root_sig: transmute(base + title_rva::PSO_RELEASE_ROOT_SIG),
                pso_finalize_obj: transmute(base + title_rva::PSO_FINALIZE_OBJ),
                tls_scratch_get_alloc: transmute(base + title_rva::TLS_SCRATCH_GET_ALLOC),
                tls_scratch_free_node: transmute(base + title_rva::TLS_SCRATCH_FREE_NODE),

                cs_lock: transmute(base + title_rva::CS_LOCK),
                cs_unlock: transmute(base + title_rva::CS_UNLOCK),
                root_sig_unpack_and_serialize: transmute(base + title_rva::ROOT_SIG_UNPACK_AND_SERIALIZE),
                xmem_new16: transmute(base + title_rva::XMEM_NEW16),
                xlength_error: transmute(base + title_rva::XLENGTH_ERROR),
                hash_bytes: transmute(base + title_rva::HASH_BYTES),
                tex_desc_to_d3d_desc: transmute(base + title_rva::TEX_DESC_TO_D3D_DESC),
                xg_create_texture_computer: transmute(base + title_rva::XG_CREATE_TEXTURE_COMPUTER),

                aligned_alloc: transmute(base + title_rva::ALIGNED_ALLOC),
                rtas_alloc_compact_meta: transmute(base + title_rva::RTAS_ALLOC_COMPACT_META),
                rtas_write_transform_3x4: transmute(base + title_rva::RTAS_WRITE_TRANSFORM_3X4),
                rtas_encode_instance_flags: transmute(base + title_rva::RTAS_ENCODE_INSTANCE_FLAGS),
                gbuf_ring_lock_write: transmute(base + title_rva::GBUF_RING_LOCK_WRITE),
                tex_unlock: transmute(base + title_rva::TEX_UNLOCK),
                ring_active_slot: transmute(base + title_rva::RING_ACTIVE_SLOT),

                tex_init_external_state: transmute(base + title_rva::TEX_INIT_EXTERNAL_STATE),
                tex_calc_staging_bytes: transmute(base + title_rva::TEX_CALC_STAGING_BYTES),
                tex_desc_to_d3d_reserved: transmute(base + title_rva::TEX_DESC_TO_D3D_RESERVED),
                tex_get_alloc_info: transmute(base + title_rva::TEX_GET_ALLOC_INFO),
                tex_desc_to_d3d_alias: transmute(base + title_rva::TEX_DESC_TO_D3D_ALIAS),
                tex_get_alloc_info_alt: transmute(base + title_rva::TEX_GET_ALLOC_INFO_ALT),
                xmem_alloc_gpu_memory: transmute(base + title_rva::XMEM_ALLOC_GPU_MEMORY),
                xmem_free_gpu_memory: transmute(base + title_rva::XMEM_FREE_GPU_MEMORY),
                tex_upload_init_data: transmute(base + title_rva::TEX_UPLOAD_INIT_DATA),
                tex_upload_init_data_thunk: transmute(base + title_rva::TEX_UPLOAD_INIT_DATA_THUNK),
                tex_desc_to_d3d_full: transmute(base + title_rva::TEX_DESC_TO_D3D_FULL),
                tex_initial_state: transmute(base + title_rva::TEX_INITIAL_STATE),
                xmem_virtual_alloc: transmute(base + title_rva::XMEM_VIRTUAL_ALLOC),

                gctx_cmdlist_begin: transmute(base + title_rva::GCTX_CMDLIST_BEGIN),
                gctx_flush_barriers: transmute(base + title_rva::GCTX_FLUSH_BARRIERS),
                state_transition_tracked: transmute(base + title_rva::STATE_TRANSITION_TRACKED),
                state_transition_first: transmute(base + title_rva::STATE_TRANSITION_FIRST),
                state_transition_dsv: transmute(base + title_rva::STATE_TRANSITION_DSV),
                expand_subresource_range: transmute(base + title_rva::EXPAND_SUBRESOURCE_RANGE),
                expand_subresource_range_alt: transmute(base + title_rva::EXPAND_SUBRESOURCE_RANGE_ALT),
                record_post_clear_state: transmute(base + title_rva::RECORD_POST_CLEAR_STATE),
                commit_post_clear_state: transmute(base + title_rva::COMMIT_POST_CLEAR_STATE),
            }
        }
    }
}

#[inline(always)]
unsafe fn read_u8(addr: usize) -> u8 {
    unsafe { (addr as *const u8).read_unaligned() }
}
#[inline(always)]
unsafe fn write_u8(addr: usize, v: u8) {
    unsafe { (addr as *mut u8).write_unaligned(v) }
}
#[inline(always)]
unsafe fn read_u16(addr: usize) -> u16 {
    unsafe { (addr as *const u16).read_unaligned() }
}
#[inline(always)]
unsafe fn write_u16(addr: usize, v: u16) {
    unsafe { (addr as *mut u16).write_unaligned(v) }
}
#[inline(always)]
unsafe fn read_u32(addr: usize) -> u32 {
    unsafe { (addr as *const u32).read_unaligned() }
}
#[inline(always)]
unsafe fn write_u32(addr: usize, v: u32) {
    unsafe { (addr as *mut u32).write_unaligned(v) }
}
#[inline(always)]
unsafe fn read_u64(addr: usize) -> u64 {
    unsafe { (addr as *const u64).read_unaligned() }
}
#[inline(always)]
unsafe fn write_u64(addr: usize, v: u64) {
    unsafe { (addr as *mut u64).write_unaligned(v) }
}
#[inline(always)]
unsafe fn read_f32(addr: usize) -> f32 {
    unsafe { (addr as *const f32).read_unaligned() }
}

// ---------------------------------------------------------------------------
// MSVC `std::map<u64, V>` (`_Tree`) ABI-exact red-black tree helpers.
// Shared by `0xfa09f0` (`V = u64`, node = 0x30 B) and `0x5121980` (`V = [u8; 0x6c8]`, node = 0x6f0 B).
// ---------------------------------------------------------------------------

mod rb {
    use super::{read_u8, read_u64, write_u8, write_u16, write_u64};

    pub const LEFT: usize = 0x00;
    pub const PARENT: usize = 0x08;
    pub const RIGHT: usize = 0x10;
    pub const COLOR: usize = 0x18; // 0 = Red, 1 = Black
    pub const IS_NIL: usize = 0x19; // 1 on sentinel head
    pub const KEY: usize = 0x20;
    pub const VAL: usize = 0x28;

    pub const RED: u8 = 0;
    pub const BLACK: u8 = 1;

    /// Finds an exact key match in an MSVC `_Tree<u64, V>` rooted at `head`.
    /// Returns the node pointer if present, or `0` on miss.
    pub unsafe fn find(head: usize, key: u64) -> usize {
        if head == 0 {
            return 0;
        }
        let mut cur = unsafe { read_u64(head + PARENT) } as usize;
        let mut lower = head;
        while cur != 0 && unsafe { read_u8(cur + IS_NIL) } == 0 {
            let cur_key = unsafe { read_u64(cur + KEY) };
            if cur_key < key {
                cur = unsafe { read_u64(cur + RIGHT) } as usize;
            } else {
                lower = cur;
                cur = unsafe { read_u64(cur + LEFT) } as usize;
            }
        }
        if lower != head && unsafe { read_u8(lower + IS_NIL) } == 0 && unsafe { read_u64(lower + KEY) } == key {
            lower
        } else {
            0
        }
    }

    unsafe fn rotate_left(head: usize, x: usize) {
        let y = unsafe { read_u64(x + RIGHT) } as usize;
        let y_left = unsafe { read_u64(y + LEFT) } as usize;
        unsafe { write_u64(x + RIGHT, y_left as u64) };
        if unsafe { read_u8(y_left + IS_NIL) } == 0 {
            unsafe { write_u64(y_left + PARENT, x as u64) };
        }
        let x_parent = unsafe { read_u64(x + PARENT) } as usize;
        unsafe { write_u64(y + PARENT, x_parent as u64) };
        if x == unsafe { read_u64(head + PARENT) } as usize {
            unsafe { write_u64(head + PARENT, y as u64) };
        } else if x == unsafe { read_u64(x_parent + LEFT) } as usize {
            unsafe { write_u64(x_parent + LEFT, y as u64) };
        } else {
            unsafe { write_u64(x_parent + RIGHT, y as u64) };
        }
        unsafe {
            write_u64(y + LEFT, x as u64);
            write_u64(x + PARENT, y as u64);
        }
    }

    unsafe fn rotate_right(head: usize, x: usize) {
        let y = unsafe { read_u64(x + LEFT) } as usize;
        let y_right = unsafe { read_u64(y + RIGHT) } as usize;
        unsafe { write_u64(x + LEFT, y_right as u64) };
        if unsafe { read_u8(y_right + IS_NIL) } == 0 {
            unsafe { write_u64(y_right + PARENT, x as u64) };
        }
        let x_parent = unsafe { read_u64(x + PARENT) } as usize;
        unsafe { write_u64(y + PARENT, x_parent as u64) };
        if x == unsafe { read_u64(head + PARENT) } as usize {
            unsafe { write_u64(head + PARENT, y as u64) };
        } else if x == unsafe { read_u64(x_parent + RIGHT) } as usize {
            unsafe { write_u64(x_parent + RIGHT, y as u64) };
        } else {
            unsafe { write_u64(x_parent + LEFT, y as u64) };
        }
        unsafe {
            write_u64(y + RIGHT, x as u64);
            write_u64(x + PARENT, y as u64);
        }
    }

    /// Inserts `key` into an MSVC `_Tree<u64, V>` if absent (allocating a zeroed `node_size` node via
    /// `alloc`), rebalancing to maintain exact red-black invariants. Returns the node pointer (existing
    /// or newly inserted) and a `bool` indicating whether a new node was allocated.
    pub unsafe fn insert_or_find(
        head: usize,
        size_addr: usize,
        key: u64,
        node_size: u64,
        max_size: u64,
        alloc: unsafe extern "win64" fn(u64) -> u64,
        on_overflow: unsafe extern "win64" fn(),
    ) -> (usize, bool) {
        let mut parent = head;
        let mut cur = unsafe { read_u64(head + PARENT) } as usize;
        let mut lower = head;
        let mut go_right = true;
        while cur != 0 && unsafe { read_u8(cur + IS_NIL) } == 0 {
            parent = cur;
            let cur_key = unsafe { read_u64(cur + KEY) };
            go_right = cur_key < key;
            if !go_right {
                lower = cur;
            }
            cur = unsafe { read_u64(cur + if go_right { RIGHT } else { LEFT }) } as usize;
        }
        if lower != head && unsafe { read_u8(lower + IS_NIL) } == 0 && unsafe { read_u64(lower + KEY) } == key {
            return (lower, false);
        }

        let cur_size = unsafe { read_u64(size_addr) };
        if cur_size == max_size {
            unsafe { on_overflow() };
            return (0, false);
        }
        let node = unsafe { alloc(node_size) } as usize;
        unsafe {
            std::ptr::write_bytes((node + VAL) as *mut u8, 0, (node_size as usize).saturating_sub(VAL));
            write_u64(node + KEY, key);
            write_u64(node + LEFT, head as u64);
            write_u64(node + RIGHT, head as u64);
            write_u16(node + COLOR, 0); // color = RED (0), is_nil = 0
            write_u64(node + PARENT, parent as u64);
            write_u64(size_addr, cur_size.wrapping_add(1));
        }

        if parent == head {
            unsafe {
                write_u64(head + LEFT, node as u64);
                write_u64(head + PARENT, node as u64);
                write_u64(head + RIGHT, node as u64);
                write_u8(node + COLOR, BLACK);
            }
            return (node, true);
        }

        if go_right {
            unsafe {
                write_u64(parent + RIGHT, node as u64);
                if parent == read_u64(head + RIGHT) as usize {
                    write_u64(head + RIGHT, node as u64);
                }
            }
        } else {
            unsafe {
                write_u64(parent + LEFT, node as u64);
                if parent == read_u64(head + LEFT) as usize {
                    write_u64(head + LEFT, node as u64);
                }
            }
        }

        // Classic CLRS / MSVC `_Tree::_Insert_node` rebalance.
        let mut z = node;
        while unsafe { read_u8(read_u64(z + PARENT) as usize + COLOR) } == RED {
            let p = unsafe { read_u64(z + PARENT) } as usize;
            let gp = unsafe { read_u64(p + PARENT) } as usize;
            if p == unsafe { read_u64(gp + LEFT) } as usize {
                let u = unsafe { read_u64(gp + RIGHT) } as usize;
                if unsafe { read_u8(u + COLOR) } == RED {
                    unsafe {
                        write_u8(p + COLOR, BLACK);
                        write_u8(u + COLOR, BLACK);
                        write_u8(gp + COLOR, RED);
                    }
                    z = gp;
                } else {
                    if z == unsafe { read_u64(p + RIGHT) } as usize {
                        z = p;
                        unsafe { rotate_left(head, z) };
                    }
                    let p2 = unsafe { read_u64(z + PARENT) } as usize;
                    let gp2 = unsafe { read_u64(p2 + PARENT) } as usize;
                    unsafe {
                        write_u8(p2 + COLOR, BLACK);
                        write_u8(gp2 + COLOR, RED);
                        rotate_right(head, gp2);
                    }
                }
            } else {
                let u = unsafe { read_u64(gp + LEFT) } as usize;
                if unsafe { read_u8(u + COLOR) } == RED {
                    unsafe {
                        write_u8(p + COLOR, BLACK);
                        write_u8(u + COLOR, BLACK);
                        write_u8(gp + COLOR, RED);
                    }
                    z = gp;
                } else {
                    if z == unsafe { read_u64(p + LEFT) } as usize {
                        z = p;
                        unsafe { rotate_right(head, z) };
                    }
                    let p2 = unsafe { read_u64(z + PARENT) } as usize;
                    let gp2 = unsafe { read_u64(p2 + PARENT) } as usize;
                    unsafe {
                        write_u8(p2 + COLOR, BLACK);
                        write_u8(gp2 + COLOR, RED);
                        rotate_left(head, gp2);
                    }
                }
            }
        }
        let root = unsafe { read_u64(head + PARENT) } as usize;
        unsafe { write_u8(root + COLOR, BLACK) };
        (node, true)
    }
}

pub type TextureContentsCreatedFn = unsafe extern "system" fn(*mut c_void);

#[derive(Clone, Copy)]
pub struct Step5B6Bridge {
    pub texture_contents_created: TextureContentsCreatedFn,
}

/// Live runtime bundle for Step 5 Batch 6 native entries.
#[derive(Clone, Copy)]
pub struct Step5B6Runtime {
    pub title: Step5B6Title,
    pub bridge: Step5B6Bridge,
    pub at: Addresses,
}

unsafe impl Send for Step5B6Runtime {}
unsafe impl Sync for Step5B6Runtime {}

static RUNTIME: RuntimeCell<Step5B6Runtime> = RuntimeCell::new();

#[inline(always)]
fn runtime() -> &'static Step5B6Runtime {
    unsafe { RUNTIME.get_unchecked() }
}

/// Publishes the Batch 6 runtime once.
pub fn set_runtime(rt: Step5B6Runtime) -> Result<(), ()> {
    RUNTIME.set(rt).map_err(|_| ())
}

impl Step5B6Runtime {
    #[inline]
    unsafe fn remap_a_to_b(&self, addr: u64) -> u64 {
        let win_a = unsafe { read_u64(self.at.window_a) };
        if addr < win_a {
            return addr;
        }
        let win_size = unsafe { read_u64(self.at.window_size) };
        let delta = addr.wrapping_sub(win_a);
        if delta < win_size {
            delta.wrapping_add(unsafe { read_u64(self.at.window_b) })
        } else {
            addr
        }
    }

    /// Native body of `0x248d810` (`swapchain_hdr_rebuild_if_changed`, 366 B).
    pub unsafe fn run_swapchain_hdr_rebuild_if_changed(&self) {
        unsafe { (self.title.swapchain_pre_check)() };
        let arr_b = unsafe { read_u64(self.at.swapchain_ui_arrays_b) } as usize;
        let has_b = u8::from(unsafe { read_u64(arr_b) } != 0);
        if unsafe { read_u8(self.at.swapchain_hdr_flag) } == has_b {
            return;
        }

        let queue = unsafe { read_u64(self.at.swapchain_queue_obj) } as usize;
        let vtbl = unsafe { read_u64(queue) } as usize;
        let flush_fn: unsafe extern "win64" fn(*mut c_void, u64, u64, u64) -> i32 =
            unsafe { std::mem::transmute(read_u64(vtbl + 0x100) as usize) };
        let hr = unsafe { flush_fn(queue as *mut c_void, 0, 0, 0) };
        unsafe { (self.title.rdev_check_hresult_fatal)(hr) };

        let mgr = unsafe { (self.title.swapchain_get_mgr)() };
        if unsafe { read_u64(self.at.swapchain_hook_token) } != 0 {
            unsafe { (self.title.swapchain_hook_begin)(mgr, self.at.swapchain_callback_tag as u64, 0) };
        }

        let mut i = unsafe { read_u32(self.at.swapchain_backbuf_count) } as usize;
        while i != 0 {
            let off = (i - 1) * 8;
            let views_a = unsafe { read_u64(self.at.swapchain_ui_views_a) } as usize;
            let view = unsafe { read_u64(views_a + off) };
            unsafe { (self.title.swapchain_release_view)(view) };
            let views_a2 = unsafe { read_u64(self.at.swapchain_ui_views_a) } as usize;
            unsafe { write_u64(views_a2 + off, 0) };

            let arrays_a = unsafe { read_u64(self.at.swapchain_ui_arrays_a) } as usize;
            let res = unsafe { read_u64(arrays_a + off) };
            if res != 0 {
                unsafe { (self.title.swapchain_release_res)(res) };
                let arrays_a2 = unsafe { read_u64(self.at.swapchain_ui_arrays_a) } as usize;
                unsafe { write_u64(arrays_a2 + off, 0) };
            }
            i -= 1;
        }

        if unsafe { read_u8(self.at.swapchain_hdr_flag) } == 0
            && unsafe { read_u64(self.at.swapchain_ui_arrays_b) } != 0
        {
            let mut j = unsafe { read_u32(self.at.swapchain_backbuf_count) } as usize;
            while j != 0 {
                let off = (j - 1) * 8;
                let views_b = unsafe { read_u64(self.at.swapchain_ui_views_b) } as usize;
                let view = unsafe { read_u64(views_b + off) };
                unsafe { (self.title.swapchain_release_view)(view) };
                let views_b2 = unsafe { read_u64(self.at.swapchain_ui_views_b) } as usize;
                unsafe { write_u64(views_b2 + off, 0) };

                let arrays_b = unsafe { read_u64(self.at.swapchain_ui_arrays_b) } as usize;
                let res = unsafe { read_u64(arrays_b + off) };
                if res != 0 {
                    unsafe { (self.title.swapchain_release_res)(res) };
                    let arrays_b2 = unsafe { read_u64(self.at.swapchain_ui_arrays_b) } as usize;
                    unsafe { write_u64(arrays_b2 + off, 0) };
                }
                j -= 1;
            }
        }

        if unsafe { read_u64(self.at.swapchain_hook_token) } != 0 {
            unsafe { (self.title.swapchain_hook_end)(mgr, self.at.swapchain_callback_tag as u64) };
            unsafe { write_u64(self.at.swapchain_hook_token, 0) };
        }

        unsafe { (self.title.swapchain_recreate_targets)() };
        let target_count = unsafe { read_u32(self.at.swapchain_target_count) };
        unsafe { write_u32(self.at.swapchain_backbuf_count, target_count) };
    }

    unsafe fn tls_scratch_pop_and_drain(&self, tls: usize) {
        if unsafe { read_u8(tls + tls_field::INIT_FLAG) } == 0 {
            unsafe { (self.title.init_tls)() };
        }
        let depth = unsafe { read_u16(tls + tls_field::SCRATCH_DEPTH) }.wrapping_sub(1);
        unsafe { write_u16(tls + tls_field::SCRATCH_DEPTH, depth) };
        if depth != 0 {
            return;
        }
        unsafe {
            write_u32(tls + tls_field::SCRATCH_SIZE, 0);
            write_u64(tls + tls_field::SCRATCH_PTR, 0);
        }
        loop {
            let count = unsafe { read_u64(tls + tls_field::OVERFLOW_COUNT) };
            if count == 0 {
                break;
            }
            let head = unsafe { read_u64(tls + tls_field::OVERFLOW_HEAD) } as usize;
            if head != 0 {
                let next = unsafe { read_u64(head) } as usize;
                unsafe {
                    write_u64(tls + tls_field::OVERFLOW_HEAD, next as u64);
                    write_u64(head, 0);
                    if next != 0 {
                        write_u64(next + 8, 0);
                    } else {
                        write_u64(tls + tls_field::OVERFLOW_TAIL, 0);
                    }
                    write_u64(tls + tls_field::OVERFLOW_COUNT, count - 1);
                }
            }
            let alloc = unsafe { (self.title.tls_scratch_get_alloc)(0, 0) };
            unsafe { (self.title.tls_scratch_free_node)(alloc, head as u64) };
        }
    }

    /// Native body of `0x247fd30` (`pso_create_compute_cached`, 795 B).
    pub unsafe fn run_pso_create_compute_cached(&self, pso_obj: u64, tls: usize) -> u64 {
        let mut arena = vec![0u8; 0x32000];
        let mut desc = [0u64; 7]; // 56 B: [0]=pRootSignature, [1..3]=CS blob, [3]=NodeMask(u32), [4..7]=CachedPSO/Flags
        let mut tmp_out = 0u64;

        unsafe {
            write_u32(tls + tls_field::SCRATCH_SIZE, 0x32000);
            write_u64(tls + tls_field::SCRATCH_PTR, arena.as_mut_ptr() as u64);
            if read_u8(tls + tls_field::INIT_FLAG) == 0 {
                (self.title.init_tls)();
            }
            let d = read_u16(tls + tls_field::SCRATCH_DEPTH).wrapping_add(1);
            write_u16(tls + tls_field::SCRATCH_DEPTH, d);
            (self.title.pso_build_compute_desc)(
                desc.as_mut_ptr().add(1) as u64,
                pso_obj,
                (&mut tmp_out as *mut u64) as u64,
                0,
            );
            self.tls_scratch_pop_and_drain(tls);
        }

        let pso = pso_obj as usize;
        let root_sig = unsafe { read_u64(pso + 0x118) };
        desc[0] = root_sig;
        desc[3] = (desc[3] & 0xffff_ffff_0000_0000) | 1; // NodeMask = 1 at +0x18

        let mut ok = 1u64;
        let cache = unsafe { read_u64(self.at.pso_cache_ptr) };
        let mut hit = false;
        if cache != 0 {
            let key = unsafe { read_u64(pso + 0x18) };
            // Retail passes the root signature in R8. The B3 baked entry uses it
            // as the pipeline-library payload before calling the device.
            let cached = unsafe { (self.title.pso_cache_find)(cache, key, root_sig) };
            unsafe { write_u64(pso + 0x120, cached) };
            if cached != 0 {
                hit = true;
            }
        }
        if !hit {
            let dev = unsafe { read_u64(self.at.device) } as usize;
            let vtbl = unsafe { read_u64(dev) } as usize;
            let create_fn: unsafe extern "win64" fn(
                *mut c_void,
                *const c_void,
                u64,
                u64,
                *const c_void,
                *mut u64,
            ) -> i32 = unsafe { std::mem::transmute(read_u64(vtbl + 0x1f0) as usize) };
            let hr = unsafe {
                create_fn(
                    dev as *mut c_void,
                    desc.as_ptr().cast(),
                    0,
                    0,
                    self.at.iid_pipeline_state as *const c_void,
                    (pso + 0x120) as *mut u64,
                )
            };
            if hr < 0 {
                let rs = unsafe { read_u64(pso + 0x118) };
                unsafe { (self.title.pso_release_root_sig)(rs) };
                ok = 0;
            }
        }

        unsafe {
            (self.title.pso_finalize_obj)(pso_obj);
            self.tls_scratch_pop_and_drain(tls);
        }
        drop(arena);
        ok
    }

    /// Native body of `0xfa09f0` (`root_sig_create_from_dxbc_cached`, 1117 B).
    pub unsafe fn run_root_sig_create_from_dxbc_cached(&self, node_mask: u32, dxbc: u64, out_rs: u64) -> i32 {
        const E_NOINTERFACE: i32 = 0x8000_4002_u32 as i32;
        const DXBC_MAGIC: u32 = 0x4342_5844; // "DXBC"
        const PRIV_MAGIC: u32 = 0x5649_5250; // "PRIV"
        const MAX_NODES: u64 = 0x0555_5555_5555_5555;

        let base = dxbc as usize;
        if unsafe { read_u32(base) } != DXBC_MAGIC {
            return E_NOINTERFACE;
        }
        let chunk_count = unsafe { read_u32(base + 0x1c) };
        if chunk_count == 0 {
            return E_NOINTERFACE;
        }

        let mut priv_chunk = 0usize;
        for i in 0..chunk_count as usize {
            let off = unsafe { read_u32(base + 0x20 + i * 4) } as usize;
            let chunk = base + off;
            if unsafe { read_u32(chunk) } == PRIV_MAGIC {
                priv_chunk = chunk;
                break;
            }
        }
        if priv_chunk == 0 {
            return E_NOINTERFACE;
        }
        if unsafe { read_u8(priv_chunk + 8) } != 0xdc || unsafe { read_u8(priv_chunk + 9) } != 0xe2 {
            return E_NOINTERFACE;
        }

        unsafe { (self.title.cs_lock)(self.at.rs_cache_lock as u64) };
        let key = unsafe { read_u32(priv_chunk + 0xb) } as u64;
        let head = unsafe { read_u64(self.at.rs_cache_head) } as usize;
        let existing = unsafe { rb::find(head, key) };
        if existing != 0 {
            let rs = unsafe { read_u64(existing + rb::VAL) } as usize;
            let vtbl = unsafe { read_u64(rs) } as usize;
            let add_ref: unsafe extern "win64" fn(*mut c_void) -> u32 =
                unsafe { std::mem::transmute(read_u64(vtbl + 0x08) as usize) };
            unsafe {
                add_ref(rs as *mut c_void);
                write_u64(out_rs as usize, rs as u64);
                let hits = read_u32(self.at.rs_cache_hits).wrapping_add(1);
                write_u32(self.at.rs_cache_hits, hits);
                (self.title.cs_unlock)(self.at.rs_cache_lock as u64);
            }
            return 0;
        }

        let chunk_len = unsafe { read_u32(priv_chunk + 4) } as usize;
        let start = (priv_chunk + 0xa) as u64;
        let end = (priv_chunk + 8 + chunk_len) as u64;
        let mut blob: u64 = 0;
        let hr_unpack = unsafe { (self.title.root_sig_unpack_and_serialize)(start, end, &mut blob) };
        if hr_unpack < 0 {
            unsafe { (self.title.cs_unlock)(self.at.rs_cache_lock as u64) };
            return hr_unpack;
        }

        let blob_vtbl = unsafe { read_u64(blob as usize) } as usize;
        let get_size: unsafe extern "win64" fn(*mut c_void) -> u64 =
            unsafe { std::mem::transmute(read_u64(blob_vtbl + 0x20) as usize) };
        let get_ptr: unsafe extern "win64" fn(*mut c_void) -> u64 =
            unsafe { std::mem::transmute(read_u64(blob_vtbl + 0x18) as usize) };
        let release: unsafe extern "win64" fn(*mut c_void) -> u32 =
            unsafe { std::mem::transmute(read_u64(blob_vtbl + 0x10) as usize) };
        let blob_len = unsafe { get_size(blob as *mut c_void) };
        let blob_ptr = unsafe { get_ptr(blob as *mut c_void) };

        let dev = unsafe { read_u64(self.at.device) } as usize;
        let dev_vtbl = unsafe { read_u64(dev) } as usize;
        let create_rs: unsafe extern "win64" fn(*mut c_void, u32, u64, u64, *const c_void, *mut u64) -> i32 =
            unsafe { std::mem::transmute(read_u64(dev_vtbl + 0x80) as usize) };
        let hr = unsafe {
            create_rs(
                dev as *mut c_void,
                node_mask,
                blob_ptr,
                blob_len,
                self.at.iid_root_sig as *const c_void,
                out_rs as usize as *mut u64,
            )
        };
        unsafe { release(blob as *mut c_void) };
        if hr < 0 {
            unsafe { (self.title.cs_unlock)(self.at.rs_cache_lock as u64) };
            return hr;
        }

        let created = unsafe { read_u64(out_rs as usize) };
        let head2 = unsafe { read_u64(self.at.rs_cache_head) } as usize;
        let (node, _) = unsafe {
            rb::insert_or_find(
                head2,
                self.at.rs_cache_size,
                key,
                0x30,
                MAX_NODES,
                self.title.xmem_new16,
                self.title.xlength_error,
            )
        };
        if node != 0 {
            unsafe { write_u64(node + rb::VAL, created) };
        }
        let rs_vtbl = unsafe { read_u64(created as usize) } as usize;
        let add_ref: unsafe extern "win64" fn(*mut c_void) -> u32 =
            unsafe { std::mem::transmute(read_u64(rs_vtbl + 0x08) as usize) };
        unsafe {
            add_ref(created as *mut c_void);
            (self.title.cs_unlock)(self.at.rs_cache_lock as u64);
        }
        0
    }

    /// Native body of `0x5121980` (`tex_get_plane_layout_cached`, 1040 B).
    pub unsafe fn run_tex_get_plane_layout_cached(&self, out: u64, desc: u64, bind: u32, swizzle: u32, plane: u32) {
        const PLANE_BYTES: usize = 0x6c8;
        const NODE_BYTES: u64 = 0x6f0;
        const MAX_NODES: u64 = 0x0024_e6a1_7102_4e6a;

        let seed = ((swizzle & 0xff) << 16) | bind;
        let key = unsafe { (self.title.hash_bytes)(desc, 0xe, seed) };
        unsafe { (self.title.cs_lock)(self.at.plane_cache_lock as u64) };

        let head = unsafe { read_u64(self.at.plane_cache_head) } as usize;
        let existing = unsafe { rb::find(head, key) };
        if existing != 0 {
            unsafe {
                std::ptr::copy_nonoverlapping((existing + rb::VAL) as *const u8, out as usize as *mut u8, PLANE_BYTES);
                (self.title.cs_unlock)(self.at.plane_cache_lock as u64);
            }
            return;
        }

        let mut d3d_desc = [0u8; 56];
        unsafe { (self.title.tex_desc_to_d3d_desc)(d3d_desc.as_mut_ptr() as u64, desc, bind, 1) };
        let mut computer: u64 = 0;
        let hr = unsafe { (self.title.xg_create_texture_computer)(d3d_desc.as_ptr() as u64, &mut computer) };
        unsafe { (self.title.rdev_check_hresult_fatal)(hr) };
        if hr < 0 {
            unsafe { (self.title.cs_unlock)(self.at.plane_cache_lock as u64) };
            return;
        }

        let mut scratch = xg_layout_scratch();
        let layout = &mut scratch.0;
        let vtbl = unsafe { read_u64(computer as usize) } as usize;
        let get_layout: unsafe extern "win64" fn(*mut c_void, *mut u8) -> i32 =
            unsafe { std::mem::transmute(read_u64(vtbl + 0x10) as usize) };
        let release: unsafe extern "win64" fn(*mut c_void) -> u32 =
            unsafe { std::mem::transmute(read_u64(vtbl + 0x08) as usize) };
        unsafe {
            get_layout(computer as *mut c_void, layout.as_mut_ptr());
            release(computer as *mut c_void);
        }

        let plane_off = 0x18 + (plane as usize).saturating_mul(PLANE_BYTES);
        if plane_off + PLANE_BYTES <= layout.len() {
            unsafe {
                std::ptr::copy_nonoverlapping(layout.as_ptr().add(plane_off), out as usize as *mut u8, PLANE_BYTES);
            }
        }

        let head2 = unsafe { read_u64(self.at.plane_cache_head) } as usize;
        let (node, _) = unsafe {
            rb::insert_or_find(
                head2,
                self.at.plane_cache_size,
                key,
                NODE_BYTES,
                MAX_NODES,
                self.title.xmem_new16,
                self.title.xlength_error,
            )
        };
        if node != 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(out as usize as *const u8, (node + rb::VAL) as *mut u8, PLANE_BYTES);
            }
        }
        unsafe { (self.title.cs_unlock)(self.at.plane_cache_lock as u64) };
    }

    /// Native body of `0x75480` (`rtas_prepare_prebuild_inputs`, 1416 B).
    pub unsafe fn run_rtas_prepare_prebuild_inputs(&self, req_addr: u64) -> u64 {
        const RTAS_SCRATCH_CAP: u64 = 0x1a_8000;
        const BLAS_FLAG_TABLE: [u32; 4] = [8, 0, 4, 0]; // `.rdata` 0x1461e0748

        let req = req_addr as usize;
        let req_flags = unsafe { read_u32(req + 0x10) };
        let is_tlas = ((req_flags >> 28) & 1) != 0;
        let count = (req_flags & 0x03ff_ffff) as u64;

        let extra_bytes: u64 = if is_tlas {
            0
        } else {
            let geoms_aligned = (count * 0x38 + 0xf) & !0xf;
            let xforms = count * 0x30;
            geoms_aligned + xforms
        };
        let total_size = extra_bytes + 0x40;

        // `and ecx, 0x90000000; neg ecx; jno` -> OF is set iff `(req_flags & 0x9000_0000) == 0x8000_0000`.
        let use_scratch_arena = (req_flags & 0x9000_0000) == 0x8000_0000;
        let caller_buf = unsafe { read_u64(req + 0x20) } as usize;
        let (out_ptr, scratch_tag_bit): (usize, u32) = if use_scratch_arena {
            let slot = unsafe { read_u32(self.at.rtas_scratch_slot) } as usize;
            let cur_off = unsafe { read_u64(self.at.rtas_scratch_offs + slot * 8) };
            let aligned_len = (extra_bytes + 0x4f) & !0xf;
            let new_off = cur_off.wrapping_add(aligned_len);
            let cap = if unsafe { read_u8(self.at.rtas_scratch_enabled) } != 0 {
                RTAS_SCRATCH_CAP
            } else {
                0
            };
            if caller_buf != 0 {
                if new_off <= cap {
                    unsafe { write_u64(self.at.rtas_scratch_offs + slot * 8, new_off) };
                    (caller_buf, 0x8000_0000)
                } else {
                    (caller_buf, 0)
                }
            } else if new_off <= cap {
                let base = unsafe { read_u64(self.at.rtas_scratch_bases + slot * 8) };
                unsafe { write_u64(self.at.rtas_scratch_offs + slot * 8, new_off) };
                (base.wrapping_add(cur_off) as usize, 0x8000_0000)
            } else {
                let alloc = unsafe { (self.title.aligned_alloc)(0x10, total_size) } as usize;
                (alloc, 0)
            }
        } else if caller_buf != 0 {
            (caller_buf, 0)
        } else {
            let alloc = unsafe { (self.title.aligned_alloc)(0x10, total_size) } as usize;
            (alloc, 0)
        };

        unsafe {
            std::ptr::write_bytes(out_ptr as *mut u8, 0, total_size as usize);
            write_u64(req + 0x28, 0);
            write_u64(out_ptr + 0x20, 0);
            // D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS at out_ptr + 0x28:
            // Type = 0 (TOP_LEVEL) if is_tlas, 1 (BOTTOM_LEVEL) otherwise.
            write_u32(out_ptr + 0x28, u32::from(!is_tlas));
            write_u32(out_ptr + 0x2c, 0);
            write_u32(out_ptr + 0x34, 0); // DescsLayout = ARRAY (0)
            let prev18 = read_u32(out_ptr + 0x18) & 0x7fff_ffff;
            write_u32(out_ptr + 0x18, prev18 | scratch_tag_bit);
        }

        let req_flags_now = unsafe { read_u32(req + 0x10) };
        let bvh = unsafe { read_u64(self.at.bvh_builder_obj) };
        let set_morton: unsafe extern "win64" fn(u64, u8) =
            unsafe { std::mem::transmute(read_u64(self.at.iat_bvh_set_64bit_morton) as usize) };
        let prebuild_fn: unsafe extern "win64" fn(u64, *const c_void, u64, *mut [u64; 3]) =
            unsafe { std::mem::transmute(read_u64(self.at.iat_bvh_prebuild_info) as usize) };

        if ((req_flags_now >> 28) & 1) == 0 {
            // ── BLAS path ───────────────────────────────────────────────────
            let n = req_flags_now & 0x03ff_ffff;
            unsafe { write_u32(out_ptr + 0x30, n) };
            let pref = ((req_flags_now >> 26) & 3) as usize;
            let allow_update = (req_flags_now >> 29) & 1;
            let mut build_flags = BLAS_FLAG_TABLE[pref] | allow_update;
            unsafe { write_u32(out_ptr + 0x2c, build_flags) };
            if (unsafe { read_u8(req + 0x13) } & 0x40) != 0 {
                build_flags |= 2; // ALLOW_COMPACTION
                unsafe { write_u32(out_ptr + 0x2c, build_flags) };
                let mut zero_slot = 0u64;
                let mut meta_desc = [0u8; 0x28];
                unsafe {
                    write_u64(meta_desc.as_mut_ptr() as usize, (&mut zero_slot as *mut u64) as u64);
                    write_u64(meta_desc.as_mut_ptr() as usize + 8, 8);
                }
                let pool = unsafe { read_u64(self.at.rtas_compact_pool) };
                let meta = unsafe {
                    (self.title.rtas_alloc_compact_meta)(pool, 2, 0x200, meta_desc.as_ptr() as u64)
                };
                unsafe {
                    write_u64(req + 0x28, meta);
                    write_u64(out_ptr + 0x20, meta);
                }
            }

            let geoms_base = out_ptr + 0x40;
            unsafe { write_u64(out_ptr + 0x38, geoms_base as u64) };
            let geom_count = (unsafe { read_u32(req + 0x10) } & 0x03ff_ffff) as usize;
            if geom_count != 0 {
                let mut xform_cursor = (geoms_base + geom_count * 0x38 + 0xf) & !0xf;
                for idx in 0..geom_count {
                    let src_arr = unsafe { read_u64(req) } as usize;
                    let src = src_arr + idx * 0x30;
                    let dst = geoms_base + idx * 0x38;
                    let hdr = unsafe { read_u32(src) };
                    unsafe { write_u32(dst + 4, (hdr >> 1) & 1) }; // Flags = bit 1
                    if (hdr & 1) != 0 {
                        // Triangles geometry
                        unsafe { write_u32(dst, 0) };
                        let xform_src = unsafe { read_u64(src + 0x28) };
                        if xform_src != 0 {
                            unsafe {
                                write_u64(dst + 8, xform_cursor as u64);
                                (self.title.rtas_write_transform_3x4)(xform_cursor as u64, xform_src);
                            }
                            xform_cursor += 0x30;
                        } else {
                            unsafe { write_u64(dst + 8, 0) };
                        }
                        let raw_fmt = unsafe { read_u8(src + 0x19) };
                        let fmt = if raw_fmt == 0x35 { 0x39u32 } else { raw_fmt as u32 };
                        let stride_lo = (unsafe { read_u16(src + 0x1a) } & 0x7fff) as u64;
                        let flag_bit15 = (((unsafe { read_u8(src) } >> 2) as u16) << 15) as u64;
                        let vtx_fmt = unsafe { read_u8(src + 0x18) } as u32;
                        // `vmovsd + vshufps 0xe1`: swaps u32[+0x1c] and u32[+0x20]
                        let d_1c = unsafe { read_u32(src + 0x1c) };
                        let d_20 = unsafe { read_u32(src + 0x20) };
                        let idx_va = unsafe { self.remap_a_to_b(read_u64(src + 0x10)) };
                        let vtx_va = unsafe {
                            let raw = (read_u32(src + 0x24) as u64).wrapping_add(read_u64(src + 0x08));
                            self.remap_a_to_b(raw)
                        };
                        unsafe {
                            write_u32(dst + 0x10, fmt);
                            write_u64(dst + 0x30, flag_bit15 | stride_lo);
                            write_u32(dst + 0x14, vtx_fmt);
                            write_u32(dst + 0x18, d_20);
                            write_u32(dst + 0x1c, d_1c);
                            write_u64(dst + 0x20, idx_va);
                            write_u64(dst + 0x28, vtx_va);
                        }
                    } else {
                        // Procedural AABB geometry
                        let aabb_count = unsafe { read_u32(src + 0x10) } as u64;
                        let aabb_addr = unsafe { read_u64(src + 0x08) };
                        let aabb_stride = unsafe { read_u32(src + 0x14) } as u64;
                        unsafe {
                            write_u32(dst, 1);
                            write_u64(dst + 0x08, aabb_count);
                            write_u64(dst + 0x10, aabb_addr);
                            write_u64(dst + 0x18, aabb_stride);
                        }
                    }
                }
            }
        } else {
            // ── TLAS path ───────────────────────────────────────────────────
            unsafe { set_morton(bvh, 1) };
            let mut lock_desc = [0u8; 0x40];
            lock_desc[0x3c] = 1;
            let ring = unsafe { read_u64(req + 8) };
            let locked = unsafe { (self.title.gbuf_ring_lock_write)(ring, lock_desc.as_mut_ptr() as u64) };
            let pref = (unsafe { read_u32(req + 0x10) } >> 26) & 3;
            let tlas_flags = match pref {
                1 => Some(0u32),
                2 => Some(4u32),
                3 => None,
                _ => Some(8u32),
            };
            if locked == 0 {
                unsafe { write_u32(out_ptr + 0x30, 0) };
                if let Some(f) = tlas_flags {
                    unsafe { write_u32(out_ptr + 0x2c, f) };
                }
            } else {
                let ring_hdr = unsafe { read_u64(ring as usize) } as usize;
                let stride = (unsafe { read_u16(ring_hdr + 0x0c) } & 0xfff) as u32;
                let elem_count = unsafe { read_u32(ring_hdr + 0x08) };
                let total_bytes = stride.wrapping_mul(elem_count);
                unsafe {
                    write_u32(lock_desc.as_mut_ptr() as usize + 0x08, total_bytes);
                    write_u32(lock_desc.as_mut_ptr() as usize + 0x0c, total_bytes);
                }

                let dst_base = unsafe { read_u64(lock_desc.as_ptr() as usize) } as usize;
                let mask = unsafe { read_u64(req + 0x18) };
                let inst_total = (unsafe { read_u32(req + 0x10) } & 0x03ff_ffff) as usize;
                let mut written = 0u32;
                for i in 0..inst_total {
                    let src_arr = unsafe { read_u64(req) } as usize;
                    let src = src_arr + i * 0x60;
                    let meta = unsafe { read_u64(src + 0x48) };
                    if (((meta >> 24) & mask) << 29) != 0 {
                        let mut inst = [0u8; 64];
                        unsafe {
                            (self.title.rtas_write_transform_3x4)(inst.as_mut_ptr() as u64, src as u64);
                            let id_mask = read_u32(src + 0x40);
                            write_u32(inst.as_mut_ptr() as usize + 0x30, id_mask);
                            let flags_byte = (self.title.rtas_encode_instance_flags)((meta >> 59) as u32);
                            let contrib_flags = ((flags_byte as u32) << 24) | ((meta as u32) & 0x00ff_ffff);
                            write_u32(inst.as_mut_ptr() as usize + 0x34, contrib_flags);
                            let blas_va = read_u64(src + 0x50);
                            write_u64(inst.as_mut_ptr() as usize + 0x38, blas_va);
                            std::ptr::copy_nonoverlapping(
                                inst.as_ptr(),
                                (dst_base + (written as usize) * 64) as *mut u8,
                                64,
                            );
                        }
                        written += 1;
                    }
                }

                unsafe { (self.title.tex_unlock)(lock_desc.as_mut_ptr() as u64) };
                let ring2 = unsafe { read_u64(req + 8) };
                let slot = unsafe { (self.title.ring_active_slot)(ring2) } as usize;
                let ring_buf = unsafe { read_u64(ring2 as usize + slot * 8) } as usize;
                let inst_gpu_va = unsafe { read_u64(ring_buf + 0x38) };
                unsafe {
                    write_u64(out_ptr + 0x38, inst_gpu_va);
                    write_u32(out_ptr + 0x30, written);
                }
                if let Some(f) = tlas_flags {
                    unsafe { write_u32(out_ptr + 0x2c, f) };
                }
            }
        }

        // ── Query prebuild info & finalize ──────────────────────────────────
        let mut prebuild = [0u64; 3]; // [ResultDataMaxSizeInBytes, ScratchDataSizeInBytes, UpdateScratchDataSizeInBytes]
        unsafe {
            prebuild_fn(bvh, (out_ptr + 0x28) as *const c_void, 0, &mut prebuild);
            write_u64(out_ptr, prebuild[0]);
            write_u64(out_ptr + 0x08, prebuild[1]);
            let num_descs = read_u32(out_ptr + 0x30) & 0x7fff_ffff;
            let tag_hi = read_u32(out_ptr + 0x18) & 0x8000_0000;
            write_u32(out_ptr + 0x18, tag_hi | num_descs);
            let upd = if ((read_u32(req + 0x10) >> 29) & 1) != 0 { prebuild[2] } else { 0 };
            write_u64(out_ptr + 0x10, upd);
        }

        let end_flags = unsafe { read_u32(req + 0x10) };
        if ((end_flags >> 28) & 1) != 0 {
            unsafe { set_morton(bvh, 0) };
        } else {
            let geom_count = (end_flags & 0x03ff_ffff) as usize;
            for idx in 0..geom_count {
                let src = unsafe { read_u64(req) } as usize + idx * 0x30;
                if (unsafe { read_u8(src) } & 1) != 0 {
                    let raw_fmt = unsafe { read_u8(src + 0x19) } as u32;
                    unsafe { write_u32(out_ptr + 0x50 + idx * 0x38, raw_fmt) };
                }
            }
        }

        out_ptr as u64
    }

    /// Native body of `0x193de10` (`tex_create_d3d_resource`, 1481 B).
    pub unsafe fn run_tex_create_d3d_resource(&self, tex_addr: u64, placement_addr: u64) -> u64 {
        let tex = tex_addr as usize;
        let placement = placement_addr as usize;
        let bind = unsafe { read_u16(tex + 0x0e) } as u32;

        if placement == 0 {
            unsafe { write_u64(tex + 0x18, 0) };
        } else {
            let mut mem = unsafe { read_u64(placement + 0x10) };
            if mem == 0 || unsafe { read_u64(placement + 0x18) } == 0 || (unsafe { read_u8(tex + 0x10) } & 0x10) == 0 {
                mem = 0;
            }
            unsafe { write_u64(tex + 0x18, mem) };
            if unsafe { read_u32(placement + 0x20) } != 0 {
                let ext_res = unsafe { read_u64(placement + 0x10) };
                unsafe {
                    write_u64(tex + 0x20, ext_res);
                    (self.title.tex_init_external_state)(tex_addr, 0x116);
                }
                return 1;
            }
        }

        #[allow(clippy::too_many_arguments)]
        let call_committed = |heap_props: *const u32,
                              heap_flags: u32,
                              desc: *const u8,
                              init_state: u32,
                              clear_val: *const u8|
         -> u64 {
            let dev = unsafe { read_u64(self.at.device_primary) } as usize;
            let vtbl = unsafe { read_u64(dev) } as usize;
            #[allow(clippy::type_complexity)]
            let create_fn: unsafe extern "win64" fn(
                *mut c_void,
                *const u32,
                u32,
                *const u8,
                u32,
                *const u8,
                u64,
                u32,
                u64,
                *const c_void,
                *mut u64,
            ) -> i32 = unsafe { std::mem::transmute(read_u64(vtbl + 0x3f8) as usize) };
            let hr = unsafe {
                create_fn(
                    dev as *mut c_void,
                    heap_props,
                    heap_flags,
                    desc,
                    init_state,
                    clear_val,
                    0,
                    0,
                    0,
                    self.at.iid_resource as *const c_void,
                    (tex + 0x20) as *mut u64,
                )
            };
            unsafe { (self.title.rdev_check_hresult_fatal)(hr) };
            u64::from(hr >= 0)
        };

        // Path 1: Staging/readback buffer (bind == 0x100 || bit 9, and heap_hi in {1, 2}).
        if bind == 0x100 || ((bind >> 9) & 1) != 0 {
            let mem_flags = unsafe { read_u16(tex + 0x10) };
            let heap_hi = ((mem_flags >> 3) & 3) as u8;
            if heap_hi == 1 || heap_hi == 2 {
                let heap_type = if (mem_flags & 0x18) == 0x10 { 3u32 } else { 2u32 };
                let heap_props: [u32; 5] = [heap_type, 0, 0, 1, 1];
                let mut desc_copy = [0u8; 16];
                unsafe {
                    write_u64(desc_copy.as_mut_ptr() as usize, read_u64(tex + 0x38));
                    write_u64(desc_copy.as_mut_ptr() as usize + 6, read_u64(tex + 0x3e));
                }
                let width = unsafe { (self.title.tex_calc_staging_bytes)(desc_copy.as_ptr() as u64) } as u64;
                let mut res_desc = [0u8; 64];
                unsafe {
                    write_u32(res_desc.as_mut_ptr() as usize, 1); // BUFFER
                    write_u64(res_desc.as_mut_ptr() as usize + 0x08, 0);
                    write_u64(res_desc.as_mut_ptr() as usize + 0x10, width);
                    write_u64(res_desc.as_mut_ptr() as usize + 0x18, 0x0001_0001_0000_0001);
                    write_u64(res_desc.as_mut_ptr() as usize + 0x20, 0x0000_0001_0000_0000);
                    write_u64(res_desc.as_mut_ptr() as usize + 0x28, 0x0000_0001_0000_0000);
                }
                return call_committed(heap_props.as_ptr(), 0, res_desc.as_ptr(), 0xffff_ffff, std::ptr::null());
            }
        }

        let desc_ptr = (tex + 0x38) as u64;

        // Path 2: Reserved / alias-flag texture (`tex+0x44` bit 4).
        if (unsafe { read_u8(tex + 0x44) } & 0x10) != 0 {
            let mut d3d_desc = [0u8; 64];
            let mut alloc_info = [0u64; 2];
            unsafe {
                (self.title.tex_desc_to_d3d_reserved)(d3d_desc.as_mut_ptr() as u64, desc_ptr, bind, 1);
                (self.title.tex_get_alloc_info)(alloc_info.as_mut_ptr() as u64, d3d_desc.as_ptr() as u64);
            }
            let mut gpu_va = unsafe { read_u64(tex + 0x18) };
            if gpu_va == 0 {
                let w = (unsafe { read_u32(tex + 0x0c) } & 0xffff_f000) | 0x400;
                unsafe { write_u16(tex + 0x0c, w as u16) };
                if placement == 0 {
                    return 0;
                }
                gpu_va = unsafe { read_u64(placement + 0x10) };
                unsafe { write_u64(tex + 0x18, gpu_va) };
                let mut sz = unsafe { read_u64(placement + 0x18) };
                if sz == 0 {
                    sz = alloc_info[0];
                }
                unsafe { write_u32(tex + 0x08, (sz >> 10) as u32) };
            }
            let rdev = unsafe { read_u64(self.at.placing_device) } as usize;
            let vtbl = unsafe { read_u64(rdev) } as usize;
            let create_placed: unsafe extern "win64" fn(
                *mut c_void,
                u64,
                *const u8,
                u32,
                *const u8,
                *const c_void,
                *mut u64,
            ) -> i32 = unsafe { std::mem::transmute(read_u64(vtbl + 0x428) as usize) };
            let hr = unsafe {
                create_placed(
                    rdev as *mut c_void,
                    gpu_va,
                    d3d_desc.as_ptr(),
                    6,
                    std::ptr::null(),
                    self.at.iid_resource as *const c_void,
                    (tex + 0x20) as *mut u64,
                )
            };
            unsafe { (self.title.rdev_check_hresult_fatal)(hr) };
            return u64::from(hr >= 0);
        }

        // Path 3: Shader-only texture with no D3D resource needed (`bind & 8`, not tracked, heap_hi == 0, placement != null).
        let tracker_idx = unsafe { read_u16(tex + 0x12) }.wrapping_sub(1);
        let resident_count = unsafe { read_u16(self.at.pool_resident_count) };
        let mem_flags_w = unsafe { read_u16(tex + 0x10) };
        if (bind & 8) != 0
            && tracker_idx >= resident_count
            && (mem_flags_w & 0x18) == 0
            && placement != 0
        {
            let init_data = unsafe { read_u64(placement) };
            let mut mem = unsafe { read_u64(placement + 0x10) };
            if init_data != 0 {
                if mem == 0 {
                    let mut d3d_desc = [0u8; 64];
                    let mut alloc_info = [0u64; 2];
                    unsafe {
                        (self.title.tex_desc_to_d3d_alias)(d3d_desc.as_mut_ptr() as u64, desc_ptr, bind, 1);
                        (self.title.tex_get_alloc_info_alt)(alloc_info.as_mut_ptr() as u64, d3d_desc.as_ptr() as u64);
                    }
                    let mf = unsafe { read_u8(tex + 0x10) };
                    mem = unsafe {
                        (self.title.xmem_alloc_gpu_memory)(
                            ((mf >> 3) & 3) as u64,
                            (mf & 3) as u64,
                            alloc_info[0],
                            alloc_info[1],
                        )
                    };
                    unsafe {
                        (self.title.tex_upload_init_data)(mem, init_data, desc_ptr, d3d_desc.as_ptr() as u64);
                        write_u8(tex + 0x10, read_u8(tex + 0x10) | 4);
                    }
                }
                unsafe {
                    write_u64(tex + 0x18, mem);
                    write_u64(tex + 0x20, 0);
                }
                return 1;
            } else if mem != 0 {
                unsafe {
                    write_u64(tex + 0x18, mem);
                    write_u64(tex + 0x20, 0);
                }
                return 1;
            }
        }

        // Path 4/5: Standard committed or placed texture with optional clear value.
        let mut flag_extra = 0u32;
        if (mem_flags_w & 4) == 0 {
            let mut node = unsafe { read_u64(tex + 0x30) } as usize;
            while node != 0 {
                let raw = unsafe { read_u64(node) };
                if (raw & 7) == 2 {
                    flag_extra = u32::from(unsafe { read_u8(node + 0x11) } != 0xff);
                    break;
                }
                node = (raw & !7) as usize;
            }
        }

        let mut d3d_desc = [0u8; 64];
        unsafe { (self.title.tex_desc_to_d3d_full)(d3d_desc.as_mut_ptr() as u64, desc_ptr, flag_extra, bind, 0) };

        let mut clear_val = [0u8; 20]; // D3D12_CLEAR_VALUE: format(u32) + color[4] / depth+stencil
        let fmt = unsafe { read_u8(tex + 0x3f) } as u32;
        unsafe { write_u32(clear_val.as_mut_ptr() as usize, fmt) };
        let clear_ptr: *const u8 = if (bind & 0x20) != 0 {
            let trackers = unsafe { read_u64(self.at.pool_trackers) } as usize;
            let idx = unsafe { read_u16(tex + 0x12) } as usize;
            let entry = unsafe { read_u64(trackers + idx * 8 - 8) } as usize;
            let sub = unsafe { read_u16(entry + 0x80) } as usize;
            let src = entry + 0x84 + sub * 0x60;
            unsafe { std::ptr::copy_nonoverlapping(src as *const u8, clear_val.as_mut_ptr().add(4), 16) };
            clear_val.as_ptr()
        } else if (bind & 0x40) != 0 {
            let trackers = unsafe { read_u64(self.at.pool_trackers) } as usize;
            let idx = unsafe { read_u16(tex + 0x12) } as usize;
            let entry = unsafe { read_u64(trackers + idx * 8 - 8) } as usize;
            let sub = unsafe { read_u16(entry + 0x80) } as usize;
            let src = entry + 0x84 + sub * 0x60;
            unsafe {
                write_u32(clear_val.as_mut_ptr() as usize + 4, read_u32(src));
                write_u8(clear_val.as_mut_ptr() as usize + 8, read_u8(src + 4));
            }
            clear_val.as_ptr()
        } else {
            std::ptr::null()
        };

        let init_state = if placement == 0 && bind == 8 {
            0
        } else {
            unsafe { (self.title.tex_initial_state)(bind, flag_extra) }
        };

        // Path 4: Committed texture (`tex+0x44` bit 3).
        if (unsafe { read_u8(tex + 0x44) } & 8) != 0 {
            let heap_props: [u32; 5] = [1, 0, 0, 1, 1]; // `.rdata` 0x14615c090 + CreationNodeMask/VisibleNodeMask
            return call_committed(heap_props.as_ptr(), 8, d3d_desc.as_ptr(), init_state, clear_ptr);
        }

        // Path 5: Placed texture (allocate GPU memory if placement lacks one, remap window A->B, CreatePlacedResourceX).
        let mut alloc_info = [0u64; 2];
        let mut gpu_mem = if placement != 0 {
            unsafe { read_u64(placement + 0x10) }
        } else {
            0
        };
        unsafe { (self.title.tex_get_alloc_info)(alloc_info.as_mut_ptr() as u64, d3d_desc.as_ptr() as u64) };

        let mut contents_uploaded = false;
        if gpu_mem == 0 {
            if (bind & 0x40) != 0 && (unsafe { read_u8(tex + 0x45) } & 4) != 0 {
                gpu_mem = unsafe { (self.title.xmem_virtual_alloc)(0, alloc_info[0], 0x2000_3000, 0x283, 0x2004) };
            }
            if gpu_mem == 0 {
                let mf = unsafe { read_u8(tex + 0x10) };
                gpu_mem = unsafe {
                    (self.title.xmem_alloc_gpu_memory)(
                        ((mf >> 3) & 3) as u64,
                        (mf & 3) as u64,
                        alloc_info[0],
                        alloc_info[1],
                    )
                };
                if gpu_mem == 0 {
                    return 0;
                }
                if placement != 0 {
                    let init_data = unsafe { read_u64(placement) };
                    if init_data != 0 {
                        unsafe {
                            (self.title.tex_upload_init_data_thunk)(gpu_mem, init_data, desc_ptr, d3d_desc.as_ptr() as u64);
                        }
                        contents_uploaded = true;
                    }
                }
                unsafe { write_u8(tex + 0x10, read_u8(tex + 0x10) | 4) };
            }
        }

        let remapped = unsafe { self.remap_a_to_b(gpu_mem) };
        let rdev = unsafe { read_u64(self.at.placing_device) } as usize;
        let vtbl = unsafe { read_u64(rdev) } as usize;
        let create_placed: unsafe extern "win64" fn(
            *mut c_void,
            u64,
            *const u8,
            u32,
            *const u8,
            *const c_void,
            *mut u64,
        ) -> i32 = unsafe { std::mem::transmute(read_u64(vtbl + 0x428) as usize) };
        let hr = unsafe {
            create_placed(
                rdev as *mut c_void,
                remapped,
                d3d_desc.as_ptr(),
                init_state,
                clear_ptr,
                self.at.iid_resource as *const c_void,
                (tex + 0x20) as *mut u64,
            )
        };
        unsafe { (self.title.rdev_check_hresult_fatal)(hr) };
        if hr >= 0 {
            if contents_uploaded {
                unsafe { (self.bridge.texture_contents_created)(read_u64(tex + 0x20) as *mut c_void) };
            }
            return 1;
        }
        let mf_end = unsafe { read_u16(tex + 0x10) };
        if (mf_end & 4) != 0 {
            unsafe { (self.title.xmem_free_gpu_memory)((mf_end & 3) as u64, gpu_mem) };
        }
        0
    }

    /// Stamps `(0x1000_001d, frame_id)` across every subresource in expanded range `r`.
    unsafe fn stamp_subresource_range(entry: usize, ctx_slot: u32, frame_id: u32, r: [u16; 3]) {
        if r[1] < 0x20 {
            return;
        }
        let mip_start = (r[0] & 0xf) as usize;
        let slice_start = ((r[0] >> 5) & 0x7ff) as usize;
        let mip_count = (r[1] & 0xf) as usize;
        let slice_count = (r[1] >> 5) as usize;
        let mip_stride = (r[2] >> 12) as usize;
        let sub_count = unsafe { read_u16(entry + 0x80) } as usize;
        let base = entry + 0x84 + (ctx_slot as usize) * sub_count * 8;
        for s in slice_start..(slice_start + slice_count) {
            for m in mip_start..(mip_start + mip_count) {
                let slot = base + (s * mip_stride + m) * 8;
                unsafe {
                    write_u32(slot, 0x1000_001d);
                    write_u32(slot + 4, frame_id);
                }
            }
        }
    }

    /// Native body of `0x50a5eb0` (`gctx_clear_bound_targets`, 2808 B).
    pub unsafe fn run_gctx_clear_bound_targets(
        &self,
        ctx_addr: u64,
        mut rtv_mask: u32,
        clear_depth: u32,
        clear_stencil: u32,
    ) {
        let ctx = ctx_addr as usize;
        let rtv_count = unsafe { read_u32(ctx + 0x1268c) };
        let resident_count = unsafe { read_u16(self.at.pool_resident_count) };
        let trackers_base = unsafe { read_u64(self.at.pool_trackers) } as usize;

        let active_rtv_mask: u32 = if rtv_mask == 0 {
            0
        } else {
            for i in 0..(rtv_count as usize) {
                if ((rtv_mask >> (i & 31)) & 1) == 0 {
                    continue;
                }
                let view = unsafe { read_u64(ctx + 0x12640 + i * 8) } as usize;
                if view == 0 {
                    rtv_mask &= !(1u32 << (i & 31));
                    continue;
                }
                let tex = unsafe { read_u64(view + 0x08) } as usize;
                if tex == 0 {
                    continue;
                }
                let tidx = unsafe { read_u16(tex + 0x12) };
                if tidx.wrapping_sub(1) >= resident_count {
                    continue;
                }
                unsafe { write_u8(ctx + 0x121a4, 1) };
                let view_range = [
                    unsafe { read_u16(view + 0x18) },
                    unsafe { read_u16(view + 0x1a) },
                    unsafe { read_u16(view + 0x1c) },
                ];
                if unsafe { read_u8(ctx + 0x1220c) } != 1 {
                    continue;
                }
                let entry = unsafe { read_u64(trackers_base + (tidx as usize) * 8 - 8) } as usize;
                let frame_id = unsafe { read_u32(ctx + 0x12194) };
                let ctx_slot = unsafe { read_u32(ctx + 0x12190) };
                let sub_count = unsafe { read_u16(entry + 0x80) };

                if sub_count == 1 {
                    let tracked_frame = unsafe { read_u32(entry + 0x88 + (ctx_slot as usize) * 8) };
                    let all_range = [0xffffu16, 0xffff, 0xffff];
                    if tracked_frame == frame_id {
                        unsafe { (self.title.state_transition_tracked)(ctx_addr, 0, tex as u64, &all_range, 0x11d, 0) };
                    } else {
                        unsafe { (self.title.state_transition_first)(ctx_addr, 0, tex as u64, &all_range, 0x11d) };
                        let mut out_r = [0u16; 3];
                        let ctx_slot2 = unsafe { read_u32(ctx + 0x12190) };
                        let tidx2 = unsafe { read_u16(tex + 0x12) } as usize;
                        let entry2 = unsafe { read_u64(read_u64(self.at.pool_trackers) as usize + tidx2 * 8 - 8) } as usize;
                        unsafe {
                            (self.title.expand_subresource_range)(&all_range, &mut out_r, tex as u64);
                            Self::stamp_subresource_range(entry2, ctx_slot2, frame_id, out_r);
                        }
                    }
                } else {
                    let mut exp = [0u16; 3];
                    unsafe { (self.title.expand_subresource_range_alt)(&view_range, &mut exp, tex as u64) };
                    if exp[1] >= 0x20 {
                        let mip_start = (exp[0] & 0xf) as usize;
                        let slice_start = (exp[0] >> 5) as usize;
                        let mip_count = (exp[1] & 0xf) as usize;
                        let slice_count = (exp[1] >> 5) as usize;
                        let mip_stride = (exp[2] >> 12) as usize;
                        let slot_base = entry + 0x84 + (ctx_slot as usize) * (sub_count as usize) * 8;

                        let mut any_same = false;
                        let mut any_diff = false;
                        for s in slice_start..(slice_start + slice_count) {
                            for m in mip_start..(mip_start + mip_count) {
                                let tf = unsafe { read_u32(slot_base + (s * mip_stride + m) * 8 + 4) };
                                if tf == frame_id {
                                    any_same = true;
                                } else {
                                    any_diff = true;
                                }
                            }
                        }

                        if any_diff {
                            if any_same {
                                let w0_flag = exp[0] & 0x10;
                                let w1_single = (exp[1] & 0x10) | 0x21;
                                for s in slice_start..(slice_start + slice_count) {
                                    for m in mip_start..(mip_start + mip_count) {
                                        let tf = unsafe { read_u32(slot_base + (s * mip_stride + m) * 8 + 4) };
                                        if tf != frame_id {
                                            let single = [
                                                ((s as u16) << 5) | ((m as u16) & 0xf) | w0_flag,
                                                w1_single,
                                                exp[2],
                                            ];
                                            let mut out_r = [0u16; 3];
                                            unsafe { (self.title.state_transition_first)(ctx_addr, 0, tex as u64, &single, 0x11d) };
                                            let ctx_slot2 = unsafe { read_u32(ctx + 0x12190) };
                                            let tidx2 = unsafe { read_u16(tex + 0x12) } as usize;
                                            let entry2 = unsafe {
                                                read_u64(read_u64(self.at.pool_trackers) as usize + tidx2 * 8 - 8)
                                            } as usize;
                                            unsafe {
                                                (self.title.expand_subresource_range)(&single, &mut out_r, tex as u64);
                                                Self::stamp_subresource_range(entry2, ctx_slot2, frame_id, out_r);
                                            }
                                        }
                                    }
                                }
                            } else {
                                let mut out_r = [0u16; 3];
                                unsafe { (self.title.state_transition_first)(ctx_addr, 0, tex as u64, &view_range, 0x11d) };
                                let ctx_slot2 = unsafe { read_u32(ctx + 0x12190) };
                                let tidx2 = unsafe { read_u16(tex + 0x12) } as usize;
                                let entry2 = unsafe {
                                    read_u64(read_u64(self.at.pool_trackers) as usize + tidx2 * 8 - 8)
                                } as usize;
                                unsafe {
                                    (self.title.expand_subresource_range)(&view_range, &mut out_r, tex as u64);
                                    Self::stamp_subresource_range(entry2, ctx_slot2, frame_id, out_r);
                                }
                            }
                            if any_same {
                                let w2_hi = exp[2] & 0xf000;
                                for s in slice_start..(slice_start + slice_count) {
                                    for m in mip_start..(mip_start + mip_count) {
                                        let tf = unsafe { read_u32(slot_base + (s * mip_stride + m) * 8 + 4) };
                                        if tf == frame_id {
                                            let single = [((s as u16) << 5) | ((m as u16) & 0xf), 0x21, w2_hi];
                                            unsafe {
                                                (self.title.state_transition_tracked)(ctx_addr, 0, tex as u64, &single, 0x11d, 0);
                                            }
                                        }
                                    }
                                }
                            }
                        } else if any_same {
                            unsafe {
                                (self.title.state_transition_tracked)(ctx_addr, 0, tex as u64, &view_range, 0x11d, 0);
                            }
                        }
                    }
                }
            }
            // `bzhi ebp, ebp, rtv_count`
            if rtv_count >= 32 {
                rtv_mask
            } else if rtv_count == 0 {
                0
            } else {
                rtv_mask & ((1u32 << rtv_count) - 1)
            }
        };

        // ── Depth / Stencil gating & pre-clear transition ───────────────────
        let mut eff_depth = (clear_depth & 0xff) as u8;
        let mut eff_stencil = (clear_stencil & 0xff) as u8;
        let mut do_dsv = false;
        if (eff_depth | eff_stencil) == 1 {
            let dsv = unsafe { read_u64(ctx + 0x12680) } as usize;
            if dsv != 0 {
                let dsv_tex = unsafe { read_u64(dsv + 0x08) } as usize;
                let fmt = unsafe { read_u8(dsv_tex + 0x3f) };
                let has_stencil_fmt = fmt == 0x14 || fmt == 0x76;
                eff_stencil &= u8::from(has_stencil_fmt);
                if (eff_depth | eff_stencil) == 1 {
                    do_dsv = true;
                    let tidx = unsafe { read_u16(dsv_tex + 0x12) };
                    if tidx.wrapping_sub(1) < resident_count {
                        unsafe { write_u8(ctx + 0x121a4, 1) };
                        let dsv_range = [
                            unsafe { read_u16(dsv + 0x18) },
                            unsafe { read_u16(dsv + 0x1a) },
                            unsafe { read_u16(dsv + 0x1c) },
                        ];
                        unsafe { (self.title.state_transition_dsv)(ctx_addr, 0, dsv_tex as u64, &dsv_range, 0x11e) };
                    }
                }
            }
        }
        if !do_dsv {
            eff_depth = 0;
            eff_stencil = 0;
        }

        if active_rtv_mask == 0 && eff_depth == 0 && eff_stencil == 0 {
            return;
        }

        // ── Command list emission ───────────────────────────────────────────
        let mut list = unsafe { read_u64(ctx + 0x127c8) } as usize;
        let cmdbuf = (ctx + 0x12780) as u64;
        if list == 0 {
            unsafe { (self.title.gctx_cmdlist_begin)(cmdbuf) };
            list = unsafe { read_u64(ctx + 0x127c8) } as usize;
        }
        unsafe { (self.title.gctx_flush_barriers)(cmdbuf) };

        let has_dsv = u8::from(eff_depth != 0 || eff_stencil != 0);
        let batch_clear = (has_dsv as u32) + active_rtv_mask.count_ones() > 2;
        let list_vtbl = unsafe { read_u64(list) } as usize;
        let set_auto_barrier: unsafe extern "win64" fn(*mut c_void, u32, u32) =
            unsafe { std::mem::transmute(read_u64(list_vtbl + 0x328) as usize) };
        if batch_clear {
            unsafe { set_auto_barrier(list as *mut c_void, 2, 1) };
        }

        if rtv_count != 0 && active_rtv_mask != 0 {
            let clear_rtv: unsafe extern "win64" fn(*mut c_void, u64, *const c_void, u32, *const c_void) =
                unsafe { std::mem::transmute(read_u64(list_vtbl + 0x1a0) as usize) };
            let trackers = unsafe { read_u64(self.at.pool_trackers) } as usize;
            for i in 0..(rtv_count as usize) {
                if ((active_rtv_mask >> (i & 31)) & 1) == 0 {
                    continue;
                }
                let view = unsafe { read_u64(ctx + 0x12640 + i * 8) } as usize;
                let tex = unsafe { read_u64(view + 0x08) } as usize;
                let handle = unsafe { read_u64(view + 0x20) };
                let tidx = unsafe { read_u16(tex + 0x12) } as usize;
                let entry = unsafe { read_u64(trackers + tidx * 8 - 8) } as usize;
                let sub = unsafe { read_u16(entry + 0x80) } as usize;
                let color_ptr = (entry + 0x84 + sub * 0x60) as *const c_void;
                unsafe { clear_rtv(list as *mut c_void, handle, color_ptr, 0, std::ptr::null()) };
            }
        }

        if has_dsv != 0 {
            let clear_dsv: unsafe extern "win64" fn(*mut c_void, u64, u32, f32, u8, u32, *const c_void) =
                unsafe { std::mem::transmute(read_u64(list_vtbl + 0x198) as usize) };
            let dsv = unsafe { read_u64(ctx + 0x12680) } as usize;
            let tex = unsafe { read_u64(dsv + 0x08) } as usize;
            let handle = unsafe { read_u64(dsv + 0x20) };
            let trackers = unsafe { read_u64(self.at.pool_trackers) } as usize;
            let tidx = unsafe { read_u16(tex + 0x12) } as usize;
            let entry = unsafe { read_u64(trackers + tidx * 8 - 8) } as usize;
            let sub = unsafe { read_u16(entry + 0x80) } as usize;
            let val_addr = entry + 0x84 + sub * 0x60;
            let depth = unsafe { read_f32(val_addr) };
            let stencil = unsafe { read_u8(val_addr + 4) };
            let clear_flags = (eff_depth as u32) + (eff_stencil as u32) * 2;
            unsafe { clear_dsv(list as *mut c_void, handle, clear_flags, depth, stencil, 0, std::ptr::null()) };
        }

        if batch_clear {
            unsafe { set_auto_barrier(list as *mut c_void, 2, 0) };
        }

        // ── Post-clear state tracking ───────────────────────────────────────
        if rtv_count != 0 && active_rtv_mask != 0 {
            for i in 0..(rtv_count as usize) {
                if ((active_rtv_mask >> (i & 31)) & 1) == 0 {
                    continue;
                }
                let view = unsafe { read_u64(ctx + 0x12640 + i * 8) } as usize;
                let tex = unsafe { read_u64(view + 0x08) };
                let r = [
                    unsafe { read_u16(view + 0x18) },
                    unsafe { read_u16(view + 0x1a) },
                    unsafe { read_u16(view + 0x1c) },
                ];
                let slot = unsafe { read_u32(ctx + 0x12190) };
                let frame = unsafe { read_u32(ctx + 0x12194) };
                unsafe {
                    (self.title.record_post_clear_state)(slot, frame, tex, &r, 0x10e);
                    (self.title.commit_post_clear_state)(ctx_addr, tex, &r, 0x10e);
                }
            }
        }
        if has_dsv != 0 {
            let dsv = unsafe { read_u64(ctx + 0x12680) } as usize;
            let tex = unsafe { read_u64(dsv + 0x08) };
            let r = [
                unsafe { read_u16(dsv + 0x18) },
                unsafe { read_u16(dsv + 0x1a) },
                unsafe { read_u16(dsv + 0x1c) },
            ];
            let slot = unsafe { read_u32(ctx + 0x12190) };
            let frame = unsafe { read_u32(ctx + 0x12194) };
            unsafe {
                (self.title.record_post_clear_state)(slot, frame, tex, &r, 0x10f);
                (self.title.commit_post_clear_state)(ctx_addr, tex, &r, 0x10f);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Native ABI entry points (Win64 calling convention).
// ---------------------------------------------------------------------------

mod entry {
    use super::runtime;

    pub unsafe extern "win64" fn swapchain_hdr_rebuild_if_changed() {
        unsafe { runtime().run_swapchain_hdr_rebuild_if_changed() };
    }

    pub unsafe extern "win64" fn pso_create_compute_cached(pso_obj: u64) -> u64 {
        let tls = unsafe { crate::sync::current_title_tls_block() as usize };
        unsafe { runtime().run_pso_create_compute_cached(pso_obj, tls) }
    }

    pub unsafe extern "win64" fn root_sig_create_from_dxbc_cached(node_mask: u32, dxbc: u64, out_rs: u64) -> i32 {
        unsafe { runtime().run_root_sig_create_from_dxbc_cached(node_mask, dxbc, out_rs) }
    }

    pub unsafe extern "win64" fn tex_get_plane_layout_cached(out: u64, desc: u64, bind: u32, swizzle: u32, plane: u32) {
        unsafe { runtime().run_tex_get_plane_layout_cached(out, desc, bind, swizzle, plane) };
    }

    pub unsafe extern "win64" fn rtas_prepare_prebuild_inputs(req: u64) -> u64 {
        unsafe { runtime().run_rtas_prepare_prebuild_inputs(req) }
    }

    pub unsafe extern "win64" fn tex_create_d3d_resource(tex: u64, placement: u64) -> u64 {
        unsafe { runtime().run_tex_create_d3d_resource(tex, placement) }
    }

    pub unsafe extern "win64" fn gctx_clear_bound_targets(ctx: u64, rtv_mask: u32, clear_depth: u32, clear_stencil: u32) {
        unsafe { runtime().run_gctx_clear_bound_targets(ctx, rtv_mask, clear_depth, clear_stencil) };
    }
}

// ---------------------------------------------------------------------------
// Live `=check` wrappers & per-entry tallies.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CheckStats {
    pub calls: u64,
    pub matched: u64,
    pub mismatched: u64,
    pub unverified: u64,
}

struct AtomicCheckStats {
    calls: AtomicU64,
    matched: AtomicU64,
    mismatched: AtomicU64,
    unverified: AtomicU64,
}

impl AtomicCheckStats {
    const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            matched: AtomicU64::new(0),
            mismatched: AtomicU64::new(0),
            unverified: AtomicU64::new(0),
        }
    }
    fn snapshot(&self) -> CheckStats {
        CheckStats {
            calls: self.calls.load(Ordering::Relaxed),
            matched: self.matched.load(Ordering::Relaxed),
            mismatched: self.mismatched.load(Ordering::Relaxed),
            unverified: self.unverified.load(Ordering::Relaxed),
        }
    }
    fn record(&self, ok: Option<bool>) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        match ok {
            Some(true) => {
                self.matched.fetch_add(1, Ordering::Relaxed);
            }
            Some(false) => {
                self.mismatched.fetch_add(1, Ordering::Relaxed);
            }
            None => {
                self.unverified.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

const XG_LAYOUT_BYTES: usize = 0x1b40;

#[repr(C, align(8))]
struct XgLayoutScratch([u8; XG_LAYOUT_BYTES]);

#[inline(always)]
fn xg_layout_scratch() -> XgLayoutScratch {
    XgLayoutScratch([0u8; XG_LAYOUT_BYTES])
}

const ENTRY_COUNT: usize = 7;
static CHECK_AT: OnceLock<Addresses> = OnceLock::new();
static CHECK_ORIG: [AtomicUsize; ENTRY_COUNT] = [const { AtomicUsize::new(0) }; ENTRY_COUNT];
static CHECK_STATS: [AtomicCheckStats; ENTRY_COUNT] = [const { AtomicCheckStats::new() }; ENTRY_COUNT];

pub fn check_stats(kind: Step5B6Kind) -> CheckStats {
    CHECK_STATS[kind as usize].snapshot()
}

/// Logs one line per Batch 6 `check` wrapper that ran; logs nothing when none ran.
pub fn log_check_summary() {
    for target in &NATIVE_TARGETS {
        let seen = check_stats(target.kind);
        if seen.calls != 0 {
            tracing::info!(
                site = target.baked.export,
                rva = format_args!("{:#x}", target.baked.rva),
                calls = seen.calls,
                matched = seen.matched,
                mismatched = seen.mismatched,
                unverified = seen.unverified,
                "sga step 5 b6 check summary"
            );
        }
    }
}

mod check {
    use super::{CHECK_AT, CHECK_ORIG, CHECK_STATS, Step5B6Kind, read_u8, read_u32, read_u64};
    use std::sync::atomic::Ordering;

    pub unsafe extern "win64" fn swapchain_hdr_rebuild_if_changed() {
        let orig = CHECK_ORIG[Step5B6Kind::SwapchainHdrRebuildIfChanged as usize].load(Ordering::Acquire);
        let f: unsafe extern "win64" fn() = unsafe { std::mem::transmute(orig) };
        unsafe { f() };
        let ok = CHECK_AT.get().map(|at| {
            let hdr = unsafe { read_u8(at.swapchain_hdr_flag) };
            let arr_b = unsafe { read_u64(at.swapchain_ui_arrays_b) } as usize;
            arr_b != 0 && u8::from(unsafe { read_u64(arr_b) } != 0) == hdr
        });
        CHECK_STATS[Step5B6Kind::SwapchainHdrRebuildIfChanged as usize].record(ok);
    }

    pub unsafe extern "win64" fn pso_create_compute_cached(pso_obj: u64) -> u64 {
        let orig = CHECK_ORIG[Step5B6Kind::PsoCreateComputeCached as usize].load(Ordering::Acquire);
        let f: unsafe extern "win64" fn(u64) -> u64 = unsafe { std::mem::transmute(orig) };
        let ret = unsafe { f(pso_obj) };
        let ok = if pso_obj != 0 {
            let pso_ptr = unsafe { read_u64(pso_obj as usize + 0x120) };
            Some(((ret & 0xff) != 0) == (pso_ptr != 0))
        } else {
            None
        };
        CHECK_STATS[Step5B6Kind::PsoCreateComputeCached as usize].record(ok);
        ret
    }

    pub unsafe extern "win64" fn root_sig_create_from_dxbc_cached(node_mask: u32, dxbc: u64, out_rs: u64) -> i32 {
        let orig = CHECK_ORIG[Step5B6Kind::RootSigCreateFromDxbcCached as usize].load(Ordering::Acquire);
        let f: unsafe extern "win64" fn(u32, u64, u64) -> i32 = unsafe { std::mem::transmute(orig) };
        let hr = unsafe { f(node_mask, dxbc, out_rs) };
        let ok = if dxbc != 0 && out_rs != 0 {
            let magic = unsafe { read_u32(dxbc as usize) };
            if magic != 0x4342_5844 {
                Some(hr == (0x8000_4002_u32 as i32))
            } else if hr >= 0 {
                Some(unsafe { read_u64(out_rs as usize) } != 0)
            } else {
                Some(true)
            }
        } else {
            None
        };
        CHECK_STATS[Step5B6Kind::RootSigCreateFromDxbcCached as usize].record(ok);
        hr
    }

    pub unsafe extern "win64" fn tex_get_plane_layout_cached(out: u64, desc: u64, bind: u32, swizzle: u32, plane: u32) {
        let orig = CHECK_ORIG[Step5B6Kind::TexGetPlaneLayoutCached as usize].load(Ordering::Acquire);
        let f: unsafe extern "win64" fn(u64, u64, u32, u32, u32) = unsafe { std::mem::transmute(orig) };
        unsafe { f(out, desc, bind, swizzle, plane) };
        let ok = CHECK_AT.get().map(|at| unsafe { read_u64(at.plane_cache_size) } > 0);
        CHECK_STATS[Step5B6Kind::TexGetPlaneLayoutCached as usize].record(ok);
    }

    pub unsafe extern "win64" fn rtas_prepare_prebuild_inputs(req: u64) -> u64 {
        let orig = CHECK_ORIG[Step5B6Kind::RtasPreparePrebuildInputs as usize].load(Ordering::Acquire);
        let f: unsafe extern "win64" fn(u64) -> u64 = unsafe { std::mem::transmute(orig) };
        let out = unsafe { f(req) };
        let ok = if req != 0 && out != 0 {
            let is_tlas = ((unsafe { read_u32(req as usize + 0x10) } >> 28) & 1) != 0;
            let inputs_type = unsafe { read_u32(out as usize + 0x28) };
            Some(inputs_type == u32::from(!is_tlas))
        } else {
            None
        };
        CHECK_STATS[Step5B6Kind::RtasPreparePrebuildInputs as usize].record(ok);
        out
    }

    pub unsafe extern "win64" fn tex_create_d3d_resource(tex: u64, placement: u64) -> u64 {
        let orig = CHECK_ORIG[Step5B6Kind::TexCreateD3dResource as usize].load(Ordering::Acquire);
        let f: unsafe extern "win64" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(orig) };
        let ret = unsafe { f(tex, placement) };
        let ok = if tex != 0 {
            let res = unsafe { read_u64(tex as usize + 0x20) };
            let mem = unsafe { read_u64(tex as usize + 0x18) };
            Some(if (ret & 0xff) != 0 { res != 0 || mem != 0 } else { true })
        } else {
            None
        };
        CHECK_STATS[Step5B6Kind::TexCreateD3dResource as usize].record(ok);
        ret
    }

    pub unsafe extern "win64" fn gctx_clear_bound_targets(ctx: u64, rtv_mask: u32, clear_depth: u32, clear_stencil: u32) {
        let orig = CHECK_ORIG[Step5B6Kind::GctxClearBoundTargets as usize].load(Ordering::Acquire);
        let f: unsafe extern "win64" fn(u64, u32, u32, u32) = unsafe { std::mem::transmute(orig) };
        unsafe { f(ctx, rtv_mask, clear_depth, clear_stencil) };
        let ok = if ctx != 0 {
            let rtv_count = unsafe { read_u32(ctx as usize + 0x1268c) };
            Some(rtv_count <= 32)
        } else {
            None
        };
        CHECK_STATS[Step5B6Kind::GctxClearBoundTargets as usize].record(ok);
    }
}

// ---------------------------------------------------------------------------
// Target registry, host/recomp skip audit table, and install entry points.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum Step5B6Kind {
    SwapchainHdrRebuildIfChanged = 0,
    PsoCreateComputeCached = 1,
    RootSigCreateFromDxbcCached = 2,
    TexGetPlaneLayoutCached = 3,
    RtasPreparePrebuildInputs = 4,
    TexCreateD3dResource = 5,
    GctxClearBoundTargets = 6,
}

impl Step5B6Kind {
    pub const fn needs_title_tls(self) -> bool {
        matches!(self, Self::PsoCreateComputeCached)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step5B6Target {
    pub baked: Baked,
    pub kind: Step5B6Kind,
}

pub static NATIVE_TARGETS: [Step5B6Target; ENTRY_COUNT] = [
    Step5B6Target {
        baked: Baked {
            rva: title_rva::SWAPCHAIN_HDR_REBUILD_IF_CHANGED,
            export: "nvi_sga_swapchain_hdr_rebuild_if_changed_248d810",
            prologue: prologue("56574883ec28e8d54ca203488b0596614b08488338000f95"),
        },
        kind: Step5B6Kind::SwapchainHdrRebuildIfChanged,
    },
    Step5B6Target {
        baked: Baked {
            rva: title_rva::PSO_CREATE_COMPUTE_CACHED,
            export: "nvi_sga_pso_create_compute_cached_247fd30",
            prologue: prologue("41574156565753b880200300e8ff731c034829c4c5f857c0"),
        },
        kind: Step5B6Kind::PsoCreateComputeCached,
    },
    Step5B6Target {
        baked: Baked {
            rva: title_rva::ROOT_SIG_CREATE_FROM_DXBC_CACHED,
            export: "nvi_sga_root_sig_create_from_dxbc_cached_fa09f0",
            prologue: prologue("4157415641554154565755534883ec38813a44584243b802"),
        },
        kind: Step5B6Kind::RootSigCreateFromDxbcCached,
    },
    Step5B6Target {
        baked: Baked {
            rva: title_rva::TEX_GET_PLANE_LAYOUT_CACHED,
            export: "nvi_sga_tex_get_plane_layout_cached_5121980",
            prologue: prologue("41574156415456575553b8a01b0000e8ac5752004829c444"),
        },
        kind: Step5B6Kind::TexGetPlaneLayoutCached,
    },
    Step5B6Target {
        baked: Baked {
            rva: title_rva::RTAS_PREPARE_PREBUILD_INPUTS,
            export: "nvi_sga_rtas_prepare_prebuild_inputs_75480",
            prologue: prologue("4157415641554154565755534881ecb80000004889ce8b49"),
        },
        kind: Step5B6Kind::RtasPreparePrebuildInputs,
    },
    Step5B6Target {
        baked: Baked {
            rva: title_rva::TEX_CREATE_D3D_RESOURCE,
            export: "nvi_sga_tex_create_d3d_resource_193de10",
            prologue: prologue("415741564154565755534881ece00000000fb7690e4889d7"),
        },
        kind: Step5B6Kind::TexCreateD3dResource,
    },
    Step5B6Target {
        baked: Baked {
            rva: title_rva::GCTX_CLEAR_BOUND_TARGETS,
            export: "nvi_sga_gctx_clear_bound_targets_50a5eb0",
            prologue: prologue("4157415641554154565755534881ecf8000000448ba98c26"),
        },
        kind: Step5B6Kind::GctxClearBoundTargets,
    },
];

/// Complete audit list of the 15 Batch 6 RVAs skipped because they are already owned at boot
/// by host detours in `apps/larp/src/` (10) or already natively recompiled in `larp-recomp` (5).
pub static HOST_SKIPPED: [Deferred; 15] = [
    Deferred {
        rva: 0x4f8_0240,
        name: "gctx_set_root_srv",
        size: 124,
        prologue: prologue("5657534883ec20488b81007a040048c781007a0400000000"),
        d3d12: "SetGraphicsRootShaderResourceView",
        why: "host-detoured at boot by apps/larp/src/pieces.rs::graphics_root_view",
    },
    Deferred {
        rva: 0x4d9_f3e0,
        name: "vic_ConstantRingAllocGraphics",
        size: 30,
        prologue: prologue("564883ec20e8160000004889c14889c6e82b0000004889f0"),
        d3d12: "ring_alloc_gfx",
        why: "already natively recompiled in crates/larp-recomp/src/ring.rs::RING_ALLOC_GFX_RVA",
    },
    Deferred {
        rva: 0x4ec_c8f0,
        name: "tex_get_gpu_address",
        size: 72,
        prologue: prologue("4883ec284889c8488b49204885c97530488b4018488b0db5"),
        d3d12: "GetGPUVirtualAddress",
        why: "host-detoured at boot by apps/larp/src/mips.rs::gpu_address",
    },
    Deferred {
        rva: 0x4e3_2420,
        name: "vic_ConstantRingAllocCompute",
        size: 30,
        prologue: prologue("564883ec20e8160000004889c14889c6e8ebcff6ff4889f0"),
        d3d12: "ring_alloc_cmp",
        why: "already natively recompiled in crates/larp-recomp/src/ring.rs::RING_ALLOC_CMP_RVA",
    },
    Deferred {
        rva: 0x501_f530,
        name: "desc_write_texture_srv",
        size: 976,
        prologue: prologue("4156565755534881ecc00000004c8db424800000004889ce"),
        d3d12: "CreateShaderResourceView",
        why: "host-detoured at boot by apps/larp/src/mips.rs::write_view",
    },
    Deferred {
        rva: 0x010_86b0,
        name: "xmem_free_gpu_memory",
        size: 61,
        prologue: prologue("56534883ec2889cb4889d14889d6e8bda7360284c0740748"),
        d3d12: "xmem_free",
        why: "already natively recompiled in crates/larp-recomp/src/mem.rs::FREE_HEAP0OR2_RVA",
    },
    Deferred {
        rva: 0x4fa_fdb0,
        name: "gbuf_release",
        size: 90,
        prologue: prologue("564883ec40488b41204889ce4889442420f6410e04753d31"),
        d3d12: "IUnknown::Release",
        why: "host-detoured at boot by apps/larp/src/hooks.rs::wcheap::buffer_release",
    },
    Deferred {
        rva: 0x247_4690,
        name: "xmem_alloc_gpu_memory",
        size: 61,
        prologue: prologue("4d85c0742df6c10174184983c07fb8800000004983e08049"),
        d3d12: "xmem_alloc",
        why: "already natively recompiled in crates/larp-recomp/src/mem.rs::ALLOC_HEAP0OR2_RVA",
    },
    Deferred {
        rva: 0x4fb_0580,
        name: "desc_view_pool_free",
        size: 88,
        prologue: prologue("4889c8482b055e6f63024c8b054f6f630231d249b9000000"),
        d3d12: "view_pool_free",
        why: "host-detoured at boot by apps/larp/src/hooks.rs::view_pool_free",
    },
    Deferred {
        rva: 0x249_59d0,
        name: "gbuf_ring_fill",
        size: 239,
        prologue: prologue("4157415641545657534883ec2889511883e20241be030000"),
        d3d12: "wcheap_ring_fill",
        why: "host-detoured at boot by apps/larp/src/hooks.rs::wcheap::ring_fill",
    },
    Deferred {
        rva: 0x4d9_d9a0,
        name: "vic_ConstantRingBumpAllocFast",
        size: 69,
        prologue: prologue("4c8b91900000004c8b1d0a18840289d0448b899800000041"),
        d3d12: "ring_bump_fast",
        why: "already natively recompiled in crates/larp-recomp/src/ring.rs::RING_BUMP_FAST_RVA",
    },
    Deferred {
        rva: 0x267_84b0,
        name: "frameheap_flip",
        size: 300,
        prologue: prologue("0fb6054d5e130531d2488d0d105d1305ffc0f735b85d1305"),
        d3d12: "heap_events_flip",
        why: "host-detoured at boot by apps/larp/src/heap_events.rs::flip",
    },
    Deferred {
        rva: 0x003_1e30,
        name: "vic_AllocLcmBump",
        size: 684,
        prologue: prologue("4157415641554154565755534883ec3889d54489c0488d15"),
        d3d12: "frameheap_alloc",
        why: "host-detoured by apps/larp/src/hooks.rs::spin_fixes and owned by crates/larp-recomp/src/alloc.rs::ALLOC_LCM_BUMP_RVA",
    },
    Deferred {
        rva: 0x532_f140,
        name: "tex_bink_writeback_frame_planes",
        size: 393,
        prologue: prologue("5657534883ec2080b998010000000f85f50000008a81c401"),
        d3d12: "clwb_video_planes",
        why: "host-detoured by apps/larp/src/hooks.rs::video_planes and owned by crates/larp-recomp/src/alloc.rs::FLUSH_VIDEO_PLANES_CLWB_RVA",
    },
    Deferred {
        rva: 0x4fb_0ad0,
        name: "fence_wait",
        size: 948,
        prologue: prologue("4157415641554154565755534883ec58488b014489cb4d89"),
        d3d12: "mwaitx_fence_wait",
        why: "host-detoured at boot by apps/larp/src/hooks.rs::fence_wait_detour (replaces mwaitx spin)",
    },
];

/// Zero Batch 6 functions are deferred — every unhooked remaining `sga_cutlist.json` entry is implemented.
pub static DEFERRED: [Deferred; 0] = [];

pub fn entries() -> &'static [Step5B6Target] {
    &NATIVE_TARGETS
}

pub fn host_skipped() -> &'static [Deferred] {
    &HOST_SKIPPED
}

pub fn deferred() -> &'static [Deferred] {
    &DEFERRED
}

pub fn native_target(rva: usize) -> Option<&'static Step5B6Target> {
    NATIVE_TARGETS.iter().find(|t| t.baked.rva == rva)
}

pub fn is_tls_independent_rva(rva: usize) -> bool {
    native_target(rva).is_some_and(|t| !t.kind.needs_title_tls())
}

pub fn native_entry(rva: usize) -> Option<usize> {
    let target = native_target(rva)?;
    Some(match target.kind {
        Step5B6Kind::SwapchainHdrRebuildIfChanged => entry::swapchain_hdr_rebuild_if_changed as *const () as usize,
        Step5B6Kind::PsoCreateComputeCached => entry::pso_create_compute_cached as *const () as usize,
        Step5B6Kind::RootSigCreateFromDxbcCached => entry::root_sig_create_from_dxbc_cached as *const () as usize,
        Step5B6Kind::TexGetPlaneLayoutCached => entry::tex_get_plane_layout_cached as *const () as usize,
        Step5B6Kind::RtasPreparePrebuildInputs => entry::rtas_prepare_prebuild_inputs as *const () as usize,
        Step5B6Kind::TexCreateD3dResource => entry::tex_create_d3d_resource as *const () as usize,
        Step5B6Kind::GctxClearBoundTargets => entry::gctx_clear_bound_targets as *const () as usize,
    })
}

pub fn check_entry(rva: usize) -> Option<usize> {
    let target = native_target(rva)?;
    Some(match target.kind {
        Step5B6Kind::SwapchainHdrRebuildIfChanged => check::swapchain_hdr_rebuild_if_changed as *const () as usize,
        Step5B6Kind::PsoCreateComputeCached => check::pso_create_compute_cached as *const () as usize,
        Step5B6Kind::RootSigCreateFromDxbcCached => check::root_sig_create_from_dxbc_cached as *const () as usize,
        Step5B6Kind::TexGetPlaneLayoutCached => check::tex_get_plane_layout_cached as *const () as usize,
        Step5B6Kind::RtasPreparePrebuildInputs => check::rtas_prepare_prebuild_inputs as *const () as usize,
        Step5B6Kind::TexCreateD3dResource => check::tex_create_d3d_resource as *const () as usize,
        Step5B6Kind::GctxClearBoundTargets => check::gctx_clear_bound_targets as *const () as usize,
    })
}

/// Returns `true` if `apps/larp/src/hud_virtual.rs` patched the `cmp` at `0x248d810 + 0x19`
/// (`0x248d829`) for experimental virtual ultrawide HUD.
///
/// # Safety
/// `[base, base + size)` must be readable.
pub unsafe fn hud_virtual_patched(base: usize, size: usize) -> bool {
    let off = title_rva::SWAPCHAIN_HDR_REBUILD_IF_CHANGED + HUD_VIRTUAL_COMPARE_OFFSET;
    if off + HUD_VIRTUAL_COMPARE_RETAIL.len() > size {
        return false;
    }
    let slice = unsafe { std::slice::from_raw_parts((base + off) as *const u8, HUD_VIRTUAL_COMPARE_RETAIL.len()) };
    slice != HUD_VIRTUAL_COMPARE_RETAIL
}

/// Applies `LARP_SGA_STEP5=off|check|native` from the environment for Batch 6.
///
/// # Safety
/// The mapped title image of `size` bytes at `base` must be live and idle.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize, bridge: Option<Step5B6Bridge>) -> Report {
    unsafe { apply(mode_from_env(), base, size, bridge) }
}

#[cfg(windows)]
pub(crate) unsafe fn init_baked_state(base: usize, bridge: Step5B6Bridge) -> Result<(), &'static str> {
    let runtime = Step5B6Runtime {
        title: unsafe { Step5B6Title::from_image(base) },
        bridge,
        at: Addresses::from_image(base),
    };
    set_runtime(runtime).map_err(|_| "SGA Step 5 B6 runtime already initialized")
}

/// `Off` touches nothing. `Check` verifies all 7 prologues (fail-closed) and installs
/// live-check wrappers. `Native` verifies all 7 prologues (fail-closed) and installs
/// tail-jump detours onto [`Step5B6Runtime`], refusing `0x248d810` if `hud_virtual`
/// patched `+0x19` and refusing `0x247fd30` if title TLS is unavailable.
///
/// # Safety
/// The title image of `size` bytes must be mapped at `base` with no title thread running yet.
#[cfg(windows)]
pub unsafe fn apply(mode: SgaStep4Mode, base: usize, size: usize, bridge: Option<Step5B6Bridge>) -> Report {
    use super::{FunctionTarget, RecompStatus};

    let mut report = Report { mode, ..Report::default() };
    if mode == SgaStep4Mode::Off {
        return report;
    }
    let function = |target: &'static Step5B6Target, replacement| FunctionTarget {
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
                    "sga step 5 b6: prologue differs"
                );
            }
        }
    }
    if report.mismatched != 0 {
        tracing::warn!(
            mismatched = report.mismatched,
            ?mode,
            "sga step 5 b6: refused, an entry prologue does not match scarlett.exe"
        );
        return report;
    }
    let hud_patched = unsafe { hud_virtual_patched(base, size) };
    if mode.installs_checks() {
        let _ = CHECK_AT.set(Addresses::from_image(base));
        for target in &NATIVE_TARGETS {
            if target.kind == Step5B6Kind::SwapchainHdrRebuildIfChanged && hud_patched {
                report.refused += 1;
                tracing::info!("sga step 5 b6: skipping 0x248d810 check wrapper (hud_virtual stub active)");
                continue;
            }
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
                        "sga step 5 b6: check wrapper refused"
                    );
                }
            }
        }
        return report;
    }

    let Some(bridge) = bridge else {
        tracing::warn!("sga step 5 b6: native refused, no host bridge");
        return report;
    };
    let Some(mut pool) = super::DetourPool::new(base) else {
        tracing::warn!("sga step 5 b6: native refused, no stub memory near the image");
        return report;
    };
    if unsafe { init_baked_state(base, bridge) }.is_err() {
        tracing::warn!("sga step 5 b6: native refused, already applied");
        return report;
    }
    for target in &NATIVE_TARGETS {
        if target.kind == Step5B6Kind::SwapchainHdrRebuildIfChanged && hud_patched {
            report.refused += 1;
            tracing::info!("sga step 5 b6: skipping 0x248d810 native detour (hud_virtual stub active)");
            continue;
        }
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
                    "sga step 5 b6: native detour refused"
                );
            }
        }
    }
    report
}

// ---------------------------------------------------------------------------
// Comprehensive unit & falsification tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    thread_local! {
        static LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
        static MOCK_I32: RefCell<i32> = const { RefCell::new(0) };
        static MOCK_U64: RefCell<u64> = const { RefCell::new(0) };
        static MOCK_U8: RefCell<u8> = const { RefCell::new(1) };
        static MOCK_U32: RefCell<u32> = const { RefCell::new(0) };
        static MOCK_PTR: RefCell<usize> = const { RefCell::new(0) };
        static HEAP_ALLOCS: RefCell<Vec<Vec<u8>>> = const { RefCell::new(Vec::new()) };
    }

    fn push(s: impl Into<String>) {
        LOG.with(|l| l.borrow_mut().push(s.into()));
    }
    fn take_log() -> Vec<String> {
        LOG.with(|l| std::mem::take(&mut *l.borrow_mut()))
    }
    fn aligned_block(bytes: usize) -> usize {
        let v = vec![0u8; bytes + 64];
        let p = (v.as_ptr() as usize + 63) & !63;
        HEAP_ALLOCS.with(|h| h.borrow_mut().push(v));
        p
    }

    unsafe extern "win64" fn mock_pre_check() { push("pre_check"); }
    unsafe extern "win64" fn mock_check_hr(hr: i32) { push(format!("check_hr:{hr:#x}")); }
    unsafe extern "win64" fn mock_get_mgr() -> u64 { push("get_mgr"); 0x1111_2222 }
    unsafe extern "win64" fn mock_hook_begin(mgr: u64, tag: u64, z: u64) { push(format!("hook_begin:{mgr:#x}:{tag:#x}:{z}")); }
    unsafe extern "win64" fn mock_rel_view(v: u64) { push(format!("rel_view:{v:#x}")); }
    unsafe extern "win64" fn mock_rel_res(r: u64) { push(format!("rel_res:{r:#x}")); }
    unsafe extern "win64" fn mock_hook_end(mgr: u64, tag: u64) { push(format!("hook_end:{mgr:#x}:{tag:#x}")); }
    unsafe extern "win64" fn mock_recreate() { push("recreate_targets"); }

    unsafe extern "win64" fn mock_init_tls() { push("init_tls"); }
    unsafe extern "win64" fn mock_pso_build(cs: u64, pso: u64, _tmp: u64, z: u64) {
        push(format!("pso_build:{pso:#x}:{z}"));
        unsafe {
            write_u64(cs as usize, 0xabcd_0001);
            write_u64(cs as usize + 8, 0x1234);
        }
    }
    unsafe extern "win64" fn mock_pso_cache_find(cache: u64, key: u64, root_sig: u64) -> u64 {
        push(format!("pso_cache:{cache:#x}:{key:#x}:{root_sig:#x}"));
        MOCK_U64.with(|v| *v.borrow())
    }
    unsafe extern "win64" fn mock_pso_rel_rs(rs: u64) { push(format!("pso_rel_rs:{rs:#x}")); }
    unsafe extern "win64" fn mock_pso_finalize(pso: u64) { push(format!("pso_finalize:{pso:#x}")); }
    unsafe extern "win64" fn mock_tls_alloc(a: u64, b: u64) -> u64 { push(format!("tls_alloc:{a}:{b}")); 0x9999 }
    unsafe extern "win64" fn mock_tls_free(a: u64, node: u64) { push(format!("tls_free:{a:#x}:{node:#x}")); }

    unsafe extern "win64" fn mock_cs_lock(l: u64) { push(format!("lock:{l:#x}")); }
    unsafe extern "win64" fn mock_cs_unlock(l: u64) { push(format!("unlock:{l:#x}")); }
    unsafe extern "win64" fn mock_rs_unpack(s: u64, e: u64, out_blob: *mut u64) -> i32 {
        let len = e.saturating_sub(s);
        push(format!("rs_unpack:len={len}"));
        let hr = MOCK_I32.with(|v| *v.borrow());
        if hr >= 0 {
            unsafe { *out_blob = MOCK_PTR.with(|p| *p.borrow()) as u64 };
        }
        hr
    }
    unsafe extern "win64" fn mock_xmem_new16(sz: u64) -> u64 {
        aligned_block(sz as usize) as u64
    }
    unsafe extern "win64" fn mock_xlength_error() { push("xlength_error"); }
    unsafe extern "win64" fn mock_hash_bytes(desc: u64, len: u64, seed: u32) -> u64 {
        push(format!("hash:len={len}:seed={seed:#x}"));
        let b0 = unsafe { read_u32(desc as usize) } as u64;
        (b0 << 32) | (seed as u64)
    }
    unsafe extern "win64" fn mock_tex_desc_to_d3d(out: u64, _desc: u64, bind: u32, flag: u8) {
        push(format!("tex_to_d3d:{bind:#x}:{flag}"));
        unsafe { write_u32(out as usize, bind) };
    }
    unsafe extern "win64" fn mock_xg_create(_desc: u64, out_comp: *mut u64) -> i32 {
        let hr = MOCK_I32.with(|v| *v.borrow());
        push(format!("xg_create:{hr:#x}"));
        if hr >= 0 {
            unsafe { *out_comp = MOCK_PTR.with(|p| *p.borrow()) as u64 };
        }
        hr
    }

    unsafe extern "win64" fn mock_aligned_alloc(align: u64, sz: u64) -> u64 {
        push(format!("aligned_alloc:{align}:{sz}"));
        aligned_block(sz as usize) as u64
    }
    unsafe extern "win64" fn mock_compact_meta(pool: u64, kind: u8, align: u32, _desc: u64) -> u64 {
        push(format!("compact_meta:{pool:#x}:{kind}:{align:#x}"));
        0x5555_0000
    }
    unsafe extern "win64" fn mock_write_xform(dst: u64, src: u64) {
        push(format!("xform:{src:#x}"));
        unsafe { write_u32(dst as usize, 0x3f80_0000) };
    }
    unsafe extern "win64" fn mock_encode_inst_flags(flags: u32) -> u8 {
        (flags & 0x1f) as u8 | 0x40
    }
    unsafe extern "win64" fn mock_ring_lock(ring: u64, lock_desc: u64) -> u8 {
        push(format!("ring_lock:{ring:#x}"));
        let ok = MOCK_U8.with(|v| *v.borrow());
        if ok != 0 {
            unsafe { write_u64(lock_desc as usize, MOCK_PTR.with(|p| *p.borrow()) as u64) };
        }
        ok
    }
    unsafe extern "win64" fn mock_tex_unlock(_d: u64) { push("tex_unlock"); }
    unsafe extern "win64" fn mock_ring_slot(_r: u64) -> u32 { MOCK_U32.with(|v| *v.borrow()) }

    unsafe extern "win64" fn mock_tex_ext_state(_tex: u64, st: u16) { push(format!("tex_ext:{st:#x}")); }
    unsafe extern "win64" fn mock_tex_staging_bytes(_d: u64) -> u32 { 0x4000 }
    unsafe extern "win64" fn mock_tex_reserved(_out: u64, _d: u64, bind: u32, flag: u8) { push(format!("tex_resv:{bind:#x}:{flag}")); }
    unsafe extern "win64" fn mock_tex_alloc_info(out: u64, _d: u64) {
        unsafe {
            write_u64(out as usize, 0x1_0000);
            write_u64(out as usize + 8, 0x1000);
        }
    }
    unsafe extern "win64" fn mock_tex_alias(_out: u64, _d: u64, bind: u32, flag: u8) { push(format!("tex_alias:{bind:#x}:{flag}")); }
    unsafe extern "win64" fn mock_xmem_alloc_gpu(hi: u64, lo: u64, sz: u64, al: u64) -> u64 {
        push(format!("gpu_alloc:{hi}:{lo}:{sz:#x}:{al:#x}"));
        MOCK_U64.with(|v| *v.borrow())
    }
    unsafe extern "win64" fn mock_xmem_free_gpu(lo: u64, ptr: u64) { push(format!("gpu_free:{lo}:{ptr:#x}")); }
    unsafe extern "win64" fn mock_tex_upload(dst: u64, src: u64, _d: u64, _dd: u64) { push(format!("tex_upload:{dst:#x}:{src:#x}")); }
    unsafe extern "win64" fn mock_tex_full(_out: u64, _d: u64, extra: u32, bind: u32, f0: u8) {
        push(format!("tex_full:{extra}:{bind:#x}:{f0}"));
    }
    unsafe extern "win64" fn mock_tex_init_state(bind: u32, extra: u32) -> u32 {
        push(format!("init_state:{bind:#x}:{extra}"));
        0x20
    }
    unsafe extern "win64" fn mock_xmem_valloc(_a: u64, sz: u64, ty: u32, prot: u32, ex: u32) -> u64 {
        push(format!("xmem_valloc:{sz:#x}:{ty:#x}:{prot:#x}:{ex:#x}"));
        0
    }

    unsafe extern "win64" fn mock_cmdlist_begin(cb: u64) {
        push("cmdlist_begin");
        let list = MOCK_PTR.with(|p| *p.borrow()) as u64;
        unsafe { write_u64(cb as usize + 0x48, list) };
    }
    unsafe extern "win64" fn mock_flush_barriers(_cb: u64) { push("flush_barriers"); }
    unsafe extern "win64" fn mock_st_tracked(_c: u64, _z: u32, tex: u64, r: *const [u16; 3], st: u16, _f: u8) {
        let r = unsafe { *r };
        push(format!("st_tracked:{tex:#x}:{:#x},{:#x},{:#x}:{st:#x}", r[0], r[1], r[2]));
    }
    unsafe extern "win64" fn mock_st_first(_c: u64, _z: u32, tex: u64, r: *const [u16; 3], st: u16) {
        let r = unsafe { *r };
        push(format!("st_first:{tex:#x}:{:#x},{:#x},{:#x}:{st:#x}", r[0], r[1], r[2]));
    }
    unsafe extern "win64" fn mock_st_dsv(_c: u64, _z: u32, tex: u64, r: *const [u16; 3], st: u16) {
        let r = unsafe { *r };
        push(format!("st_dsv:{tex:#x}:{:#x},{:#x},{:#x}:{st:#x}", r[0], r[1], r[2]));
    }
    unsafe extern "win64" fn mock_expand_range(in_r: *const [u16; 3], out_r: *mut [u16; 3], _tex: u64) {
        let r = unsafe { *in_r };
        // If sentinel all-0xffff -> 1 slice, 1 mip, stride 1. Otherwise echo range.
        unsafe {
            *out_r = if r == [0xffff, 0xffff, 0xffff] { [0, 0x21, 0x1000] } else { r };
        }
    }
    unsafe extern "win64" fn mock_record_post(slot: u32, frame: u32, tex: u64, _r: *const [u16; 3], st: u16) {
        push(format!("post_rec:{slot}:{frame}:{tex:#x}:{st:#x}"));
    }
    unsafe extern "win64" fn mock_commit_post(_c: u64, tex: u64, _r: *const [u16; 3], st: u16) {
        push(format!("post_commit:{tex:#x}:{st:#x}"));
    }

    unsafe extern "system" fn mock_contents_created(resource: *mut c_void) {
        push(format!("contents_created:{:#x}", resource as usize));
    }

    const MOCK_BRIDGE: Step5B6Bridge = Step5B6Bridge { texture_contents_created: mock_contents_created };

    const MOCK_TITLE: Step5B6Title = Step5B6Title {
        swapchain_pre_check: mock_pre_check,
        rdev_check_hresult_fatal: mock_check_hr,
        swapchain_get_mgr: mock_get_mgr,
        swapchain_hook_begin: mock_hook_begin,
        swapchain_release_view: mock_rel_view,
        swapchain_release_res: mock_rel_res,
        swapchain_hook_end: mock_hook_end,
        swapchain_recreate_targets: mock_recreate,
        init_tls: mock_init_tls,
        pso_build_compute_desc: mock_pso_build,
        pso_cache_find: mock_pso_cache_find,
        pso_release_root_sig: mock_pso_rel_rs,
        pso_finalize_obj: mock_pso_finalize,
        tls_scratch_get_alloc: mock_tls_alloc,
        tls_scratch_free_node: mock_tls_free,
        cs_lock: mock_cs_lock,
        cs_unlock: mock_cs_unlock,
        root_sig_unpack_and_serialize: mock_rs_unpack,
        xmem_new16: mock_xmem_new16,
        xlength_error: mock_xlength_error,
        hash_bytes: mock_hash_bytes,
        tex_desc_to_d3d_desc: mock_tex_desc_to_d3d,
        xg_create_texture_computer: mock_xg_create,
        aligned_alloc: mock_aligned_alloc,
        rtas_alloc_compact_meta: mock_compact_meta,
        rtas_write_transform_3x4: mock_write_xform,
        rtas_encode_instance_flags: mock_encode_inst_flags,
        gbuf_ring_lock_write: mock_ring_lock,
        tex_unlock: mock_tex_unlock,
        ring_active_slot: mock_ring_slot,
        tex_init_external_state: mock_tex_ext_state,
        tex_calc_staging_bytes: mock_tex_staging_bytes,
        tex_desc_to_d3d_reserved: mock_tex_reserved,
        tex_get_alloc_info: mock_tex_alloc_info,
        tex_desc_to_d3d_alias: mock_tex_alias,
        tex_get_alloc_info_alt: mock_tex_alloc_info,
        xmem_alloc_gpu_memory: mock_xmem_alloc_gpu,
        xmem_free_gpu_memory: mock_xmem_free_gpu,
        tex_upload_init_data: mock_tex_upload,
        tex_upload_init_data_thunk: mock_tex_upload,
        tex_desc_to_d3d_full: mock_tex_full,
        tex_initial_state: mock_tex_init_state,
        xmem_virtual_alloc: mock_xmem_valloc,
        gctx_cmdlist_begin: mock_cmdlist_begin,
        gctx_flush_barriers: mock_flush_barriers,
        state_transition_tracked: mock_st_tracked,
        state_transition_first: mock_st_first,
        state_transition_dsv: mock_st_dsv,
        expand_subresource_range: mock_expand_range,
        expand_subresource_range_alt: mock_expand_range,
        record_post_clear_state: mock_record_post,
        commit_post_clear_state: mock_commit_post,
    };

    fn test_runtime() -> Step5B6Runtime {
        let g = aligned_block(0x400);
        let at = Addresses {
            device: g,
            device_primary: g + 0x08,
            placing_device: g + 0x10,
            bvh_builder_obj: g + 0x18,
            pso_cache_ptr: g + 0x20,
            swapchain_queue_obj: g + 0x28,
            swapchain_hook_token: g + 0x30,
            swapchain_backbuf_count: g + 0x38,
            swapchain_hdr_flag: g + 0x3c,
            swapchain_target_count: g + 0x40,
            swapchain_ui_arrays_a: g + 0x48,
            swapchain_ui_views_a: g + 0x50,
            swapchain_ui_arrays_b: g + 0x58,
            swapchain_ui_views_b: g + 0x60,
            swapchain_callback_tag: g + 0x68,
            rs_cache_lock: g + 0x70,
            rs_cache_head: g + 0x78,
            rs_cache_size: g + 0x80,
            rs_cache_hits: g + 0x88,
            plane_cache_lock: g + 0x90,
            plane_cache_head: g + 0x98,
            plane_cache_size: g + 0xa0,
            rtas_scratch_bases: g + 0xb0,
            rtas_scratch_offs: g + 0xc0,
            rtas_scratch_enabled: g + 0xd0,
            rtas_scratch_slot: g + 0xd4,
            rtas_compact_pool: g + 0xd8,
            iid_pipeline_state: g + 0xe0,
            iid_root_sig: g + 0xf0,
            iid_resource: g + 0x100,
            iat_bvh_prebuild_info: g + 0x110,
            iat_bvh_set_64bit_morton: g + 0x118,
            window_a: g + 0x120,
            window_size: g + 0x128,
            window_b: g + 0x130,
            pool_resident_count: g + 0x138,
            pool_trackers: g + 0x140,
        };
        Step5B6Runtime { title: MOCK_TITLE, bridge: MOCK_BRIDGE, at }
    }

    fn make_rb_head() -> usize {
        let h = aligned_block(0x30);
        unsafe {
            write_u64(h + rb::LEFT, h as u64);
            write_u64(h + rb::PARENT, h as u64);
            write_u64(h + rb::RIGHT, h as u64);
            write_u8(h + rb::COLOR, rb::BLACK);
            write_u8(h + rb::IS_NIL, 1);
        }
        h
    }

    unsafe fn verify_rb_invariants(head: usize, node: usize, lo: Option<u64>, hi: Option<u64>) -> usize {
        if node == head || unsafe { read_u8(node + rb::IS_NIL) } != 0 {
            return 1;
        }
        let k = unsafe { read_u64(node + rb::KEY) };
        if let Some(l) = lo { assert!(k > l, "BST violation: {k} <= {l}"); }
        if let Some(h) = hi { assert!(k < h, "BST violation: {k} >= {h}"); }
        let left = unsafe { read_u64(node + rb::LEFT) } as usize;
        let right = unsafe { read_u64(node + rb::RIGHT) } as usize;
        if unsafe { read_u8(node + rb::COLOR) } == rb::RED {
            assert_eq!(unsafe { read_u8(left + rb::COLOR) }, rb::BLACK, "red-red left");
            assert_eq!(unsafe { read_u8(right + rb::COLOR) }, rb::BLACK, "red-red right");
        }
        let bh_l = unsafe { verify_rb_invariants(head, left, lo, Some(k)) };
        let bh_r = unsafe { verify_rb_invariants(head, right, Some(k), hi) };
        assert_eq!(bh_l, bh_r, "black height mismatch");
        bh_l + usize::from(unsafe { read_u8(node + rb::COLOR) } == rb::BLACK)
    }

    #[test]
    fn rb_tree_maintains_msvc_abi_and_red_black_invariants() {
        let head = make_rb_head();
        let size_cell = aligned_block(8);
        // Deterministic pseudo-random insertion of 80 keys + duplicate checks
        let mut x = 0x1234_5678_9abc_def0u64;
        let mut keys = Vec::new();
        for i in 0..80u64 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let k = (x >> 16) ^ i;
            let (n, inserted) = unsafe {
                rb::insert_or_find(head, size_cell, k, 0x30, 1000, mock_xmem_new16, mock_xlength_error)
            };
            assert!(inserted && n != 0);
            unsafe { write_u64(n + rb::VAL, k ^ 0xdead_beef) };
            keys.push(k);
            let root = unsafe { read_u64(head + rb::PARENT) } as usize;
            assert_eq!(unsafe { read_u8(root + rb::COLOR) }, rb::BLACK);
            unsafe { verify_rb_invariants(head, root, None, None) };
        }
        assert_eq!(unsafe { read_u64(size_cell) }, 80);
        for &k in &keys {
            let found = unsafe { rb::find(head, k) };
            assert_ne!(found, 0);
            assert_eq!(unsafe { read_u64(found + rb::VAL) }, k ^ 0xdead_beef);
            // Duplicate insert must return existing node without growing size
            let (dup, inserted) = unsafe {
                rb::insert_or_find(head, size_cell, k, 0x30, 1000, mock_xmem_new16, mock_xlength_error)
            };
            assert!(!inserted && dup == found);
        }
        assert_eq!(unsafe { read_u64(size_cell) }, 80);
        assert_eq!(unsafe { rb::find(head, 0xffff_ffff_ffff_ffff) }, 0);
        let leftmost = unsafe { read_u64(head + rb::LEFT) } as usize;
        let rightmost = unsafe { read_u64(head + rb::RIGHT) } as usize;
        assert_eq!(unsafe { read_u64(leftmost + rb::KEY) }, *keys.iter().min().unwrap());
        assert_eq!(unsafe { read_u64(rightmost + rb::KEY) }, *keys.iter().max().unwrap());
    }

    #[test]
    fn swapchain_hdr_rebuild_respects_flag_and_hud_virtual_guard() {
        let rt = test_runtime();
        let queue = aligned_block(0x10);
        let qvtbl = aligned_block(0x120);
        unsafe extern "win64" fn mock_qflush(_q: *mut c_void, a: u64, b: u64, c: u64) -> i32 {
            push(format!("qflush:{a}:{b}:{c}"));
            0
        }
        let arr_a = aligned_block(0x20);
        let views_a = aligned_block(0x20);
        let arr_b = aligned_block(0x20);
        let views_b = aligned_block(0x20);
        unsafe {
            write_u64(qvtbl + 0x100, mock_qflush as *const () as usize as u64);
            write_u64(queue, qvtbl as u64);
            write_u64(rt.at.swapchain_queue_obj, queue as u64);
            write_u64(rt.at.swapchain_ui_arrays_a, arr_a as u64);
            write_u64(rt.at.swapchain_ui_views_a, views_a as u64);
            write_u64(rt.at.swapchain_ui_arrays_b, arr_b as u64);
            write_u64(rt.at.swapchain_ui_views_b, views_b as u64);
            write_u64(arr_b, 0x7001); // has_b = 1
            write_u8(rt.at.swapchain_hdr_flag, 1); // matches has_b -> early exit!

            take_log();
            rt.run_swapchain_hdr_rebuild_if_changed();
            assert_eq!(take_log(), vec!["pre_check"]);

            // Now flip hdr_flag = 0 != has_b (1): full teardown & recreate!
            write_u8(rt.at.swapchain_hdr_flag, 0);
            write_u32(rt.at.swapchain_backbuf_count, 2);
            write_u32(rt.at.swapchain_target_count, 3);
            write_u64(rt.at.swapchain_hook_token, 1);
            write_u64(views_a, 0x100);
            write_u64(views_a + 8, 0x101);
            write_u64(arr_a, 0x200);
            write_u64(arr_a + 8, 0);
            write_u64(views_b, 0x300);
            write_u64(views_b + 8, 0x301);
            write_u64(arr_b, 0x400);
            write_u64(arr_b + 8, 0x401);

            rt.run_swapchain_hdr_rebuild_if_changed();
            assert_eq!(read_u32(rt.at.swapchain_backbuf_count), 3);
            assert_eq!(read_u64(rt.at.swapchain_hook_token), 0);
            assert_eq!(read_u64(views_a), 0);
            assert_eq!(read_u64(arr_a), 0);
            assert_eq!(read_u64(views_b), 0);
            assert_eq!(read_u64(arr_b), 0);
            let logs = take_log();
            assert!(logs.contains(&"qflush:0:0:0".to_owned()));
            assert!(logs.contains(&"rel_view:0x101".to_owned()));
            assert!(logs.contains(&"rel_res:0x200".to_owned()));
            assert!(logs.contains(&"rel_res:0x401".to_owned()));
            assert!(logs.contains(&"recreate_targets".to_owned()));
        }

        // Verify hud_virtual inline patch guard at 0x248d810 + 0x19
        let mut fake_img = vec![0u8; title_rva::SWAPCHAIN_HDR_REBUILD_IF_CHANGED + 0x40];
        let cmp_off = title_rva::SWAPCHAIN_HDR_REBUILD_IF_CHANGED + HUD_VIRTUAL_COMPARE_OFFSET;
        fake_img[cmp_off..cmp_off + 6].copy_from_slice(&HUD_VIRTUAL_COMPARE_RETAIL);
        assert!(!unsafe { hud_virtual_patched(fake_img.as_ptr() as usize, fake_img.len()) });
        fake_img[cmp_off] = 0xe8; // patched to call_stub by hud_virtual
        assert!(unsafe { hud_virtual_patched(fake_img.as_ptr() as usize, fake_img.len()) });
    }

    #[test]
    fn pso_create_compute_cached_handles_hit_miss_fail_and_tls_drain() {
        let rt = test_runtime();
        let dev = aligned_block(0x10);
        let dvtbl = aligned_block(0x210);
        unsafe extern "win64" fn mock_create_pso(
            _dev: *mut c_void,
            desc: *const c_void,
            _z0: u64,
            _z1: u64,
            _iid: *const c_void,
            out: *mut u64,
        ) -> i32 {
            let rs = unsafe { read_u64(desc as usize) };
            let nm = unsafe { read_u32(desc as usize + 0x18) };
            push(format!("create_pso:rs={rs:#x}:nm={nm}"));
            let hr = MOCK_I32.with(|v| *v.borrow());
            if hr >= 0 {
                unsafe { *out = 0x7777_0001 };
            }
            hr
        }
        let tls = aligned_block(0x800);
        let pso = aligned_block(0x140);
        let overflow_node = aligned_block(0x20);
        unsafe {
            write_u64(dvtbl + 0x1f0, mock_create_pso as *const () as usize as u64);
            write_u64(dev, dvtbl as u64);
            write_u64(rt.at.device, dev as u64);
            write_u64(rt.at.pso_cache_ptr, 0xca00);
            write_u64(pso + 0x18, 0xbeef);
            write_u64(pso + 0x118, 0x5050);

            // Case 1: cache hit + TLS overflow drain on depth==0
            write_u8(tls + tls_field::INIT_FLAG, 1);
            write_u16(tls + tls_field::SCRATCH_DEPTH, 1); // +1 -> 2, -1 -> 1, -1 -> 0 (drains!)
            write_u64(tls + tls_field::OVERFLOW_HEAD, overflow_node as u64);
            write_u64(tls + tls_field::OVERFLOW_TAIL, overflow_node as u64);
            write_u64(tls + tls_field::OVERFLOW_COUNT, 1);
            MOCK_U64.with(|v| *v.borrow_mut() = 0x8888_0001);
            take_log();
            assert_eq!(rt.run_pso_create_compute_cached(pso as u64, tls), 1);
            assert_eq!(read_u64(pso + 0x120), 0x8888_0001);
            assert_eq!(read_u64(tls + tls_field::OVERFLOW_COUNT), 0);
            assert_eq!(read_u32(tls + tls_field::SCRATCH_SIZE), 0);
            let logs = take_log();
            assert!(logs.contains(&"pso_cache:0xca00:0xbeef:0x5050".to_owned()));
            assert!(logs.iter().any(|l| l.starts_with("tls_free:")));
            assert!(!logs.iter().any(|l| l.starts_with("create_pso:")));

            // Case 2: cache miss -> device CreateComputePipelineState failure releases root sig and returns 0
            write_u16(tls + tls_field::SCRATCH_DEPTH, 2);
            MOCK_U64.with(|v| *v.borrow_mut() = 0);
            MOCK_I32.with(|v| *v.borrow_mut() = -1);
            take_log();
            assert_eq!(rt.run_pso_create_compute_cached(pso as u64, tls), 0);
            let logs = take_log();
            assert!(logs.contains(&"create_pso:rs=0x5050:nm=1".to_owned()));
            assert!(logs.contains(&"pso_rel_rs:0x5050".to_owned()));
        }
    }

    #[test]
    fn root_sig_create_from_dxbc_cached_validates_chunks_and_caches_in_rb_tree() {
        let rt = test_runtime();
        let head = make_rb_head();
        let blob = aligned_block(0x10);
        let bvtbl = aligned_block(0x30);
        let rs_obj = aligned_block(0x10);
        let rsvtbl = aligned_block(0x20);
        let dev = aligned_block(0x10);
        let dvtbl = aligned_block(0x90);
        unsafe extern "win64" fn blob_rel(_b: *mut c_void) -> u32 { push("blob_release"); 0 }
        unsafe extern "win64" fn blob_ptr(_b: *mut c_void) -> u64 { 0x4444_0000 }
        unsafe extern "win64" fn blob_sz(_b: *mut c_void) -> u64 { 0x80 }
        unsafe extern "win64" fn rs_addref(_r: *mut c_void) -> u32 { push("rs_addref"); 2 }
        unsafe extern "win64" fn dev_create_rs(
            _d: *mut c_void,
            nm: u32,
            ptr: u64,
            len: u64,
            _iid: *const c_void,
            out: *mut u64,
        ) -> i32 {
            push(format!("create_rs:nm={nm}:ptr={ptr:#x}:len={len:#x}"));
            unsafe { *out = MOCK_U64.with(|v| *v.borrow()) };
            0
        }
        unsafe {
            write_u64(bvtbl + 0x10, blob_rel as *const () as usize as u64);
            write_u64(bvtbl + 0x18, blob_ptr as *const () as usize as u64);
            write_u64(bvtbl + 0x20, blob_sz as *const () as usize as u64);
            write_u64(blob, bvtbl as u64);
            write_u64(rsvtbl + 0x08, rs_addref as *const () as usize as u64);
            write_u64(rs_obj, rsvtbl as u64);
            write_u64(dvtbl + 0x80, dev_create_rs as *const () as usize as u64);
            write_u64(dev, dvtbl as u64);
            write_u64(rt.at.device, dev as u64);
            write_u64(rt.at.rs_cache_head, head as u64);
            MOCK_PTR.with(|p| *p.borrow_mut() = blob);
            MOCK_U64.with(|v| *v.borrow_mut() = rs_obj as u64);
            MOCK_I32.with(|v| *v.borrow_mut() = 0);

            // Build valid DXBC with 1 PRIV chunk at offset 0x28
            let dxbc = aligned_block(0x60);
            let out = aligned_block(8);
            // Falsification: bad magic -> E_NOINTERFACE
            assert_eq!(rt.run_root_sig_create_from_dxbc_cached(1, dxbc as u64, out as u64), 0x8000_4002_u32 as i32);

            write_u32(dxbc, 0x4342_5844); // DXBC
            write_u32(dxbc + 0x1c, 1); // 1 chunk
            write_u32(dxbc + 0x20, 0x28);
            write_u32(dxbc + 0x28, 0x5649_5250); // PRIV
            write_u32(dxbc + 0x2c, 0x10); // chunk len
            write_u8(dxbc + 0x30, 0xdc);
            write_u8(dxbc + 0x31, 0xe2);
            write_u32(dxbc + 0x33, 0x9988_7766); // cache key

            // Miss -> unpack, CreateRootSignature, insert, AddRef
            take_log();
            assert_eq!(rt.run_root_sig_create_from_dxbc_cached(1, dxbc as u64, out as u64), 0);
            assert_eq!(read_u64(out), rs_obj as u64);
            assert_eq!(read_u64(rt.at.rs_cache_size), 1);
            let logs = take_log();
            assert!(logs.contains(&"create_rs:nm=1:ptr=0x44440000:len=0x80".to_owned()));
            assert!(logs.contains(&"blob_release".to_owned()));
            assert!(logs.contains(&"rs_addref".to_owned()));

            // Hit -> AddRef + hits incremented, no CreateRootSignature!
            write_u64(out, 0);
            take_log();
            assert_eq!(rt.run_root_sig_create_from_dxbc_cached(1, dxbc as u64, out as u64), 0);
            assert_eq!(read_u64(out), rs_obj as u64);
            assert_eq!(read_u32(rt.at.rs_cache_hits), 1);
            let logs2 = take_log();
            assert!(logs2.contains(&"rs_addref".to_owned()));
            assert!(!logs2.iter().any(|l| l.starts_with("create_rs:")));
        }
    }

    #[test]
    fn xg_layout_scratch_holds_the_whole_0x1b40_layout_out_the_hle_writes() {
        let scratch = xg_layout_scratch();
        assert_eq!(size_of::<XgLayoutScratch>(), 0x1b40);
        assert!(align_of::<XgLayoutScratch>() >= 8);
        assert_eq!(scratch.0.as_ptr() as usize % 8, 0);
        assert_eq!(scratch.0.len(), 0x1b40);
        assert!(scratch.0.len() >= 0x18 + 4 * 0x6c8 + size_of::<u32>() * 2);
        assert!(scratch.0.iter().all(|&b| b == 0));
    }

    #[test]
    fn tex_get_plane_layout_cached_computes_on_miss_and_reuses_on_hit() {
        let rt = test_runtime();
        let head = make_rb_head();
        let comp = aligned_block(0x10);
        let cvtbl = aligned_block(0x20);
        unsafe extern "win64" fn comp_rel(_c: *mut c_void) -> u32 { push("comp_release"); 0 }
        unsafe extern "win64" fn comp_layout(_c: *mut c_void, dst: *mut u8) -> i32 {
            push(if dst as usize % 8 == 0 { "comp_get_layout" } else { "comp_get_layout:misaligned" });
            unsafe {
                std::ptr::write_bytes(dst, 0, 0x1b40);
                write_u32(dst.add(0x1b38) as usize, 3);
            }
            unsafe { write_u64(dst.add(0x18 + 0x6c8) as usize, 0xface_b00c) };
            0
        }
        let desc = aligned_block(0x20);
        let out = aligned_block(0x700);
        unsafe {
            write_u64(cvtbl + 0x08, comp_rel as *const () as usize as u64);
            write_u64(cvtbl + 0x10, comp_layout as *const () as usize as u64);
            write_u64(comp, cvtbl as u64);
            write_u64(rt.at.plane_cache_head, head as u64);
            write_u32(desc, 0x1122);
            MOCK_PTR.with(|p| *p.borrow_mut() = comp);
            MOCK_I32.with(|v| *v.borrow_mut() = 0);

            // Miss -> XGCreateTextureComputer + GetResourceLayout + cache insert
            take_log();
            rt.run_tex_get_plane_layout_cached(out as u64, desc as u64, 0x8, 0x3, 1);
            assert_eq!(read_u64(out), 0xface_b00c);
            assert_eq!(read_u64(rt.at.plane_cache_size), 1);
            assert!(take_log().contains(&"comp_get_layout".to_owned()));

            // Hit -> copied straight from RB-tree, zero XGCreateTextureComputer calls
            write_u64(out, 0);
            take_log();
            rt.run_tex_get_plane_layout_cached(out as u64, desc as u64, 0x8, 0x3, 1);
            assert_eq!(read_u64(out), 0xface_b00c);
            assert!(!take_log().iter().any(|l| l.starts_with("xg_create:")));
        }
    }

    #[test]
    fn rtas_prepare_prebuild_inputs_handles_blas_remap_and_tlas_filtering() {
        let rt = test_runtime();
        unsafe extern "win64" fn mock_set_morton(_bvh: u64, en: u8) { push(format!("morton:{en}")); }
        unsafe extern "win64" fn mock_prebuild(_bvh: u64, inputs: *const c_void, _s: u64, out: *mut [u64; 3]) {
            let ty = unsafe { read_u32(inputs as usize) };
            let flags = unsafe { read_u32(inputs as usize + 4) };
            let cnt = unsafe { read_u32(inputs as usize + 8) };
            push(format!("prebuild:ty={ty}:flags={flags}:cnt={cnt}"));
            unsafe { *out = [0x1000, 0x2000, 0x3000] };
        }
        let scratch = aligned_block(0x400);
        unsafe {
            write_u64(rt.at.bvh_builder_obj, 0xbb00);
            write_u64(rt.at.iat_bvh_set_64bit_morton, mock_set_morton as *const () as usize as u64);
            write_u64(rt.at.iat_bvh_prebuild_info, mock_prebuild as *const () as usize as u64);
            write_u64(rt.at.window_a, 0x1_0000_0000);
            write_u64(rt.at.window_size, 0x1000_0000);
            write_u64(rt.at.window_b, 0x2_0000_0000);
            write_u64(rt.at.rtas_scratch_bases, scratch as u64);
            write_u8(rt.at.rtas_scratch_enabled, 1);
            write_u32(rt.at.rtas_scratch_slot, 0);

            // BLAS with 1 triangle geometry, scratch arena tag (0x8000_0000), ALLOW_UPDATE (bit 29), format 0x35->0x39->0x35
            let req = aligned_block(0x40);
            let geom = aligned_block(0x40);
            write_u64(req, geom as u64);
            write_u32(req + 0x10, 0x8000_0000 | (1 << 29) | 1); // BLAS, scratch, allow_update, 1 geom
            write_u8(geom, 0x03); // bit0=triangles, bit1=opaque flag
            write_u64(geom + 0x08, 0x1_0000_0100); // vtx base in window A
            write_u64(geom + 0x10, 0x1_0000_0200); // idx base in window A
            write_u8(geom + 0x18, 0x06); // vtx fmt
            write_u8(geom + 0x19, 0x35); // idx fmt 0x35 -> 0x39 during prebuild -> restored to 0x35
            write_u16(geom + 0x1a, 24); // stride
            write_u32(geom + 0x1c, 100); // swapped with +0x20
            write_u32(geom + 0x20, 300);
            write_u32(geom + 0x24, 0x40); // vtx offset

            take_log();
            let out = rt.run_rtas_prepare_prebuild_inputs(req as u64) as usize;
            assert_eq!(out, scratch);
            assert_eq!(read_u64(out), 0x1000);
            assert_eq!(read_u64(out + 0x08), 0x2000);
            assert_eq!(read_u64(out + 0x10), 0x3000);
            assert_eq!(read_u32(out + 0x18), 0x8000_0001); // scratch bit + 1 geom
            assert_eq!(read_u32(out + 0x40 + 0x10), 0x35); // restored after prebuild
            assert_eq!(read_u32(out + 0x40 + 0x18), 300); // vshufps swapped
            assert_eq!(read_u32(out + 0x40 + 0x1c), 100);
            assert_eq!(read_u64(out + 0x40 + 0x20), 0x2_0000_0200); // remapped idx VA
            assert_eq!(read_u64(out + 0x40 + 0x28), 0x2_0000_0140); // remapped vtx VA
            assert!(take_log().contains(&"prebuild:ty=1:flags=9:cnt=1".to_owned()));

            // TLAS with 2 instances, mask filters to 1
            let req_t = aligned_block(0x40);
            let insts = aligned_block(0xc0);
            let ring = aligned_block(0x20);
            let ring_hdr = aligned_block(0x40);
            let ring_out = aligned_block(0x100);
            write_u64(ring, ring_hdr as u64);
            write_u64(ring_hdr + 0x38, 0x3_0000_9000);
            write_u32(ring_hdr + 0x08, 2);
            write_u16(ring_hdr + 0x0c, 64);
            write_u64(req_t, insts as u64);
            write_u64(req_t + 0x08, ring as u64);
            write_u32(req_t + 0x10, (1 << 28) | (2 << 26) | 2); // TLAS, pref=2 (flags=4), 2 insts
            write_u64(req_t + 0x18, 0x1); // mask bit 0
            write_u64(insts + 0x48, 1u64 << 24); // passes mask
            write_u64(insts + 0x50, 0x9999_0000);
            write_u64(insts + 0x60 + 0x48, 2u64 << 24); // filtered out
            MOCK_U8.with(|v| *v.borrow_mut() = 1);
            MOCK_U32.with(|v| *v.borrow_mut() = 0);
            MOCK_PTR.with(|p| *p.borrow_mut() = ring_out);

            take_log();
            let out_t = rt.run_rtas_prepare_prebuild_inputs(req_t as u64) as usize;
            assert_eq!(read_u32(out_t + 0x28), 0); // TOP_LEVEL
            assert_eq!(read_u32(out_t + 0x30), 1); // 1 surviving instance
            assert_eq!(read_u64(out_t + 0x38), 0x3_0000_9000);
            assert_eq!(read_u64(ring_out + 0x38), 0x9999_0000);
            let logs = take_log();
            assert!(logs.contains(&"morton:1".to_owned()));
            assert!(logs.contains(&"prebuild:ty=0:flags=4:cnt=1".to_owned()));
            assert!(logs.contains(&"morton:0".to_owned()));
        }
    }

    #[test]
    fn tex_create_d3d_resource_covers_external_placed_and_error_rollback() {
        let rt = test_runtime();
        let rdev = aligned_block(0x10);
        let rvtbl = aligned_block(0x440);
        unsafe extern "win64" fn mock_create_placed(
            _dev: *mut c_void,
            va: u64,
            _desc: *const u8,
            st: u32,
            clear: *const u8,
            _iid: *const c_void,
            out: *mut u64,
        ) -> i32 {
            push(format!("placed:va={va:#x}:st={st:#x}:clr={}", !clear.is_null()));
            let hr = MOCK_I32.with(|v| *v.borrow());
            if hr >= 0 {
                unsafe { *out = 0xaaaa_1111 };
            }
            hr
        }
        unsafe {
            write_u64(rvtbl + 0x428, mock_create_placed as *const () as usize as u64);
            write_u64(rdev, rvtbl as u64);
            write_u64(rt.at.placing_device, rdev as u64);
            write_u64(rt.at.window_a, 0x1_0000_0000);
            write_u64(rt.at.window_size, 0x1000_0000);
            write_u64(rt.at.window_b, 0x2_0000_0000);

            // External placement shortcut
            let tex = aligned_block(0x60);
            let pl = aligned_block(0x30);
            write_u64(pl + 0x10, 0xdead_0001);
            write_u32(pl + 0x20, 1);
            take_log();
            assert_eq!(rt.run_tex_create_d3d_resource(tex as u64, pl as u64), 1);
            assert_eq!(read_u64(tex + 0x20), 0xdead_0001);
            assert_eq!(take_log(), vec!["tex_ext:0x116"]);

            // Placed texture allocation + window A->B remap + failure frees GPU memory
            let tex2 = aligned_block(0x60);
            write_u16(tex2 + 0x0e, 0x08); // bind = SRV
            write_u8(tex2 + 0x10, 0x01); // heap_lo = 1
            MOCK_U64.with(|v| *v.borrow_mut() = 0x1_0000_5000);
            MOCK_I32.with(|v| *v.borrow_mut() = -1); // force CreatePlacedResourceX fail -> free rollback!
            take_log();
            assert_eq!(rt.run_tex_create_d3d_resource(tex2 as u64, 0), 0);
            let logs = take_log();
            assert!(logs.contains(&"placed:va=0x200005000:st=0x0:clr=false".to_owned()));
            assert!(logs.contains(&"gpu_free:1:0x100005000".to_owned()));
        }
    }

    #[test]
    fn tex_create_d3d_resource_announces_contents_only_for_a_created_and_seeded_texture() {
        const SEED: u64 = 0x7700_0000;
        const MEMORY: u64 = 0x1_0000_5000;
        const RESOURCE: u64 = 0xaaaa_2222;
        unsafe extern "win64" fn mock_create_placed(
            _dev: *mut c_void,
            _va: u64,
            _desc: *const u8,
            _st: u32,
            _clear: *const u8,
            _iid: *const c_void,
            out: *mut u64,
        ) -> i32 {
            push("placed");
            let hr = MOCK_I32.with(|v| *v.borrow());
            if hr >= 0 {
                unsafe { *out = RESOURCE };
            }
            hr
        }
        let rt = test_runtime();
        let device = aligned_block(0x10);
        let table = aligned_block(0x440);
        unsafe {
            write_u64(table + 0x428, mock_create_placed as *const () as usize as u64);
            write_u64(device, table as u64);
            write_u64(rt.at.placing_device, device as u64);
        }
        let create = |seed: u64, own_memory: u64, hr: i32| {
            MOCK_U64.with(|v| *v.borrow_mut() = MEMORY);
            MOCK_I32.with(|v| *v.borrow_mut() = hr);
            let texture = aligned_block(0x60);
            let placement = aligned_block(0x30);
            unsafe {
                write_u16(texture + 0x0e, 0x100 | 0x08);
                write_u16(texture + 0x12, 1);
                write_u16(rt.at.pool_resident_count, 1);
                write_u64(placement, seed);
                write_u64(placement + 0x10, own_memory);
            }
            take_log();
            let created = unsafe { rt.run_tex_create_d3d_resource(texture as u64, placement as u64) };
            let steps: Vec<String> = take_log()
                .into_iter()
                .filter(|step| ["tex_upload", "placed", "contents_created"].iter().any(|kept| step.starts_with(kept)))
                .collect();
            (created, steps)
        };
        let upload = format!("tex_upload:{MEMORY:#x}:{SEED:#x}");

        assert_eq!(create(SEED, 0, 0), (1, vec![upload.clone(), "placed".into(), format!("contents_created:{RESOURCE:#x}")]));
        assert_eq!(create(0, 0, 0), (1, vec!["placed".into()]));
        assert_eq!(create(SEED, MEMORY, 0), (1, vec!["placed".into()]));
        assert_eq!(create(SEED, 0, -1), (0, vec![upload, "placed".into()]));
    }

    #[test]
    fn gctx_clear_bound_targets_clears_rtvs_dsv_and_toggles_batch_barrier() {
        let rt = test_runtime();
        let list = aligned_block(0x10);
        let lvtbl = aligned_block(0x340);
        unsafe extern "win64" fn mock_clear_rtv(_l: *mut c_void, h: u64, color: *const c_void, _n: u32, _r: *const c_void) {
            let c0 = unsafe { read_f32(color as usize) };
            push(format!("clear_rtv:{h:#x}:c0={c0:.1}"));
        }
        unsafe extern "win64" fn mock_clear_dsv(_l: *mut c_void, h: u64, flags: u32, d: f32, s: u8, _n: u32, _r: *const c_void) {
            push(format!("clear_dsv:{h:#x}:f={flags}:d={d:.1}:s={s}"));
        }
        unsafe extern "win64" fn mock_auto_barrier(_l: *mut c_void, mode: u32, en: u32) {
            push(format!("auto_barrier:{mode}:{en}"));
        }

        let ctx = aligned_block(0x12800);
        let trackers = aligned_block(0x40);
        let entry1 = aligned_block(0x200);
        let entry2 = aligned_block(0x200);
        let entry3 = aligned_block(0x200);
        let tex1 = aligned_block(0x60);
        let tex2 = aligned_block(0x60);
        let tex_dsv = aligned_block(0x60);
        let view1 = aligned_block(0x30);
        let view2 = aligned_block(0x30);
        let view_dsv = aligned_block(0x30);
        unsafe {
            write_u64(lvtbl + 0x198, mock_clear_dsv as *const () as usize as u64);
            write_u64(lvtbl + 0x1a0, mock_clear_rtv as *const () as usize as u64);
            write_u64(lvtbl + 0x328, mock_auto_barrier as *const () as usize as u64);
            write_u64(list, lvtbl as u64);
            write_u64(rt.at.pool_trackers, trackers as u64);
            write_u16(rt.at.pool_resident_count, 10);
            write_u64(trackers, entry1 as u64);
            write_u64(trackers + 8, entry2 as u64);
            write_u64(trackers + 16, entry3 as u64);

            // Set up 2 RTVs + 1 DSV (= 3 targets > 2 -> triggers auto_barrier 1..0!)
            write_u16(entry1 + 0x80, 1);
            ((entry1 + 0x84 + 0x60) as *mut f32).write_unaligned(0.5);
            write_u16(entry2 + 0x80, 1);
            ((entry2 + 0x84 + 0x60) as *mut f32).write_unaligned(1.0);
            write_u16(entry3 + 0x80, 1);
            ((entry3 + 0x84 + 0x60) as *mut f32).write_unaligned(0.25);
            write_u8(entry3 + 0x84 + 0x60 + 4, 7);

            write_u16(tex1 + 0x12, 1);
            write_u16(tex2 + 0x12, 2);
            write_u16(tex_dsv + 0x12, 3);
            write_u8(tex_dsv + 0x3f, 0x14); // D32_FLOAT_S8X24_UINT -> has stencil!

            write_u64(view1 + 0x08, tex1 as u64);
            write_u64(view1 + 0x20, 0xaa01);
            write_u64(view2 + 0x08, tex2 as u64);
            write_u64(view2 + 0x20, 0xaa02);
            write_u64(view_dsv + 0x08, tex_dsv as u64);
            write_u64(view_dsv + 0x20, 0xdd01);

            write_u32(ctx + 0x12190, 0);
            write_u32(ctx + 0x12194, 42);
            write_u8(ctx + 0x1220c, 1);
            write_u64(ctx + 0x12640, view1 as u64);
            write_u64(ctx + 0x12648, view2 as u64);
            write_u64(ctx + 0x12680, view_dsv as u64);
            write_u32(ctx + 0x1268c, 2);
            write_u64(ctx + 0x127c8, list as u64);

            take_log();
            rt.run_gctx_clear_bound_targets(ctx as u64, 0b11, 1, 1);
            let logs = take_log();
            assert!(logs.contains(&"auto_barrier:2:1".to_owned()));
            assert!(logs.contains(&"clear_rtv:0xaa01:c0=0.5".to_owned()));
            assert!(logs.contains(&"clear_rtv:0xaa02:c0=1.0".to_owned()));
            assert!(logs.contains(&"clear_dsv:0xdd01:f=3:d=0.2:s=7".to_owned()));
            assert!(logs.contains(&"auto_barrier:2:0".to_owned()));
            // Check single-subresource frame stamp occurred on entry1
            assert_eq!(read_u32(entry1 + 0x84), 0x1000_001d);
            assert_eq!(read_u32(entry1 + 0x88), 42);
        }
    }

    #[test]
    fn manifest_entries_and_audit_counts_complete_all_22_batch6_rvas() {
        assert_eq!(NATIVE_TARGETS.len(), 7);
        assert_eq!(HOST_SKIPPED.len(), 15);
        assert_eq!(DEFERRED.len(), 0);
        assert_eq!(NATIVE_TARGETS.len() + HOST_SKIPPED.len() + DEFERRED.len(), 22);

        // No duplicate RVAs across implemented and host/recomp-skipped lists
        let mut all = std::collections::HashSet::new();
        for t in &NATIVE_TARGETS {
            assert!(all.insert(t.baked.rva), "duplicate native RVA {:#x}", t.baked.rva);
            assert!(native_entry(t.baked.rva).is_some());
            assert!(check_entry(t.baked.rva).is_some());
        }
        for s in &HOST_SKIPPED {
            assert!(all.insert(s.rva), "duplicate skipped RVA {:#x}", s.rva);
            assert!(native_entry(s.rva).is_none());
        }
        assert_eq!(all.len(), 22);

        // TLS classification: only 0x247fd30 needs title TLS
        assert!(!is_tls_independent_rva(title_rva::PSO_CREATE_COMPUTE_CACHED));
        for t in &NATIVE_TARGETS {
            if t.baked.rva != title_rva::PSO_CREATE_COMPUTE_CACHED {
                assert!(is_tls_independent_rva(t.baked.rva));
            }
        }

        // Manifest JSON matches NATIVE_TARGETS 1-to-1
        let json_str = include_str!("../testdata/sga_step5_b6_detours.json");
        for t in &NATIVE_TARGETS {
            let rva_hex = format!("0x{:x}", t.baked.rva);
            let pro_hex: String = t.baked.prologue.iter().map(|b| format!("{b:02x}")).collect();
            assert!(json_str.contains(&rva_hex), "manifest missing {rva_hex}");
            assert!(json_str.contains(&pro_hex), "manifest missing prologue for {rva_hex}");
            assert!(json_str.contains(t.baked.export), "manifest missing export {}", t.baked.export);
        }
    }

    #[cfg(windows)]
    #[test]
    fn apply_is_default_off_and_fail_closed_on_mismatched_prologue() {
        let mut img = vec![0u8; title_rva::TEX_GET_PLANE_LAYOUT_CACHED + 0x100];
        for t in &NATIVE_TARGETS {
            img[t.baked.rva..t.baked.rva + 24].copy_from_slice(&t.baked.prologue);
        }
        let cmp_off = title_rva::SWAPCHAIN_HDR_REBUILD_IF_CHANGED + HUD_VIRTUAL_COMPARE_OFFSET;
        img[cmp_off..cmp_off + 6].copy_from_slice(&HUD_VIRTUAL_COMPARE_RETAIL);

        // Off does nothing
        let off = unsafe { apply(SgaStep4Mode::Off, img.as_ptr() as usize, img.len(), Some(MOCK_BRIDGE)) };
        assert_eq!(off, Report { mode: SgaStep4Mode::Off, ..Report::default() });

        // Corrupt 1 byte -> fail-closed (0 installed)
        img[title_rva::RTAS_PREPARE_PREBUILD_INPUTS + 5] ^= 0xff;
        let bad = unsafe { apply(SgaStep4Mode::Native, img.as_ptr() as usize, img.len(), Some(MOCK_BRIDGE)) };
        assert_eq!(bad.verified, 6);
        assert_eq!(bad.mismatched, 1);
        assert_eq!(bad.installed, 0);
    }
}
