//! Step 5 Batch 5 native `sga` rip-out (final 11 large `callers<=1` functions, 1480-4674 B:
//! 6 faithfully implemented native + check entries; 5 host-owned / inline-patched skips).
//!
//! All 6 implemented entries are instruction-verified against `scarlett.exe` (`8f19f8b`
//! baseline) with exact 24-byte prologues and zero host-hook collisions:
//! - `0x24774c0` (`1480 B`, TLS-independent) — `pso_batch_compile_job`:
//!   async PSO batch compiler (`dev[0x1c8]` + RW-lock + `std::unordered_map` insert + refcount signal)
//! - `0x2481e90` (`1987 B`, TLS-independent) — `submit_present_worker`:
//!   submission & present worker loop (`queue[0x118]` `ExecuteCommandListsX`, `dev[0x280]`
//!   `WaitFrameEventX`, `queue[0x100]` `PresentX`, `queue[0x80]` `Signal`)
//! - `0x2490110` (`1993 B`, TLS-independent) — `rtas_build_batched_gfx`:
//!   graphics-context batched RTAS build (`mode==0` 64-bit Morton TLAS; `mode!=0` BLAS build/update
//!   with scratch-cap splitting + compacted-size `CopyBufferRegion` `list[0x78]` + transitions)
//! - `0xf2c470`  (`2216 B`, TLS-independent) — `pager_commit_scatter_and_tiles`:
//!   stream-pager 21-bit packed freelist map/unmap commit + `XMemMapPhysicalPagesScatter` + `queue[0xf8]`
//! - `0x4f4210`  (`2372 B`, TLS-independent) — `copy_texture_regions`:
//!   unified CPU/GPU texture & buffer copy dispatcher (`list[0x78]` `CopyBufferRegion`,
//!   `list[0x2a8]` `CopyTextureRegionX`, `list[0x2b0]` `CopyResourceX`, transient ring + staging)
//! - `0x28ef700` (`3850 B`, **TLS-dependent**) — `fsr_dispatch`:
//!   FSR reactive-mask compute pass + texture transitions + `FfxDispatchDescUpscale` pack +
//!   `AMD_FIDELITYFX_LOADER_XBOX.DLL::ffxDispatch` + optional debug constant block
//!
//! Skipped (5 host-owned / inline-patched at boot; documented in [`DEFERRED`]):
//! - `0xcc8170`  (`2124 B`, `frameheap_layout_init`): host-owned by `apps/larp/src/poolfix.rs::hook_frameheap_layout_init`.
//! - `0x35a3b80` (`4140 B`, `drawpacket_build`): host-owned by `apps/larp/src/heap_events.rs::drawpacket_built`.
//! - `0x2478440` (`4674 B`, `graphics_init` / `kick_command_lists`): host-owned by `hooks::frame_ring_graphics_init`
//!   (prologue + anchor `0x2478465`), inline-patched at 3 sites by `subrender.rs`, already in `sga_step3::DEFERRED`,
//!   and boot mega-init (41 callees, 144 globals, 34 indirect calls, 4 Win32/BVH IAT calls).
//! - `0x24709c0` (`2642 B`, `sga_static_globals_ctor`): inline-patched at `0x2470ce4` by `subrender.rs`
//!   (`context_slots` thread mask) and C++ dynamic initializer (18 callees, 273 RIP globals).
//! - `0x248b570` (`2262 B`, `gfx_subsystem_shutdown`): inline-patched at `0x248b607` by `subrender.rs`
//!   (`p.free` particle manager size) and shutdown mega-teardown (19 callees, 80 globals, 33 COM releases).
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
    // ── 6 Batch 5 native targets ────────────────────────────────────────────
    pub const PSO_BATCH_COMPILE_JOB: usize = 0x247_74c0;
    pub const SUBMIT_PRESENT_WORKER: usize = 0x248_1e90;
    pub const RTAS_BUILD_BATCHED_GFX: usize = 0x249_0110;
    pub const PAGER_COMMIT_SCATTER_AND_TILES: usize = 0x0f2_c470;
    pub const COPY_TEXTURE_REGIONS: usize = 0x04f_4210;
    pub const FSR_DISPATCH: usize = 0x28e_f700;

    // ── Direct title helper & import thunk callees ──────────────────────────
    pub const EVENT_SET: usize = 0x000_5930;
    pub const SEM_WAIT: usize = 0x000_6180;
    pub const SEM_SIGNAL: usize = 0x000_62d0;
    pub const RDEV_CHECK_HRESULT_FATAL: usize = 0x4e9_b660;
    pub const PSO_HASH_KEY: usize = 0x4ef_d510;
    pub const XMEM_NEW16: usize = 0x4f9_7130;
    pub const PSO_HASH_REHASH: usize = 0x247_7a90;
    pub const FREE_BATCH_JOB: usize = 0x58c_8f60;
    pub const XLENGTH_ERROR: usize = 0x5f3_fcb0;

    pub const LOCK_RELEASE: usize = 0x4e9_b630;
    pub const LOCK_ACQUIRE: usize = 0x4e9_b640;
    pub const FRAME_MARKER: usize = 0x0a1_c290;
    pub const FLUSH_STATE_RESET: usize = 0x247_ab10;
    pub const POST_SUBMIT_HOOK: usize = 0x248_2660;
    pub const ON_FRAME_TOKEN: usize = 0x248_26a0;
    pub const PRESENT_CHECK: usize = 0x248_2780;
    pub const PRE_PRESENT: usize = 0x248_27c0;
    pub const POST_PRESENT: usize = 0x248_28b0;

    pub const CMDLIST_WAIT_FLAG: usize = 0x003_7a50;
    pub const CMDLIST_SUBMIT_GFX: usize = 0x005_6cb0;
    pub const CMDLIST_OPEN_GFX: usize = 0x018_8430;
    pub const RTAS_TRANSITION_BUF_GFX: usize = 0x4db_f3c0;
    pub const FLUSH_GFX_BARRIERS: usize = 0x4e3_4010;
    pub const CMDLIST_NEED_FLUSH_GFX: usize = 0x4e8_8f60;

    pub const PAGER_LOCK_FN: usize = 0x000_4b40;
    pub const PAGER_UNLOCK_FN: usize = 0x4d9_dab0;
    pub const PAGER_UNBIND_PAGE: usize = 0x221_ba60;
    pub const PAGER_SORT_SCATTER: usize = 0x221_bbc0;
    pub const PAGER_BIND_PAGE: usize = 0x55a_a6a0;
    pub const XMEM_MAP_PHYS_PAGES_SCATTER: usize = 0x5f3_fd20;

    pub const DEFER_DESTROY_ALLOC: usize = 0x0a6_18e0;
    pub const BUF_CREATE_STAGING: usize = 0x0ad_0ad0;
    pub const RING_TAKE_GFX: usize = 0x4d9_f3e0;
    pub const SUBRES_RANGE_DECODE: usize = 0x4da_9b70;
    pub const RING_RELEASE_PAGE: usize = 0x4da_9f50;
    pub const TEX_UNLOCK: usize = 0x4e8_abe0;
    pub const TEX_GET_AUX_HANDLE: usize = 0x4ec_c8f0;
    pub const TEX_LOCK: usize = 0x512_1690;
    pub const TEX_CREATE_STAGING: usize = 0x520_4e60;
    pub const BUILD_COPY_LOC: usize = 0x555_e9e0;
    pub const MEMCPY_THUNK: usize = 0x5f4_0560;

    pub const DISPATCH_COMPUTE: usize = 0x005_6a20;
    pub const FSR_PRE_DISPATCH: usize = 0x045_9680;
    pub const FSR_GET_RESULT: usize = 0x0dd_c560;
    pub const FFX_INIT_HEADER: usize = 0x0df_e240;
    pub const FSR_SET_PHASE_DIMS: usize = 0x13f_44a0;
    pub const FFX_WRAP_TEX: usize = 0x28f_0b30;
    pub const FFX_WRAP_EXPOSURE: usize = 0x28f_0b40;
    pub const FSR_DEBUG_FILL: usize = 0x28f_0c80;
    pub const FSR_DEBUG_DRAW: usize = 0x28f_0d50;
    pub const BIND_SRV_EXTRA: usize = 0x4d9_dcb0;
    pub const BIND_CBV: usize = 0x4da_8e20;
    pub const TRANSITION_BARRIER: usize = 0x4db_ce00;
    pub const ALLOC_CBV: usize = 0x4e3_d460;
    pub const GET_DEPTH_HOLDER: usize = 0x4e6_b070;
    pub const CTX_RESTORE_STATE: usize = 0x4e8_a9e0;
    pub const INIT_TLS: usize = 0x55d_b994;
    pub const FFX_DISPATCH: usize = 0x5f3_ffb0;

    // ── Globals & IAT slots ─────────────────────────────────────────────────
    pub const IID_PSO_1C8: usize = 0x61e_06b8;
    pub const STR_UNORDERED_MAP_TOO_LONG: usize = 0x678_0dba;
    pub const DEVICE: usize = 0x875_9d00;

    pub const FRAME_RING: usize = 0x75d_e4b0;
    pub const FRAME_TOKEN: usize = 0x75e_0e88;
    pub const FRAME_LATENCY: usize = 0xa94_390c;

    pub const IAT_BVH_BUILD_BATCHED: usize = 0x679_3f88;
    pub const IAT_BVH_SET_64BIT_MORTON: usize = 0x679_3fa8;
    pub const RTAS_TLAS_SLOTS: usize = 0x75a_4810;
    pub const RTAS_TLAS_TOGGLE: usize = 0x75a_4824;
    pub const BVH_BUILDER: usize = 0x75d_f0a8;
    pub const RTAS_POSTBUILD_BUF: usize = 0x75e_7628;

    pub const PAGER_HEAP: usize = 0x71b_faa8;
    pub const PAGER_TILE_FLAGS: usize = 0x71b_faca;
    pub const PAGER_LOCK: usize = 0x71b_fad8;
    pub const PAGER_PHYS_TABLE: usize = 0x71b_fcc0;
    pub const PAGER_NEXT_TABLE: usize = 0x71b_fcd0;
    pub const PAGER_FREE_HEAD: usize = 0x71b_fcd8;
    pub const PAGER_FREE_TAIL: usize = 0x71b_fcdc;
    pub const PAGER_FREE_COUNT: usize = 0x71b_fce0;
    pub const PAGER_QUEUE: usize = 0x71b_fce8;
    pub const WINDOW_A: usize = 0x9e1_dac0;
    pub const WINDOW_B: usize = 0x9e1_dad0;

    pub const RING_RESOURCE: usize = 0x75d_f108;
    pub const RING_BASE: usize = 0x75d_f1b8;
    pub const RING_MAX_SIZE: usize = 0x75d_f1cc;

    pub const FSR_MASK_SRV_GLOBAL: usize = 0x91a_ca08;
    pub const RENDER_WIDTH: usize = 0x99f_ecf8;
    pub const RENDER_HEIGHT: usize = 0x99f_ecfc;
    pub const VIEWPORT_BASE: usize = 0xa21_0cb8;
    pub const VIEWPORT_INDEX_B: usize = 0xa21_0d14;
    pub const POOL_RESIDENT_COUNT: usize = 0xa94_3ab8;
}

pub mod tls_field {
    pub const INIT_FLAG: usize = 0x08;
    pub const GFX_CTX: usize = 0x12a8;
    pub const THREAD_FLAGS: usize = 0x12d8;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Step5B5Kind {
    PsoBatchCompileJob = 0,
    SubmitPresentWorker = 1,
    RtasBuildBatchedGfx = 2,
    PagerCommitScatterAndTiles = 3,
    CopyTextureRegions = 4,
    FsrDispatch = 5,
}

impl Step5B5Kind {
    pub const COUNT: usize = 6;

    pub const fn needs_title_tls(self) -> bool {
        matches!(self, Self::FsrDispatch)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Step5B5Target {
    pub baked: Baked,
    pub size: u32,
    pub kind: Step5B5Kind,
}

// ── Win64 ABI function pointer types ────────────────────────────────────────
pub type VoidFn = unsafe extern "win64" fn();
pub type PtrFn = unsafe extern "win64" fn(u64);
pub type PtrRetU64Fn = unsafe extern "win64" fn(u64) -> u64;
pub type PtrRetU32Fn = unsafe extern "win64" fn(u64) -> u32;
pub type PtrRetU8Fn = unsafe extern "win64" fn(u64) -> u8;
pub type HrCheckFn = unsafe extern "win64" fn(i32);
pub type SemWaitFn = unsafe extern "win64" fn(u64, u32, *mut u64) -> u8;
pub type SemSignalFn = unsafe extern "win64" fn(u64, u64, *mut u64) -> u8;
pub type RehashFn = unsafe extern "win64" fn(u64, u64);
pub type FreeBatchJobFn = unsafe extern "win64" fn(u64, *mut u64);
pub type FrameMarkerFn = unsafe extern "win64" fn(u64, u8, u32);
pub type PostSubmitHookFn = unsafe extern "win64" fn(u64, u8);
pub type OnFrameTokenFn = unsafe extern "win64" fn(u64, u64);
pub type CmdListWaitFlagFn = unsafe extern "win64" fn(u64, u32, u8);
pub type RtasTransitionBufFn = unsafe extern "win64" fn(u64, u64, u32, u32, *const [u8; 6]);
pub type PagerUnbindPageFn = unsafe extern "win64" fn(u32) -> u32;
pub type PagerBindPageFn = unsafe extern "win64" fn(u32, u32);
pub type PagerSortScatterFn = unsafe extern "win64" fn(*mut u64, *mut u64, usize);
pub type XMemMapScatterFn = unsafe extern "win64" fn(*const u64, u32, *const u64) -> u32;
pub type RingTakeGfxFn = unsafe extern "win64" fn(u64, u32, u32) -> u64;
pub type RingReleasePageFn = unsafe extern "win64" fn(u64, u64);
pub type SubresRangeDecodeFn = unsafe extern "win64" fn(*mut [u8; 16], u64, u32);
pub type BuildCopyLocFn = unsafe extern "win64" fn(*mut D3d12TextureCopyLocation, *const [u8; 8], u32, u32, u32, u64);
pub type MemcpyFn = unsafe extern "win64" fn(u64, u64, u64) -> u64;
pub type TexCreateStagingFn =
    unsafe extern "win64" fn(u64, *const [u8; 16], u8, u32, u64, u32, u8, *const [u8; 16], u64, u64) -> u64;
pub type BufCreateStagingFn =
    unsafe extern "win64" fn(u32, u32, u8, u32, u32, u8, u8, u8, u64) -> u64;
pub type DeferDestroyAllocFn = unsafe extern "win64" fn(u32) -> u64;
pub type DispatchComputeFn = unsafe extern "win64" fn(u64, i32, i32, u32);
pub type FsrPreDispatchFn = unsafe extern "win64" fn(u64, u64);
pub type FsrSetPhaseDimsFn = unsafe extern "win64" fn(u64, u32, u32);
pub type FfxWrapTexFn = unsafe extern "win64" fn(*mut [u8; 48], u64, u32);
pub type FsrDebugFillFn = unsafe extern "win64" fn(u64, u32);
pub type BindSrvExtraFn = unsafe extern "win64" fn(u64, u32, u32);
pub type AllocCbvFn = unsafe extern "win64" fn(u64, u32, u64, u32) -> u64;
pub type BindCbvFn = unsafe extern "win64" fn(u64, u32, u64);
pub type TransitionBarrierFn = unsafe extern "win64" fn(u64, u8, u64, *const [u8; 6], u16);
pub type GetDepthHolderFn = unsafe extern "win64" fn() -> u64;
pub type FfxDispatchFn = unsafe extern "win64" fn(u64, *const FfxDispatchDescUpscale) -> u32;

// COM & IAT function pointer types.
type ComCreatePso1c8Fn = unsafe extern "win64" fn(u64, u64, u64, *mut u64) -> i32;
type ComExecuteCmdListsXFn = unsafe extern "win64" fn(u64, u32, *const u64, u64, u32);
type ComCallbackV0Fn = unsafe extern "win64" fn(u64, u64);
type ComWaitFrameEventXFn = unsafe extern "win64" fn(u64, u32, u32, u32, u32, *mut u64) -> i32;
type ComPresentXFn = unsafe extern "win64" fn(u64, u32, *const PresentPlaneParams, *const PresentParams) -> i32;
type ComQueueSignalFn = unsafe extern "win64" fn(u64, u64, u64) -> i32;
type ComResourceBarrierFn = unsafe extern "win64" fn(u64, u32, *const [u64; 4]);
type ComCopyBufferRegionFn = unsafe extern "win64" fn(u64, u64, u64, u64, u64, u64);
type ComCopyTextureRegionXFn =
    unsafe extern "win64" fn(u64, *const D3d12TextureCopyLocation, u32, u32, u32, *const D3d12TextureCopyLocation, *const D3d12Box, u32);
type ComCopyResourceXFn = unsafe extern "win64" fn(u64, u64, u64, u32);
type ComDestroyV0Fn = unsafe extern "win64" fn(u64, u32);
type ComQueueTileMapF8Fn = unsafe extern "win64" fn(u64, u32, *const PagerTileOp, u64, u32, u32);
type BvhSet64BitMortonFn = unsafe extern "win64" fn(u64, u8);
type BvhBuildBatchedFn = unsafe extern "win64" fn(u64, u64, u32, *const c_void);

// ── Repr(C) structs verified against scarlett.exe disassembly ───────────────

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PresentPlaneParams {
    pub token: u64,
    pub resource_count: u32,
    pub _pad0: u32,
    pub resource_ptr: u64,
    pub src_rect_ptr: u64,
    pub color_rect_ptr: u64,
    pub flags: u32,
    pub _pad1: u32,
    pub _reserved: [u64; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PresentParams {
    pub words: [u32; 8],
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

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PagerTileRange {
    pub flags: u32,
    pub tile_offset: u32,
    pub count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PagerTileOp {
    pub va_window_b: u64,
    pub num_ranges: u32,
    pub _pad0: u32,
    pub ranges: *const PagerTileRange,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12TextureCopyLocation {
    pub resource: u64,
    pub kind: u32,
    pub _pad0: u32,
    pub offset_or_subresource: u64,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12Box {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfxDispatchDescUpscale {
    pub header_type: u64,                        // +0x000 (0x10001)
    pub header_next: u64,                        // +0x008 (0)
    pub command_list: u64,                       // +0x010
    pub color: [u8; 48],                         // +0x018
    pub depth: [u8; 48],                         // +0x048
    pub motion_vectors: [u8; 48],                // +0x078
    pub exposure: [u8; 48],                      // +0x0a8
    pub reactive: [u8; 48],                      // +0x0d8
    pub transparency_and_composition: [u8; 48],  // +0x108
    pub output: [u8; 48],                        // +0x138
    pub jitter_offset: [f32; 2],                 // +0x168
    pub motion_vector_scale: [f32; 2],           // +0x170
    pub render_size: [u32; 2],                   // +0x178
    pub upscale_size: [u32; 2],                  // +0x180
    pub enable_sharpening: u8,                   // +0x188
    pub _pad_sharp: [u8; 3],                     // +0x189
    pub sharpness: f32,                          // +0x18c
    pub frame_time_delta: f32,                   // +0x190
    pub pre_exposure: f32,                       // +0x194
    pub reset: u8,                               // +0x198
    pub _pad_reset: [u8; 3],                     // +0x199
    pub camera_near: f32,                        // +0x19c
    pub camera_far: f32,                         // +0x1a0
    pub camera_fov_y: f32,                       // +0x1a4
    pub view_space_to_meters: f32,               // +0x1a8
    pub flags: u32,                              // +0x1ac
}

impl Default for FfxDispatchDescUpscale {
    fn default() -> Self {
        Self {
            header_type: 0,
            header_next: 0,
            command_list: 0,
            color: [0; 48],
            depth: [0; 48],
            motion_vectors: [0; 48],
            exposure: [0; 48],
            reactive: [0; 48],
            transparency_and_composition: [0; 48],
            output: [0; 48],
            jitter_offset: [0.0; 2],
            motion_vector_scale: [0.0; 2],
            render_size: [0; 2],
            upscale_size: [0; 2],
            enable_sharpening: 0,
            _pad_sharp: [0; 3],
            sharpness: 0.0,
            frame_time_delta: 0.0,
            pre_exposure: 0.0,
            reset: 0,
            _pad_reset: [0; 3],
            camera_near: 0.0,
            camera_far: 0.0,
            camera_fov_y: 0.0,
            view_space_to_meters: 0.0,
            flags: 0,
        }
    }
}

const _: () = assert!(std::mem::size_of::<PresentPlaneParams>() == 0x48);
const _: () = assert!(std::mem::size_of::<PresentParams>() == 0x20);
const _: () = assert!(std::mem::size_of::<RtasBuildDesc>() == 0x50);
const _: () = assert!(std::mem::size_of::<RtasPostbuildInfoDesc>() == 0x10);
const _: () = assert!(std::mem::size_of::<PagerTileRange>() == 0x0c);
const _: () = assert!(std::mem::size_of::<PagerTileOp>() == 0x18);
const _: () = assert!(std::mem::size_of::<D3d12TextureCopyLocation>() == 0x30);
const _: () = assert!(std::mem::size_of::<D3d12Box>() == 0x18);
const _: () = assert!(std::mem::size_of::<FfxDispatchDescUpscale>() == 0x1b0);

// ── Memory, COM, IAT & bit-packed freelist helpers ──────────────────────────

#[inline]
unsafe fn read_u8(addr: usize) -> u8 {
    unsafe { (addr as *const u8).read_unaligned() }
}
#[inline]
unsafe fn read_u16(addr: usize) -> u16 {
    unsafe { (addr as *const u16).read_unaligned() }
}
#[inline]
unsafe fn read_u32(addr: usize) -> u32 {
    unsafe { (addr as *const u32).read_unaligned() }
}
#[inline]
unsafe fn read_i32(addr: usize) -> i32 {
    unsafe { (addr as *const i32).read_unaligned() }
}
#[inline]
unsafe fn read_u64(addr: usize) -> u64 {
    unsafe { (addr as *const u64).read_unaligned() }
}
#[inline]
unsafe fn read_f32(addr: usize) -> f32 {
    f32::from_bits(unsafe { read_u32(addr) })
}
#[inline]
unsafe fn write_u8(addr: usize, val: u8) {
    unsafe { (addr as *mut u8).write_unaligned(val) };
}
#[inline]
unsafe fn write_u16(addr: usize, val: u16) {
    unsafe { (addr as *mut u16).write_unaligned(val) };
}
#[inline]
unsafe fn write_u32(addr: usize, val: u32) {
    unsafe { (addr as *mut u32).write_unaligned(val) };
}
#[inline]
unsafe fn write_u64(addr: usize, val: u64) {
    unsafe { (addr as *mut u64).write_unaligned(val) };
}
#[inline]
unsafe fn write_f32(addr: usize, val: f32) {
    unsafe { write_u32(addr, val.to_bits()) };
}
#[inline]
unsafe fn vtable_fn<T: Copy>(obj: u64, slot_bytes: usize) -> T {
    let vtbl = unsafe { read_u64(obj as usize) } as usize;
    let fp = unsafe { read_u64(vtbl + slot_bytes) } as usize;
    unsafe { std::mem::transmute_copy(&fp) }
}
#[inline]
unsafe fn iat_fn<T: Copy>(iat_slot: usize) -> T {
    let fp = unsafe { read_u64(iat_slot) } as usize;
    unsafe { std::mem::transmute_copy(&fp) }
}

/// Bit-packed 3x21-bit freelist / physical-table entry reader (`idx / 3`, `(idx % 3) * 21`).
#[inline]
pub unsafe fn packed21_read(table: usize, idx: u32) -> u32 {
    let word = (idx / 3) as usize;
    let shift = (idx % 3) * 21;
    ((unsafe { read_u64(table + word * 8) } >> shift) & 0x1f_ffff) as u32
}

/// Bit-packed 3x21-bit freelist entry writer (`idx / 3`, `(idx % 3) * 21`).
#[inline]
pub unsafe fn packed21_write(table: usize, idx: u32, val: u32) {
    let word = (idx / 3) as usize;
    let shift = (idx % 3) * 21;
    let mask = 0x1f_ffffu64 << shift;
    let cur = unsafe { read_u64(table + word * 8) };
    let next = (cur & !mask) | (((val & 0x1f_ffff) as u64) << shift);
    unsafe { write_u64(table + word * 8, next) };
}

/// Exact fast-spin + fallback semaphore acquire (`count >= 1` in upper 32 bits, `0x6180`).
#[inline]
unsafe fn sem_acquire_one(sem_addr: usize, sem_wait: SemWaitFn) {
    let sem = unsafe { &*(sem_addr as *const AtomicU64) };
    let init = sem.load(Ordering::Acquire);
    let mut cur = sem.load(Ordering::Acquire);
    let mut spins = ((init as u32) >> 7) & 0x00ff_ffff;
    while spins != 0 {
        if (cur as i64) >= 0x1_0000_0000i64 {
            let next = cur.wrapping_sub(0x1_0000_0000);
            match sem.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        } else {
            std::hint::spin_loop();
            cur = sem.load(Ordering::Acquire);
        }
        spins -= 1;
    }
    loop {
        let mut observed = sem.load(Ordering::Acquire);
        loop {
            if (observed as i64) >= 0x1_0000_0000i64 {
                let next = observed.wrapping_sub(0x1_0000_0000);
                match sem.compare_exchange_weak(observed, next, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => return,
                    Err(_) => break,
                }
            } else {
                let woken = unsafe { sem_wait(sem_addr as u64, 1, &mut observed) };
                if woken != 0 {
                    return;
                }
            }
        }
    }
}

/// Exact fast-path CAS + fallback semaphore release (`count` in upper 32 bits, `0x62d0`).
#[inline]
unsafe fn sem_release_n(sem_addr: usize, count: u64, sem_signal: SemSignalFn) {
    let sem = unsafe { &*(sem_addr as *const AtomicU64) };
    let delta = count << 32;
    let mut observed = sem.load(Ordering::Acquire);
    loop {
        if (observed as i64) >= 0 {
            let next = observed.wrapping_add(delta);
            match sem.compare_exchange_weak(observed, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return,
                Err(actual) => observed = actual,
            }
        } else {
            let woken = unsafe { sem_signal(sem_addr as u64, count, &mut observed) };
            if woken != 0 {
                return;
            }
        }
    }
}

/// Computes `((v + 15) / 16)` matching signed x86 `sar` with negative bias (`0x28efd4f`).
#[inline]
pub const fn div16_ceil_signed(v: i32) -> i32 {
    let a = v.wrapping_add(15);
    if a >= 0 {
        a >> 4
    } else {
        v.wrapping_add(30) >> 4
    }
}

/// Checks whether a texture resource descriptor uses planar/MSAA layout requiring multi-subresource copy.
#[inline]
unsafe fn is_special_tex_layout(obj: usize) -> bool {
    let w_e = unsafe { read_u16(obj + 0x0e) };
    if w_e != 0x100 && (w_e & 0x200) == 0 {
        return false;
    }
    let kind = (unsafe { read_u8(obj + 0x10) } >> 3) & 3;
    matches!(kind, 1 | 2)
}

/// Title helper table for all 6 Step 5 Batch 5 native entries.
#[derive(Clone, Copy)]
pub struct Step5B5Title {
    pub event_set: PtrFn,
    pub sem_wait: SemWaitFn,
    pub sem_signal: SemSignalFn,
    pub rdev_check_hresult_fatal: HrCheckFn,
    pub pso_hash_key: PtrRetU64Fn,
    pub xmem_new16: PtrRetU64Fn,
    pub pso_hash_rehash: RehashFn,
    pub free_batch_job: FreeBatchJobFn,
    pub xlength_error: PtrFn,

    pub lock_release: PtrFn,
    pub lock_acquire: PtrFn,
    pub frame_marker: FrameMarkerFn,
    pub flush_state_reset: PtrFn,
    pub post_submit_hook: PostSubmitHookFn,
    pub on_frame_token: OnFrameTokenFn,
    pub present_check: PtrRetU8Fn,
    pub pre_present: PtrFn,
    pub post_present: PtrFn,

    pub cmdlist_wait_flag: CmdListWaitFlagFn,
    pub cmdlist_submit_gfx: PtrFn,
    pub cmdlist_open_gfx: PtrFn,
    pub rtas_transition_buf_gfx: RtasTransitionBufFn,
    pub flush_gfx_barriers: PtrFn,
    pub cmdlist_need_flush_gfx: PtrRetU8Fn,

    pub pager_lock_fn: PtrFn,
    pub pager_unlock_fn: PtrFn,
    pub pager_unbind_page: PagerUnbindPageFn,
    pub pager_sort_scatter: PagerSortScatterFn,
    pub pager_bind_page: PagerBindPageFn,
    pub xmem_map_phys_pages_scatter: XMemMapScatterFn,

    pub defer_destroy_alloc: DeferDestroyAllocFn,
    pub buf_create_staging: BufCreateStagingFn,
    pub ring_take_gfx: RingTakeGfxFn,
    pub subres_range_decode: SubresRangeDecodeFn,
    pub ring_release_page: RingReleasePageFn,
    pub tex_unlock: PtrFn,
    pub tex_get_aux_handle: PtrRetU64Fn,
    pub tex_lock: PtrRetU8Fn,
    pub tex_create_staging: TexCreateStagingFn,
    pub build_copy_loc: BuildCopyLocFn,
    pub memcpy_fn: MemcpyFn,

    pub dispatch_compute: DispatchComputeFn,
    pub fsr_pre_dispatch: FsrPreDispatchFn,
    pub fsr_get_result: PtrRetU64Fn,
    pub ffx_init_header: PtrFn,
    pub fsr_set_phase_dims: FsrSetPhaseDimsFn,
    pub ffx_wrap_tex: FfxWrapTexFn,
    pub ffx_wrap_exposure: FfxWrapTexFn,
    pub fsr_debug_fill: FsrDebugFillFn,
    pub fsr_debug_draw: PtrFn,
    pub bind_srv_extra: BindSrvExtraFn,
    pub bind_cbv: BindCbvFn,
    pub transition_barrier: TransitionBarrierFn,
    pub alloc_cbv: AllocCbvFn,
    pub get_depth_holder: GetDepthHolderFn,
    pub ctx_restore_state: PtrFn,
    pub init_tls: VoidFn,
    pub ffx_dispatch: FfxDispatchFn,

    pub trap: fn() -> !,
}

impl Step5B5Title {
    /// Resolves every title helper relative to mapped image `base`.
    ///
    /// # Safety
    /// `base` must be the live mapped `scarlett.exe` image.
    #[cfg(windows)]
    pub unsafe fn from_image(base: usize) -> Self {
        use std::mem::transmute;
        unsafe {
            Self {
                event_set: transmute::<usize, PtrFn>(base + title_rva::EVENT_SET),
                sem_wait: transmute::<usize, SemWaitFn>(base + title_rva::SEM_WAIT),
                sem_signal: transmute::<usize, SemSignalFn>(base + title_rva::SEM_SIGNAL),
                rdev_check_hresult_fatal: transmute::<usize, HrCheckFn>(base + title_rva::RDEV_CHECK_HRESULT_FATAL),
                pso_hash_key: transmute::<usize, PtrRetU64Fn>(base + title_rva::PSO_HASH_KEY),
                xmem_new16: transmute::<usize, PtrRetU64Fn>(base + title_rva::XMEM_NEW16),
                pso_hash_rehash: transmute::<usize, RehashFn>(base + title_rva::PSO_HASH_REHASH),
                free_batch_job: transmute::<usize, FreeBatchJobFn>(base + title_rva::FREE_BATCH_JOB),
                xlength_error: transmute::<usize, PtrFn>(base + title_rva::XLENGTH_ERROR),

                lock_release: transmute::<usize, PtrFn>(base + title_rva::LOCK_RELEASE),
                lock_acquire: transmute::<usize, PtrFn>(base + title_rva::LOCK_ACQUIRE),
                frame_marker: transmute::<usize, FrameMarkerFn>(base + title_rva::FRAME_MARKER),
                flush_state_reset: transmute::<usize, PtrFn>(base + title_rva::FLUSH_STATE_RESET),
                post_submit_hook: transmute::<usize, PostSubmitHookFn>(base + title_rva::POST_SUBMIT_HOOK),
                on_frame_token: transmute::<usize, OnFrameTokenFn>(base + title_rva::ON_FRAME_TOKEN),
                present_check: transmute::<usize, PtrRetU8Fn>(base + title_rva::PRESENT_CHECK),
                pre_present: transmute::<usize, PtrFn>(base + title_rva::PRE_PRESENT),
                post_present: transmute::<usize, PtrFn>(base + title_rva::POST_PRESENT),

                cmdlist_wait_flag: transmute::<usize, CmdListWaitFlagFn>(base + title_rva::CMDLIST_WAIT_FLAG),
                cmdlist_submit_gfx: transmute::<usize, PtrFn>(base + title_rva::CMDLIST_SUBMIT_GFX),
                cmdlist_open_gfx: transmute::<usize, PtrFn>(base + title_rva::CMDLIST_OPEN_GFX),
                rtas_transition_buf_gfx: transmute::<usize, RtasTransitionBufFn>(
                    base + title_rva::RTAS_TRANSITION_BUF_GFX,
                ),
                flush_gfx_barriers: transmute::<usize, PtrFn>(base + title_rva::FLUSH_GFX_BARRIERS),
                cmdlist_need_flush_gfx: transmute::<usize, PtrRetU8Fn>(base + title_rva::CMDLIST_NEED_FLUSH_GFX),

                pager_lock_fn: transmute::<usize, PtrFn>(base + title_rva::PAGER_LOCK_FN),
                pager_unlock_fn: transmute::<usize, PtrFn>(base + title_rva::PAGER_UNLOCK_FN),
                pager_unbind_page: transmute::<usize, PagerUnbindPageFn>(base + title_rva::PAGER_UNBIND_PAGE),
                pager_sort_scatter: transmute::<usize, PagerSortScatterFn>(base + title_rva::PAGER_SORT_SCATTER),
                pager_bind_page: transmute::<usize, PagerBindPageFn>(base + title_rva::PAGER_BIND_PAGE),
                xmem_map_phys_pages_scatter: transmute::<usize, XMemMapScatterFn>(
                    base + title_rva::XMEM_MAP_PHYS_PAGES_SCATTER,
                ),

                defer_destroy_alloc: transmute::<usize, DeferDestroyAllocFn>(base + title_rva::DEFER_DESTROY_ALLOC),
                buf_create_staging: transmute::<usize, BufCreateStagingFn>(base + title_rva::BUF_CREATE_STAGING),
                ring_take_gfx: transmute::<usize, RingTakeGfxFn>(base + title_rva::RING_TAKE_GFX),
                subres_range_decode: transmute::<usize, SubresRangeDecodeFn>(base + title_rva::SUBRES_RANGE_DECODE),
                ring_release_page: transmute::<usize, RingReleasePageFn>(base + title_rva::RING_RELEASE_PAGE),
                tex_unlock: transmute::<usize, PtrFn>(base + title_rva::TEX_UNLOCK),
                tex_get_aux_handle: transmute::<usize, PtrRetU64Fn>(base + title_rva::TEX_GET_AUX_HANDLE),
                tex_lock: transmute::<usize, PtrRetU8Fn>(base + title_rva::TEX_LOCK),
                tex_create_staging: transmute::<usize, TexCreateStagingFn>(base + title_rva::TEX_CREATE_STAGING),
                build_copy_loc: transmute::<usize, BuildCopyLocFn>(base + title_rva::BUILD_COPY_LOC),
                memcpy_fn: transmute::<usize, MemcpyFn>(base + title_rva::MEMCPY_THUNK),

                dispatch_compute: transmute::<usize, DispatchComputeFn>(base + title_rva::DISPATCH_COMPUTE),
                fsr_pre_dispatch: transmute::<usize, FsrPreDispatchFn>(base + title_rva::FSR_PRE_DISPATCH),
                fsr_get_result: transmute::<usize, PtrRetU64Fn>(base + title_rva::FSR_GET_RESULT),
                ffx_init_header: transmute::<usize, PtrFn>(base + title_rva::FFX_INIT_HEADER),
                fsr_set_phase_dims: transmute::<usize, FsrSetPhaseDimsFn>(base + title_rva::FSR_SET_PHASE_DIMS),
                ffx_wrap_tex: transmute::<usize, FfxWrapTexFn>(base + title_rva::FFX_WRAP_TEX),
                ffx_wrap_exposure: transmute::<usize, FfxWrapTexFn>(base + title_rva::FFX_WRAP_EXPOSURE),
                fsr_debug_fill: transmute::<usize, FsrDebugFillFn>(base + title_rva::FSR_DEBUG_FILL),
                fsr_debug_draw: transmute::<usize, PtrFn>(base + title_rva::FSR_DEBUG_DRAW),
                bind_srv_extra: transmute::<usize, BindSrvExtraFn>(base + title_rva::BIND_SRV_EXTRA),
                bind_cbv: transmute::<usize, BindCbvFn>(base + title_rva::BIND_CBV),
                transition_barrier: transmute::<usize, TransitionBarrierFn>(base + title_rva::TRANSITION_BARRIER),
                alloc_cbv: transmute::<usize, AllocCbvFn>(base + title_rva::ALLOC_CBV),
                get_depth_holder: transmute::<usize, GetDepthHolderFn>(base + title_rva::GET_DEPTH_HOLDER),
                ctx_restore_state: transmute::<usize, PtrFn>(base + title_rva::CTX_RESTORE_STATE),
                init_tls: transmute::<usize, VoidFn>(base + title_rva::INIT_TLS),
                ffx_dispatch: transmute::<usize, FfxDispatchFn>(base + title_rva::FFX_DISPATCH),

                trap: default_trap,
            }
        }
    }
}

#[cfg(windows)]
fn default_trap() -> ! {
    // SAFETY: matches retail `int3` fatal invariant trap in `scarlett.exe`.
    unsafe { core::arch::asm!("int3", options(noreturn)) }
}

/// Resolved global/IAT addresses in one mapped title image (or synthetic test block).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Addresses {
    pub iid_pso_1c8: usize,
    pub str_unordered_map_too_long: usize,
    pub device: usize,

    pub frame_ring: usize,
    pub frame_token: usize,
    pub frame_latency: usize,

    pub iat_bvh_build_batched: usize,
    pub iat_bvh_set_64bit_morton: usize,
    pub rtas_tlas_slots: usize,
    pub rtas_tlas_toggle: usize,
    pub bvh_builder: usize,
    pub rtas_postbuild_buf: usize,

    pub pager_heap: usize,
    pub pager_tile_flags: usize,
    pub pager_lock: usize,
    pub pager_phys_table: usize,
    pub pager_next_table: usize,
    pub pager_free_head: usize,
    pub pager_free_tail: usize,
    pub pager_free_count: usize,
    pub pager_queue: usize,
    pub window_a: usize,
    pub window_b: usize,

    pub ring_resource: usize,
    pub ring_base: usize,
    pub ring_max_size: usize,

    pub fsr_mask_srv_global: usize,
    pub render_width: usize,
    pub render_height: usize,
    pub viewport_base: usize,
    pub viewport_index_b: usize,
    pub pool_resident_count: usize,
}

impl Addresses {
    pub const fn from_image(base: usize) -> Self {
        Self {
            iid_pso_1c8: base + title_rva::IID_PSO_1C8,
            str_unordered_map_too_long: base + title_rva::STR_UNORDERED_MAP_TOO_LONG,
            device: base + title_rva::DEVICE,

            frame_ring: base + title_rva::FRAME_RING,
            frame_token: base + title_rva::FRAME_TOKEN,
            frame_latency: base + title_rva::FRAME_LATENCY,

            iat_bvh_build_batched: base + title_rva::IAT_BVH_BUILD_BATCHED,
            iat_bvh_set_64bit_morton: base + title_rva::IAT_BVH_SET_64BIT_MORTON,
            rtas_tlas_slots: base + title_rva::RTAS_TLAS_SLOTS,
            rtas_tlas_toggle: base + title_rva::RTAS_TLAS_TOGGLE,
            bvh_builder: base + title_rva::BVH_BUILDER,
            rtas_postbuild_buf: base + title_rva::RTAS_POSTBUILD_BUF,

            pager_heap: base + title_rva::PAGER_HEAP,
            pager_tile_flags: base + title_rva::PAGER_TILE_FLAGS,
            pager_lock: base + title_rva::PAGER_LOCK,
            pager_phys_table: base + title_rva::PAGER_PHYS_TABLE,
            pager_next_table: base + title_rva::PAGER_NEXT_TABLE,
            pager_free_head: base + title_rva::PAGER_FREE_HEAD,
            pager_free_tail: base + title_rva::PAGER_FREE_TAIL,
            pager_free_count: base + title_rva::PAGER_FREE_COUNT,
            pager_queue: base + title_rva::PAGER_QUEUE,
            window_a: base + title_rva::WINDOW_A,
            window_b: base + title_rva::WINDOW_B,

            ring_resource: base + title_rva::RING_RESOURCE,
            ring_base: base + title_rva::RING_BASE,
            ring_max_size: base + title_rva::RING_MAX_SIZE,

            fsr_mask_srv_global: base + title_rva::FSR_MASK_SRV_GLOBAL,
            render_width: base + title_rva::RENDER_WIDTH,
            render_height: base + title_rva::RENDER_HEIGHT,
            viewport_base: base + title_rva::VIEWPORT_BASE,
            viewport_index_b: base + title_rva::VIEWPORT_INDEX_B,
            pool_resident_count: base + title_rva::POOL_RESIDENT_COUNT,
        }
    }
}

pub struct Step5B5Runtime {
    pub title: Step5B5Title,
    pub at: Addresses,
}

unsafe impl Sync for Step5B5Runtime {}
unsafe impl Send for Step5B5Runtime {}

impl Step5B5Runtime {
    pub fn new(title: Step5B5Title, at: Addresses) -> Self {
        Self { title, at }
    }

    /// `0x24774c0` (`1480 B`): async PSO batch compiler worker job.
    pub unsafe fn run_pso_batch_compile_job(&self, job: u64) -> u8 {
        unsafe {
            let job_addr = job as usize;
            let mgr = read_u64(job_addr + 0x10) as usize;
            let mut cur = read_u64(job_addr + 0x28) as usize;
            let end = read_u64(job_addr + 0x30) as usize;

            if cur != end {
                let root_sig = read_u64(job_addr + 0x20);
                let map_obj = read_u64(job_addr + 0x18) as usize;
                let lock_word = &*((mgr + 0x2c8) as *const AtomicU32);
                let reader_sem = mgr + 0x2d0;
                let writer_sem = mgr + 0x2d8;

                while cur != end {
                    write_u64(cur + 0x40, root_sig);
                    let dev = read_u64(self.at.device);
                    let create_pso: ComCreatePso1c8Fn = vtable_fn(dev, 0x1c8);
                    let mut out_pso: u64 = 0;
                    let hr = create_pso(dev, (cur + 0x40) as u64, self.at.iid_pso_1c8 as u64, &mut out_pso);
                    (self.title.rdev_check_hresult_fatal)(hr);

                    if hr >= 0 {
                        let mut cur_lock = lock_word.load(Ordering::Acquire);
                        loop {
                            if (cur_lock & 0x0100_00ff) == 0 {
                                match lock_word.compare_exchange_weak(
                                    cur_lock,
                                    cur_lock | 0x0100_0000,
                                    Ordering::AcqRel,
                                    Ordering::Acquire,
                                ) {
                                    Ok(_) => break,
                                    Err(actual) => cur_lock = actual,
                                }
                            } else {
                                match lock_word.compare_exchange_weak(
                                    cur_lock,
                                    cur_lock.wrapping_add(0x0001_0000),
                                    Ordering::AcqRel,
                                    Ordering::Acquire,
                                ) {
                                    Ok(_) => {
                                        sem_acquire_one(writer_sem, self.title.sem_wait);
                                        cur_lock = lock_word.load(Ordering::Acquire);
                                    }
                                    Err(actual) => cur_lock = actual,
                                }
                            }
                        }

                        let key = read_u64(cur + 0x18);
                        let mut entry_buf = [0u8; 56];
                        entry_buf[0..8].copy_from_slice(&key.to_le_bytes());
                        entry_buf[8..16].copy_from_slice(&0u64.to_le_bytes());
                        std::ptr::copy_nonoverlapping((cur + 0x20) as *const u8, entry_buf.as_mut_ptr().add(16), 32);
                        entry_buf[48..56].copy_from_slice(&(out_pso >> 1).to_le_bytes());

                        let hash = (self.title.pso_hash_key)(entry_buf.as_ptr() as u64);
                        let mut mask = read_u64(map_obj + 0x40);
                        let mut vec = read_u64(map_obj + 0x28) as usize;
                        let mut head = read_u64(map_obj + 0x18) as usize;
                        let mut bucket = (hash & mask) as usize;
                        let mut b_last = read_u64(vec + (bucket * 2 + 1) * 8) as usize;

                        let mut already_present = false;
                        let mut ins_pos = head;
                        if b_last != head {
                            if key == read_u64(b_last + 0x10) {
                                already_present = true;
                            } else {
                                let b_first = read_u64(vec + bucket * 16) as usize;
                                let mut walk = b_last;
                                while walk != b_first {
                                    walk = read_u64(walk + 8) as usize;
                                    if key == read_u64(walk + 0x10) {
                                        already_present = true;
                                        break;
                                    }
                                }
                                ins_pos = walk;
                            }
                        }

                        if !already_present {
                            let old_size = read_u64(map_obj + 0x20);
                            if old_size == 0x038e_38e3_8e38_e38e {
                                (self.title.xlength_error)(self.at.str_unordered_map_too_long as u64);
                                (self.title.trap)();
                            }
                            let node = (self.title.xmem_new16)(0x48) as usize;
                            std::ptr::copy_nonoverlapping(entry_buf.as_ptr(), (node + 0x10) as *mut u8, 56);

                            let new_size = old_size + 1;
                            let max_load = read_f32(map_obj + 0x10);
                            let buckets = read_u64(map_obj + 0x48);
                            let new_size_f = new_size as f32;
                            let buckets_f = buckets as f32;

                            if (new_size_f / buckets_f) > max_load {
                                let needed = (new_size_f / max_load).ceil() as u64;
                                let target = if needed < 9 { 8 } else { needed };
                                let rehash_n = if buckets < target {
                                    if buckets < 0x200 {
                                        (buckets.wrapping_mul(8)).max(target)
                                    } else {
                                        target
                                    }
                                } else {
                                    buckets
                                };
                                (self.title.pso_hash_rehash)((map_obj + 0x10) as u64, rehash_n);

                                mask = read_u64(map_obj + 0x40);
                                vec = read_u64(map_obj + 0x28) as usize;
                                head = read_u64(map_obj + 0x18) as usize;
                                bucket = (hash & mask) as usize;
                                b_last = read_u64(vec + (bucket * 2 + 1) * 8) as usize;
                                if b_last == head {
                                    ins_pos = head;
                                } else if key == read_u64(b_last + 0x10) {
                                    ins_pos = read_u64(b_last) as usize;
                                } else {
                                    let b_first = read_u64(vec + bucket * 16) as usize;
                                    let mut walk = b_last;
                                    loop {
                                        if walk == b_first {
                                            ins_pos = walk;
                                            break;
                                        }
                                        walk = read_u64(walk + 8) as usize;
                                        if key == read_u64(walk + 0x10) {
                                            ins_pos = read_u64(walk) as usize;
                                            break;
                                        }
                                    }
                                }
                            }

                            let prev = read_u64(ins_pos + 8) as usize;
                            write_u64(map_obj + 0x20, read_u64(map_obj + 0x20).wrapping_add(1));
                            write_u64(node, ins_pos as u64);
                            write_u64(node + 8, prev as u64);
                            write_u64(prev, node as u64);
                            write_u64(ins_pos + 8, node as u64);

                            let first_slot = vec + bucket * 16;
                            let last_slot = vec + (bucket * 2 + 1) * 8;
                            let cur_first = read_u64(first_slot) as usize;
                            if cur_first == head {
                                write_u64(first_slot, node as u64);
                                write_u64(last_slot, node as u64);
                            } else if cur_first == ins_pos {
                                write_u64(first_slot, node as u64);
                            } else if b_last == prev {
                                write_u64(last_slot, node as u64);
                            }
                        }

                        let mut prev_lock = lock_word.load(Ordering::Acquire);
                        loop {
                            match lock_word.compare_exchange_weak(
                                prev_lock,
                                prev_lock & 0xfeff_ffff,
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            ) {
                                Ok(_) => break,
                                Err(actual) => prev_lock = actual,
                            }
                        }

                        if (prev_lock & 0x00ff_0000) != 0 {
                            let mut w = prev_lock & 0xfeff_ffff;
                            while (w & 0x00ff_0000) != 0 {
                                match lock_word.compare_exchange_weak(
                                    w,
                                    w.wrapping_sub(0x0001_0000),
                                    Ordering::AcqRel,
                                    Ordering::Acquire,
                                ) {
                                    Ok(_) => {
                                        sem_release_n(writer_sem, 1, self.title.sem_signal);
                                        break;
                                    }
                                    Err(actual) => w = actual,
                                }
                            }
                        } else if (prev_lock & 0x0000_ff00) != 0 {
                            let mut r = lock_word.load(Ordering::Acquire);
                            loop {
                                match lock_word.compare_exchange_weak(
                                    r,
                                    r & 0xffff_00ff,
                                    Ordering::AcqRel,
                                    Ordering::Acquire,
                                ) {
                                    Ok(_) => break,
                                    Err(actual) => r = actual,
                                }
                            }
                            let wake_readers = ((r >> 8) & 0xff) as u64;
                            if wake_readers != 0 {
                                sem_release_n(reader_sem, wake_readers, self.title.sem_signal);
                            }
                        }
                    }

                    cur = read_u64(cur) as usize;
                }
            }

            let refcnt = &*((mgr + 0x540) as *const AtomicU32);
            let old = refcnt.fetch_sub(1, Ordering::AcqRel);
            if old == 0x8000_0001 {
                (self.title.event_set)(read_u64(mgr + 0x548));
            }
            let mut job_copy = job;
            (self.title.free_batch_job)((mgr + 0x4d0) as u64, &mut job_copy);
            1
        }
    }

    /// `0x2481e90` (`1987 B`): GPU command submission & PresentX worker thread loop.
    pub unsafe fn run_submit_present_worker(&self, worker: u64) {
        unsafe {
            let w = worker as usize;
            let free_sem = w + 0x08;
            let ring_entries = w + 0x10;
            let lock = (w + 0x1b10) as u64;
            let in_sem = w + 0x1b38;
            let present_sem = w + 0x1be8;

            let mut batch_lists = [0u64; 256];
            let mut batch_cb_objs = [0u64; 256];
            let mut batch_cb_args = [0u64; 256];

            loop {
                sem_acquire_one(in_sem, self.title.sem_wait);
                (self.title.lock_acquire)(lock);

                let mut read_idx = read_u32(w + 0x1b2c).wrapping_add(1);
                if read_idx == 0x60 {
                    read_idx = 0;
                }
                write_u32(w + 0x1b2c, read_idx);

                let entry = ring_entries + (read_idx as usize) * 0x48;
                let queue = read_u64(entry);
                let flag_byte = read_u8(entry + 0x08);
                let ring_buf = read_u64(entry + 0x10) as usize;
                let ring_cap = read_u32(entry + 0x18) as usize;
                let start_idx = read_u32(entry + 0x1c) as usize;
                let item_count = read_u32(entry + 0x20) as usize;
                let done_sem = read_u64(entry + 0x28) as usize;
                let signal_fence = read_u64(entry + 0x30);
                let done_val_ptr = read_u64(entry + 0x38) as usize;
                let signal_val = read_u64(entry + 0x40);

                write_u32(w + 0x1b30, read_u32(w + 0x1b30).wrapping_sub(1));
                (self.title.lock_release)(lock);

                sem_release_n(free_sem, 1, self.title.sem_signal);

                if queue == 0 {
                    return;
                }

                let wrap_end = ring_buf + ring_cap * 0x50;
                let mut cur = ring_buf + start_idx * 0x50;
                let raw_end = cur + item_count * 0x50;
                let end = if raw_end <= wrap_end {
                    raw_end
                } else {
                    raw_end - ring_cap * 0x50
                };

                if cur != end {
                    let mut batch_len: usize = 0;

                    loop {
                        let item = cur;
                        let step = item + 0x50;
                        let mut next_cur = if step == end || step < wrap_end { step } else { ring_buf };
                        let kind = read_u8(item);

                        let is_last;
                        let flush_now;
                        if kind > 1 {
                            flush_now = batch_len != 0;
                            is_last = next_cur == end;
                        } else if read_u8(item + 0x28) != 0 && batch_len != 0 {
                            next_cur = item;
                            flush_now = true;
                            is_last = next_cur == end;
                        } else if kind == 0 {
                            batch_lists[batch_len] = read_u64(item + 0x08);
                            batch_cb_objs[batch_len] = read_u64(item + 0x18);
                            batch_cb_args[batch_len] = read_u64(item + 0x10);
                            batch_len += 1;
                            if read_u8(item + 0x28) != 0 {
                                (self.title.post_submit_hook)(queue, flag_byte);
                            }
                            is_last = next_cur == end;
                            flush_now = batch_len >= 0x100 || (is_last && batch_len != 0);
                        } else {
                            if read_u8(item + 0x28) != 0 {
                                (self.title.post_submit_hook)(queue, flag_byte);
                            }
                            is_last = next_cur == end;
                            flush_now = batch_len != 0 && is_last;
                        }

                        if flush_now {
                            let exec_fn: ComExecuteCmdListsXFn = vtable_fn(queue, 0x118);
                            exec_fn(
                                queue,
                                batch_len as u32,
                                batch_lists.as_ptr(),
                                read_u64(self.at.frame_token),
                                3,
                            );
                            for i in 0..batch_len {
                                let cb_obj = batch_cb_objs[i];
                                let cb_fn: ComCallbackV0Fn = vtable_fn(cb_obj, 0x00);
                                cb_fn(cb_obj, batch_cb_args[i]);
                            }
                            batch_len = 0;
                        }

                        if kind != 0 {
                            match kind {
                                1 => {
                                    if read_u64(item + 0x08) != 0 {
                                        let cb_obj = read_u64(item + 0x18);
                                        let cb_fn: ComCallbackV0Fn = vtable_fn(cb_obj, 0x00);
                                        cb_fn(cb_obj, read_u64(item + 0x10));
                                    }
                                }
                                3 => {
                                    let tok = read_u64(item + 0x08);
                                    if tok != 0 {
                                        write_u64(self.at.frame_token, tok);
                                    } else {
                                        write_u64(self.at.frame_token, 0);
                                        let dev = read_u64(self.at.device);
                                        let wait_fn: ComWaitFrameEventXFn = vtable_fn(dev, 0x280);
                                        let hr = wait_fn(dev, 0, 0, 0, 2, self.at.frame_token as *mut u64);
                                        if hr < 0 {
                                            (self.title.trap)();
                                        }
                                        let frame_idx = read_u64(item + 0x10);
                                        let live_tok = read_u64(self.at.frame_token);
                                        (self.title.on_frame_token)(live_tok, frame_idx);
                                        if frame_idx != u64::MAX {
                                            let slot = ((frame_idx & 0xf) as usize) * 0x90;
                                            write_u64(self.at.frame_ring + slot + 8, read_u64(self.at.frame_token));
                                        }
                                    }
                                    (self.title.post_submit_hook)(queue, flag_byte);
                                }
                                _ => {
                                    let mode_ptr = (item + 0x3c) as u64;
                                    if (self.title.present_check)(mode_ptr) != 0 {
                                        (self.title.flush_state_reset)(mode_ptr);
                                    }
                                    let color_rect: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
                                    let plane_count = read_u32(item + 0x38) as usize;
                                    let mut rects = [[0u32; 4]; 2];
                                    let mut planes = [PresentPlaneParams::default(); 2];
                                    let live_tok = read_u64(self.at.frame_token);
                                    for i in 0..plane_count.min(2) {
                                        let p_src = item + 0x08 + i * 0x18;
                                        rects[i] = [0, 0, read_u32(p_src + 0x0c), read_u32(p_src + 0x10)];
                                        planes[i] = PresentPlaneParams {
                                            token: live_tok,
                                            resource_count: 1,
                                            _pad0: 0,
                                            resource_ptr: p_src as u64,
                                            src_rect_ptr: rects[i].as_ptr() as u64,
                                            color_rect_ptr: color_rect.as_ptr() as u64,
                                            flags: read_u32(p_src + 0x08),
                                            _pad1: 0,
                                            _reserved: [0; 3],
                                        };
                                    }
                                    let mut pparams = PresentParams::default();
                                    pparams.words[6] = u32::from(read_u8(item + 0x3e) == 0);

                                    let frame_id = read_u64(item + 0x48);
                                    (self.title.pre_present)(frame_id);
                                    (self.title.frame_marker)(frame_id, 5, 0);

                                    let latency = read_u32(self.at.frame_latency) as u64;
                                    let wait_idx = frame_id.wrapping_sub(latency);
                                    if wait_idx != u64::MAX {
                                        let slot = ((wait_idx & 0xf) as usize) * 0x90;
                                        let mut wait_tok = read_u64(self.at.frame_ring + slot + 8);
                                        if wait_tok != 0 {
                                            let dev = read_u64(self.at.device);
                                            let wait_fn: ComWaitFrameEventXFn = vtable_fn(dev, 0x280);
                                            let hr = wait_fn(dev, 2, u32::MAX, 0, 0, &mut wait_tok);
                                            (self.title.rdev_check_hresult_fatal)(hr);
                                        }
                                    }

                                    let present_fn: ComPresentXFn = vtable_fn(queue, 0x100);
                                    let hr = present_fn(queue, plane_count as u32, planes.as_ptr(), &pparams);
                                    (self.title.rdev_check_hresult_fatal)(hr);

                                    (self.title.frame_marker)(frame_id, 6, 0);
                                    (self.title.post_present)(frame_id);
                                    write_u64(self.at.frame_token, 0);

                                    if read_u8(item + 0x44) == 1 {
                                        sem_release_n(present_sem, 1, self.title.sem_signal);
                                    }
                                }
                            }
                        }

                        cur = next_cur;
                        if is_last {
                            break;
                        }
                    }
                }

                if done_sem != 0 {
                    sem_release_n(done_sem, item_count as u64, self.title.sem_signal);
                }
                if signal_fence != 0 {
                    let sig_fn: ComQueueSignalFn = vtable_fn(queue, 0x80);
                    let hr = sig_fn(queue, signal_fence, signal_val);
                    (self.title.rdev_check_hresult_fatal)(hr);
                }
                if done_val_ptr != 0 {
                    write_u64(done_val_ptr, signal_val);
                }
            }
        }
    }

    /// `0x2490110` (`1993 B`): graphics-context batched RTAS build (exact twin of `0xfe4e50`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_rtas_build_batched_gfx(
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
            (self.title.flush_gfx_barriers)(cmdbuf);

            if mode_flag == 0 {
                let next_toggle = (!read_u32(self.at.rtas_tlas_toggle)) & 1;
                write_u32(self.at.rtas_tlas_toggle, next_toggle);
                write_u64(self.at.rtas_tlas_slots + (next_toggle as usize) * 8, 0);
            } else {
                let mut l0 = read_u64((cmdbuf as usize) + 0x48);
                if l0 == 0 {
                    (self.title.cmdlist_open_gfx)(cmdbuf);
                    l0 = read_u64((cmdbuf as usize) + 0x48);
                }
                let barrier_fn: ComResourceBarrierFn = vtable_fn(l0, 0xd0);
                barrier_fn(l0, 1, &uav_barrier);
            }

            let mut list = read_u64((cmdbuf as usize) + 0x48);
            if list == 0 {
                (self.title.cmdlist_open_gfx)(cmdbuf);
                list = read_u64((cmdbuf as usize) + 0x48);
            }
            let ctx = cmdbuf.wrapping_sub(0x12780);
            let mut batch = [RtasBuildDesc::default(); 16];

            let flush_if_needed = |cmdbuf: u64, ctx: u64| {
                let flag_ptr = read_u64(cmdbuf.wrapping_sub(0x5e8) as usize) as usize;
                if (read_u32(flag_ptr) & 0x0c00_0000) == 0 && (self.title.cmdlist_need_flush_gfx)(ctx) != 0 {
                    let fp = read_u64(cmdbuf.wrapping_sub(0x5e8) as usize);
                    while (read_u32(fp as usize) & 0x0e00_0000) != 0x0200_0000 {
                        (self.title.cmdlist_wait_flag)(fp, 0, 1);
                    }
                    (self.title.cmdlist_submit_gfx)(ctx);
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
                            (self.title.cmdlist_open_gfx)(cmdbuf);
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
                    let scratch_sz = (read_u64(dptr + 0x08).wrapping_add(0xff)) & !0xff;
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
                    (self.title.cmdlist_open_gfx)(cmdbuf);
                    blist = read_u64((cmdbuf as usize) + 0x48);
                }
                let final_barrier: ComResourceBarrierFn = vtable_fn(blist, 0xd0);
                final_barrier(blist, 1, &uav_barrier);
                set_morton(read_u64(self.at.bvh_builder), 0);
                return;
            }

            let mut post_descs = vec![RtasPostbuildInfoDesc::default(); count as usize];
            let mut post_alloc_idx: usize = 0;
            let mut post_count: u32 = 0;
            let mut batch_len: usize = 0;
            let mut scratch_off: u64 = 0;

            for i in 0..(count as usize) {
                let dptr = read_u64((descs as usize) + i * 8) as usize;
                let desc_flags = read_u8(dptr + 0x2c);
                let upd = read_u8((is_update as usize) + i);
                let raw_scratch = if upd != 0 { read_u64(dptr + 0x10) } else { read_u64(dptr + 0x08) };
                let scratch_sz = (raw_scratch.wrapping_add(0xff)) & !0xff;
                let over_cap = scratch_off.wrapping_add(scratch_sz) > scratch_cap;

                if batch_len >= 16 || over_cap {
                    let build_fn: BvhBuildBatchedFn = iat_fn(self.at.iat_bvh_build_batched);
                    build_fn(
                        read_u64(self.at.bvh_builder),
                        list,
                        batch_len as u32,
                        batch.as_ptr() as *const c_void,
                    );
                    if over_cap {
                        let barrier_fn: ComResourceBarrierFn = vtable_fn(list, 0xd0);
                        barrier_fn(list, 1, &uav_barrier);
                        scratch_off = 0;
                    }
                    flush_if_needed(cmdbuf, ctx);
                    list = read_u64((cmdbuf as usize) + 0x48);
                    if list == 0 {
                        (self.title.cmdlist_open_gfx)(cmdbuf);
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
                    let stride = (read_u16(pb_buf + 0x0c) & 0xfff) as u32;
                    let pb_va = read_u64(pb_buf + 0x18).wrapping_add(stride.wrapping_mul(post_count) as u64);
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
                (self.title.cmdlist_open_gfx)(cmdbuf);
                blist = read_u64((cmdbuf as usize) + 0x48);
            }

            if post_count != 0 {
                let all_subres = [0xffu8; 6];
                let pb_buf = read_u64(self.at.rtas_postbuild_buf);
                (self.title.rtas_transition_buf_gfx)(cmdbuf, pb_buf, 5, 0x18, &all_subres);
                (self.title.flush_gfx_barriers)(cmdbuf);
                let barrier_fn: ComResourceBarrierFn = vtable_fn(blist, 0xd0);
                barrier_fn(blist, 1, &uav_barrier);

                let pb_live = read_u64(self.at.rtas_postbuild_buf) as usize;
                let stride = (read_u16(pb_live + 0x0c) & 0xfff) as u32;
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
                (self.title.rtas_transition_buf_gfx)(cmdbuf, pb_buf2, 0x18, 5, &all_subres);
            }

            let final_barrier: ComResourceBarrierFn = vtable_fn(blist, 0xd0);
            final_barrier(blist, 1, &uav_barrier);
        }
    }

    /// `0xf2c470` (`2216 B`): stream-pager scatter physical map/unmap & GPU tile-mapping commit.
    pub unsafe fn run_pager_commit_scatter_and_tiles(&self, batch: u64) {
        const EMPTY: u32 = 0x1f_ffff;
        unsafe {
            let b = batch as usize;
            let page_op_count = read_u32(b + 0x18) as usize;
            let range_count = read_u32(b + 0x1c) as usize;
            let tile_op_count = read_u32(b + 0x20) as usize;

            let mut scatter = vec![0u64; page_op_count];
            let mut phys_out = vec![0u64; page_op_count];
            let mut tile_ops = vec![PagerTileOp::default(); tile_op_count];
            let mut tile_ranges = vec![PagerTileRange::default(); range_count];

            (self.title.pager_lock_fn)(self.at.pager_lock as u64);

            let ops_begin = read_u64(b) as usize;
            let ops_end = read_u64(b + 0x08) as usize;
            let mut s_idx: usize = 0;
            let mut t_idx: usize = 0;
            let mut r_idx: usize = 0;

            let mut p = ops_begin;
            while p != ops_end {
                let word = read_u32(p);
                p += 4;
                let kind = word >> 29;
                if kind > 5 {
                    continue;
                }
                let count = (word & 0xff) + 1;
                let mut vpage = (word >> 8) & 0x1f_ffff;

                match kind {
                    0 | 1 | 2 => {
                        let emit_tile = kind == 0 || kind == 2;
                        let emit_scatter = kind == 0 || kind == 1;
                        let tile_slot = t_idx;
                        if emit_tile {
                            let va_b = read_u64(self.at.window_b).wrapping_add((vpage as u64) << 16);
                            tile_ops[tile_slot] = PagerTileOp {
                                va_window_b: va_b,
                                num_ranges: 0,
                                _pad0: 0,
                                ranges: tile_ranges.as_ptr().add(r_idx),
                            };
                        }
                        let mut head = read_u32(self.at.pager_free_head);
                        for _ in 0..count {
                            write_u32(self.at.pager_free_count, read_u32(self.at.pager_free_count).wrapping_sub(1));
                            if head == EMPTY {
                                (self.title.trap)();
                            }
                            (self.title.pager_bind_page)(vpage, head);
                            let popped = read_u32(self.at.pager_free_head);
                            if emit_scatter {
                                scatter[s_idx] = ((vpage as u64) << 32) | (popped as u64);
                                s_idx += 1;
                            }
                            if emit_tile {
                                tile_ops[tile_slot].num_ranges += 1;
                                tile_ranges[r_idx] = PagerTileRange {
                                    flags: 1,
                                    tile_offset: popped,
                                    count: 1,
                                };
                                r_idx += 1;
                            }
                            let next_table = read_u64(self.at.pager_next_table) as usize;
                            head = packed21_read(next_table, popped);
                            write_u32(self.at.pager_free_head, head);
                            vpage = vpage.wrapping_add(1);
                        }
                        if emit_tile {
                            t_idx += 1;
                        }
                        if head == EMPTY {
                            write_u32(self.at.pager_free_tail, EMPTY);
                        }
                    }
                    3 | 4 | 5 => {
                        let emit_tile = kind == 3 || kind == 5;
                        let emit_scatter = kind == 3 || kind == 4;
                        if emit_tile {
                            let va_b = read_u64(self.at.window_b).wrapping_add((vpage as u64) << 16);
                            tile_ops[t_idx] = PagerTileOp {
                                va_window_b: va_b,
                                num_ranges: 1,
                                _pad0: 0,
                                ranges: tile_ranges.as_ptr().add(r_idx),
                            };
                            tile_ranges[r_idx] = PagerTileRange {
                                flags: 2,
                                tile_offset: 0,
                                count,
                            };
                            r_idx += 1;
                            t_idx += 1;
                        }
                        let mut last_freed = 0u32;
                        for _ in 0..count {
                            write_u32(self.at.pager_free_count, read_u32(self.at.pager_free_count).wrapping_add(1));
                            if emit_scatter {
                                scatter[s_idx] = ((vpage as u64) << 32) | 0xffff_ffff;
                                s_idx += 1;
                            }
                            let freed = (self.title.pager_unbind_page)(vpage);
                            let tail = read_u32(self.at.pager_free_tail);
                            if tail == EMPTY {
                                write_u32(self.at.pager_free_head, freed);
                            } else {
                                let next_table = read_u64(self.at.pager_next_table) as usize;
                                packed21_write(next_table, tail, freed);
                            }
                            write_u32(self.at.pager_free_tail, freed);
                            last_freed = freed;
                            vpage = vpage.wrapping_add(1);
                        }
                        let next_table = read_u64(self.at.pager_next_table) as usize;
                        packed21_write(next_table, last_freed, EMPTY);
                    }
                    _ => unreachable!(),
                }
            }

            write_u64(b + 0x08, ops_begin as u64);
            write_u32(b + 0x20, 0);
            write_u64(b + 0x18, 0);

            (self.title.pager_unlock_fn)(self.at.pager_lock as u64);

            (self.title.pager_sort_scatter)(
                scatter.as_mut_ptr(),
                scatter.as_mut_ptr().add(page_op_count),
                page_op_count,
            );

            if page_op_count != 0 {
                let phys_table = read_u64(self.at.pager_phys_table) as usize;
                let win_a = read_u64(self.at.window_a);
                let mut out_n: usize = 0;
                for i in 0..page_op_count {
                    let entry = scatter[i];
                    let phys_idx = entry as u32;
                    let phys_page = if phys_idx == u32::MAX {
                        0u64
                    } else {
                        ((packed21_read(phys_table, phys_idx) << 4) & 0x01ff_fff0) as u64
                    };
                    let vpage = (entry >> 32) as u32;
                    let va = win_a.wrapping_add((vpage as u64) << 16);
                    phys_out[out_n] = phys_page;
                    scatter[out_n] = va;
                    if out_n == 0 || scatter[out_n - 1] != va {
                        out_n += 1;
                    }
                }
                if out_n != 0 {
                    let ok = (self.title.xmem_map_phys_pages_scatter)(
                        scatter.as_ptr(),
                        out_n as u32,
                        phys_out.as_ptr(),
                    );
                    if ok == 0 {
                        (self.title.trap)();
                    }
                }
            }

            if tile_op_count != 0 {
                let queue = read_u64(self.at.pager_queue);
                let flags = read_u32(self.at.pager_tile_flags);
                let heap = read_u64(self.at.pager_heap);
                let tile_fn: ComQueueTileMapF8Fn = vtable_fn(queue, 0xf8);
                tile_fn(queue, tile_op_count as u32, tile_ops.as_ptr(), heap, flags, 0);
            }
        }
    }

    /// `0x4f4210` (`2372 B`): unified CPU/GPU texture & buffer region copy dispatcher.
    pub unsafe fn run_copy_texture_regions(&self, cmdbuf: u64, dst: u64, src: u64) {
        unsafe {
            let mut list = read_u64((cmdbuf as usize) + 0x48);
            if list == 0 {
                (self.title.cmdlist_open_gfx)(cmdbuf);
                list = read_u64((cmdbuf as usize) + 0x48);
            }

            let d = dst as usize;
            let s = src as usize;

            if read_u32(s) == 1 {
                let ctx = cmdbuf.wrapping_sub(0x12780);
                let dst_res = read_u64((read_u64(d + 0x08) as usize) + 0x20);
                (self.title.flush_gfx_barriers)(cmdbuf);

                let dst_obj = read_u64(d + 0x08) as usize;
                let dst_kind = read_u16(dst_obj + 0x10) & 0x1f80;
                if dst_kind == 0x980 {
                    let z_end = read_u32(d + 0x34);
                    let z_beg = read_u32(d + 0x28);
                    let depth = z_end.wrapping_sub(z_beg);
                    let src_pitch = read_u32(s + 0x18) as u64;
                    let aligned_pitch = (src_pitch.wrapping_add(0xff)) & !0xff;
                    let w = read_u32(d + 0x2c).wrapping_sub(read_u32(d + 0x20));
                    let h = read_u32(d + 0x30).wrapping_sub(read_u32(d + 0x24));
                    let total_bytes = (depth as u64).wrapping_mul(aligned_pitch).wrapping_mul(h as u64);

                    let dst_loc = D3d12TextureCopyLocation {
                        resource: dst_res,
                        kind: 0,
                        _pad0: 0,
                        offset_or_subresource: read_u32(d + 0x38) as u64,
                        format: 0,
                        width: 0,
                        height: 0,
                        depth: 0,
                        row_pitch: 0,
                        _pad1: 0,
                    };
                    let mut src_loc = D3d12TextureCopyLocation {
                        resource: 0,
                        kind: 1,
                        _pad0: 0,
                        offset_or_subresource: 0,
                        format: read_u8(dst_obj + 0x3f) as u32,
                        width: w,
                        height: h,
                        depth,
                        row_pitch: aligned_pitch as u32,
                        _pad1: 0,
                    };

                    let mut lock_buf = [0u8; 64];
                    lock_buf[0x3c] = 1;
                    let ring_max = read_u32(self.at.ring_max_size) as u64;
                    let (mut staging_tex, mapped_ptr) = if total_bytes < ring_max {
                        let ptr = (self.title.ring_take_gfx)(ctx, total_bytes as u32, 0x100);
                        src_loc.resource = read_u64(self.at.ring_resource);
                        src_loc.offset_or_subresource = ptr.wrapping_sub(read_u64(self.at.ring_base));
                        (0u64, ptr)
                    } else {
                        let mut desc = [0u8; 16];
                        desc[0..8].copy_from_slice(&read_u64(dst_obj + 0x38).to_le_bytes());
                        desc[6..14].copy_from_slice(&read_u64(dst_obj + 0x3e).to_le_bytes());
                        desc[8] = 0;
                        let zero16 = [0u8; 16];
                        let tex = (self.title.tex_create_staging)(
                            0,
                            &desc,
                            2,
                            2,
                            0,
                            0x100,
                            1,
                            &zero16,
                            0,
                            0,
                        );
                        lock_buf[0x30..0x38].copy_from_slice(&tex.to_le_bytes());
                        lock_buf[0x38..0x3c].copy_from_slice(&0u32.to_le_bytes());
                        lock_buf[0x3c] = 2;
                        let locked = (self.title.tex_lock)(lock_buf.as_mut_ptr() as u64);
                        if locked == 0 {
                            self.defer_destroy_staging_tex(tex);
                            return;
                        }
                        let st = tex as usize;
                        src_loc.resource = read_u64(st + 0x20);
                        src_loc.offset_or_subresource = if (read_u16(st + 0x10) & 0x2040) != 0 {
                            read_u32(st + 0x14) as u64
                        } else {
                            0
                        };
                        let ptr = u64::from_le_bytes(lock_buf[0..8].try_into().unwrap());
                        (tex, ptr)
                    };

                    if mapped_ptr != 0 {
                        if h != 0 && depth != 0 {
                            let mut src_cursor = read_u64(s + 0x08);
                            let mut dst_cursor = mapped_ptr;
                            for _ in 0..depth {
                                for _ in 0..h {
                                    (self.title.memcpy_fn)(dst_cursor, src_cursor, src_pitch);
                                    src_cursor = src_cursor.wrapping_add(src_pitch);
                                    dst_cursor = dst_cursor.wrapping_add(aligned_pitch);
                                }
                            }
                        }
                        let copy_tex: ComCopyTextureRegionXFn = vtable_fn(list, 0x2a8);
                        copy_tex(
                            list,
                            &dst_loc,
                            read_u32(d + 0x20),
                            read_u32(d + 0x24),
                            read_u32(d + 0x28),
                            &src_loc,
                            std::ptr::null(),
                            0,
                        );
                        let live_ring_max = read_u32(self.at.ring_max_size) as u64;
                        if total_bytes < live_ring_max {
                            (self.title.ring_release_page)(ctx, mapped_ptr);
                        } else {
                            (self.title.tex_unlock)(lock_buf.as_mut_ptr() as u64);
                            self.defer_destroy_staging_tex(staging_tex);
                        }
                    } else {
                        let live_ring_max = read_u32(self.at.ring_max_size) as u64;
                        if total_bytes < live_ring_max {
                            (self.title.ring_release_page)(ctx, 0);
                        } else {
                            let tex = std::mem::take(&mut staging_tex);
                            self.defer_destroy_staging_tex(tex);
                        }
                    }
                } else {
                    let dst_off_arg = read_u64(d + 0x10);
                    let byte_len = read_u64(s + 0x10);
                    let ring_max = read_u32(self.at.ring_max_size) as u64;

                    if byte_len < ring_max {
                        let ring_ptr = (self.title.ring_take_gfx)(ctx, byte_len as u32, 0x10);
                        (self.title.memcpy_fn)(ring_ptr, read_u64(s + 0x08), byte_len);
                        let live_dst_obj = read_u64(d + 0x08) as usize;
                        let dst_base = if (read_u16(live_dst_obj + 0x10) & 0x2040) != 0 {
                            read_u32(live_dst_obj + 0x14) as u64
                        } else {
                            0
                        };
                        let src_off = ring_ptr.wrapping_sub(read_u64(self.at.ring_base));
                        let copy_buf: ComCopyBufferRegionFn = vtable_fn(list, 0x78);
                        copy_buf(
                            list,
                            dst_res,
                            dst_base.wrapping_add(dst_off_arg),
                            read_u64(self.at.ring_resource),
                            src_off,
                            byte_len,
                        );
                        (self.title.ring_release_page)(ctx, ring_ptr);
                    } else {
                        let staging_buf = (self.title.buf_create_staging)(
                            byte_len as u32,
                            1,
                            2,
                            0,
                            0x100,
                            1,
                            0x27,
                            0,
                            0,
                        );
                        let mut lock_buf = [0u8; 64];
                        lock_buf[0x30..0x38].copy_from_slice(&staging_buf.to_le_bytes());
                        lock_buf[0x38..0x3c].copy_from_slice(&0u32.to_le_bytes());
                        lock_buf[0x3c] = 2;
                        if (self.title.tex_lock)(lock_buf.as_mut_ptr() as u64) != 0 {
                            let lock_ptr = u64::from_le_bytes(lock_buf[0..8].try_into().unwrap());
                            (self.title.memcpy_fn)(lock_ptr, read_u64(s + 0x08), byte_len);
                            (self.title.tex_unlock)(lock_buf.as_mut_ptr() as u64);

                            let sb = staging_buf as usize;
                            let live_dst_obj = read_u64(d + 0x08) as usize;
                            let src_off = if (read_u16(sb + 0x10) & 0x2040) != 0 {
                                read_u32(sb + 0x14) as u64
                            } else {
                                0
                            };
                            let dst_base = if (read_u16(live_dst_obj + 0x10) & 0x2040) != 0 {
                                read_u32(live_dst_obj + 0x14) as u64
                            } else {
                                0
                            };
                            let copy_buf: ComCopyBufferRegionFn = vtable_fn(list, 0x78);
                            copy_buf(
                                list,
                                dst_res,
                                dst_base.wrapping_add(dst_off_arg),
                                read_u64(sb + 0x20),
                                src_off,
                                byte_len,
                            );
                        }
                        let destroy_fn: ComDestroyV0Fn = vtable_fn(staging_buf, 0x00);
                        destroy_fn(staging_buf, 1);
                    }
                }
                return;
            }

            let src_res = read_u64((read_u64(s + 0x08) as usize) + 0x20);
            let dst_res = read_u64((read_u64(d + 0x08) as usize) + 0x20);
            (self.title.flush_gfx_barriers)(cmdbuf);

            let src_obj = read_u64(s + 0x08) as usize;
            let src_flags = read_u16(src_obj + 0x10);
            if (src_flags & 0x1f80) == 0x980 {
                let dst_obj = read_u64(d + 0x08) as usize;
                let bx = D3d12Box {
                    left: read_u32(s + 0x20),
                    top: read_u32(s + 0x24),
                    front: read_u32(s + 0x28),
                    right: read_u32(s + 0x2c),
                    bottom: read_u32(s + 0x30),
                    back: read_u32(s + 0x34),
                };
                let empty_box = bx.left == bx.right && bx.top == bx.bottom && bx.front == bx.back;
                let box_ptr = if empty_box { std::ptr::null() } else { &bx as *const D3d12Box };
                let src_sub = read_u32(s + 0x38);
                let dst_sub = read_u32(d + 0x38);

                let same_fmt = read_u8(src_obj + 0x3f) == read_u8(dst_obj + 0x3f);
                if same_fmt {
                    let dst_special = is_special_tex_layout(dst_obj);
                    let src_special = is_special_tex_layout(src_obj);
                    if src_res != dst_res && !(dst_sub != u32::MAX && src_sub != u32::MAX) && !dst_special && !src_special {
                        let copy_res: ComCopyResourceXFn = vtable_fn(list, 0x2b0);
                        copy_res(list, dst_res, src_res, 0);
                        return;
                    }
                    if !src_special && !dst_special {
                        let src_loc = D3d12TextureCopyLocation {
                            resource: src_res,
                            kind: 0,
                            _pad0: 0,
                            offset_or_subresource: if src_sub == u32::MAX { 0 } else { src_sub as u64 },
                            ..D3d12TextureCopyLocation::default()
                        };
                        let dst_loc = D3d12TextureCopyLocation {
                            resource: dst_res,
                            kind: 0,
                            _pad0: 0,
                            offset_or_subresource: if dst_sub == u32::MAX { 0 } else { dst_sub as u64 },
                            ..D3d12TextureCopyLocation::default()
                        };
                        let copy_tex: ComCopyTextureRegionXFn = vtable_fn(list, 0x2a8);
                        copy_tex(list, &dst_loc, read_u32(d + 0x20), read_u32(d + 0x24), 0, &src_loc, box_ptr, 0);
                        return;
                    }
                }

                let mut src_range = [0u8; 16];
                let mut dst_range = [0u8; 16];
                (self.title.subres_range_decode)(&mut src_range, src_obj as u64, src_sub);
                (self.title.subres_range_decode)(&mut dst_range, dst_obj as u64, dst_sub);

                let packed = u16::from_le_bytes([src_range[2], src_range[3]]) as u32;
                let planes = 1 + ((packed >> 4) & 1);
                let mips = packed & 0xf;
                let slices = packed >> 5;
                if packed < 0x20 || mips == 0 {
                    return;
                }

                let mut src_r6 = [0u8; 8];
                src_r6[..6].copy_from_slice(&src_range[..6]);
                let mut dst_r6 = [0u8; 8];
                dst_r6[..6].copy_from_slice(&dst_range[..6]);

                let copy_tex: ComCopyTextureRegionXFn = vtable_fn(list, 0x2a8);
                for plane in 0..planes {
                    for slice in 0..slices {
                        for mip in 0..mips {
                            let mut src_loc = D3d12TextureCopyLocation::default();
                            let mut dst_loc = D3d12TextureCopyLocation::default();
                            (self.title.build_copy_loc)(&mut src_loc, &src_r6, mip, slice, plane, read_u64(s + 0x08));
                            (self.title.build_copy_loc)(&mut dst_loc, &dst_r6, mip, slice, plane, read_u64(d + 0x08));
                            copy_tex(
                                list,
                                &dst_loc,
                                read_u32(d + 0x20),
                                read_u32(d + 0x24),
                                0,
                                &src_loc,
                                box_ptr,
                                0,
                            );
                        }
                    }
                }
            } else {
                let src_off_arg = read_u64(s + 0x10);
                let mut byte_len = read_u64(s + 0x18);
                let dst_obj = read_u64(d + 0x08) as usize;
                let dst_off_arg = read_u64(d + 0x10);
                if byte_len == u64::MAX {
                    let dst_cap = ((read_u16(dst_obj + 0x0c) & 0xfff) as u32).wrapping_mul(read_u32(dst_obj + 0x08)) as u64;
                    let src_cap = ((read_u16(src_obj + 0x0c) & 0xfff) as u32).wrapping_mul(read_u32(src_obj + 0x08)) as u64;
                    byte_len = dst_cap.wrapping_sub(dst_off_arg).min(src_cap.wrapping_sub(src_off_arg));
                }
                let src_base = if (src_flags & 0x2040) != 0 {
                    read_u32(src_obj + 0x14) as u64
                } else {
                    0
                };
                let dst_base = if (read_u16(dst_obj + 0x10) & 0x2040) != 0 {
                    read_u32(dst_obj + 0x14) as u64
                } else {
                    0
                };
                let copy_buf: ComCopyBufferRegionFn = vtable_fn(list, 0x78);
                copy_buf(
                    list,
                    dst_res,
                    dst_base.wrapping_add(dst_off_arg),
                    src_res,
                    src_base.wrapping_add(src_off_arg),
                    byte_len,
                );
            }
        }
    }

    unsafe fn defer_destroy_staging_tex(&self, staging_tex: u64) {
        unsafe {
            let st = staging_tex as usize;
            let rec = (self.title.defer_destroy_alloc)(4) as usize;
            write_u64(rec, read_u64(st + 0x20));
            let flags = read_u8(st + 0x10);
            let aux = if (flags & 4) != 0 {
                (self.title.tex_get_aux_handle)(staging_tex)
            } else {
                0
            };
            write_u64(rec + 0x08, aux);
            write_u32(rec + 0x10, read_u32(st + 0x14));
            write_u8(rec + 0x14, flags & 3);
            write_u8(rec + 0x15, (flags >> 6) & 1);
            let destroy_fn: ComDestroyV0Fn = vtable_fn(staging_tex, 0x00);
            destroy_fn(staging_tex, 1);
        }
    }

    /// `0x28ef700` (`3850 B`, TLS-dependent): FSR reactive-mask pass + `ffxDispatch` upscale.
    pub unsafe fn run_fsr_dispatch(&self, fsr_ctx: u64, out_ret: u64, params: u64, tls: usize) -> u64 {
        unsafe {
            let f = fsr_ctx as usize;
            let p = params as usize;

            let ensure_tls = || {
                if read_u8(tls + tls_field::INIT_FLAG) == 0 {
                    (self.title.init_tls)();
                }
            };

            let transition_view_subres = |ctx: usize, view: usize, flags: u8, state: u16, off_sub: usize| {
                let res = read_u64(view + 0x08) as usize;
                if res == 0 {
                    return;
                }
                let pool_idx = read_u16(res + 0x12).wrapping_sub(1);
                if pool_idx < read_u16(self.at.pool_resident_count) {
                    write_u8(ctx + 0x121a4, 1);
                    let mut sub = [0u8; 6];
                    sub[0..4].copy_from_slice(&read_u32(view + off_sub).to_le_bytes());
                    sub[4..6].copy_from_slice(&read_u16(view + off_sub + 4).to_le_bytes());
                    (self.title.transition_barrier)(ctx as u64, flags, res as u64, &sub, state);
                }
            };

            let transition_srv_resource = |ctx: usize, view: usize| {
                let res = read_u64(view + 0x08) as usize;
                let pool_idx = read_u16(res + 0x12).wrapping_sub(1);
                if pool_idx >= read_u16(self.at.pool_resident_count) {
                    return;
                }
                write_u8(ctx + 0x121a4, 1);
                let mut sub = [0xffu8; 6];
                if (read_u16(res + 0x10) & 0x1f80) == 0x980 {
                    sub[0..4].copy_from_slice(&read_u32(view + 0x12).to_le_bytes());
                    sub[4..6].copy_from_slice(&read_u16(view + 0x16).to_le_bytes());
                }
                (self.title.transition_barrier)(ctx as u64, 0, res as u64, &sub, 0x103);
            };

            let bind_uav_slot = |ctx: usize, view: u64, slot: u16| {
                if slot == 0 {
                    return;
                }
                let idx = (slot >> 2) as usize;
                let ptr_slot = ctx + 0x39c0 + idx * 8;
                if read_u64(ptr_slot) != view {
                    write_u64(ptr_slot, view);
                    let dirty = 0x10u64 << (slot & 3);
                    write_u64(ctx + 0x20, read_u64(ctx + 0x20) | dirty);
                }
            };

            let bind_srv_slot = |ctx: usize, view: u64, slot: u16| {
                if slot == 0 {
                    return;
                }
                let idx = (slot >> 2) as usize;
                let ptr_slot = ctx + 0x40 + idx * 8;
                if read_u64(ptr_slot) != view {
                    write_u64(ptr_slot, view);
                    let dirty = 1u64 << (slot & 3);
                    write_u64(ctx + 0x20, read_u64(ctx + 0x20) | dirty);
                    (self.title.bind_srv_extra)(ctx as u64, slot as u32, 0);
                    write_u16(ctx + 0x6200 + idx * 2, 0);
                }
            };

            ensure_tls();
            let gfx_ctx = read_u64(tls + tls_field::GFX_CTX) as usize;
            (self.title.fsr_pre_dispatch)((f + 0x58) as u64, read_u64(f + 0x150));

            if read_u8(f + 0x98) == 1 {
                ensure_tls();
                let ctx = read_u64(tls + tls_field::GFX_CTX) as usize;

                let uav0 = read_u64(f + 0xb8) as usize;
                transition_view_subres(ctx, uav0, 1, 0x105, 0x12);
                bind_uav_slot(ctx, read_u64(f + 0xb8), read_u16(f + 0xc0));

                let uav1 = read_u64(f + 0xd0) as usize;
                transition_view_subres(ctx, uav1, 1, 0x105, 0x12);
                bind_uav_slot(ctx, read_u64(f + 0xd0), read_u16(f + 0xd8));

                let srv0 = read_u64((read_u64(p + 0x18) as usize) + 0x28) as usize;
                transition_srv_resource(ctx, srv0);
                bind_srv_slot(ctx, srv0 as u64, read_u16(f + 0xda));

                let depth_holder = (self.title.get_depth_holder)() as usize;
                let srv1 = read_u64((read_u64(depth_holder + 0x08) as usize) + 0x28) as usize;
                transition_srv_resource(ctx, srv1);
                bind_srv_slot(ctx, srv1 as u64, read_u16(f + 0xdc));

                let srv2 = read_u64(self.at.fsr_mask_srv_global) as usize;
                transition_srv_resource(ctx, srv2);
                bind_srv_slot(ctx, srv2 as u64, read_u16(f + 0xde));

                let cb_slot = read_u16(f + 0xac);
                if cb_slot != 0 {
                    let cb_ptr = (self.title.alloc_cbv)(ctx as u64, cb_slot as u32, (f + 0x9c) as u64, 0x10);
                    (self.title.bind_cbv)(ctx as u64, cb_slot as u32, cb_ptr);
                    write_u16(ctx + 0x70c0 + ((cb_slot >> 2) as usize) * 2, 0);
                }

                ensure_tls();
                let ctx2 = read_u64(tls + tls_field::GFX_CTX) as usize;
                let shader_grp = read_u64(f + 0xe8) as usize;
                let tech_idx = read_u8(f + 0xf0) as usize;
                let tech_table = read_u64(shader_grp + 0xc68) as usize;
                let pass_table = read_u64(shader_grp + 0xc70) as usize;
                let pass_idx = ((read_u32(tech_table + tech_idx * 4) >> 15) & 0x1ff) as usize;
                let pass_ptr = pass_table + pass_idx * 24;
                write_u64(ctx2 + 0x12298, pass_ptr as u64);

                let pso_table = read_u64(shader_grp + 0xc60) as usize;
                let new_pso = read_u64(pso_table + (read_u8(pass_ptr + 5) as usize) * 8);
                let old_pso = read_u64(ctx2 + 0x10);
                if new_pso != old_pso {
                    let dirty_mask: u64 = if new_pso == 0 || old_pso == 0 {
                        0x70_0002_f0ff
                    } else {
                        let np = new_pso as usize;
                        let op = old_pso as usize;
                        let mut m: u64 = 0;
                        let slots: [(usize, usize, u64); 4] = [
                            (0xe8, 0x108, 0x1011),
                            (0xf0, 0x109, 0x2022),
                            (0xf8, 0x10a, 0x4044),
                            (0x100, 0x10b, 0x8088),
                        ];
                        for (ptr_off, tag_off, bit) in slots {
                            let a = read_u64(op + ptr_off) as usize;
                            let b = read_u64(np + ptr_off) as usize;
                            let same = a != 0
                                && b != 0
                                && read_u64(a) == read_u64(b)
                                && read_u8(np + tag_off) == read_u8(op + tag_off);
                            if !same {
                                m |= bit;
                            }
                        }
                        m | 0x2_0000
                    };
                    write_u64(ctx2 + 0x10, new_pso);
                    write_u64(ctx2 + 0x20, read_u64(ctx2 + 0x20) | dirty_mask);
                }

                write_u8(ctx2 + 0x121a4, 1);
                let gx = div16_ceil_signed(read_i32(self.at.render_width));
                let gy = div16_ceil_signed(read_i32(self.at.render_height));
                (self.title.dispatch_compute)(ctx2 as u64, gx, gy, 1);

                let fp = read_u64(ctx2 + 0x12198);
                if (read_u32(fp as usize) & 0x0c00_0000) == 0 && (self.title.cmdlist_need_flush_gfx)(ctx2 as u64) != 0 {
                    let fp2 = read_u64(ctx2 + 0x12198);
                    while (read_u32(fp2 as usize) & 0x0e00_0000) != 0x0200_0000 {
                        (self.title.cmdlist_wait_flag)(fp2, 0, 1);
                    }
                    (self.title.cmdlist_submit_gfx)(ctx2 as u64);
                }
                write_u64(ctx2 + 0x12748, 0);
            }

            let skip_exposure = read_u64(p + 0x30) == 0 || read_u8(f + 0x146) != 0;
            for off in [0x00usize, 0x08, 0x28] {
                let view = read_u64(p + off) as usize;
                if view != 0 {
                    transition_view_subres(gfx_ctx, view, 0, 0x103, 0x18);
                }
            }
            let out_view = {
                let v = read_u64(f + 0x88) as usize;
                if v != 0 { v } else { read_u64(f + 0x58) as usize }
            };
            if out_view != 0 {
                transition_view_subres(gfx_ctx, out_view, 0, 0x105, 0x18);
            }

            ensure_tls();
            let tflags = read_u32(tls + tls_field::THREAD_FLAGS);
            let vp_off = if (tflags & 6) != 0 {
                0x5cusize
            } else {
                ensure_tls();
                if (read_u32(tls + tls_field::THREAD_FLAGS) & 0x20) != 0 {
                    0x5c
                } else {
                    0x58
                }
            };
            let vp = read_i32(self.at.viewport_base + vp_off) as isize;
            let jx = read_f32((f as isize).wrapping_add(vp * 4).wrapping_add(0x118) as usize);
            let jy = read_f32((f as isize).wrapping_add(vp * 4).wrapping_add(0x120) as usize);

            let mut desc = FfxDispatchDescUpscale {
                header_type: 0x10001,
                ..FfxDispatchDescUpscale::default()
            };

            let color_view = read_u64(p) as usize;
            let color_res = read_u64(color_view + 0x08) as usize;
            (self.title.ffx_wrap_tex)(&mut desc.color, read_u64(color_res + 0x20), 0x0c);

            let depth_res = read_u64((read_u64(p + 0x08) as usize) + 0x08) as usize;
            (self.title.ffx_wrap_tex)(&mut desc.depth, read_u64(depth_res + 0x20), 0x0c);

            let mv_res = read_u64((read_u64(p + 0x28) as usize) + 0x08) as usize;
            (self.title.ffx_wrap_tex)(&mut desc.motion_vectors, read_u64(mv_res + 0x20), 0x0c);

            let out_res = read_u64(out_view + 0x08) as usize;
            (self.title.ffx_wrap_tex)(&mut desc.output, read_u64(out_res + 0x20), 0x02);

            if read_u8(f + 0x98) == 1 {
                let react_res = read_u64((read_u64(f + 0xb0) as usize) + 0x08) as usize;
                (self.title.ffx_wrap_tex)(&mut desc.reactive, read_u64(react_res + 0x20), 0x02);

                let transp_res = read_u64((read_u64(f + 0xc8) as usize) + 0x08) as usize;
                (self.title.ffx_wrap_tex)(&mut desc.transparency_and_composition, read_u64(transp_res + 0x20), 0x02);
            }

            if !skip_exposure {
                let exp_res = read_u64(p + 0x30) as usize;
                let pool_idx = read_u16(exp_res + 0x12).wrapping_sub(1);
                if pool_idx < read_u16(self.at.pool_resident_count) {
                    write_u8(gfx_ctx + 0x121a4, 1);
                    let all = [0xffu8; 6];
                    (self.title.transition_barrier)(gfx_ctx as u64, 0, exp_res as u64, &all, 0x102);
                }
                let live_exp = read_u64(p + 0x30) as usize;
                (self.title.ffx_wrap_exposure)(&mut desc.exposure, read_u64(live_exp + 0x20), 0x0c);
            }

            let color_mip = ((read_u8(color_view + 0x12) >> 1) & 0xf) as u32;
            let cw = ((read_u16(color_res + 0x38) as u32) >> color_mip).max(1);
            let ch = ((read_u16(color_res + 0x3a) as u32) >> color_mip).max(1);

            let out_mip = ((read_u8(out_view + 0x12) >> 1) & 0xf) as u32;
            let ow = ((read_u16(out_res + 0x38) as u32) >> out_mip).max(1);
            let oh = ((read_u16(out_res + 0x3a) as u32) >> out_mip).max(1);

            desc.jitter_offset = [-jx, -jy];
            desc.motion_vector_scale = [1.0, 1.0];
            desc.render_size = [cw, ch];
            desc.upscale_size = [ow, oh];
            let sharpness = read_f32(f + 0x130);
            desc.enable_sharpening = u8::from(sharpness > 0.0);
            desc.sharpness = sharpness;
            desc.frame_time_delta = read_f32(p + 0x38);
            desc.pre_exposure = 1.0;
            desc.reset = read_u8(p + 0x3d);

            let near_raw = read_f32(p + 0x40);
            let far_raw = read_f32(p + 0x44);
            if (read_u8(f + 0x147) & 1) != 0 {
                desc.camera_near = far_raw;
                desc.camera_far = near_raw;
            } else {
                desc.camera_near = near_raw;
                desc.camera_far = far_raw;
            }
            desc.camera_fov_y = read_f32(p + 0x48);
            desc.view_space_to_meters = 0.0;
            desc.flags = read_u8(f + 0x144) as u32;

            (self.title.fsr_set_phase_dims)((f + 0x134) as u64, read_u32(f + 0xf8), read_u32(f + 0x100));

            ensure_tls();
            let cur_ctx = read_u64(tls + tls_field::GFX_CTX) as usize;
            let cmdbuf = (cur_ctx + 0x12780) as u64;
            write_u8(cur_ctx + 0x121a4, 1);
            (self.title.flush_gfx_barriers)(cmdbuf);
            let mut list = read_u64(cur_ctx + 0x127c8);
            if list == 0 {
                (self.title.cmdlist_open_gfx)(cmdbuf);
                list = read_u64(cur_ctx + 0x127c8);
            }
            desc.command_list = list;
            (self.title.ffx_init_header)(&mut desc as *mut FfxDispatchDescUpscale as u64);
            (self.title.ffx_dispatch)((f + 0x128) as u64, &desc);

            let counter = read_u32(f + 0x108);
            let modulus = read_u32(f + 0x10c);
            let vp_b = read_i32(self.at.viewport_index_b) as isize;
            write_u32((f as isize).wrapping_add(vp_b * 4).wrapping_add(0x110) as usize, counter % modulus);
            write_u32(f + 0x108, counter.wrapping_add(1));

            ensure_tls();
            (self.title.ctx_restore_state)(read_u64(tls + tls_field::GFX_CTX));

            let out_view2 = {
                let v = read_u64(f + 0x88) as usize;
                if v != 0 { v } else { read_u64(f + 0x58) as usize }
            };
            if out_view2 != 0 {
                transition_view_subres(gfx_ctx, out_view2, 0, 0x103, 0x18);
            }

            if read_u8(f + 0x14b) == 1 {
                write_u32(f + 0x1a0, read_u8(p + 0x60) as u32);
                let rw = read_u32(f + 0xf8) as f32;
                let rh = read_u32(f + 0xfc) as f32;
                write_f32(f + 0x158, rw);
                write_f32(f + 0x15c, rh);
                write_f32(f + 0x160, 1.0 / rw);
                write_f32(f + 0x164, 1.0 / rh);

                let dw = read_u32(f + 0x100) as f32;
                let dh = read_u32(f + 0x104) as f32;
                write_f32(f + 0x178, dw);
                write_f32(f + 0x17c, dh);
                write_f32(f + 0x180, 1.0 / dw);
                write_f32(f + 0x184, 1.0 / dh);

                write_f32(f + 0x198, jx);
                write_f32(f + 0x19c, jy);
                write_u32(f + 0x1b8, read_u8(p + 0x3e) as u32);

                (self.title.fsr_debug_fill)((f + 0x158) as u64, read_u32(p + 0xa0));
                let dbg_slot = read_u16(f + 0x228);
                if dbg_slot != 0 {
                    let cb = (self.title.alloc_cbv)(gfx_ctx as u64, dbg_slot as u32, (f + 0x158) as u64, 0xd0);
                    (self.title.bind_cbv)(gfx_ctx as u64, dbg_slot as u32, cb);
                    write_u16(gfx_ctx + 0x70c0 + ((dbg_slot >> 2) as usize) * 2, 0);
                }
                (self.title.fsr_debug_draw)(params);
            }

            let res_ptr = (self.title.fsr_get_result)(fsr_ctx) as *const u8;
            std::ptr::copy_nonoverlapping(res_ptr, out_ret as *mut u8, 56);
            out_ret
        }
    }
}

static RUNTIME: RuntimeCell<Step5B5Runtime> = RuntimeCell::new();

#[inline(always)]
fn rt() -> &'static Step5B5Runtime {
    unsafe { RUNTIME.get_unchecked() }
}

/// Win64 native entry points for all 6 Step 5 Batch 5 targets.
pub mod entry {
    use super::*;

    pub unsafe extern "win64" fn pso_batch_compile_job(job: u64) -> u8 {
        unsafe { rt().run_pso_batch_compile_job(job) }
    }

    pub unsafe extern "win64" fn submit_present_worker(worker: u64) {
        unsafe { rt().run_submit_present_worker(worker) };
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "win64" fn rtas_build_batched_gfx(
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
            rt().run_rtas_build_batched_gfx(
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

    pub unsafe extern "win64" fn pager_commit_scatter_and_tiles(batch: u64) {
        unsafe { rt().run_pager_commit_scatter_and_tiles(batch) };
    }

    pub unsafe extern "win64" fn copy_texture_regions(cmdbuf: u64, dst: u64, src: u64) {
        unsafe { rt().run_copy_texture_regions(cmdbuf, dst, src) };
    }

    pub unsafe extern "win64" fn fsr_dispatch(fsr_ctx: u64, out_ret: u64, params: u64) -> u64 {
        let tls = unsafe { crate::sync::current_title_tls_block() } as usize;
        unsafe { rt().run_fsr_dispatch(fsr_ctx, out_ret, params, tls) }
    }
}

// ── Self-contained live `=check` wrappers ───────────────────────────────────

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CheckStats {
    pub calls: u64,
    pub drifts: u64,
}

static CHECK_AT: OnceLock<Addresses> = OnceLock::new();
static CHECK_ORIG: [AtomicUsize; Step5B5Kind::COUNT] = [const { AtomicUsize::new(0) }; Step5B5Kind::COUNT];
static CHECK_CALLS: [AtomicU64; Step5B5Kind::COUNT] = [const { AtomicU64::new(0) }; Step5B5Kind::COUNT];
static CHECK_DRIFTS: [AtomicU64; Step5B5Kind::COUNT] = [const { AtomicU64::new(0) }; Step5B5Kind::COUNT];

pub fn check_stats(kind: Step5B5Kind) -> CheckStats {
    let idx = kind as usize;
    CheckStats {
        calls: CHECK_CALLS[idx].load(Ordering::Relaxed),
        drifts: CHECK_DRIFTS[idx].load(Ordering::Relaxed),
    }
}

/// Logs one line per Batch 5 `check` wrapper that ran; logs nothing when none ran.
pub fn log_check_summary() {
    for target in &NATIVE_TARGETS {
        let seen = check_stats(target.kind);
        if seen.calls != 0 {
            tracing::info!(
                site = target.baked.export,
                rva = format_args!("{:#x}", target.baked.rva),
                calls = seen.calls,
                drifts = seen.drifts,
                "sga step 5 b5 check summary"
            );
        }
    }
}

pub mod check {
    use super::*;

    #[inline]
    fn orig<T: Copy>(kind: Step5B5Kind) -> T {
        let p = CHECK_ORIG[kind as usize].load(Ordering::Acquire);
        debug_assert!(p != 0, "sga_step5_b5 check wrapper called without original trampoline");
        unsafe { std::mem::transmute_copy(&p) }
    }

    #[inline]
    fn record(kind: Step5B5Kind, ok: bool) {
        let idx = kind as usize;
        CHECK_CALLS[idx].fetch_add(1, Ordering::Relaxed);
        if !ok {
            CHECK_DRIFTS[idx].fetch_add(1, Ordering::Relaxed);
            tracing::warn!(?kind, "sga step 5 b5: live check invariant drift");
        }
    }

    pub unsafe extern "win64" fn pso_batch_compile_job(job: u64) -> u8 {
        let k = Step5B5Kind::PsoBatchCompileJob;
        let f: PtrRetU8Fn = orig(k);
        let ret = unsafe { f(job) };
        record(k, ret == 1);
        ret
    }

    pub unsafe extern "win64" fn submit_present_worker(worker: u64) {
        let k = Step5B5Kind::SubmitPresentWorker;
        let f: PtrFn = orig(k);
        unsafe { f(worker) };
        record(k, true);
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "win64" fn rtas_build_batched_gfx(
        cmdbuf: u64,
        descs: u64,
        dst_vas: u64,
        is_update: u64,
        count: u32,
        scratch_base: u64,
        scratch_cap: u64,
        mode_flag: u8,
    ) {
        let k = Step5B5Kind::RtasBuildBatchedGfx;
        let f: unsafe extern "win64" fn(u64, u64, u64, u64, u32, u64, u64, u8) = orig(k);
        let before_toggle = CHECK_AT.get().map(|at| unsafe { read_u32(at.rtas_tlas_toggle) });
        unsafe { f(cmdbuf, descs, dst_vas, is_update, count, scratch_base, scratch_cap, mode_flag) };
        let ok = if count != 0 && mode_flag == 0 {
            CHECK_AT
                .get()
                .zip(before_toggle)
                .is_none_or(|(at, prev)| unsafe { read_u32(at.rtas_tlas_toggle) == ((!prev) & 1) })
        } else {
            true
        };
        record(k, ok);
    }

    pub unsafe extern "win64" fn pager_commit_scatter_and_tiles(batch: u64) {
        let k = Step5B5Kind::PagerCommitScatterAndTiles;
        let f: PtrFn = orig(k);
        let ops_begin = unsafe { read_u64(batch as usize) };
        unsafe { f(batch) };
        let b = batch as usize;
        let ok = unsafe {
            read_u64(b + 0x08) == ops_begin && read_u64(b + 0x18) == 0 && read_u32(b + 0x20) == 0
        };
        record(k, ok);
    }

    pub unsafe extern "win64" fn copy_texture_regions(cmdbuf: u64, dst: u64, src: u64) {
        let k = Step5B5Kind::CopyTextureRegions;
        let f: unsafe extern "win64" fn(u64, u64, u64) = orig(k);
        unsafe { f(cmdbuf, dst, src) };
        let ok = unsafe { read_u64((cmdbuf as usize) + 0x48) != 0 };
        record(k, ok);
    }

    pub unsafe extern "win64" fn fsr_dispatch(fsr_ctx: u64, out_ret: u64, params: u64) -> u64 {
        let k = Step5B5Kind::FsrDispatch;
        let f: unsafe extern "win64" fn(u64, u64, u64) -> u64 = orig(k);
        let before_cnt = unsafe { read_u32((fsr_ctx as usize) + 0x108) };
        let ret = unsafe { f(fsr_ctx, out_ret, params) };
        let after_cnt = unsafe { read_u32((fsr_ctx as usize) + 0x108) };
        record(k, ret == out_ret && after_cnt == before_cnt.wrapping_add(1));
        ret
    }
}

// ── Target & Deferred tables ────────────────────────────────────────────────

const fn target(
    rva: usize,
    size: u32,
    export: &'static str,
    pro_hex: &str,
    kind: Step5B5Kind,
) -> Step5B5Target {
    Step5B5Target {
        baked: Baked {
            rva,
            export,
            prologue: prologue(pro_hex),
        },
        size,
        kind,
    }
}

/// The 6 Step 5 Batch 5 native targets (exact 24-byte `scarlett.exe` prologues).
pub static NATIVE_TARGETS: [Step5B5Target; Step5B5Kind::COUNT] = [
    target(
        title_rva::PSO_BATCH_COMPILE_JOB,
        1480,
        "nvi_sga_pso_batch_compile_job_24774c0",
        "4157415641554154565755534881ecc8000000c5f829b424",
        Step5B5Kind::PsoBatchCompileJob,
    ),
    target(
        title_rva::SUBMIT_PRESENT_WORKER,
        1987,
        "nvi_sga_submit_present_worker_2481e90",
        "415741564155415456575553b8a8190000e89a521c034829",
        Step5B5Kind::SubmitPresentWorker,
    ),
    target(
        title_rva::RTAS_BUILD_BATCHED_GFX,
        1993,
        "nvi_sga_rtas_build_batched_gfx_2490110",
        "5541574156415541545657534881ec98000000488dac2480",
        Step5B5Kind::RtasBuildBatchedGfx,
    ),
    target(
        title_rva::PAGER_COMMIT_SCATTER_AND_TILES,
        2216,
        "nvi_sga_pager_commit_scatter_and_tiles_f2c470",
        "5541574156415541545657534883ec68488d6c24608b7918",
        Step5B5Kind::PagerCommitScatterAndTiles,
    ),
    target(
        title_rva::COPY_TEXTURE_REGIONS,
        2372,
        "nvi_sga_copy_texture_regions_4f4210",
        "4157415641554154565755534881ec88010000c5f97fbc24",
        Step5B5Kind::CopyTextureRegions,
    ),
    target(
        title_rva::FSR_DISPATCH,
        3850,
        "nvi_sga_fsr_dispatch_28ef700",
        "4157415641554154565755534881ec78030000c578298424",
        Step5B5Kind::FsrDispatch,
    ),
];

/// The 5 Batch 5 candidates intentionally skipped due to host-hook / inline-patch ownership
/// (all 5 are actively hooked or inline-patched at boot by `apps/larp/src/`).
pub static DEFERRED: [Deferred; 5] = [
    Deferred {
        rva: 0x0cc_8170,
        name: "frameheap_layout_init",
        size: 2124,
        prologue: prologue("4157415641554154565755534881ec08010000c578298c24"),
        d3d12: "R3/R4 render-record pool slicer + xmem_cache_writeback_range (19 callees, 63 RIP globals)",
        why: "SKIPPED (host-owned): detoured at boot by apps/larp/src/poolfix.rs::hook_frameheap_layout_init (run.rs:455, larp-game/src/hooks.rs:2309) to deepen the 48-byte render record pool",
    },
    Deferred {
        rva: 0x35a_3b80,
        name: "drawpacket_build",
        size: 4140,
        prologue: prologue("4157415641554154565755534881ecf8000000488b818000"),
        d3d12: "drawpacket builder + 3x cache writeback (11 callees, 8 RIP globals, 2 indirect calls)",
        why: "SKIPPED (host-owned): detoured at boot by apps/larp/src/heap_events.rs::drawpacket_built (run.rs:534, larp-game/src/hooks.rs:2008) for heapfeed material/drawpacket tracking",
    },
    Deferred {
        rva: 0x247_8440,
        name: "graphics_init",
        size: 4674,
        prologue: prologue("4157415641554154565755534881ec28020000c5f97fbc24"),
        d3d12: "device/window/queues/allocators/lists/BVH boot init (41 callees, 144 globals, 34 indirect calls, 4 Win32/BVH IAT calls)",
        why: "SKIPPED (host-owned + inline-patched + boot mega-init): detoured by hooks::frame_ring_graphics_init (anchor 0x2478465), inline-patched at 0x24789ac/0x24789c8/0x24792e5 by subrender.rs, already in sga_step3::DEFERRED",
    },
    Deferred {
        rva: 0x247_09c0,
        name: "sga_static_globals_ctor",
        size: 2642,
        prologue: prologue("565755534883ec38c5f829742420488d05ab39b9fd488d0d"),
        d3d12: "one-shot C++ dynamic initializer (18 callees incl. atexit/asyncqueue_event_create, 273 RIP globals)",
        why: "SKIPPED (inline-patched + static-ctor mega-init): apps/larp/src/subrender.rs:3582 patches context_slots at 0x2470ce4 to dynamic ((1<<threads)-1) mask",
    },
    Deferred {
        rva: 0x248_b570,
        name: "gfx_subsystem_shutdown",
        size: 2262,
        prologue: prologue("4157415641545657534883ec28e87e74a203488b351f3b15"),
        d3d12: "shutdown teardown: 33 COM Release/queue calls, ~XboxBvhBuilder, VirtualFree (19 callees, 80 RIP globals)",
        why: "SKIPPED (inline-patched + shutdown mega-teardown): apps/larp/src/subrender.rs:3524 patches particle manager free size at 0x248b607 (p.free)",
    },
];

pub fn entries() -> &'static [Step5B5Target] {
    &NATIVE_TARGETS
}

pub fn deferred() -> &'static [Deferred] {
    &DEFERRED
}

pub fn native_target(rva: usize) -> Option<&'static Step5B5Target> {
    NATIVE_TARGETS.iter().find(|t| t.baked.rva == rva)
}

pub fn is_tls_independent_rva(rva: usize) -> bool {
    native_target(rva).is_some_and(|t| !t.kind.needs_title_tls())
}

pub fn native_entry(rva: usize) -> Option<usize> {
    let target = native_target(rva)?;
    Some(match target.kind {
        Step5B5Kind::PsoBatchCompileJob => entry::pso_batch_compile_job as *const () as usize,
        Step5B5Kind::SubmitPresentWorker => entry::submit_present_worker as *const () as usize,
        Step5B5Kind::RtasBuildBatchedGfx => entry::rtas_build_batched_gfx as *const () as usize,
        Step5B5Kind::PagerCommitScatterAndTiles => entry::pager_commit_scatter_and_tiles as *const () as usize,
        Step5B5Kind::CopyTextureRegions => entry::copy_texture_regions as *const () as usize,
        Step5B5Kind::FsrDispatch => entry::fsr_dispatch as *const () as usize,
    })
}

pub fn check_entry(rva: usize) -> Option<usize> {
    let target = native_target(rva)?;
    Some(match target.kind {
        Step5B5Kind::PsoBatchCompileJob => check::pso_batch_compile_job as *const () as usize,
        Step5B5Kind::SubmitPresentWorker => check::submit_present_worker as *const () as usize,
        Step5B5Kind::RtasBuildBatchedGfx => check::rtas_build_batched_gfx as *const () as usize,
        Step5B5Kind::PagerCommitScatterAndTiles => check::pager_commit_scatter_and_tiles as *const () as usize,
        Step5B5Kind::CopyTextureRegions => check::copy_texture_regions as *const () as usize,
        Step5B5Kind::FsrDispatch => check::fsr_dispatch as *const () as usize,
    })
}

/// Applies `LARP_SGA_STEP5=off|check|native` from the environment for Batch 5.
///
/// # Safety
/// The mapped title image of `size` bytes at `base` must be live and idle.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) -> Report {
    unsafe { apply(mode_from_env(), base, size) }
}

#[cfg(windows)]
pub(crate) unsafe fn init_baked_state(base: usize) -> Result<(), &'static str> {
    let runtime = Step5B5Runtime::new(unsafe { Step5B5Title::from_image(base) }, Addresses::from_image(base));
    RUNTIME.set(runtime).map_err(|_| "SGA Step 5 B5 runtime already initialized")
}

/// `Off` touches nothing. `Check` verifies all 6 prologues (fail-closed) and installs
/// self-contained live-check wrappers. `Native` verifies all 6 prologues (fail-closed)
/// and installs tail-jump detours onto [`Step5B5Runtime`] (gating TLS-dependent `0x28ef700`
/// on `target_tls_ready`).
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
    let function = |target: &'static Step5B5Target, replacement| FunctionTarget {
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
                    "sga step 5 b5: prologue differs"
                );
            }
        }
    }
    if report.mismatched != 0 {
        tracing::warn!(
            mismatched = report.mismatched,
            ?mode,
            "sga step 5 b5: refused, an entry prologue does not match scarlett.exe"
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
                        "sga step 5 b5: check wrapper refused"
                    );
                }
            }
        }
        return report;
    }

    let Some(mut pool) = super::DetourPool::new(base) else {
        tracing::warn!("sga step 5 b5: native refused, no stub memory near the image");
        return report;
    };
    if unsafe { init_baked_state(base) }.is_err() {
        tracing::warn!("sga step 5 b5: native refused, already applied");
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
                    "sga step 5 b5: native detour refused"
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
        static LAST_FFX_DESC: RefCell<Option<FfxDispatchDescUpscale>> = const { RefCell::new(None) };
        static LAST_TILE_OPS: RefCell<Vec<(u64, u32, Vec<PagerTileRange>)>> = const { RefCell::new(Vec::new()) };
        static LAST_SCATTER: RefCell<Vec<(u64, u64)>> = const { RefCell::new(Vec::new()) };
        static NEXT_ALLOC_PTRS: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
        static MOCK_PSO_HR: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
        static MOCK_PSO_OUT: RefCell<u64> = const { RefCell::new(0x4000_0000) };
        static MOCK_DEPTH_HOLDER: RefCell<u64> = const { RefCell::new(0) };
        static MOCK_FSR_RESULT: RefCell<u64> = const { RefCell::new(0) };
        static MOCK_STAGING_TEX: RefCell<u64> = const { RefCell::new(0) };
        static MOCK_LOCK_PTR: RefCell<u64> = const { RefCell::new(0) };
        static MOCK_DEFER_REC: RefCell<u64> = const { RefCell::new(0) };
        static MOCK_UNBIND_RET: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
        static MOCK_NEED_FLUSH: RefCell<u8> = const { RefCell::new(0) };
        static MOCK_RING_BASE: RefCell<u64> = const { RefCell::new(0) };
    }

    fn reset_tls() {
        LOG.with(|l| l.borrow_mut().clear());
        LAST_FFX_DESC.with(|d| *d.borrow_mut() = None);
        LAST_TILE_OPS.with(|t| t.borrow_mut().clear());
        LAST_SCATTER.with(|s| s.borrow_mut().clear());
        NEXT_ALLOC_PTRS.with(|p| p.borrow_mut().clear());
        MOCK_PSO_HR.with(|h| h.borrow_mut().clear());
        MOCK_PSO_OUT.with(|o| *o.borrow_mut() = 0x4000_0000);
        MOCK_DEPTH_HOLDER.with(|d| *d.borrow_mut() = 0);
        MOCK_FSR_RESULT.with(|r| *r.borrow_mut() = 0);
        MOCK_STAGING_TEX.with(|t| *t.borrow_mut() = 0);
        MOCK_LOCK_PTR.with(|p| *p.borrow_mut() = 0);
        MOCK_DEFER_REC.with(|r| *r.borrow_mut() = 0);
        MOCK_UNBIND_RET.with(|u| u.borrow_mut().clear());
        MOCK_NEED_FLUSH.with(|f| *f.borrow_mut() = 0);
        MOCK_RING_BASE.with(|b| *b.borrow_mut() = 0);
    }

    fn log(s: String) {
        LOG.with(|l| l.borrow_mut().push(s));
    }

    fn take_log() -> Vec<String> {
        LOG.with(|l| l.borrow().clone())
    }

    struct Block {
        _buf: Vec<u64>,
        addr: usize,
    }

    impl Block {
        fn new(bytes: usize) -> Self {
            let words = (bytes + 7) / 8 + 4;
            let mut buf = vec![0u64; words];
            let addr = buf.as_mut_ptr() as usize;
            Self { _buf: buf, addr }
        }
        fn addr(&self) -> usize {
            self.addr
        }
    }

    fn test_trap() -> ! {
        panic!("test_trap invoked");
    }

    unsafe extern "win64" fn mock_event_set(ev: u64) {
        log(format!("event_set({ev:#x})"));
    }
    unsafe extern "win64" fn mock_sem_wait(sem: u64, count: u32, out: *mut u64) -> u8 {
        log(format!("sem_wait({sem:#x},{count})"));
        unsafe { *out = 0x1_0000_0000 };
        1
    }
    unsafe extern "win64" fn mock_sem_signal(sem: u64, count: u64, _out: *mut u64) -> u8 {
        log(format!("sem_signal({sem:#x},{count})"));
        1
    }
    unsafe extern "win64" fn mock_hr_check(hr: i32) {
        log(format!("hr_check({hr:#x})"));
    }
    unsafe extern "win64" fn mock_pso_hash(ptr: u64) -> u64 {
        let key = unsafe { read_u64(ptr as usize) };
        key & 0xff
    }
    unsafe extern "win64" fn mock_xmem_new16(sz: u64) -> u64 {
        log(format!("xmem_new16({sz:#x})"));
        NEXT_ALLOC_PTRS.with(|v| v.borrow_mut().remove(0))
    }
    unsafe extern "win64" fn mock_pso_rehash(_hdr: u64, buckets: u64) {
        log(format!("pso_rehash({buckets})"));
    }
    unsafe extern "win64" fn mock_free_batch_job(_pool: u64, job_ptr: *mut u64) {
        log(format!("free_batch_job({:#x})", unsafe { *job_ptr }));
    }
    unsafe extern "win64" fn mock_xlength_error(msg: u64) {
        log(format!("xlength_error({msg:#x})"));
    }
    unsafe extern "win64" fn mock_lock_acq(_l: u64) {
        log("lock_acq".into());
    }
    unsafe extern "win64" fn mock_lock_rel(_l: u64) {
        log("lock_rel".into());
    }
    unsafe extern "win64" fn mock_frame_marker(frame: u64, phase: u8, extra: u32) {
        log(format!("frame_marker({frame},{phase},{extra})"));
    }
    unsafe extern "win64" fn mock_flush_state_reset(_p: u64) {
        log("flush_state_reset".into());
    }
    unsafe extern "win64" fn mock_post_submit_hook(_q: u64, flag: u8) {
        log(format!("post_submit({flag})"));
    }
    unsafe extern "win64" fn mock_on_frame_token(tok: u64, frame: u64) {
        log(format!("on_frame_token({tok:#x},{frame})"));
    }
    unsafe extern "win64" fn mock_present_check(_p: u64) -> u8 {
        1
    }
    unsafe extern "win64" fn mock_pre_present(frame: u64) {
        log(format!("pre_present({frame})"));
    }
    unsafe extern "win64" fn mock_post_present(frame: u64) {
        log(format!("post_present({frame})"));
    }
    unsafe extern "win64" fn mock_cmdlist_wait_flag(fp: u64, _a: u32, _b: u8) {
        log("wait_flag".into());
        unsafe { write_u32(fp as usize, 0x0200_0000) };
    }
    unsafe extern "win64" fn mock_cmdlist_submit_gfx(_ctx: u64) {
        log("submit_gfx".into());
    }
    unsafe extern "win64" fn mock_cmdlist_open_gfx(cmdbuf: u64) {
        log(format!("open_gfx({cmdbuf:#x})"));
    }
    unsafe extern "win64" fn mock_rtas_transition(_cmdbuf: u64, buf: u64, from: u32, to: u32, _sub: *const [u8; 6]) {
        log(format!("rtas_trans({buf:#x},{from}->{to})"));
    }
    unsafe extern "win64" fn mock_flush_gfx_barriers(_cmdbuf: u64) {
        log("flush_gfx_barriers".into());
    }
    unsafe extern "win64" fn mock_need_flush_gfx(_ctx: u64) -> u8 {
        MOCK_NEED_FLUSH.with(|f| *f.borrow())
    }
    unsafe extern "win64" fn mock_pager_lock(_l: u64) {
        log("pager_lock".into());
    }
    unsafe extern "win64" fn mock_pager_unlock(_l: u64) {
        log("pager_unlock".into());
    }
    unsafe extern "win64" fn mock_pager_bind_page(vpage: u32, phys: u32) {
        log(format!("bind({vpage}->{phys})"));
    }
    unsafe extern "win64" fn mock_pager_unbind_page(vpage: u32) -> u32 {
        let ret = MOCK_UNBIND_RET.with(|u| u.borrow_mut().remove(0));
        log(format!("unbind({vpage})={ret}"));
        ret
    }
    unsafe extern "win64" fn mock_pager_sort_scatter(begin: *mut u64, _end: *mut u64, n: usize) {
        let s = unsafe { std::slice::from_raw_parts_mut(begin, n) };
        s.sort_by_key(|&entry| entry >> 32);
    }
    unsafe extern "win64" fn mock_xmem_map_scatter(vas: *const u64, n: u32, phys: *const u64) -> u32 {
        let mut out = Vec::new();
        for i in 0..(n as usize) {
            out.push((unsafe { *vas.add(i) }, unsafe { *phys.add(i) }));
        }
        LAST_SCATTER.with(|s| *s.borrow_mut() = out);
        log(format!("xmem_scatter({n})"));
        1
    }
    unsafe extern "win64" fn mock_defer_destroy_alloc(kind: u32) -> u64 {
        log(format!("defer_alloc({kind})"));
        MOCK_DEFER_REC.with(|r| *r.borrow())
    }
    unsafe extern "win64" fn mock_buf_create_staging(sz: u32, _a: u32, _b: u8, _c: u32, _d: u32, _e: u8, _f: u8, _g: u8, _h: u64) -> u64 {
        log(format!("buf_staging({sz})"));
        MOCK_STAGING_TEX.with(|t| *t.borrow())
    }
    unsafe extern "win64" fn mock_ring_take_gfx(_ctx: u64, sz: u32, align: u32) -> u64 {
        log(format!("ring_take({sz},{align})"));
        MOCK_RING_BASE.with(|b| *b.borrow() + 0x100)
    }
    unsafe extern "win64" fn mock_subres_range_decode(out: *mut [u8; 16], _obj: u64, _sub: u32) {
        // 2 slices, 2 mips, 1 plane => packed = (2 << 5) | 2 = 0x42.
        let mut r = [0u8; 16];
        r[2..4].copy_from_slice(&0x0042u16.to_le_bytes());
        unsafe { *out = r };
    }
    unsafe extern "win64" fn mock_ring_release_page(_ctx: u64, ptr: u64) {
        log(format!("ring_release({ptr:#x})"));
    }
    unsafe extern "win64" fn mock_tex_unlock(_lock: u64) {
        log("tex_unlock".into());
    }
    unsafe extern "win64" fn mock_tex_get_aux(_tex: u64) -> u64 {
        0xdead_beef
    }
    unsafe extern "win64" fn mock_tex_lock(lock: u64) -> u8 {
        let ptr = MOCK_LOCK_PTR.with(|p| *p.borrow());
        unsafe { write_u64(lock as usize, ptr) };
        log(format!("tex_lock({ptr:#x})"));
        1
    }
    unsafe extern "win64" fn mock_tex_create_staging(
        _a: u64, _desc: *const [u8; 16], _b: u8, _c: u32, _d: u64, _e: u32, _f: u8, _g: *const [u8; 16], _h: u64, _i: u64,
    ) -> u64 {
        log("tex_staging".into());
        MOCK_STAGING_TEX.with(|t| *t.borrow())
    }
    unsafe extern "win64" fn mock_build_copy_loc(
        out: *mut D3d12TextureCopyLocation, _r: *const [u8; 8], mip: u32, slice: u32, plane: u32, obj: u64,
    ) {
        unsafe {
            *out = D3d12TextureCopyLocation {
                resource: read_u64((obj as usize) + 0x20),
                kind: 0,
                offset_or_subresource: (plane * 100 + slice * 10 + mip) as u64,
                ..D3d12TextureCopyLocation::default()
            };
        }
    }
    unsafe extern "win64" fn mock_memcpy(dst: u64, src: u64, len: u64) -> u64 {
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len as usize) };
        dst
    }
    unsafe extern "win64" fn mock_dispatch_compute(_ctx: u64, gx: i32, gy: i32, gz: u32) {
        log(format!("dispatch_compute({gx},{gy},{gz})"));
    }
    unsafe extern "win64" fn mock_fsr_pre_dispatch(_a: u64, _b: u64) {
        log("fsr_pre_dispatch".into());
    }
    unsafe extern "win64" fn mock_fsr_get_result(_ctx: u64) -> u64 {
        MOCK_FSR_RESULT.with(|r| *r.borrow())
    }
    unsafe extern "win64" fn mock_ffx_init_header(_desc: u64) {
        log("ffx_init_header".into());
    }
    unsafe extern "win64" fn mock_fsr_set_phase_dims(_p: u64, rw: u32, dw: u32) {
        log(format!("fsr_phase_dims({rw},{dw})"));
    }
    unsafe extern "win64" fn mock_ffx_wrap_tex(out: *mut [u8; 48], res: u64, state: u32) {
        let mut buf = [0u8; 48];
        buf[0..8].copy_from_slice(&res.to_le_bytes());
        buf[8..12].copy_from_slice(&state.to_le_bytes());
        unsafe { *out = buf };
    }
    unsafe extern "win64" fn mock_ffx_wrap_exposure(out: *mut [u8; 48], res: u64, state: u32) {
        let mut buf = [0u8; 48];
        buf[0..8].copy_from_slice(&res.to_le_bytes());
        buf[8..12].copy_from_slice(&state.to_le_bytes());
        buf[12] = 0xee;
        unsafe { *out = buf };
    }
    unsafe extern "win64" fn mock_fsr_debug_fill(_p: u64, v: u32) {
        log(format!("fsr_debug_fill({v})"));
    }
    unsafe extern "win64" fn mock_fsr_debug_draw(_params: u64) {
        log("fsr_debug_draw".into());
    }
    unsafe extern "win64" fn mock_bind_srv_extra(_ctx: u64, slot: u32, _z: u32) {
        log(format!("bind_srv_extra({slot})"));
    }
    unsafe extern "win64" fn mock_bind_cbv(_ctx: u64, slot: u32, _cb: u64) {
        log(format!("bind_cbv({slot})"));
    }
    unsafe extern "win64" fn mock_transition_barrier(_ctx: u64, flags: u8, res: u64, _sub: *const [u8; 6], state: u16) {
        log(format!("trans({flags},{res:#x},{state:#x})"));
    }
    unsafe extern "win64" fn mock_alloc_cbv(_ctx: u64, slot: u32, _src: u64, sz: u32) -> u64 {
        log(format!("alloc_cbv({slot},{sz:#x})"));
        0xc000_0000 + sz as u64
    }
    unsafe extern "win64" fn mock_get_depth_holder() -> u64 {
        MOCK_DEPTH_HOLDER.with(|d| *d.borrow())
    }
    unsafe extern "win64" fn mock_ctx_restore_state(_ctx: u64) {
        log("ctx_restore_state".into());
    }
    unsafe extern "win64" fn mock_init_tls() {
        log("init_tls".into());
    }
    unsafe extern "win64" fn mock_ffx_dispatch(_ctx: u64, desc: *const FfxDispatchDescUpscale) -> u32 {
        LAST_FFX_DESC.with(|d| *d.borrow_mut() = Some(unsafe { *desc }));
        log("ffx_dispatch".into());
        0
    }

    // COM mocks
    unsafe extern "win64" fn mock_com_create_pso_1c8(_dev: u64, _desc: u64, _iid: u64, out: *mut u64) -> i32 {
        let hr = MOCK_PSO_HR.with(|v| if v.borrow().is_empty() { 0 } else { v.borrow_mut().remove(0) });
        if hr >= 0 {
            let pso = MOCK_PSO_OUT.with(|o| {
                let mut m = o.borrow_mut();
                let v = *m;
                *m += 0x10;
                v
            });
            unsafe { *out = pso };
        }
        log(format!("create_pso_1c8(hr={hr:#x})"));
        hr
    }
    unsafe extern "win64" fn mock_com_exec_lists(_q: u64, n: u32, lists: *const u64, tok: u64, flags: u32) {
        let first = if n > 0 { unsafe { *lists } } else { 0 };
        log(format!("exec_lists(n={n},first={first:#x},tok={tok:#x},flags={flags})"));
    }
    unsafe extern "win64" fn mock_com_cb_v0(_obj: u64, arg: u64) {
        log(format!("cb_v0({arg:#x})"));
    }
    unsafe extern "win64" fn mock_com_wait_frame(_dev: u64, ev: u32, _to: u32, _a: u32, _b: u32, tok_ptr: *mut u64) -> i32 {
        if ev == 0 {
            unsafe { *tok_ptr = 0x7777_8888 };
        }
        log(format!("wait_frame(ev={ev},tok={:#x})", unsafe { *tok_ptr }));
        0
    }
    unsafe extern "win64" fn mock_com_present_x(_q: u64, n: u32, planes: *const PresentPlaneParams, pp: *const PresentParams) -> i32 {
        let w6 = unsafe { (*pp).words[6] };
        let tok = if n > 0 { unsafe { (*planes).token } } else { 0 };
        log(format!("present_x(n={n},tok={tok:#x},w6={w6})"));
        0
    }
    unsafe extern "win64" fn mock_com_queue_signal(_q: u64, fence: u64, val: u64) -> i32 {
        log(format!("queue_signal({fence:#x},{val})"));
        0
    }
    unsafe extern "win64" fn mock_com_barrier(_list: u64, n: u32, _b: *const [u64; 4]) {
        log(format!("barrier({n})"));
    }
    unsafe extern "win64" fn mock_com_copy_buf(_list: u64, dst: u64, doff: u64, src: u64, soff: u64, len: u64) {
        log(format!("copy_buf({dst:#x}+{doff:#x}<-{src:#x}+{soff:#x},{len:#x})"));
    }
    unsafe extern "win64" fn mock_com_copy_tex(
        _list: u64,
        dst: *const D3d12TextureCopyLocation,
        x: u32,
        y: u32,
        z: u32,
        src: *const D3d12TextureCopyLocation,
        bx: *const D3d12Box,
        _flags: u32,
    ) {
        let d = unsafe { *dst };
        let s = unsafe { *src };
        let has_box = !bx.is_null();
        log(format!(
            "copy_tex(dst={:#x}[{}],xyz=({x},{y},{z}),src={:#x}[k={},off={:#x},pitch={}],box={has_box})",
            d.resource, d.offset_or_subresource, s.resource, s.kind, s.offset_or_subresource, s.row_pitch
        ));
    }
    unsafe extern "win64" fn mock_com_copy_res(_list: u64, dst: u64, src: u64, _flags: u32) {
        log(format!("copy_res({dst:#x}<-{src:#x})"));
    }
    unsafe extern "win64" fn mock_com_destroy_v0(obj: u64, flag: u32) {
        log(format!("destroy_v0({obj:#x},{flag})"));
    }
    unsafe extern "win64" fn mock_com_tile_map(_q: u64, n: u32, ops: *const PagerTileOp, heap: u64, flags: u32, _z: u32) {
        let mut rec = Vec::new();
        for i in 0..(n as usize) {
            let op = unsafe { *ops.add(i) };
            let ranges = unsafe { std::slice::from_raw_parts(op.ranges, op.num_ranges as usize) }.to_vec();
            rec.push((op.va_window_b, op.num_ranges, ranges));
        }
        LAST_TILE_OPS.with(|t| *t.borrow_mut() = rec);
        log(format!("tile_map(n={n},heap={heap:#x},flags={flags:#x})"));
    }
    unsafe extern "win64" fn mock_bvh_set_morton(_bvh: u64, en: u8) {
        log(format!("bvh_morton({en})"));
    }
    unsafe extern "win64" fn mock_bvh_build(_bvh: u64, _list: u64, n: u32, descs: *const c_void) {
        let arr = unsafe { std::slice::from_raw_parts(descs as *const RtasBuildDesc, n as usize) };
        let post_n: u32 = arr.iter().map(|d| d.num_postbuild_descs).sum();
        let scratch: Vec<u64> = arr.iter().map(|d| d.scratch_va).collect();
        log(format!("bvh_build(n={n},post={post_n},scratch={scratch:x?})"));
    }

    fn mock_title() -> Step5B5Title {
        Step5B5Title {
            event_set: mock_event_set,
            sem_wait: mock_sem_wait,
            sem_signal: mock_sem_signal,
            rdev_check_hresult_fatal: mock_hr_check,
            pso_hash_key: mock_pso_hash,
            xmem_new16: mock_xmem_new16,
            pso_hash_rehash: mock_pso_rehash,
            free_batch_job: mock_free_batch_job,
            xlength_error: mock_xlength_error,
            lock_release: mock_lock_rel,
            lock_acquire: mock_lock_acq,
            frame_marker: mock_frame_marker,
            flush_state_reset: mock_flush_state_reset,
            post_submit_hook: mock_post_submit_hook,
            on_frame_token: mock_on_frame_token,
            present_check: mock_present_check,
            pre_present: mock_pre_present,
            post_present: mock_post_present,
            cmdlist_wait_flag: mock_cmdlist_wait_flag,
            cmdlist_submit_gfx: mock_cmdlist_submit_gfx,
            cmdlist_open_gfx: mock_cmdlist_open_gfx,
            rtas_transition_buf_gfx: mock_rtas_transition,
            flush_gfx_barriers: mock_flush_gfx_barriers,
            cmdlist_need_flush_gfx: mock_need_flush_gfx,
            pager_lock_fn: mock_pager_lock,
            pager_unlock_fn: mock_pager_unlock,
            pager_unbind_page: mock_pager_unbind_page,
            pager_sort_scatter: mock_pager_sort_scatter,
            pager_bind_page: mock_pager_bind_page,
            xmem_map_phys_pages_scatter: mock_xmem_map_scatter,
            defer_destroy_alloc: mock_defer_destroy_alloc,
            buf_create_staging: mock_buf_create_staging,
            ring_take_gfx: mock_ring_take_gfx,
            subres_range_decode: mock_subres_range_decode,
            ring_release_page: mock_ring_release_page,
            tex_unlock: mock_tex_unlock,
            tex_get_aux_handle: mock_tex_get_aux,
            tex_lock: mock_tex_lock,
            tex_create_staging: mock_tex_create_staging,
            build_copy_loc: mock_build_copy_loc,
            memcpy_fn: mock_memcpy,
            dispatch_compute: mock_dispatch_compute,
            fsr_pre_dispatch: mock_fsr_pre_dispatch,
            fsr_get_result: mock_fsr_get_result,
            ffx_init_header: mock_ffx_init_header,
            fsr_set_phase_dims: mock_fsr_set_phase_dims,
            ffx_wrap_tex: mock_ffx_wrap_tex,
            ffx_wrap_exposure: mock_ffx_wrap_exposure,
            fsr_debug_fill: mock_fsr_debug_fill,
            fsr_debug_draw: mock_fsr_debug_draw,
            bind_srv_extra: mock_bind_srv_extra,
            bind_cbv: mock_bind_cbv,
            transition_barrier: mock_transition_barrier,
            alloc_cbv: mock_alloc_cbv,
            get_depth_holder: mock_get_depth_holder,
            ctx_restore_state: mock_ctx_restore_state,
            init_tls: mock_init_tls,
            ffx_dispatch: mock_ffx_dispatch,
            trap: test_trap,
        }
    }

    #[test]
    fn manifest_and_targets_are_unique_disjoint_and_account_for_all_11_rvas() {
        assert_eq!(entries().len(), 6);
        assert_eq!(deferred().len(), 5);

        let expected_all = BTreeSet::from([
            0x247_74c0usize,
            0x248_1e90,
            0x249_0110,
            0x0cc_8170,
            0x0f2_c470,
            0x248_b570,
            0x04f_4210,
            0x247_09c0,
            0x28e_f700,
            0x35a_3b80,
            0x247_8440,
        ]);

        let mut seen = BTreeSet::new();
        let mut native_addrs = BTreeSet::new();
        let mut check_addrs = BTreeSet::new();
        for t in entries() {
            assert!(seen.insert(t.baked.rva), "duplicate target rva {:#x}", t.baked.rva);
            assert!(native_addrs.insert(native_entry(t.baked.rva).unwrap()));
            assert!(check_addrs.insert(check_entry(t.baked.rva).unwrap()));
            assert_eq!(is_tls_independent_rva(t.baked.rva), t.baked.rva != title_rva::FSR_DISPATCH);
        }
        for d in deferred() {
            assert!(seen.insert(d.rva), "overlap between native and deferred at {:#x}", d.rva);
            assert!(!is_tls_independent_rva(d.rva));
            assert!(native_entry(d.rva).is_none());
            assert!(check_entry(d.rva).is_none());
        }
        assert_eq!(seen, expected_all);

        // Verify detour manifest JSON fragment matches NATIVE_TARGETS bit-for-bit.
        let json = include_str!("../testdata/sga_step5_b5_detours.json");
        for t in entries() {
            let rva_str = format!("\"rva\": \"0x{:x}\"", t.baked.rva);
            let exp_str = format!("\"hal_export_name\": \"{}\"", t.baked.export);
            let pro_hex: String = t.baked.prologue.iter().map(|b| format!("{b:02x}")).collect();
            let pro_str = format!("\"expected_prologue_hex\": \"{pro_hex}\"");
            assert!(json.contains(&rva_str), "manifest missing {rva_str}");
            assert!(json.contains(&exp_str), "manifest missing {exp_str}");
            assert!(json.contains(&pro_str), "manifest missing {pro_str}");
        }
    }

    #[test]
    fn pso_batch_compile_job_inserts_dedups_and_wakes_waiters() {
        reset_tls();
        let globals = Block::new(0x100);
        let dev_vtbl = Block::new(0x300);
        let dev_obj = Block::new(0x20);
        let mgr = Block::new(0x600);
        let map_obj = Block::new(0x80);
        let head = Block::new(0x48);
        let buckets = Block::new(16 * 16); // 8 buckets * 2 ptrs
        let alloc1 = Block::new(0x48);
        let alloc2 = Block::new(0x48);
        let node1 = Block::new(0x80);
        let node2 = Block::new(0x80);
        let node3 = Block::new(0x80);
        let node_end = Block::new(0x80);
        let job = Block::new(0x60);

        unsafe {
            write_u64(dev_vtbl.addr() + 0x1c8, mock_com_create_pso_1c8 as *const () as usize as u64);
            write_u64(dev_obj.addr(), dev_vtbl.addr() as u64);
            write_u64(globals.addr(), dev_obj.addr() as u64);

            // Init circular list head
            write_u64(head.addr(), head.addr() as u64);
            write_u64(head.addr() + 8, head.addr() as u64);
            for i in 0..16 {
                write_u64(buckets.addr() + i * 8, head.addr() as u64);
            }
            write_f32(map_obj.addr() + 0x10, 1.0); // max_load
            write_u64(map_obj.addr() + 0x18, head.addr() as u64);
            write_u64(map_obj.addr() + 0x20, 0); // size
            write_u64(map_obj.addr() + 0x28, buckets.addr() as u64);
            write_u64(map_obj.addr() + 0x40, 7); // mask (8 buckets)
            write_u64(map_obj.addr() + 0x48, 8); // bucket count

            // 3 nodes: key=0x11 (ok), key=0x11 (dup -> skip insert), key=0x22 (fail hr=-1)
            write_u64(node1.addr(), node2.addr() as u64);
            write_u64(node1.addr() + 0x18, 0x11);
            write_u64(node1.addr() + 0x20, 0xaaaa_bbbb);
            write_u64(node2.addr(), node3.addr() as u64);
            write_u64(node2.addr() + 0x18, 0x11);
            write_u64(node3.addr(), node_end.addr() as u64);
            write_u64(node3.addr() + 0x18, 0x22);

            write_u64(job.addr() + 0x10, mgr.addr() as u64);
            write_u64(job.addr() + 0x18, map_obj.addr() as u64);
            write_u64(job.addr() + 0x20, 0x9999_0000); // root_sig
            write_u64(job.addr() + 0x28, node1.addr() as u64);
            write_u64(job.addr() + 0x30, node_end.addr() as u64);

            // Seed 2 waiting readers in lock_word (bits 8..15) and refcnt = 0x8000_0001
            write_u32(mgr.addr() + 0x2c8, 0x0000_0200);
            write_u64(mgr.addr() + 0x2d0, 0);
            write_u32(mgr.addr() + 0x540, 0x8000_0001);
            write_u64(mgr.addr() + 0x548, 0x5555_6666);

            NEXT_ALLOC_PTRS.with(|v| *v.borrow_mut() = vec![alloc1.addr() as u64, alloc2.addr() as u64]);
            MOCK_PSO_HR.with(|h| *h.borrow_mut() = vec![0, 0, -1]);

            let at = Addresses {
                device: globals.addr(),
                iid_pso_1c8: globals.addr() + 0x20,
                str_unordered_map_too_long: globals.addr() + 0x40,
                ..Addresses::default()
            };
            let rt = Step5B5Runtime::new(mock_title(), at);
            let ret = rt.run_pso_batch_compile_job(job.addr() as u64);
            assert_eq!(ret, 1);
            assert_eq!(read_u64(node1.addr() + 0x40), 0x9999_0000);
            // Only 1 unique key inserted (node2 was duplicate key=0x11, node3 had hr=-1).
            assert_eq!(read_u64(map_obj.addr() + 0x20), 1);
            assert_eq!(read_u64(alloc1.addr() + 0x10), 0x11);
            assert_eq!(read_u64(alloc1.addr() + 0x40), 0x4000_0000 >> 1);
            // Bucket 1 (0x11 & 7 == 1) points both first & last to alloc1.
            assert_eq!(read_u64(buckets.addr() + 16), alloc1.addr() as u64);
            assert_eq!(read_u64(buckets.addr() + 24), alloc1.addr() as u64);
            // Waiting readers woken (+2 in upper 32 bits of reader_sem) & lock cleared.
            assert_eq!(read_u32(mgr.addr() + 0x2c8), 0);
            assert_eq!(read_u64(mgr.addr() + 0x2d0) >> 32, 2);
            assert_eq!(read_u32(mgr.addr() + 0x540), 0x8000_0000);
            let lg = take_log();
            assert!(lg.iter().any(|s| s == "event_set(0x55556666)"));
            assert!(lg.iter().any(|s| s.starts_with("free_batch_job(")));
        }
    }

    #[test]
    fn pso_batch_compile_job_triggers_rehash_when_load_exceeds_max() {
        reset_tls();
        let globals = Block::new(0x100);
        let dev_vtbl = Block::new(0x300);
        let dev_obj = Block::new(0x20);
        let mgr = Block::new(0x600);
        let map_obj = Block::new(0x80);
        let head = Block::new(0x48);
        let buckets = Block::new(16 * 16);
        let alloc1 = Block::new(0x48);
        let node1 = Block::new(0x80);
        let node_end = Block::new(0x80);
        let job = Block::new(0x60);

        unsafe {
            write_u64(dev_vtbl.addr() + 0x1c8, mock_com_create_pso_1c8 as *const () as usize as u64);
            write_u64(dev_obj.addr(), dev_vtbl.addr() as u64);
            write_u64(globals.addr(), dev_obj.addr() as u64);
            write_u64(head.addr(), head.addr() as u64);
            write_u64(head.addr() + 8, head.addr() as u64);
            for i in 0..16 {
                write_u64(buckets.addr() + i * 8, head.addr() as u64);
            }
            write_f32(map_obj.addr() + 0x10, 1.0);
            write_u64(map_obj.addr() + 0x18, head.addr() as u64);
            write_u64(map_obj.addr() + 0x20, 8); // size=8 -> new_size=9 > 8*1.0 -> triggers rehash(64)
            write_u64(map_obj.addr() + 0x28, buckets.addr() as u64);
            write_u64(map_obj.addr() + 0x40, 7);
            write_u64(map_obj.addr() + 0x48, 8);

            write_u64(node1.addr(), node_end.addr() as u64);
            write_u64(node1.addr() + 0x18, 0x33);
            write_u64(job.addr() + 0x10, mgr.addr() as u64);
            write_u64(job.addr() + 0x18, map_obj.addr() as u64);
            write_u64(job.addr() + 0x28, node1.addr() as u64);
            write_u64(job.addr() + 0x30, node_end.addr() as u64);
            write_u32(mgr.addr() + 0x540, 2);
            NEXT_ALLOC_PTRS.with(|v| *v.borrow_mut() = vec![alloc1.addr() as u64]);

            let at = Addresses { device: globals.addr(), ..Addresses::default() };
            let rt = Step5B5Runtime::new(mock_title(), at);
            assert_eq!(rt.run_pso_batch_compile_job(job.addr() as u64), 1);
            assert!(take_log().iter().any(|s| s == "pso_rehash(64)"));
        }
    }

    #[test]
    fn submit_present_worker_executes_batches_callbacks_tokens_and_present() {
        reset_tls();
        let worker = Block::new(0x2000);
        let ring_items = Block::new(8 * 0x50);
        let q_vtbl = Block::new(0x200);
        let q_obj = Block::new(0x20);
        let cb_vtbl = Block::new(0x40);
        let cb_obj = Block::new(0x20);
        let dev_vtbl = Block::new(0x300);
        let dev_obj = Block::new(0x20);
        let done_sem = Block::new(0x10);
        let done_val = Block::new(0x10);
        let globals = Block::new(0x1000);

        unsafe {
            write_u64(q_vtbl.addr() + 0x80, mock_com_queue_signal as *const () as usize as u64);
            write_u64(q_vtbl.addr() + 0x100, mock_com_present_x as *const () as usize as u64);
            write_u64(q_vtbl.addr() + 0x118, mock_com_exec_lists as *const () as usize as u64);
            write_u64(q_obj.addr(), q_vtbl.addr() as u64);

            write_u64(cb_vtbl.addr(), mock_com_cb_v0 as *const () as usize as u64);
            write_u64(cb_obj.addr(), cb_vtbl.addr() as u64);

            write_u64(dev_vtbl.addr() + 0x280, mock_com_wait_frame as *const () as usize as u64);
            write_u64(dev_obj.addr(), dev_vtbl.addr() as u64);

            // 4 items in ring:
            // [0]: kind=3 (acquire frame token via WaitFrameEventX, frame_idx=4)
            let it0 = ring_items.addr();
            write_u8(it0, 3);
            write_u64(it0 + 0x08, 0); // tok==0 => WaitFrameEventX(0)
            write_u64(it0 + 0x10, 4);
            // [1]: kind=0 (cmdlist 0x1111)
            let it1 = it0 + 0x50;
            write_u8(it1, 0);
            write_u64(it1 + 0x08, 0x1111);
            write_u64(it1 + 0x10, 0xaa01);
            write_u64(it1 + 0x18, cb_obj.addr() as u64);
            // [2]: kind=1 (standalone callback)
            let it2 = it1 + 0x50;
            write_u8(it2, 1);
            write_u64(it2 + 0x08, 1);
            write_u64(it2 + 0x10, 0xbb02);
            write_u64(it2 + 0x18, cb_obj.addr() as u64);
            // [3]: kind=2 (PresentX, 1 plane, frame_id=5, signal present_sem)
            let it3 = it2 + 0x50;
            write_u8(it3, 2);
            write_u32(it3 + 0x38, 1); // 1 plane
            write_u8(it3 + 0x3e, 0); // pparams.words[6] = 1
            write_u8(it3 + 0x44, 1); // signal present_sem
            write_u64(it3 + 0x48, 5);

            // Queue 2 packets in worker ring: read_idx starts at 0 -> reads slot 1 (work), then slot 2 (queue=0 exit)
            write_u32(worker.addr() + 0x1b2c, 0);
            write_u32(worker.addr() + 0x1b30, 2);
            write_u64(worker.addr() + 0x1b38, 2u64 << 32); // in_sem = 2

            let e1 = worker.addr() + 0x10 + 0x48;
            write_u64(e1, q_obj.addr() as u64);
            write_u8(e1 + 0x08, 1);
            write_u64(e1 + 0x10, ring_items.addr() as u64);
            write_u32(e1 + 0x18, 8);
            write_u32(e1 + 0x1c, 0);
            write_u32(e1 + 0x20, 4);
            write_u64(e1 + 0x28, done_sem.addr() as u64);
            write_u64(e1 + 0x30, 0xfee0);
            write_u64(e1 + 0x38, done_val.addr() as u64);
            write_u64(e1 + 0x40, 42);

            let e2 = worker.addr() + 0x10 + 2 * 0x48;
            write_u64(e2, 0); // sentinel exit

            let frame_ring = globals.addr() + 0x100;
            let at = Addresses {
                device: globals.addr(),
                frame_token: globals.addr() + 0x10,
                frame_latency: globals.addr() + 0x20,
                frame_ring,
                ..Addresses::default()
            };
            write_u64(at.device, dev_obj.addr() as u64);
            write_u32(at.frame_latency, 1); // wait_idx = 5 - 1 = 4 (reads token stored by item 0!)

            let rt = Step5B5Runtime::new(mock_title(), at);
            rt.run_submit_present_worker(worker.addr() as u64);

            assert_eq!(read_u64(at.frame_token), 0); // cleared after PresentX
            assert_eq!(read_u64(frame_ring + 4 * 0x90 + 8), 0x7777_8888);
            assert_eq!(read_u64(done_val.addr()), 42);
            assert_eq!(read_u64(done_sem.addr()) >> 32, 4);
            assert_eq!(read_u64(worker.addr() + 0x1be8) >> 32, 1);
            assert_eq!(read_u64(worker.addr() + 0x08) >> 32, 2); // free_sem signaled twice

            let lg = take_log();
            assert!(lg.iter().any(|s| s == "wait_frame(ev=0,tok=0x77778888)"));
            assert!(lg.iter().any(|s| s == "exec_lists(n=1,first=0x1111,tok=0x77778888,flags=3)"));
            assert!(lg.iter().any(|s| s == "cb_v0(0xaa01)"));
            assert!(lg.iter().any(|s| s == "cb_v0(0xbb02)"));
            assert!(lg.iter().any(|s| s == "wait_frame(ev=2,tok=0x77778888)"));
            assert!(lg.iter().any(|s| s == "present_x(n=1,tok=0x77778888,w6=1)"));
            assert!(lg.iter().any(|s| s == "queue_signal(0xfee0,42)"));
        }
    }

    #[test]
    fn rtas_build_batched_gfx_tlas_morton_and_blas_postbuild_copy() {
        reset_tls();
        let globals = Block::new(0x200);
        let ctx = Block::new(0x13000);
        let flag_word = Block::new(0x10);
        let list_vtbl = Block::new(0x200);
        let list_obj = Block::new(0x20);
        let pb_buf = Block::new(0x40);
        let dst_buf = Block::new(0x40);
        let desc0 = Block::new(0x60);
        let desc1 = Block::new(0x60);

        unsafe {
            write_u64(list_vtbl.addr() + 0x78, mock_com_copy_buf as *const () as usize as u64);
            write_u64(list_vtbl.addr() + 0xd0, mock_com_barrier as *const () as usize as u64);
            write_u64(list_obj.addr(), list_vtbl.addr() as u64);

            let cmdbuf = ctx.addr() + 0x12780;
            write_u64(cmdbuf + 0x48, list_obj.addr() as u64);
            write_u64(cmdbuf - 0x5e8, flag_word.addr() as u64); // gfx context flag ptr!
            write_u32(flag_word.addr(), 0);

            write_u64(pb_buf.addr() + 0x18, 0x5000_0000);
            write_u64(pb_buf.addr() + 0x20, 0x9001);
            write_u16(pb_buf.addr() + 0x0c, 16); // stride = 16

            write_u16(dst_buf.addr() + 0x10, 0x2040);
            write_u32(dst_buf.addr() + 0x14, 0x40); // dst_off = 0x40
            write_u64(dst_buf.addr() + 0x20, 0x9002);

            write_u64(desc0.addr() + 0x08, 0x300);
            write_u64(desc0.addr() + 0x10, 0x100);
            write_u64(desc0.addr() + 0x18, 0xdead_0000);
            write_u64(desc0.addr() + 0x20, dst_buf.addr() as u64);
            write_u8(desc0.addr() + 0x2c, 2); // postbuild bit

            write_u64(desc1.addr() + 0x08, 0x300);
            write_u64(desc1.addr() + 0x10, 0x200);
            write_u64(desc1.addr() + 0x18, 0xdead_0000);
            write_u8(desc1.addr() + 0x2c, 2);

            let descs = [desc0.addr() as u64, desc1.addr() as u64];
            let dst_vas = [0x1000_0000u64, 0x2000_0000u64];
            let updates = [0u8, 1u8];

            let at = Addresses {
                iat_bvh_build_batched: globals.addr(),
                iat_bvh_set_64bit_morton: globals.addr() + 0x08,
                bvh_builder: globals.addr() + 0x10,
                rtas_tlas_slots: globals.addr() + 0x20,
                rtas_tlas_toggle: globals.addr() + 0x30,
                rtas_postbuild_buf: globals.addr() + 0x40,
                ..Addresses::default()
            };
            write_u64(at.iat_bvh_build_batched, mock_bvh_build as *const () as usize as u64);
            write_u64(at.iat_bvh_set_64bit_morton, mock_bvh_set_morton as *const () as usize as u64);
            write_u64(at.bvh_builder, 0xb000);
            write_u64(at.rtas_postbuild_buf, pb_buf.addr() as u64);
            write_u32(at.rtas_tlas_toggle, 0);
            write_u64(at.rtas_tlas_slots + 8, 0xdead);

            let rt = Step5B5Runtime::new(mock_title(), at);

            // 1. TLAS mode (mode_flag=0) toggles 0->1, clears slot[1], brackets Set64BitMortonCodes(1..0).
            MOCK_NEED_FLUSH.with(|f| *f.borrow_mut() = 1);
            rt.run_rtas_build_batched_gfx(
                cmdbuf as u64,
                descs.as_ptr() as u64,
                dst_vas.as_ptr() as u64,
                updates.as_ptr() as u64,
                2,
                0x8000_0000,
                0x1000,
                0,
            );
            assert_eq!(read_u32(at.rtas_tlas_toggle), 1);
            assert_eq!(read_u64(at.rtas_tlas_slots + 8), 0);
            let lg0 = take_log();
            assert!(lg0.iter().any(|s| s == "bvh_morton(1)"));
            assert!(lg0.iter().any(|s| s == "bvh_morton(0)"));
            assert!(lg0.iter().any(|s| s == "submit_gfx"));
            assert!(lg0.iter().any(|s| s == "bvh_build(n=2,post=0,scratch=[80000000, 80000300])"));

            // 2. BLAS mode (mode_flag=1) with tight scratch_cap=0x300 forces split + postbuild CopyBufferRegion.
            reset_tls();
            rt.run_rtas_build_batched_gfx(
                cmdbuf as u64,
                descs.as_ptr() as u64,
                dst_vas.as_ptr() as u64,
                updates.as_ptr() as u64,
                2,
                0x8000_0000,
                0x300,
                1,
            );
            let lg1 = take_log();
            assert_eq!(lg1.iter().filter(|s| s.starts_with("bvh_build(")).count(), 2);
            assert!(lg1.iter().any(|s| s == "copy_buf(0x9002+0x40<-0x9001+0x0,0x10)"));
            assert!(lg1.iter().any(|s| s.contains("5->24")));
            assert!(lg1.iter().any(|s| s.contains("24->5")));

            reset_tls();
            rt.run_rtas_build_batched_gfx(
                cmdbuf as u64,
                descs.as_ptr() as u64,
                dst_vas.as_ptr() as u64,
                updates.as_ptr() as u64,
                2,
                0x8000_0000,
                0x500,
                1,
            );
            let lg2 = take_log();
            let builds: Vec<&String> = lg2.iter().filter(|s| s.starts_with("bvh_build(")).collect();
            assert_eq!(builds, ["bvh_build(n=2,post=1,scratch=[80000000, 80000300])"]);
        }
    }

    #[test]
    fn pager_commit_scatter_and_tiles_maps_unmaps_dedups_and_updates_freelist() {
        reset_tls();
        let globals = Block::new(0x200);
        let next_table = Block::new(0x100);
        let phys_table = Block::new(0x100);
        let q_vtbl = Block::new(0x200);
        let q_obj = Block::new(0x20);
        let batch = Block::new(0x40);

        unsafe {
            write_u64(q_vtbl.addr() + 0xf8, mock_com_tile_map as *const () as usize as u64);
            write_u64(q_obj.addr(), q_vtbl.addr() as u64);

            // Build 21-bit packed freelist: 1 -> 4 -> 0x1fffff (crosses u64 word boundary!)
            packed21_write(next_table.addr(), 1, 4);
            packed21_write(next_table.addr(), 4, 0x1f_ffff);
            // Physical page indices for slots 1 and 4
            packed21_write(phys_table.addr(), 1, 0x123);
            packed21_write(phys_table.addr(), 4, 0x456);

            // Op 0: kind=0 (map + tile + scatter), vpage=0x10, count=2 (count_m1=1)
            // Op 1: kind=3 (unmap + tile + scatter), vpage=0x11, count=1 (count_m1=0) -> duplicates vpage=0x11!
            let ops = [
                (0u32 << 29) | (0x10u32 << 8) | 1,
                (3u32 << 29) | (0x11u32 << 8) | 0,
            ];
            write_u64(batch.addr(), ops.as_ptr() as u64);
            write_u64(batch.addr() + 0x08, ops.as_ptr().add(ops.len()) as u64);
            write_u32(batch.addr() + 0x18, 3); // 3 scatter page ops
            write_u32(batch.addr() + 0x1c, 3); // 2 map ranges + 1 unmap range
            write_u32(batch.addr() + 0x20, 2); // 2 tile ops

            MOCK_UNBIND_RET.with(|u| *u.borrow_mut() = vec![7]);

            let at = Addresses {
                pager_heap: globals.addr(),
                pager_tile_flags: globals.addr() + 0x08,
                pager_lock: globals.addr() + 0x10,
                pager_phys_table: globals.addr() + 0x20,
                pager_next_table: globals.addr() + 0x28,
                pager_free_head: globals.addr() + 0x30,
                pager_free_tail: globals.addr() + 0x34,
                pager_free_count: globals.addr() + 0x38,
                pager_queue: globals.addr() + 0x40,
                window_a: globals.addr() + 0x48,
                window_b: globals.addr() + 0x50,
                ..Addresses::default()
            };
            write_u64(at.pager_heap, 0xbeef);
            write_u32(at.pager_tile_flags, 0x5);
            write_u64(at.pager_phys_table, phys_table.addr() as u64);
            write_u64(at.pager_next_table, next_table.addr() as u64);
            write_u32(at.pager_free_head, 1);
            write_u32(at.pager_free_tail, 4);
            write_u32(at.pager_free_count, 2);
            write_u64(at.pager_queue, q_obj.addr() as u64);
            write_u64(at.window_a, 0x1_0000_0000);
            write_u64(at.window_b, 0x2_0000_0000);

            let rt = Step5B5Runtime::new(mock_title(), at);
            rt.run_pager_commit_scatter_and_tiles(batch.addr() as u64);

            // Batch counters cleared
            assert_eq!(read_u64(batch.addr() + 0x08), ops.as_ptr() as u64);
            assert_eq!(read_u64(batch.addr() + 0x18), 0);
            assert_eq!(read_u32(batch.addr() + 0x20), 0);
            // Freelist popped 1 & 4 (count 2->0), then pushed 7 (count 0->1, head=tail=7, next[7]=EMPTY)
            assert_eq!(read_u32(at.pager_free_count), 1);
            assert_eq!(read_u32(at.pager_free_head), 7);
            assert_eq!(read_u32(at.pager_free_tail), 7);
            assert_eq!(packed21_read(next_table.addr(), 7), 0x1f_ffff);

            // Scatter deduplicated 3 -> 2 unique VAs (0x10 and 0x11)
            LAST_SCATTER.with(|s| {
                let sc = s.borrow();
                assert_eq!(sc.len(), 2);
                assert_eq!(sc[0], (0x1_0010_0000, 0x123 << 4));
                assert_eq!(sc[1].0, 0x1_0011_0000);
            });
            // Tile ops emitted on Window B
            LAST_TILE_OPS.with(|t| {
                let ops = t.borrow();
                assert_eq!(ops.len(), 2);
                assert_eq!(ops[0].0, 0x2_0010_0000);
                assert_eq!(ops[0].1, 2);
                assert_eq!(ops[0].2[0], PagerTileRange { flags: 1, tile_offset: 1, count: 1 });
                assert_eq!(ops[0].2[1], PagerTileRange { flags: 1, tile_offset: 4, count: 1 });
                assert_eq!(ops[1].0, 0x2_0011_0000);
                assert_eq!(ops[1].1, 1);
                assert_eq!(ops[1].2[0], PagerTileRange { flags: 2, tile_offset: 0, count: 1 });
            });
        }
    }

    #[test]
    fn copy_texture_regions_covers_cpu_ring_staging_and_gpu_tex_and_buf_paths() {
        reset_tls();
        let globals = Block::new(0x100);
        let ctx = Block::new(0x13000);
        let list_vtbl = Block::new(0x300);
        let list_obj = Block::new(0x20);
        let ring_mem = Block::new(0x1000);
        let cpu_src = Block::new(0x400);
        let dst_obj = Block::new(0x60);
        let src_obj = Block::new(0x60);
        let staging_obj = Block::new(0x60);
        let staging_vtbl = Block::new(0x40);
        let defer_rec = Block::new(0x40);
        let dst_arg = Block::new(0x60);
        let src_arg = Block::new(0x60);

        unsafe {
            write_u64(list_vtbl.addr() + 0x78, mock_com_copy_buf as *const () as usize as u64);
            write_u64(list_vtbl.addr() + 0x2a8, mock_com_copy_tex as *const () as usize as u64);
            write_u64(list_vtbl.addr() + 0x2b0, mock_com_copy_res as *const () as usize as u64);
            write_u64(list_obj.addr(), list_vtbl.addr() as u64);
            let cmdbuf = ctx.addr() + 0x12780;
            write_u64(cmdbuf + 0x48, list_obj.addr() as u64);

            write_u64(staging_vtbl.addr(), mock_com_destroy_v0 as *const () as usize as u64);
            write_u64(staging_obj.addr(), staging_vtbl.addr() as u64);
            write_u16(staging_obj.addr() + 0x10, 0x2044); // bit 2 (aux) + 0x2040 (offset)
            write_u32(staging_obj.addr() + 0x14, 0x200);
            write_u64(staging_obj.addr() + 0x20, 0x57a9);

            MOCK_RING_BASE.with(|b| *b.borrow_mut() = ring_mem.addr() as u64);
            MOCK_STAGING_TEX.with(|t| *t.borrow_mut() = staging_obj.addr() as u64);
            MOCK_LOCK_PTR.with(|p| *p.borrow_mut() = ring_mem.addr() as u64 + 0x400);
            MOCK_DEFER_REC.with(|r| *r.borrow_mut() = defer_rec.addr() as u64);

            let at = Addresses {
                ring_resource: globals.addr(),
                ring_base: globals.addr() + 0x08,
                ring_max_size: globals.addr() + 0x10,
                ..Addresses::default()
            };
            write_u64(at.ring_resource, 0x1111_0000);
            write_u64(at.ring_base, ring_mem.addr() as u64);
            write_u32(at.ring_max_size, 0x400); // 1 KiB ring threshold

            let rt = Step5B5Runtime::new(mock_title(), at);

            // 1. CPU -> Texture fast ring path (2 rows x 64B -> aligned 256B = 512B < 1024B)
            write_u16(dst_obj.addr() + 0x10, 0x980);
            write_u64(dst_obj.addr() + 0x20, 0x2222);
            write_u8(dst_obj.addr() + 0x3f, 28);
            write_u64(dst_arg.addr() + 0x08, dst_obj.addr() as u64);
            write_u32(dst_arg.addr() + 0x20, 0);
            write_u32(dst_arg.addr() + 0x24, 0);
            write_u32(dst_arg.addr() + 0x28, 0);
            write_u32(dst_arg.addr() + 0x2c, 16);
            write_u32(dst_arg.addr() + 0x30, 2); // h=2
            write_u32(dst_arg.addr() + 0x34, 1); // depth=1
            write_u32(dst_arg.addr() + 0x38, 3); // subres=3

            write_u32(src_arg.addr(), 1); // CPU upload
            write_u64(src_arg.addr() + 0x08, cpu_src.addr() as u64);
            write_u32(src_arg.addr() + 0x18, 64); // pitch=64 -> aligned 256
            rt.run_copy_texture_regions(cmdbuf as u64, dst_arg.addr() as u64, src_arg.addr() as u64);
            let lg = take_log();
            assert!(lg.iter().any(|s| s == "ring_take(512,256)"));
            assert!(lg.iter().any(|s| s.contains("copy_tex(dst=0x2222[3],xyz=(0,0,0),src=0x11110000[k=1,off=0x100,pitch=256]")));
            assert!(lg.iter().any(|s| s.starts_with("ring_release(")));

            // 2. CPU -> Texture slow staging path (h=8 * 256 = 2048B >= 1024B)
            reset_tls();
            MOCK_RING_BASE.with(|b| *b.borrow_mut() = ring_mem.addr() as u64);
            MOCK_STAGING_TEX.with(|t| *t.borrow_mut() = staging_obj.addr() as u64);
            MOCK_LOCK_PTR.with(|p| *p.borrow_mut() = ring_mem.addr() as u64 + 0x400);
            MOCK_DEFER_REC.with(|r| *r.borrow_mut() = defer_rec.addr() as u64);
            write_u32(dst_arg.addr() + 0x30, 8);
            rt.run_copy_texture_regions(cmdbuf as u64, dst_arg.addr() as u64, src_arg.addr() as u64);
            let lg = take_log();
            assert!(lg.iter().any(|s| s == "tex_staging"));
            assert!(lg.iter().any(|s| s == "tex_unlock"));
            assert!(lg.iter().any(|s| s == "defer_alloc(4)"));
            assert_eq!(read_u64(defer_rec.addr()), 0x57a9);
            assert_eq!(read_u64(defer_rec.addr() + 0x08), 0xdead_beef);

            // 3. GPU -> GPU Texture full-resource CopyResourceX (same fmt, dst_sub=-1)
            reset_tls();
            write_u32(src_arg.addr(), 0); // GPU copy
            write_u16(src_obj.addr() + 0x10, 0x980);
            write_u64(src_obj.addr() + 0x20, 0x3333);
            write_u8(src_obj.addr() + 0x3f, 28);
            write_u64(src_arg.addr() + 0x08, src_obj.addr() as u64);
            write_u32(src_arg.addr() + 0x38, u32::MAX);
            write_u32(dst_arg.addr() + 0x38, u32::MAX);
            rt.run_copy_texture_regions(cmdbuf as u64, dst_arg.addr() as u64, src_arg.addr() as u64);
            assert!(take_log().iter().any(|s| s == "copy_res(0x2222<-0x3333)"));

            // 4. GPU -> GPU Texture cross-format multi-subresource loop (2 slices x 2 mips = 4 CopyTextureRegionX)
            reset_tls();
            write_u8(src_obj.addr() + 0x3f, 29); // format differs!
            rt.run_copy_texture_regions(cmdbuf as u64, dst_arg.addr() as u64, src_arg.addr() as u64);
            assert_eq!(take_log().iter().filter(|s| s.starts_with("copy_tex(")).count(), 4);

            // 5. GPU -> GPU Buffer with u64::MAX clamped length & 0x2040 base offsets
            reset_tls();
            write_u16(src_obj.addr() + 0x10, 0x2040);
            write_u32(src_obj.addr() + 0x08, 100);
            write_u16(src_obj.addr() + 0x0c, 4); // src_cap = 400
            write_u32(src_obj.addr() + 0x14, 0x20);
            write_u16(dst_obj.addr() + 0x10, 0x2040);
            write_u32(dst_obj.addr() + 0x08, 80);
            write_u16(dst_obj.addr() + 0x0c, 4); // dst_cap = 320
            write_u32(dst_obj.addr() + 0x14, 0x10);
            write_u64(src_arg.addr() + 0x10, 0x10); // src_off_arg
            write_u64(src_arg.addr() + 0x18, u64::MAX); // clamp -> min(320-0x20, 400-0x10) = 288 = 0x120
            write_u64(dst_arg.addr() + 0x10, 0x20); // dst_off_arg
            rt.run_copy_texture_regions(cmdbuf as u64, dst_arg.addr() as u64, src_arg.addr() as u64);
            assert!(take_log().iter().any(|s| s == "copy_buf(0x2222+0x30<-0x3333+0x30,0x120)"));
        }
    }

    #[test]
    fn fsr_dispatch_runs_reactive_mask_pass_packs_desc_and_debug_overlay() {
        reset_tls();
        let tls = Block::new(0x1400);
        let gfx_ctx = Block::new(0x13000);
        let flag_word = Block::new(0x10);
        let fsr_ctx = Block::new(0x300);
        let params = Block::new(0x100);
        let globals = Block::new(0x200);
        let out_ret = Block::new(0x40);
        let fsr_res_src = Block::new(0x40);

        let make_view_res = |res_id: u64, w: u16, h: u16, mip: u8, pool_id: u16| -> (Block, Block) {
            let v = Block::new(0x40);
            let r = Block::new(0x60);
            unsafe {
                write_u64(v.addr() + 0x08, r.addr() as u64);
                write_u8(v.addr() + 0x12, mip << 1);
                write_u16(r.addr() + 0x10, 0x980);
                write_u16(r.addr() + 0x12, pool_id);
                write_u64(r.addr() + 0x20, res_id);
                write_u16(r.addr() + 0x38, w);
                write_u16(r.addr() + 0x3a, h);
            }
            (v, r)
        };

        let (v_color, _r_color) = make_view_res(0x1001, 1920, 1080, 1, 1); // mip 1 => 960x540
        let (v_depth, _r_depth) = make_view_res(0x1002, 1920, 1080, 0, 1);
        let (v_mv, _r_mv) = make_view_res(0x1003, 1920, 1080, 0, 1);
        let (v_out, _r_out) = make_view_res(0x1004, 3840, 2160, 0, 1);
        let (v_uav0, _r_uav0) = make_view_res(0x1005, 1920, 1080, 0, 1);
        let (v_uav1, _r_uav1) = make_view_res(0x1006, 1920, 1080, 0, 1);
        let (v_srv0, _r_srv0) = make_view_res(0x1007, 1920, 1080, 0, 1);
        let (v_srv1, _r_srv1) = make_view_res(0x1008, 1920, 1080, 0, 1);
        let (v_srv2, _r_srv2) = make_view_res(0x1009, 1920, 1080, 0, 1);
        let (_v_exp, r_exp) = make_view_res(0x100a, 1, 1, 0, 1);

        let srv0_holder = Block::new(0x40);
        let depth_holder = Block::new(0x40);
        let depth_inner = Block::new(0x40);
        let shader_grp = Block::new(0xd00);
        let tech_tbl = Block::new(0x20);
        let pass_tbl = Block::new(0x40);
        let pso_tbl = Block::new(0x20);
        let pso_new = Block::new(0x120);

        unsafe {
            write_u8(tls.addr() + tls_field::INIT_FLAG, 1);
            write_u64(tls.addr() + tls_field::GFX_CTX, gfx_ctx.addr() as u64);
            write_u32(tls.addr() + tls_field::THREAD_FLAGS, 0);

            write_u64(gfx_ctx.addr() + 0x12198, flag_word.addr() as u64);
            write_u64(gfx_ctx.addr() + 0x127c8, 0x7777); // pre-opened cmd list

            write_u64(srv0_holder.addr() + 0x28, v_srv0.addr() as u64);
            write_u64(depth_inner.addr() + 0x28, v_srv1.addr() as u64);
            write_u64(depth_holder.addr() + 0x08, depth_inner.addr() as u64);
            MOCK_DEPTH_HOLDER.with(|d| *d.borrow_mut() = depth_holder.addr() as u64);

            // Shader group / technique / pass / PSO
            write_u64(shader_grp.addr() + 0xc60, pso_tbl.addr() as u64);
            write_u64(shader_grp.addr() + 0xc68, tech_tbl.addr() as u64);
            write_u64(shader_grp.addr() + 0xc70, pass_tbl.addr() as u64);
            write_u32(tech_tbl.addr(), 1u32 << 15); // pass_idx = 1
            write_u8(pass_tbl.addr() + 24 + 5, 0); // pso_idx = 0
            write_u64(pso_tbl.addr(), pso_new.addr() as u64);

            // Populate fsr_ctx
            write_u64(fsr_ctx.addr() + 0x88, v_out.addr() as u64);
            write_u8(fsr_ctx.addr() + 0x98, 1); // enable reactive mask pass
            write_u16(fsr_ctx.addr() + 0xac, 4); // cb slot
            write_u64(fsr_ctx.addr() + 0xb0, v_uav0.addr() as u64);
            write_u64(fsr_ctx.addr() + 0xb8, v_uav0.addr() as u64);
            write_u16(fsr_ctx.addr() + 0xc0, 5); // uav0 slot
            write_u64(fsr_ctx.addr() + 0xc8, v_uav1.addr() as u64);
            write_u64(fsr_ctx.addr() + 0xd0, v_uav1.addr() as u64);
            write_u16(fsr_ctx.addr() + 0xd8, 9); // uav1 slot
            write_u16(fsr_ctx.addr() + 0xda, 4); // srv0 slot
            write_u16(fsr_ctx.addr() + 0xdc, 8); // srv1 slot
            write_u16(fsr_ctx.addr() + 0xde, 12); // srv2 slot
            write_u64(fsr_ctx.addr() + 0xe8, shader_grp.addr() as u64);
            write_u8(fsr_ctx.addr() + 0xf0, 0);
            write_u32(fsr_ctx.addr() + 0xf8, 1920);
            write_u32(fsr_ctx.addr() + 0xfc, 1080);
            write_u32(fsr_ctx.addr() + 0x100, 3840);
            write_u32(fsr_ctx.addr() + 0x104, 2160);
            write_u32(fsr_ctx.addr() + 0x108, 7); // frame counter
            write_u32(fsr_ctx.addr() + 0x10c, 8); // modulus
            write_f32(fsr_ctx.addr() + 0x118, 0.25); // jx
            write_f32(fsr_ctx.addr() + 0x120, -0.5); // jy
            write_f32(fsr_ctx.addr() + 0x130, 0.4); // sharpness > 0
            write_u8(fsr_ctx.addr() + 0x144, 0x3); // flags
            write_u8(fsr_ctx.addr() + 0x146, 0); // use exposure
            write_u8(fsr_ctx.addr() + 0x147, 1); // swap near/far!
            write_u8(fsr_ctx.addr() + 0x14b, 1); // debug overlay on
            write_u16(fsr_ctx.addr() + 0x228, 8); // dbg cb slot

            // Populate params
            write_u64(params.addr(), v_color.addr() as u64);
            write_u64(params.addr() + 0x08, v_depth.addr() as u64);
            write_u64(params.addr() + 0x18, srv0_holder.addr() as u64);
            write_u64(params.addr() + 0x28, v_mv.addr() as u64);
            write_u64(params.addr() + 0x30, r_exp.addr() as u64);
            write_f32(params.addr() + 0x38, 16.6);
            write_u8(params.addr() + 0x3d, 1); // reset
            write_u8(params.addr() + 0x3e, 2);
            write_f32(params.addr() + 0x40, 0.1); // near
            write_f32(params.addr() + 0x44, 1000.0); // far
            write_f32(params.addr() + 0x48, 1.047); // fov_y
            write_u8(params.addr() + 0x60, 7);
            write_u32(params.addr() + 0xa0, 99);

            // Seed 56-byte return pattern
            for i in 0..56usize {
                write_u8(fsr_res_src.addr() + i, (i as u8) ^ 0x5a);
            }
            MOCK_FSR_RESULT.with(|r| *r.borrow_mut() = fsr_res_src.addr() as u64);

            let at = Addresses {
                fsr_mask_srv_global: globals.addr(),
                render_width: globals.addr() + 0x08,
                render_height: globals.addr() + 0x0c,
                viewport_base: globals.addr() + 0x20,
                viewport_index_b: globals.addr() + 0x20 + 0x5c,
                pool_resident_count: globals.addr() + 0x90,
                ..Addresses::default()
            };
            write_u64(at.fsr_mask_srv_global, v_srv2.addr() as u64);
            write_u32(at.render_width, 1920);
            write_u32(at.render_height, 1080);
            write_u32(at.viewport_base + 0x58, 0);
            write_u32(at.viewport_index_b, 0);
            write_u16(at.pool_resident_count, 10);

            let rt = Step5B5Runtime::new(mock_title(), at);
            let ret = rt.run_fsr_dispatch(fsr_ctx.addr() as u64, out_ret.addr() as u64, params.addr() as u64, tls.addr());
            assert_eq!(ret, out_ret.addr() as u64);

            // Verify 56-byte copy
            for i in 0..56usize {
                assert_eq!(read_u8(out_ret.addr() + i), (i as u8) ^ 0x5a);
            }
            // Verify counter wrap & increment (7 % 8 = 7, counter 7 -> 8)
            assert_eq!(read_u32(fsr_ctx.addr() + 0x110), 7);
            assert_eq!(read_u32(fsr_ctx.addr() + 0x108), 8);
            // Verify debug constants
            assert_eq!(read_f32(fsr_ctx.addr() + 0x158), 1920.0);
            assert_eq!(read_f32(fsr_ctx.addr() + 0x198), 0.25);
            assert_eq!(read_f32(fsr_ctx.addr() + 0x19c), -0.5);

            // Verify exact FfxDispatchDescUpscale fields
            let desc = LAST_FFX_DESC.with(|d| d.borrow().expect("ffx_dispatch not called"));
            assert_eq!(desc.header_type, 0x10001);
            assert_eq!(desc.command_list, 0x7777);
            assert_eq!(desc.jitter_offset, [-0.25, 0.5]);
            assert_eq!(desc.motion_vector_scale, [1.0, 1.0]);
            assert_eq!(desc.render_size, [960, 540]); // mip-shifted by 1!
            assert_eq!(desc.upscale_size, [3840, 2160]);
            assert_eq!(desc.enable_sharpening, 1);
            assert_eq!(desc.sharpness, 0.4);
            assert_eq!(desc.pre_exposure, 1.0);
            assert_eq!(desc.reset, 1);
            assert_eq!(desc.camera_near, 1000.0); // swapped because f[0x147] & 1 == 1
            assert_eq!(desc.camera_far, 0.1);
            assert_eq!(desc.flags, 3);
            assert_eq!(desc.exposure[12], 0xee);

            let lg = take_log();
            assert!(lg.iter().any(|s| s == "dispatch_compute(120,68,1)"));
            assert!(lg.iter().any(|s| s == "fsr_debug_fill(99)"));
            assert!(lg.iter().any(|s| s == "fsr_debug_draw"));
            assert!(lg.iter().any(|s| s == "ctx_restore_state"));
        }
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
    fn apply_respects_default_off_fail_closed_mismatch_check_and_tls_gated_native() {
        use SgaStep4Mode::{Check, Native, Off};

        let count = NATIVE_TARGETS.len();
        assert_eq!(count, 6);
        let tls_indep = NATIVE_TARGETS.iter().filter(|t| !t.kind.needs_title_tls()).count();
        assert_eq!(tls_indep, 5);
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
        image[title_rva::COPY_TEXTURE_REGIONS + 6] ^= 0xff;
        assert_eq!(
            unsafe { apply(Check, base, size) },
            Report { mode: Check, verified: count - 1, mismatched: 1, ..Report::default() }
        );
        assert_eq!(
            unsafe { apply(Native, base, size) },
            Report { mode: Native, verified: count - 1, mismatched: 1, ..Report::default() }
        );
        image[title_rva::COPY_TEXTURE_REGIONS + 6] ^= 0xff;
        assert!(image == pristine);

        // 3. Check mode installs all 6 wrappers on a synthetic PE with .pdata
        let mut tabled = with_function_table(&pristine);
        let wrapped = unsafe { apply(Check, tabled.as_mut_ptr() as usize, tabled.len()) };
        assert_eq!(wrapped, Report { mode: Check, installed: count, ..checked });
        for t in &NATIVE_TARGETS {
            assert_eq!(tabled[t.baked.rva], 0xe9, "check entry {:#x} should be wrapped", t.baked.rva);
            assert_ne!(CHECK_ORIG[t.kind as usize].load(Ordering::Acquire), 0);
        }

        // 4. Native mode with unset title TLS index installs all 5 TLS-independent detours
        //    and refuses the 1 TLS-dependent entry (0x28ef700).
        let native_rep = unsafe { apply(Native, base, size) };
        assert_eq!(
            native_rep,
            Report { mode: Native, installed: tls_indep, refused: count - tls_indep, ..checked }
        );
        for t in &NATIVE_TARGETS {
            if t.kind.needs_title_tls() {
                assert_eq!(
                    image[t.baked.rva], t.baked.prologue[0],
                    "TLS-dependent entry {:#x} should stay untouched without TLS index",
                    t.baked.rva
                );
            } else {
                assert_eq!(image[t.baked.rva], 0xe9, "native entry {:#x} should be detoured", t.baked.rva);
            }
        }
    }
}
