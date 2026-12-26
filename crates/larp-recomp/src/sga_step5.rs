//! Step 5 Batch 1 native `sga` rip-out (`74 -> 93 / 213` of `sga_cutlist.json`).
//!
//! Covers 19 unhooked, instruction-verified title layer entries with zero host-hook collisions:
//! - Deferred Step 4 C2 view: `table_slot_raw_buffer_at_address` (`0x4e31bb0`)
//! - Core memory/pool/lock/ring seams: `gbuf_new_rw` (`0x6ebaa0`, 268 callers),
//!   `gfx_transient_vb_alloc_bind` (`0x517a290`, 81 callers),
//!   `desc_view_pool_alloc_slot` (`0x55ac240`, 28 callers),
//!   `gbuf_ring_lock_read_wrapper` (`0x524dab0`, 20 callers),
//!   `tex_cpu_address_of_q` (`0x4fd2940`, 17 callers),
//!   `gbuf_staged_lock_wrapper` (`0xb96f50`, 3 callers)
//! - First `console_instr` rip-out: `context_state_reset` (`0x4e8aa10`, replaces 10 AMD `clzero` loops)
//! - Query & console marker/fence list commands: `0x4f55040` (`list:0xe0`), `0x2482ae0` (`list:0xe8`
//!   + `list:0x240`), `0x2484330` (`list:0xf0`), `0x2484ad0` & `0x248ff40` (`list:0x250`),
//!   `0x4ed4670` & `0x248ffd0` (`list:0x238`), `0x6c6630` & `0x7d2150` (`list:0x240`)
//! - Ring/descriptor helpers: `0x555e570`, `0x1a0e040`
//!
//! Note on console `clwb` functions (`0x4e4b670`, `0x50f75c0`) and lock/copy-back hooks
//! (`0x4e8abe0`, `0x5121550`, `0x5121690`, `0x979650`, `0x4ecc510`): those RVAs are already owned
//! at boot by `apps/larp/src/{heap_events,hooks,pieces,copyback,mips}.rs` (and note PE64
//! `--clwb-mode=hook` for standalone binaries without `heap_events`), so Step 5 leaves them owned
//! by the host rather than double-detouring them.
//!
//! Opt-in via `LARP_SGA_STEP5=off|check|native`, default `off`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use super::dynslots::{self, DynSlot};
use super::runtime_cell::RuntimeCell;
use super::sga_device_tap::{DeviceCall, DeviceTap, device_slot};
use super::sga_record::{Baked, ContextClass, Drift, Memory, Named, SlotCall};
use super::sga_step4::{Report, SgaStep4Mode};
use super::sga_step4b::DeviceCmd;

pub type PlacedSrvFn = unsafe extern "system" fn(*mut c_void, *const c_void, *const c_void, u64);
pub type CopyDescriptorsFn = unsafe extern "system" fn(*mut c_void, u32, u64, u64, u32);

/// Environment variable selecting `off`, `check`, or `native` for Step 5 Batch 1.
pub const ENV: &str = "LARP_SGA_STEP5";

pub fn mode_from_env() -> SgaStep4Mode {
    SgaStep4Mode::parse(std::env::var(ENV).ok().as_deref())
}

pub mod list_slot {
    pub const BEGIN_QUERY: usize = 0xe0;
    pub const END_QUERY: usize = 0xe8;
    pub const RESOLVE_QUERY_DATA: usize = 0xf0;
    pub const WRITE_VALUE32: usize = 0x238;
    pub const WRITE_VALUE64: usize = 0x240;
    pub const WAIT_VALUE64: usize = 0x250;
}

pub mod title_rva {
    // 19 Step 5 Batch 1 targets.
    pub const TABLE_SLOT_RAW_BUFFER: usize = 0x4e3_1bb0;
    pub const BUFFER_NEW_RW: usize = 0x06e_baa0;
    pub const TRANSIENT_VB_ALLOC_BIND: usize = 0x517_a290;
    pub const VIEW_POOL_ALLOC_SLOT: usize = 0x55a_c240;
    pub const RING_LOCK_READ_WRAPPER: usize = 0x524_dab0;
    pub const TEX_CPU_ADDRESS_OF: usize = 0x4fd_2940;
    pub const STAGED_LOCK_WRAPPER: usize = 0x0b9_6f50;
    pub const CONTEXT_STATE_RESET: usize = 0x4e8_aa10;
    pub const GFX_BEGIN_QUERY: usize = 0x4f5_5040;
    pub const GFX_END_QUERY: usize = 0x248_2ae0;
    pub const GFX_RESOLVE_QUERY_DATA: usize = 0x248_4330;
    pub const GFX_WAIT_VALUE64: usize = 0x248_4ad0;
    pub const CMP_WAIT_VALUE64: usize = 0x248_ff40;
    pub const GFX_WRITE_VALUE32: usize = 0x4ed_4670;
    pub const CMP_WRITE_VALUE32: usize = 0x248_ffd0;
    pub const GFX_WRITE_FENCE64: usize = 0x06c_6630;
    pub const CMP_WRITE_FENCE64: usize = 0x07d_2150;
    pub const GFX_ALLOC_BIND_ROOT_SRV_100: usize = 0x555_e570;
    pub const DESC_TABLE_ALIGNED_SLOT_COUNT: usize = 0x1a0_e040;

    // Title helpers called by native Step 5 entries.
    pub const INIT_TLS: usize = 0x55d_b994;
    pub const BUFFER_RELEASE_OLD: usize = 0x4fa_f600;
    pub const BUFFER_ALLOC_OBJ: usize = 0x52a_40a0;
    pub const BUFFER_INIT_HDR: usize = 0x032_0090;
    pub const BUFFER_CREATE_RES: usize = 0x4ec_54f0;
    pub const BUFFER_FREE_OBJ: usize = 0x4d9_c130;
    pub const BUFFER_CREATE_UAV: usize = 0x4ec_5bb0;
    pub const RING_ALLOC_VB: usize = 0x517_a440;
    pub const RING_RELEASE_PAGE: usize = 0x4da_9f50;
    pub const RING_LOCK_PREP: usize = 0x524_dbf0;
    pub const RING_SLOT_INDEX: usize = 0x4f2_44b0;
    pub const TEX_LOCK: usize = 0x512_1690;
    pub const TEX_GPU_ADDR_INNER: usize = 0x4fd_2980;
    pub const TRANSITION_BARRIER: usize = 0x4db_ce00;
    pub const COPY_REGION_HELPER: usize = 0x52d_d400;
    pub const OPEN_GFX_LIST: usize = 0x018_8430;
    pub const OPEN_CMP_LIST: usize = 0x247_4a90;
    pub const QUERY_BEGIN_SLOT: usize = 0x4f5_50c0;
    pub const QUERY_END_SLOT: usize = 0x55a_cd50;
    pub const END_TS_QUERY: usize = 0x1f7_7e50;
    pub const END_OCC_QUERY: usize = 0x4f3_db50;
    pub const MARKER_ADDR: usize = 0x4ed_46d0;
    pub const ALLOC_MARKER_SLOT: usize = 0x249_0040;
    pub const FLUSH_GFX_BARRIERS: usize = 0x4e3_4010;
    pub const FLUSH_CMP_BARRIERS: usize = 0x4da_6190;
    pub const FENCE_STATE_LOOKUP: usize = 0x55a_c620;
    pub const RING_TAKE_GFX: usize = 0x4d9_f3e0;
    pub const SET_ROOT_SRV_GFX: usize = 0x4f8_0240;
    pub const LAYOUT_LOOKUP: usize = 0x1a0_e0a0;

    // Title globals read by Step 5 entries.
    pub const DEVICE: usize = 0x875_9d00;
    pub const DESC_STRIDE: usize = 0x75e_7000;
    pub const SCRATCH_HANDLES: usize = 0x75e_75a0;
    /// `0x4e31bb0 + 0x89`: `48 8d 05 <disp32>` (`lea rax, [rip + disp32]`) loading
    /// `&slot_staging_srvs`. `subrender::recording_threads` (`larp_loader::move_data`)
    /// rewrites `<disp32>` in place when widening worker threads, leaving the original
    /// static `SCRATCH_HANDLES` (`0x75e75a0`) zero-filled.
    pub const TABLE_SLOT_RAW_BUFFER_LEA: usize = TABLE_SLOT_RAW_BUFFER + 0x89;
    pub const VIEW_POOL_WRAPPER: usize = 0x75e_74e0;
    pub const VIEW_POOL_BASE: usize = 0x75e_74e8;
    pub const VIEW_POOL_HEAD: usize = 0x75e_74f0;
    pub const RING_SEG2_BASE: usize = 0x75d_f138;
    pub const RING_BASE: usize = 0x75d_f1b8;
    pub const WINDOW_A: usize = 0x9e1_dac0;
    pub const WINDOW_SIZE: usize = 0x9e1_dac8;
    pub const WINDOW_B: usize = 0x9e1_dad0;
    pub const FENCE_VALUE: usize = 0xa94_37ac;
    pub const POOL_RESIDENT_COUNT: usize = 0xa94_3ab8;
    pub const FRAME_COUNTER_MAIN: usize = 0xabc_e29c;
    pub const FRAME_COUNTER_PTR: usize = 0xabc_e2a8;
}

pub mod tls_field {
    pub const INIT_FLAG: usize = 0x8;
    pub const SCRATCH_SLOT: usize = 0x1294;
    pub const THREAD_FLAGS: usize = 0x12d8;
}

pub mod ctx_field {
    pub const PENDING_DIRTY: usize = 0x20;
    pub const CLEAR_START: usize = 0x40;
    pub const CLEAR_END: usize = 0x7440;
    pub const ROOT_SRV_GFX: usize = 0xda40;
    pub const ROOT_SRV_CMP: usize = 0xdac0;
    pub const RECORDED_FLAG: usize = 0x121a4;
    pub const QUERY_TRACKER: usize = 0x121b0;
    pub const QUERY_TRACKER_OWNER: usize = 0x121f0;
    pub const QUERY_STATE: usize = 0x12210;
    pub const VB_SLOT0: usize = 0x12420;
    pub const DIRTY_BYTE: usize = 0x12523;
    pub const VB_SLOT_COUNT: usize = 0x12530;
    pub const VB_STRIDE0: usize = 0x12538;
    pub const TRANSIENT_VB: usize = 0x12698;
    pub const TRANSIENT_VB_CAP: usize = 0x126a0;
    pub const TRANSIENT_VB_STRIDE_WORD: usize = 0x126a4;
    pub const TRANSIENT_VB_PTR: usize = 0x126b0;
    pub const TRANSIENT_VB_GPU_VA: usize = 0x126d0;
    pub const TRANSIENT_VB_ELEM_STRIDE: usize = 0x126d8;
    pub const TRANSIENT_VB_USED: usize = 0x126dc;
    pub const GFX_CMDBUF: usize = 0x12780;
    pub const GFX_LIST: usize = 0x127c8;
    pub const ROOT_SRV_RING_PTR: usize = 0x47a00;
}

pub mod cmdbuf_field {
    pub const LIST: usize = 0x48;
    pub const FENCE_SLOT: usize = 0x58;
    pub const MARKER_SLOT: usize = 0x1f9c4;
}

pub mod query_field {
    pub const COUNT: usize = 0x08;
    pub const KIND_BYTE: usize = 0x3a;
    pub const POOL: usize = 0x40;
    pub const ACTIVE_FLAGS: usize = 0x48;
    pub const HEAP_OR_TS_ADDR: usize = 0x58;
    pub const RESOLVE_DST: usize = 0x60;
    pub const D3D_QUERY_TYPE: usize = 0x68;
}

/// Resolved global addresses in one mapped title image (or synthetic test block).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Addresses {
    pub device: usize,
    pub desc_stride: usize,
    pub scratch_handles: usize,
    pub view_pool_wrapper: usize,
    pub view_pool_base: usize,
    pub view_pool_head: usize,
    pub ring_seg2_base: usize,
    pub ring_base: usize,
    pub window_a: usize,
    pub window_size: usize,
    pub window_b: usize,
    pub fence_value: usize,
    pub pool_resident_count: usize,
    pub frame_counter_main: usize,
    pub frame_counter_ptr: usize,
}

impl Addresses {
    pub const fn from_image(base: usize) -> Self {
        Self {
            device: base + title_rva::DEVICE,
            desc_stride: base + title_rva::DESC_STRIDE,
            scratch_handles: base + title_rva::SCRATCH_HANDLES,
            view_pool_wrapper: base + title_rva::VIEW_POOL_WRAPPER,
            view_pool_base: base + title_rva::VIEW_POOL_BASE,
            view_pool_head: base + title_rva::VIEW_POOL_HEAD,
            ring_seg2_base: base + title_rva::RING_SEG2_BASE,
            ring_base: base + title_rva::RING_BASE,
            window_a: base + title_rva::WINDOW_A,
            window_size: base + title_rva::WINDOW_SIZE,
            window_b: base + title_rva::WINDOW_B,
            fence_value: base + title_rva::FENCE_VALUE,
            pool_resident_count: base + title_rva::POOL_RESIDENT_COUNT,
            frame_counter_main: base + title_rva::FRAME_COUNTER_MAIN,
            frame_counter_ptr: base + title_rva::FRAME_COUNTER_PTR,
        }
    }
}

pub type BeginQueryFn = unsafe extern "system" fn(*mut c_void, u64, u32, u32);
pub type EndQueryFn = unsafe extern "system" fn(*mut c_void, u64, u32, u32);
pub type ResolveQueryDataFn = unsafe extern "system" fn(*mut c_void, u64, u32, u32, u32, u64, u64);
pub type WriteValue32Fn = unsafe extern "system" fn(*mut c_void, u64, u32, u32, u32);
pub type WriteValue64Fn = unsafe extern "system" fn(*mut c_void, u64, u64, u32, u32);
pub type WaitValue64Fn = unsafe extern "system" fn(*mut c_void, u64, u32, u64, u32);

/// Host bridge for Step 5 Batch 1 native entries.
#[derive(Clone, Copy)]
pub struct Step5Bridge {
    pub create_placed_shader_resource_view: PlacedSrvFn,
    pub copy_descriptors_simple: CopyDescriptorsFn,
    pub begin_query: BeginQueryFn,
    pub end_query: EndQueryFn,
    pub resolve_query_data: ResolveQueryDataFn,
    pub write_value32: WriteValue32Fn,
    pub write_value64: WriteValue64Fn,
    pub wait_value64: WaitValue64Fn,
    pub b2: super::sga_step5_b2::Step5B2Bridge,
    pub b3: super::sga_step5_b3::Step5B3Bridge,
    pub b6: super::sga_step5_b6::Step5B6Bridge,
    pub writeback_gpu_pools: Option<super::sga_step5_b4::WritebackGpuPoolsFn>,
}

pub type VoidFn = unsafe extern "win64" fn();
pub type PtrFn = unsafe extern "win64" fn(u64);
pub type AllocObjFn = unsafe extern "win64" fn(*mut u64, u32);
pub type InitBufHdrFn = unsafe extern "win64" fn(u64, u32, u32, u32, u32, u8, u8, u8);
pub type CreateBufResFn = unsafe extern "win64" fn(u64, u64) -> u64;
pub type CreateBufUavFn = unsafe extern "win64" fn(u64, u64, *const [u32; 3]);
pub type RingAllocVbFn = unsafe extern "win64" fn(u64, u32) -> u64;
pub type RingReleaseFn = unsafe extern "win64" fn(u64, u64);
pub type RingSlotIdxFn = unsafe extern "win64" fn(u32, u32) -> u32;
pub type TexLockFn = unsafe extern "win64" fn(u64) -> u64;
pub type TexGpuAddrInnerFn = unsafe extern "win64" fn(u64, u64) -> u64;
pub type TransitionBarrierFn = unsafe extern "win64" fn(u64, u32, u64, *const u8, u16);
pub type CopyRegionHelperFn = unsafe extern "win64" fn(u64, *const CopyRegion, *const CopyRegion);
pub type QuerySlotFn = unsafe extern "win64" fn(u64, u32, u64) -> u32;
pub type EndQueryNotifyFn = unsafe extern "win64" fn(u64, u64, u32);
pub type MarkerAddrFn = unsafe extern "win64" fn(u32) -> u64;
pub type AllocMarkerSlotFn = unsafe extern "win64" fn() -> u32;
pub type FenceStateFn = unsafe extern "win64" fn(u64) -> *mut u8;
pub type RingTakeGfxFn = unsafe extern "win64" fn(u64, u32, u32) -> u64;
pub type SetRootSrvGfxFn = unsafe extern "win64" fn(u64, u64, u32);
pub type LayoutLookupFn = unsafe extern "win64" fn(u32) -> *const u8;

/// Title helper entry points still invoked by Step 5 native bodies.
#[derive(Clone, Copy)]
pub struct Step5Title {
    pub init_tls: VoidFn,
    pub buffer_release_old: PtrFn,
    pub buffer_alloc_obj: AllocObjFn,
    pub buffer_init_hdr: InitBufHdrFn,
    pub buffer_create_res: CreateBufResFn,
    pub buffer_free_obj: PtrFn,
    pub buffer_create_uav: CreateBufUavFn,
    pub ring_alloc_vb: RingAllocVbFn,
    pub ring_release_page: RingReleaseFn,
    pub ring_lock_prep: PtrFn,
    pub ring_slot_index: RingSlotIdxFn,
    pub tex_lock: TexLockFn,
    pub tex_gpu_addr_inner: TexGpuAddrInnerFn,
    pub transition_barrier: TransitionBarrierFn,
    pub copy_region_helper: CopyRegionHelperFn,
    pub open_gfx_list: PtrFn,
    pub open_cmp_list: PtrFn,
    pub query_begin_slot: QuerySlotFn,
    pub query_end_slot: QuerySlotFn,
    pub end_ts_query: EndQueryNotifyFn,
    pub end_occ_query: EndQueryNotifyFn,
    pub marker_addr: MarkerAddrFn,
    pub alloc_marker_slot: AllocMarkerSlotFn,
    pub flush_gfx_barriers: PtrFn,
    pub flush_cmp_barriers: PtrFn,
    pub fence_state_lookup: FenceStateFn,
    pub ring_take_gfx: RingTakeGfxFn,
    pub set_root_srv_gfx: SetRootSrvGfxFn,
    pub layout_lookup: LayoutLookupFn,
}

impl Step5Title {
    /// # Safety
    /// `base` is the mapped title image for build 1.0.2.1.
    pub unsafe fn from_image(base: usize) -> Self {
        use std::mem::transmute;
        unsafe {
            Self {
                init_tls: transmute::<usize, VoidFn>(base + title_rva::INIT_TLS),
                buffer_release_old: transmute::<usize, PtrFn>(base + title_rva::BUFFER_RELEASE_OLD),
                buffer_alloc_obj: transmute::<usize, AllocObjFn>(base + title_rva::BUFFER_ALLOC_OBJ),
                buffer_init_hdr: transmute::<usize, InitBufHdrFn>(base + title_rva::BUFFER_INIT_HDR),
                buffer_create_res: transmute::<usize, CreateBufResFn>(base + title_rva::BUFFER_CREATE_RES),
                buffer_free_obj: transmute::<usize, PtrFn>(base + title_rva::BUFFER_FREE_OBJ),
                buffer_create_uav: transmute::<usize, CreateBufUavFn>(base + title_rva::BUFFER_CREATE_UAV),
                ring_alloc_vb: transmute::<usize, RingAllocVbFn>(base + title_rva::RING_ALLOC_VB),
                ring_release_page: transmute::<usize, RingReleaseFn>(base + title_rva::RING_RELEASE_PAGE),
                ring_lock_prep: transmute::<usize, PtrFn>(base + title_rva::RING_LOCK_PREP),
                ring_slot_index: transmute::<usize, RingSlotIdxFn>(base + title_rva::RING_SLOT_INDEX),
                tex_lock: transmute::<usize, TexLockFn>(base + title_rva::TEX_LOCK),
                tex_gpu_addr_inner: transmute::<usize, TexGpuAddrInnerFn>(base + title_rva::TEX_GPU_ADDR_INNER),
                transition_barrier: transmute::<usize, TransitionBarrierFn>(base + title_rva::TRANSITION_BARRIER),
                copy_region_helper: transmute::<usize, CopyRegionHelperFn>(base + title_rva::COPY_REGION_HELPER),
                open_gfx_list: transmute::<usize, PtrFn>(base + title_rva::OPEN_GFX_LIST),
                open_cmp_list: transmute::<usize, PtrFn>(base + title_rva::OPEN_CMP_LIST),
                query_begin_slot: transmute::<usize, QuerySlotFn>(base + title_rva::QUERY_BEGIN_SLOT),
                query_end_slot: transmute::<usize, QuerySlotFn>(base + title_rva::QUERY_END_SLOT),
                end_ts_query: transmute::<usize, EndQueryNotifyFn>(base + title_rva::END_TS_QUERY),
                end_occ_query: transmute::<usize, EndQueryNotifyFn>(base + title_rva::END_OCC_QUERY),
                marker_addr: transmute::<usize, MarkerAddrFn>(base + title_rva::MARKER_ADDR),
                alloc_marker_slot: transmute::<usize, AllocMarkerSlotFn>(base + title_rva::ALLOC_MARKER_SLOT),
                flush_gfx_barriers: transmute::<usize, PtrFn>(base + title_rva::FLUSH_GFX_BARRIERS),
                flush_cmp_barriers: transmute::<usize, PtrFn>(base + title_rva::FLUSH_CMP_BARRIERS),
                fence_state_lookup: transmute::<usize, FenceStateFn>(base + title_rva::FENCE_STATE_LOOKUP),
                ring_take_gfx: transmute::<usize, RingTakeGfxFn>(base + title_rva::RING_TAKE_GFX),
                set_root_srv_gfx: transmute::<usize, SetRootSrvGfxFn>(base + title_rva::SET_ROOT_SRV_GFX),
                layout_lookup: transmute::<usize, LayoutLookupFn>(base + title_rva::LAYOUT_LOOKUP),
            }
        }
    }
}

/// 64-byte copy-region descriptor passed by `0xb96f50` to `0x52dd400`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyRegion {
    pub kind: u32,
    pub _pad: u32,
    pub object: u64,
    pub offset: u64,
    pub size: u64,
    pub box_xyz: [u32; 6],
    pub subresource: u32,
    pub _tail_pad: u32,
}

impl CopyRegion {
    pub const fn whole(object: u64) -> Self {
        Self {
            kind: 0,
            _pad: 0,
            object,
            offset: 0,
            size: u64::MAX,
            box_xyz: [0; 6],
            subresource: u32::MAX,
            _tail_pad: 0,
        }
    }
}

/// Semantic kind for each of the 19 Step 5 Batch 1 entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step5Kind {
    TableSlotRawBuffer,
    BufferNewRw,
    TransientVbAllocBind,
    ViewPoolAllocSlot,
    RingLockReadWrapper,
    TexCpuAddressOf,
    StagedLockWrapper,
    ContextStateReset,
    GfxBeginQuery,
    GfxEndQuery,
    GfxResolveQueryData,
    GfxWaitValue64,
    CmpWaitValue64,
    GfxWriteValue32,
    CmpWriteValue32,
    GfxWriteFence64,
    CmpWriteFence64,
    GfxAllocBindRootSrv100,
    DescTableAlignedSlotCount,
}

impl Step5Kind {
    pub const fn needs_title_tls(self) -> bool {
        matches!(self, Self::TableSlotRawBuffer | Self::RingLockReadWrapper)
    }

    pub const fn device_slots(self) -> &'static [usize] {
        match self {
            Self::TableSlotRawBuffer => &[device_slot::PLACED_SHADER_RESOURCE_VIEW, device_slot::COPY_DESCRIPTORS],
            _ => &[],
        }
    }

    pub const fn list_slots(self) -> &'static [usize] {
        match self {
            Self::GfxBeginQuery => &[list_slot::BEGIN_QUERY],
            Self::GfxEndQuery => &[list_slot::END_QUERY, list_slot::WRITE_VALUE64],
            Self::GfxResolveQueryData => &[list_slot::RESOLVE_QUERY_DATA],
            Self::GfxWaitValue64 | Self::CmpWaitValue64 => &[list_slot::WAIT_VALUE64],
            Self::GfxWriteValue32 | Self::CmpWriteValue32 => &[list_slot::WRITE_VALUE32],
            Self::GfxWriteFence64 | Self::CmpWriteFence64 => &[list_slot::WRITE_VALUE64],
            _ => &[],
        }
    }

    pub fn watched_list(self, mem: &impl Memory, arg0: u64) -> usize {
        if arg0 == 0 {
            return 0;
        }
        let at = arg0 as usize;
        match self {
            Self::GfxBeginQuery | Self::GfxEndQuery | Self::GfxResolveQueryData => {
                mem.u64(at + ContextClass::Gfx.command_list()) as usize
            }
            Self::GfxWaitValue64
            | Self::CmpWaitValue64
            | Self::GfxWriteValue32
            | Self::CmpWriteValue32
            | Self::GfxWriteFence64
            | Self::CmpWriteFence64 => mem.u64(at + cmdbuf_field::LIST) as usize,
            _ => 0,
        }
    }
}

/// Pure list-slot command forecasted by Step 5 query/marker/fence entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Step5ListCmd {
    BeginQuery { heap: u64, kind: u32, index: Option<u32> },
    EndQuery { heap: u64, kind: u32, index: Option<u32> },
    ResolveQueryData { heap: u64, kind: u32, start: u32, count: u32, dst_buffer: u64, dst_offset: u64 },
    WriteValue32 { address: Option<u64>, value: u32, flags: u32, extra: u32 },
    WriteValue64 { address: u64, value: u64, flags: u32, extra: u32 },
    WaitValue64 { address: u64, op: u32, value: u64, flags: u32 },
}

impl Step5ListCmd {
    pub fn name(&self) -> &'static str {
        match self {
            Self::BeginQuery { .. } => "BeginQuery",
            Self::EndQuery { .. } => "EndQuery",
            Self::ResolveQueryData { .. } => "ResolveQueryData",
            Self::WriteValue32 { .. } => "WriteValue32",
            Self::WriteValue64 { .. } => "WriteValue64",
            Self::WaitValue64 { .. } => "WaitValue64",
        }
    }

    pub fn fields(&self) -> Named {
        match *self {
            Self::BeginQuery { heap, kind, index } => (
                "BeginQuery",
                vec![("heap", 0, heap), ("kind", 0, kind as u64), ("index", 0, index.unwrap_or(0) as u64)],
            ),
            Self::EndQuery { heap, kind, index } => (
                "EndQuery",
                vec![("heap", 0, heap), ("kind", 0, kind as u64), ("index", 0, index.unwrap_or(0) as u64)],
            ),
            Self::ResolveQueryData { heap, kind, start, count, dst_buffer, dst_offset } => (
                "ResolveQueryData",
                vec![
                    ("heap", 0, heap),
                    ("kind", 0, kind as u64),
                    ("start", 0, start as u64),
                    ("count", 0, count as u64),
                    ("dst_buffer", 0, dst_buffer),
                    ("dst_offset", 0, dst_offset),
                ],
            ),
            Self::WriteValue32 { address, value, flags, extra } => (
                "WriteValue32",
                vec![
                    ("address", 0, address.unwrap_or(0)),
                    ("value", 0, value as u64),
                    ("flags", 0, flags as u64),
                    ("extra", 0, extra as u64),
                ],
            ),
            Self::WriteValue64 { address, value, flags, extra } => (
                "WriteValue64",
                vec![
                    ("address", 0, address),
                    ("value", 0, value),
                    ("flags", 0, flags as u64),
                    ("extra", 0, extra as u64),
                ],
            ),
            Self::WaitValue64 { address, op, value, flags } => (
                "WaitValue64",
                vec![
                    ("address", 0, address),
                    ("op", 0, op as u64),
                    ("value", 0, value),
                    ("flags", 0, flags as u64),
                ],
            ),
        }
    }
}

/// Decodes a tapped list vtable call for Step 5 list slots.
pub fn decode_list_call(call: &SlotCall) -> Option<Step5ListCmd> {
    let a = call.args;
    match call.slot {
        list_slot::BEGIN_QUERY => Some(Step5ListCmd::BeginQuery {
            heap: a[0],
            kind: a[1] as u32,
            index: Some(a[2] as u32),
        }),
        list_slot::END_QUERY => Some(Step5ListCmd::EndQuery {
            heap: a[0],
            kind: a[1] as u32,
            index: Some(a[2] as u32),
        }),
        list_slot::RESOLVE_QUERY_DATA => Some(Step5ListCmd::ResolveQueryData {
            heap: a[0],
            kind: a[1] as u32,
            start: a[2] as u32,
            count: a[3] as u32,
            dst_buffer: a[4],
            dst_offset: a[5],
        }),
        list_slot::WRITE_VALUE32 => Some(Step5ListCmd::WriteValue32 {
            address: Some(a[0]),
            value: a[1] as u32,
            flags: a[2] as u32,
            extra: a[3] as u32,
        }),
        list_slot::WRITE_VALUE64 => Some(Step5ListCmd::WriteValue64 {
            address: a[0],
            value: a[1],
            flags: a[2] as u32,
            extra: a[3] as u32,
        }),
        list_slot::WAIT_VALUE64 => Some(Step5ListCmd::WaitValue64 {
            address: a[0],
            op: a[1] as u32,
            value: a[2],
            flags: a[3] as u32,
        }),
        _ => None,
    }
}

/// Compares forecasted Step 5 list commands against decoded `Named` calls (wildcarding dynamic
/// helper indices/addresses where the title helper mutates internal pool state).
pub fn compare_list_named(expected: &[Step5ListCmd], actual: &[Named]) -> Result<(), Vec<Drift>> {
    if expected.len() != actual.len() {
        return Err(vec![Drift {
            command: expected.len().min(actual.len()),
            field: "count",
            element: 0,
            native: expected.len() as u64,
            xbox: actual.len() as u64,
        }]);
    }
    let mut drifts = Vec::new();
    for (command, (exp, act)) in expected.iter().zip(actual).enumerate() {
        let exp_named = exp.fields();
        if exp_named.0 != act.0 {
            drifts.push(Drift { command, field: "kind", element: 0, native: 0, xbox: 1 });
            continue;
        }
        let wildcard_field = match exp {
            Step5ListCmd::BeginQuery { index: None, .. } | Step5ListCmd::EndQuery { index: None, .. } => Some("index"),
            Step5ListCmd::WriteValue32 { address: None, .. } => Some("address"),
            _ => None,
        };
        for ((field, element, native), (_, _, xbox)) in exp_named.1.into_iter().zip(act.1.iter().copied()) {
            if wildcard_field == Some(field) {
                continue;
            }
            if native != xbox {
                drifts.push(Drift { command, field, element, native, xbox });
            }
        }
    }
    if drifts.is_empty() { Ok(()) } else { Err(drifts) }
}

static RESOLVED_SCRATCH_STATIC: AtomicUsize = AtomicUsize::new(0);
static RESOLVED_SCRATCH_LIVE: AtomicUsize = AtomicUsize::new(0);

/// Records the live relocated `slot_staging_srvs` address corresponding to `static_addr`.
pub fn set_live_scratch_handles(static_addr: usize, live_addr: usize) {
    RESOLVED_SCRATCH_STATIC.store(static_addr, Ordering::Release);
    RESOLVED_SCRATCH_LIVE.store(live_addr, Ordering::Release);
}

/// Returns the live `slot_staging_srvs` table base for `static_addr`, following any
/// relocation recorded at `apply` time from `0x4e31c39`.
#[inline]
pub fn effective_scratch_handles(static_addr: usize) -> usize {
    let live = RESOLVED_SCRATCH_LIVE.load(Ordering::Acquire);
    if live != 0 && static_addr == RESOLVED_SCRATCH_STATIC.load(Ordering::Acquire) {
        live
    } else {
        static_addr
    }
}

/// Resolves the live `slot_staging_srvs` base from `0x4e31bb0 + 0x89` (`0x4e31c39`):
/// `48 8d 05 <disp32>` (`lea rax, [rip + disp32]`).
///
/// When `subrender::recording_threads` moves `slot_staging_srvs` via
/// `larp_loader::move_data`, it rewrites the 4-byte RIP-relative displacement at
/// `0x4e31c3c` so the title reads from the widened array while the static global at
/// `base + 0x75e75a0` remains zero. Following the instruction displacement keeps both
/// `=check` and `=native` byte-exact with retail `scarlett.exe`.
pub fn resolve_scratch_handles(mem: &impl Memory, base: usize, size: usize, fallback: usize) -> usize {
    const LEA_END: usize = title_rva::TABLE_SLOT_RAW_BUFFER_LEA + 7;
    if size < LEA_END {
        return fallback;
    }
    let ins = base + title_rva::TABLE_SLOT_RAW_BUFFER_LEA;
    if mem.u8(ins) == 0x48 && mem.u8(ins + 1) == 0x8d && mem.u8(ins + 2) == 0x05 {
        let disp = mem.u32(ins + 3) as i32 as isize;
        return (ins + 7).wrapping_add_signed(disp);
    }
    fallback
}

/// Dual-window A -> B remap (used by `0x4e31bb0`).
pub fn remap_a_to_b(mem: &impl Memory, at: &Addresses, addr: u64) -> u64 {
    let win_a = mem.u64(at.window_a);
    if addr < win_a {
        return addr;
    }
    let size = mem.u64(at.window_size);
    if addr < win_a.wrapping_add(size) {
        addr.wrapping_sub(win_a).wrapping_add(mem.u64(at.window_b))
    } else {
        addr
    }
}

/// Dual-window B -> A remap (used by `0x4fd2940`).
pub fn remap_b_to_a(mem: &impl Memory, at: &Addresses, addr: u64) -> u64 {
    let win_b = mem.u64(at.window_b);
    if addr < win_b {
        return addr;
    }
    let size = mem.u64(at.window_size);
    if addr < win_b.wrapping_add(size) {
        addr.wrapping_sub(win_b).wrapping_add(mem.u64(at.window_a))
    } else {
        addr
    }
}

const TABLE_SLOT_BUFFER_BYTES: u64 = 0x7fc;

/// Computes the exact 56-byte resource desc and 64-byte placed SRV desc for `0x4e31bb0`.
pub fn raw_buffer_descs(remapped_gpu_va: u64) -> ([u64; 7], [u64; 8]) {
    let res_desc = [
        1u64,
        0u64,
        TABLE_SLOT_BUFFER_BYTES,
        0x0001_0001_0000_0001_u64,
        0x0000_0001_0000_0000_u64,
        0x0000_0001_0000_0000_u64,
        0u64,
    ];
    let srv_desc = [
        0x0000_0001_0000_0000_u64,
        0x1688_u64,
        0u64,
        0x0000_07fc_0000_0001_u64,
        0u64,
        remapped_gpu_va,
        0u64,
        0u64,
    ];
    (res_desc, srv_desc)
}

/// Computes the exact `0x6ebaa0` UAV view descriptor triple `[first, count, flags]`.
pub fn buffer_new_rw_uav_desc(elem_count: u32, stride_word: u16) -> [u32; 3] {
    let mut desc = [0u32, u32::MAX, 0u32];
    let mut first = 0u32;
    let stride = (stride_word & 0x0fff) as u32;
    let total = elem_count.wrapping_mul(stride);
    if total == 0 {
        first = u32::MAX;
        desc[0] = u32::MAX;
    }
    if first.wrapping_sub(1).wrapping_mul(stride) > total {
        desc[1] = (total / stride).wrapping_sub(first);
    }
    desc
}

/// Exact retail run-scanning loop from `0x2484330` (`gfx_resolve_query_data` when `[query+0x40] == 0`).
#[inline(always)]
pub fn for_each_query_run(flags: &[u8], mut emit: impl FnMut(u32, u32)) {
    let n = flags.len();
    if n == 0 {
        return;
    }
    let mut ecx = 0usize;
    let mut r9 = 0usize;
    while ecx < n {
        let mut r14 = ecx;
        if flags[r14] == 0 {
            if ecx > r9 {
                emit(r9 as u32, (ecx - r9) as u32);
            }
            loop {
                r9 = r14 + 1;
                if r9 >= n {
                    return;
                }
                if flags[r9] != 0 {
                    ecx = r9;
                    break;
                }
                r14 = r9;
            }
        }
        ecx += 1;
    }
}

/// The runs of [`for_each_query_run`], collected.
pub fn resolve_query_runs(flags: &[u8]) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    for_each_query_run(flags, |start, count| out.push((start, count)));
    out
}

/// Decodes a tapped device call for `0x4e31bb0` (`0x230` and `0xc0`), masking stack padding dwords.
pub fn decode_device_call(mem: &dyn Memory, call: &DeviceCall) -> Option<DeviceCmd> {
    let a = call.args;
    match call.slot {
        device_slot::PLACED_SHADER_RESOURCE_VIEW => {
            if a[0] == 0 || a[1] == 0 {
                return None;
            }
            let mut res = [0u64; 7];
            for (i, word) in res.iter_mut().enumerate() {
                *word = mem.u64(a[0] as usize + i * 8);
            }
            res[0] &= u32::MAX as u64;
            res[6] &= u32::MAX as u64;
            let mut view = [0u64; 8];
            for (i, word) in view.iter_mut().enumerate() {
                *word = mem.u64(a[1] as usize + i * 8);
            }
            view[1] &= u32::MAX as u64;
            view[4] &= u32::MAX as u64;
            Some(DeviceCmd::PlacedView { unordered: false, resource: res, view, handle: a[2] })
        }
        device_slot::COPY_DESCRIPTORS => Some(DeviceCmd::CopyDescriptors {
            count: a[0] as u32,
            to: a[1],
            from: a[2],
            kind: a[3] as u32,
        }),
        _ => None,
    }
}

/// Decoder callback passed to `sga_device_tap::listen` for `0x4e31bb0`.
pub fn decode_device_call_named(call: &DeviceCall, mem: &dyn Memory) -> Named {
    decode_device_call(mem, call).map_or(("UnknownDeviceCall", Vec::new()), |cmd| cmd.fields())
}

/// Taps the title device table for `0x4e31bb0` in `=check` mode.
///
/// # Safety
/// `at.device` must be readable in the mapped image.
pub unsafe fn tap_device(mem: &impl Memory, at: &Addresses, kind: Step5Kind) -> bool {
    if kind != Step5Kind::TableSlotRawBuffer {
        return false;
    }
    let device = mem.u64(at.device) as usize;
    if device == 0 {
        return false;
    }
    let table = mem.u64(device) as usize;
    table != 0 && unsafe { DeviceTap::install(table) }
}

/// Pre-call snapshot used by `LARP_SGA_STEP5=check` to verify post-call state & calls.
#[derive(Debug, Clone, Default)]
pub struct Before {
    pub tls_scratch_idx: Option<usize>,
    pub vb_cur_buf: u64,
    pub vb_cap: u32,
    pub vb_stride_word: u16,
    pub vb_elem_stride: u32,
    pub vb_used: u32,
    pub vb_slot0: u64,
    pub vb_stride0: u64,
    pub vb_dirty_byte: u8,
    pub pool_head: u64,
    pub pool_stride: u64,
    pub pool_base: u64,
    pub pool_next_idx: u32,
    pub staged_src: u64,
    pub staged_dst: u64,
    pub staged_dirty: u8,
    pub query_flags: Vec<u8>,
    pub query_pool_count: u32,
    pub query_pool_ptr: u64,
    pub query_kind_byte: u8,
    pub query_heap: u64,
    pub query_dst: u64,
    pub query_d3d_type: u32,
    pub marker_slot: u32,
}

pub fn snapshot(mem: &impl Memory, at: &Addresses, kind: Step5Kind, args: &[u64], tls_block: usize) -> Before {
    let mut b = Before::default();
    match kind {
        Step5Kind::TableSlotRawBuffer => {
            if tls_block != 0 && mem.u8(tls_block + tls_field::INIT_FLAG) != 0 {
                let flags = mem.u32(tls_block + tls_field::THREAD_FLAGS);
                let slot = mem.u8(tls_block + tls_field::SCRATCH_SLOT) as usize;
                b.tls_scratch_idx = Some(slot + (((flags >> 2) & 1) as usize));
            }
        }
        Step5Kind::TransientVbAllocBind => {
            let ctx = args[0] as usize;
            if ctx != 0 {
                b.vb_cur_buf = mem.u64(ctx + ctx_field::TRANSIENT_VB_PTR);
                b.vb_cap = mem.u32(ctx + ctx_field::TRANSIENT_VB_CAP);
                b.vb_stride_word = mem.u16(ctx + ctx_field::TRANSIENT_VB_STRIDE_WORD);
                b.vb_elem_stride = mem.u32(ctx + ctx_field::TRANSIENT_VB_ELEM_STRIDE);
                b.vb_used = mem.u32(ctx + ctx_field::TRANSIENT_VB_USED);
                b.vb_slot0 = mem.u64(ctx + ctx_field::VB_SLOT0);
                b.vb_stride0 = mem.u64(ctx + ctx_field::VB_STRIDE0);
                b.vb_dirty_byte = mem.u8(ctx + ctx_field::DIRTY_BYTE);
            }
        }
        Step5Kind::ViewPoolAllocSlot => {
            let wrapper = mem.u64(at.view_pool_wrapper) as usize;
            let pool_base = mem.u64(at.view_pool_base);
            let head = mem.u64(at.view_pool_head);
            b.pool_head = head;
            b.pool_base = pool_base;
            if wrapper != 0 {
                b.pool_stride = mem.u64(wrapper + 0x30);
                let idx = head as u32 as u64;
                if idx != u32::MAX as u64 && pool_base != 0 {
                    b.pool_next_idx = mem.u32(pool_base.wrapping_add(idx.wrapping_mul(b.pool_stride)) as usize);
                }
            }
        }
        Step5Kind::StagedLockWrapper => {
            let wrapper = args[0] as usize;
            if wrapper != 0 {
                b.staged_src = mem.u64(wrapper);
                b.staged_dst = mem.u64(wrapper + 8);
                b.staged_dirty = mem.u8(wrapper + 0x18);
            }
        }
        Step5Kind::GfxBeginQuery | Step5Kind::GfxEndQuery | Step5Kind::GfxResolveQueryData => {
            let q = args[1] as usize;
            if q != 0 {
                b.query_kind_byte = mem.u8(q + query_field::KIND_BYTE);
                b.query_pool_ptr = mem.u64(q + query_field::POOL);
                b.query_heap = mem.u64(q + query_field::HEAP_OR_TS_ADDR);
                b.query_dst = mem.u64(q + query_field::RESOLVE_DST);
                b.query_d3d_type = mem.u32(q + query_field::D3D_QUERY_TYPE);
                if b.query_pool_ptr != 0 {
                    b.query_pool_count = mem.u32(b.query_pool_ptr as usize + 0x30);
                } else if kind == Step5Kind::GfxResolveQueryData && b.query_kind_byte != 2 {
                    let count = mem.u32(q + query_field::COUNT) as usize;
                    let flags_ptr = mem.u64(q + query_field::ACTIVE_FLAGS) as usize;
                    if flags_ptr != 0 && count <= 0x1_0000 {
                        b.query_flags = (0..count).map(|i| mem.u8(flags_ptr + i)).collect();
                    }
                }
            }
        }
        Step5Kind::GfxWriteValue32 | Step5Kind::CmpWriteValue32 => {
            let cmdbuf = args[0] as usize;
            if cmdbuf != 0 {
                b.marker_slot = mem.u32(cmdbuf + cmdbuf_field::MARKER_SLOT);
            }
        }
        _ => {}
    }
    b
}

/// Forecasts the expected device calls for `0x4e31bb0` (`=check`).
pub fn forecast_device_calls(
    mem: &impl Memory,
    at: &Addresses,
    kind: Step5Kind,
    args: &[u64],
    before: &Before,
) -> Option<Vec<Named>> {
    if kind != Step5Kind::TableSlotRawBuffer {
        return None;
    }
    let idx = before.tls_scratch_idx?;
    let device = mem.u64(at.device) as usize;
    if device == 0 || args[0] == 0 || args[1] == 0 {
        return None;
    }
    let scratch = mem.u64(effective_scratch_handles(at.scratch_handles) + idx * 8);
    let remapped = remap_a_to_b(mem, at, args[2]);
    let (res_desc, view_desc) = raw_buffer_descs(remapped);
    let mut cmds = vec![DeviceCmd::PlacedView { unordered: false, resource: res_desc, view: view_desc, handle: scratch }.fields()];
    if mem.u8(device + 0x18) != 0 {
        let slot_idx = (mem.u16(args[1] as usize + 2) & 0x3ff) as u32;
        let stride = mem.u32(at.desc_stride);
        let dst = mem.u64(args[0] as usize + 0x10).wrapping_add(slot_idx.wrapping_mul(stride) as u64);
        cmds.push(DeviceCmd::CopyDescriptors { count: 1, to: dst, from: scratch, kind: 0 }.fields());
    }
    Some(cmds)
}

/// Forecasts the expected list calls for Step 5 list-slot entries (`=check`).
pub fn forecast_list_calls(
    mem: &impl Memory,
    at: &Addresses,
    kind: Step5Kind,
    args: &[u64],
    before: &Before,
) -> Option<Vec<Step5ListCmd>> {
    match kind {
        Step5Kind::GfxBeginQuery => {
            if args[1] == 0 {
                return None;
            }
            if before.query_kind_byte == 2 {
                return Some(Vec::new());
            }
            Some(vec![Step5ListCmd::BeginQuery {
                heap: before.query_heap,
                kind: before.query_d3d_type,
                index: None,
            }])
        }
        Step5Kind::GfxEndQuery => {
            if args[1] == 0 {
                return None;
            }
            if before.query_kind_byte == 2 {
                let addr = before.query_heap.wrapping_add((args[2] as u32 as u64) * 8);
                Some(vec![Step5ListCmd::WriteValue64 { address: addr, value: 0, flags: 0, extra: 1 }])
            } else {
                Some(vec![Step5ListCmd::EndQuery {
                    heap: before.query_heap,
                    kind: before.query_d3d_type,
                    index: None,
                }])
            }
        }
        Step5Kind::GfxResolveQueryData => {
            if args[1] == 0 {
                return None;
            }
            if before.query_kind_byte == 2 {
                return Some(Vec::new());
            }
            if before.query_pool_ptr != 0 {
                if before.query_pool_count == 0 {
                    return Some(Vec::new());
                }
                return Some(vec![Step5ListCmd::ResolveQueryData {
                    heap: before.query_heap,
                    kind: before.query_d3d_type,
                    start: 0,
                    count: before.query_pool_count,
                    dst_buffer: before.query_dst,
                    dst_offset: 0,
                }]);
            }
            let count = mem.u32(args[1] as usize + query_field::COUNT) as usize;
            if count > 0x1_0000 {
                return None;
            }
            let runs = resolve_query_runs(&before.query_flags);
            Some(
                runs.into_iter()
                    .map(|(start, run_count)| Step5ListCmd::ResolveQueryData {
                        heap: before.query_heap,
                        kind: before.query_d3d_type,
                        start,
                        count: run_count,
                        dst_buffer: before.query_dst,
                        dst_offset: (start as u64) * 8,
                    })
                    .collect(),
            )
        }
        Step5Kind::GfxWaitValue64 => Some(vec![Step5ListCmd::WaitValue64 {
            address: args[1],
            op: 7,
            value: args[2],
            flags: 1,
        }]),
        Step5Kind::CmpWaitValue64 => Some(vec![Step5ListCmd::WaitValue64 {
            address: args[1],
            op: 7,
            value: args[2],
            flags: 0,
        }]),
        Step5Kind::GfxWriteValue32 => Some(vec![Step5ListCmd::WriteValue32 {
            address: None,
            value: args[1] as u32,
            flags: 0,
            extra: 0,
        }]),
        Step5Kind::CmpWriteValue32 => {
            let cmdbuf = args[0] as usize;
            if cmdbuf == 0 {
                return None;
            }
            let slot_after = mem.u32(cmdbuf + cmdbuf_field::MARKER_SLOT);
            if slot_after == u32::MAX {
                Some(Vec::new())
            } else {
                Some(vec![Step5ListCmd::WriteValue32 {
                    address: None,
                    value: args[1] as u32,
                    flags: 0,
                    extra: 0,
                }])
            }
        }
        Step5Kind::GfxWriteFence64 | Step5Kind::CmpWriteFence64 => {
            if args[1] == 0 {
                return None;
            }
            let addr = mem.u64(args[1] as usize + 0x50);
            let value = mem.u32(at.fence_value) as u64;
            Some(vec![Step5ListCmd::WriteValue64 { address: addr, value, flags: 0x800, extra: 0 }])
        }
        _ => None,
    }
}

/// Outcome of post-call state/return verification for a Step 5 entry in `=check` mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateCheck {
    Matched,
    Unverified,
    Mismatched(Vec<Drift>),
}

/// Verifies post-call memory state and return value against the exact retail contract.
pub fn verify_state(
    mem: &impl Memory,
    at: &Addresses,
    kind: Step5Kind,
    args: &[u64],
    before: &Before,
    result: u64,
) -> StateCheck {
    let mut drifts = Vec::new();
    let mut eq = |_cmd: &'static str, field: &'static str, native: u64, xbox: u64| {
        if native != xbox {
            drifts.push(Drift { command: 0, field, element: 0, native, xbox });
        }
    };
    match kind {
        Step5Kind::TableSlotRawBuffer => {
            let Some(idx) = before.tls_scratch_idx else {
                return StateCheck::Unverified;
            };
            let device = mem.u64(at.device) as usize;
            if device == 0 || args[0] == 0 || args[1] == 0 {
                return StateCheck::Unverified;
            }
            if mem.u8(device + 0x18) == 0 {
                let scratch = mem.u64(effective_scratch_handles(at.scratch_handles) + idx * 8) as usize;
                let slot_idx = (mem.u16(args[1] as usize + 2) & 0x3ff) as u32;
                let stride = mem.u32(at.desc_stride);
                let dst = mem.u64(args[0] as usize + 0x10).wrapping_add(slot_idx.wrapping_mul(stride) as u64) as usize;
                for w in 0..4 {
                    eq("TableSlotRawBuffer", "inline_qword", mem.u64(scratch + w * 8), mem.u64(dst + w * 8));
                }
            }
        }
        Step5Kind::BufferNewRw => {
            let flags = args.get(4).copied().unwrap_or(0) as u32;
            if result != 0 && (flags & 8) != 0 {
                let view = mem.u64(result as usize + 0x28) as usize;
                if view == 0 {
                    return StateCheck::Unverified;
                }
                eq("BufferNewRw", "view_owner", result, mem.u64(view + 0x08));
                eq("BufferNewRw", "view_tag", 0x14, mem.u8(view + 0x10) as u64);
                eq("BufferNewRw", "view_sentinel_lo", u32::MAX as u64, mem.u32(view + 0x12) as u64);
                eq("BufferNewRw", "view_sentinel_hi", u16::MAX as u64, mem.u16(view + 0x16) as u64);
            }
        }
        Step5Kind::TransientVbAllocBind => {
            let ctx = args[0] as usize;
            let elem_count = args[1] as u32;
            let elem_stride = args[2] as u32;
            let out_base = args[3] as usize;
            if ctx == 0 || out_base == 0 {
                return StateCheck::Unverified;
            }
            let ring_base = mem.u64(at.ring_base);
            let seg2_base = mem.u64(at.ring_seg2_base);
            let vb_obj = (ctx + ctx_field::TRANSIENT_VB) as u64;
            let fast = before.vb_cur_buf != 0
                && before.vb_elem_stride == elem_stride
                && before.vb_used.wrapping_add(elem_count) <= before.vb_cap;
            if fast {
                let expected_gpu = ((before.vb_cur_buf.wrapping_sub(ring_base) as u32) as u64).wrapping_add(seg2_base);
                let expected_ret = before.vb_cur_buf.wrapping_add(elem_stride.wrapping_mul(before.vb_used) as u64);
                let changed = before.vb_slot0 != vb_obj || before.vb_stride0 != elem_stride as u64;
                let expected_dirty = if changed { before.vb_dirty_byte | 0x20 } else { before.vb_dirty_byte };
                eq("TransientVbAllocBind", "out_base", before.vb_used as u64, mem.u32(out_base) as u64);
                eq("TransientVbAllocBind", "used", before.vb_used.wrapping_add(elem_count) as u64, mem.u32(ctx + ctx_field::TRANSIENT_VB_USED) as u64);
                eq("TransientVbAllocBind", "gpu_va", expected_gpu, mem.u64(ctx + ctx_field::TRANSIENT_VB_GPU_VA));
                eq("TransientVbAllocBind", "vb_slot0", vb_obj, mem.u64(ctx + ctx_field::VB_SLOT0));
                eq("TransientVbAllocBind", "vb_stride0", elem_stride as u64, mem.u64(ctx + ctx_field::VB_STRIDE0));
                eq("TransientVbAllocBind", "dirty_byte", expected_dirty as u64, mem.u8(ctx + ctx_field::DIRTY_BYTE) as u64);
                eq("TransientVbAllocBind", "vb_slot_count", 1, mem.u32(ctx + ctx_field::VB_SLOT_COUNT) as u64);
                eq("TransientVbAllocBind", "return", expected_ret, result);
            } else {
                let bytes = elem_stride.wrapping_mul(elem_count);
                let alloc_count = if bytes <= 0xfff {
                    if elem_stride == 0 { return StateCheck::Unverified; }
                    0x1000 / elem_stride
                } else {
                    elem_count
                };
                let expected_gpu = ((result.wrapping_sub(ring_base) as u32) as u64).wrapping_add(seg2_base);
                let expected_stride_word = (before.vb_stride_word & 0xf000) | ((elem_stride as u16) & 0x0fff);
                eq("TransientVbAllocBind", "buf_ptr", result, mem.u64(ctx + ctx_field::TRANSIENT_VB_PTR));
                eq("TransientVbAllocBind", "stride_word", expected_stride_word as u64, mem.u16(ctx + ctx_field::TRANSIENT_VB_STRIDE_WORD) as u64);
                eq("TransientVbAllocBind", "cap", alloc_count as u64, mem.u32(ctx + ctx_field::TRANSIENT_VB_CAP) as u64);
                eq("TransientVbAllocBind", "gpu_va", expected_gpu, mem.u64(ctx + ctx_field::TRANSIENT_VB_GPU_VA));
                eq("TransientVbAllocBind", "used", elem_count as u64, mem.u32(ctx + ctx_field::TRANSIENT_VB_USED) as u64);
                eq("TransientVbAllocBind", "elem_stride", elem_stride as u64, mem.u32(ctx + ctx_field::TRANSIENT_VB_ELEM_STRIDE) as u64);
                eq("TransientVbAllocBind", "out_base", 0, mem.u32(out_base) as u64);
                eq("TransientVbAllocBind", "vb_slot0", vb_obj, mem.u64(ctx + ctx_field::VB_SLOT0));
                eq("TransientVbAllocBind", "vb_stride0", elem_stride as u64, mem.u64(ctx + ctx_field::VB_STRIDE0));
                eq("TransientVbAllocBind", "dirty_byte", (before.vb_dirty_byte | 0x20) as u64, mem.u8(ctx + ctx_field::DIRTY_BYTE) as u64);
                eq("TransientVbAllocBind", "vb_slot_count", 1, mem.u32(ctx + ctx_field::VB_SLOT_COUNT) as u64);
            }
        }
        Step5Kind::ViewPoolAllocSlot => {
            let out = args[0] as usize;
            if out == 0 || before.pool_stride == 0 {
                return StateCheck::Unverified;
            }
            let head_after = mem.u64(at.view_pool_head);
            let out_val = mem.u64(out);
            let idx = before.pool_head as u32 as u64;
            if idx == u32::MAX as u64 {
                if head_after != before.pool_head {
                    return StateCheck::Unverified;
                }
                eq("ViewPoolAllocSlot", "out_handle", 0, out_val);
            } else {
                let expected_head = (before.pool_head & 0xffff_ffff_0000_0000) | (before.pool_next_idx as u64);
                if head_after != expected_head {
                    // Another thread popped or pushed concurrently; avoid false mismatch.
                    return StateCheck::Unverified;
                }
                let expected_out = before.pool_base.wrapping_add(idx.wrapping_mul(before.pool_stride));
                eq("ViewPoolAllocSlot", "out_handle", expected_out, out_val);
            }
        }
        Step5Kind::RingLockReadWrapper => {
            let lock = args[1] as usize;
            if lock == 0 {
                return StateCheck::Unverified;
            }
            if result != 0 {
                eq("RingLockReadWrapper", "lock_offset", 0, mem.u32(lock + 0x38) as u64);
                eq("RingLockReadWrapper", "lock_mode", 1, mem.u8(lock + 0x3c) as u64);
            }
        }
        Step5Kind::TexCpuAddressOf => {
            if args[1] == 0 {
                let expected = remap_b_to_a(mem, at, remap_b_to_a(mem, at, args[0]));
                eq("TexCpuAddressOf", "return", expected, result);
            } else {
                let idempotent = remap_b_to_a(mem, at, result);
                let win_a = mem.u64(at.window_a);
                let win_b = mem.u64(at.window_b);
                if win_a != win_b {
                    eq("TexCpuAddressOf", "outside_window_b", idempotent, result);
                }
            }
        }
        Step5Kind::StagedLockWrapper => {
            let ctx = args[1] as usize;
            let lock = args[2] as usize;
            if args[0] == 0 || lock == 0 {
                return StateCheck::Unverified;
            }
            let expected_buf = if before.staged_dst != 0 { before.staged_dst } else { before.staged_src };
            eq("StagedLockWrapper", "lock_object", expected_buf, mem.u64(lock + 0x30));
            eq("StagedLockWrapper", "lock_offset", 0, mem.u32(lock + 0x38) as u64);
            eq("StagedLockWrapper", "lock_mode", 1, mem.u8(lock + 0x3c) as u64);
            if before.staged_dst != 0 && before.staged_dirty == 1 {
                eq("StagedLockWrapper", "dirty_cleared", 0, mem.u8(args[0] as usize + 0x18) as u64);
                if ctx != 0 {
                    eq("StagedLockWrapper", "ctx_recorded", 1, mem.u8(ctx + ctx_field::RECORDED_FLAG) as u64);
                }
            }
        }
        Step5Kind::ContextStateReset => {
            let ctx = args[0] as usize;
            if ctx == 0 {
                return StateCheck::Unverified;
            }
            eq("ContextStateReset", "pending_dirty", 0x00ff_ffff_ffff, mem.u64(ctx + ctx_field::PENDING_DIRTY));
            let mut nonzero = 0u64;
            for off in (ctx_field::CLEAR_START..ctx_field::CLEAR_END).step_by(8) {
                if mem.u64(ctx + off) != 0 {
                    nonzero += 1;
                }
            }
            for off in (0..32).step_by(8) {
                if mem.u64(ctx + ctx_field::ROOT_SRV_GFX + off) != 0 {
                    nonzero += 1;
                }
                if mem.u64(ctx + ctx_field::ROOT_SRV_CMP + off) != 0 {
                    nonzero += 1;
                }
            }
            eq("ContextStateReset", "nonzero_qwords", 0, nonzero);
        }
        Step5Kind::GfxAllocBindRootSrv100 => {
            let ctx = args[0] as usize;
            if ctx == 0 {
                return StateCheck::Unverified;
            }
            eq("GfxAllocBindRootSrv100", "saved_ring_ptr", result, mem.u64(ctx + ctx_field::ROOT_SRV_RING_PTR));
        }
        Step5Kind::DescTableAlignedSlotCount => {
            let stride = mem.u32(at.desc_stride);
            if stride == 0 {
                return StateCheck::Unverified;
            }
            let align = 0x80u32 / stride;
            let ret32 = result as u32;
            let step = align.wrapping_mul(2);
            if step != 0 {
                eq("DescTableAlignedSlotCount", "alignment_mod", 0, (ret32 % step) as u64);
            }
        }
        _ => {}
    }
    if drifts.is_empty() { StateCheck::Matched } else { StateCheck::Mismatched(drifts) }
}

/// Live runtime state installed once by `apply(Native, ...)`.
pub struct Step5Runtime {
    pub title: Step5Title,
    pub at: Addresses,
    pub bridge: Step5Bridge,
}

static RUNTIME: RuntimeCell<Step5Runtime> = RuntimeCell::new();

#[inline]
unsafe fn read_u8(at: usize) -> u8 {
    unsafe { (at as *const u8).read() }
}

#[inline]
unsafe fn read_u16(at: usize) -> u16 {
    unsafe { (at as *const u16).read_unaligned() }
}

#[inline]
unsafe fn read_u32(at: usize) -> u32 {
    unsafe { (at as *const u32).read_unaligned() }
}

#[inline]
unsafe fn read_u64(at: usize) -> u64 {
    unsafe { (at as *const u64).read_unaligned() }
}

#[inline]
unsafe fn write_u8(at: usize, val: u8) {
    unsafe { (at as *mut u8).write(val) }
}

#[inline]
unsafe fn write_u16(at: usize, val: u16) {
    unsafe { (at as *mut u16).write_unaligned(val) }
}

#[inline]
unsafe fn write_u32(at: usize, val: u32) {
    unsafe { (at as *mut u32).write_unaligned(val) }
}

#[inline]
unsafe fn write_u64(at: usize, val: u64) {
    unsafe { (at as *mut u64).write_unaligned(val) }
}

impl Step5Runtime {
    #[inline]
    unsafe fn remap_a_to_b(&self, addr: u64) -> u64 {
        let win_a = unsafe { read_u64(self.at.window_a) };
        if addr < win_a {
            return addr;
        }
        let size = unsafe { read_u64(self.at.window_size) };
        if addr < win_a.wrapping_add(size) {
            addr.wrapping_sub(win_a).wrapping_add(unsafe { read_u64(self.at.window_b) })
        } else {
            addr
        }
    }

    #[inline]
    unsafe fn remap_b_to_a(&self, addr: u64) -> u64 {
        let win_b = unsafe { read_u64(self.at.window_b) };
        if addr < win_b {
            return addr;
        }
        let size = unsafe { read_u64(self.at.window_size) };
        if addr < win_b.wrapping_add(size) {
            addr.wrapping_sub(win_b).wrapping_add(unsafe { read_u64(self.at.window_a) })
        } else {
            addr
        }
    }

    #[inline]
    unsafe fn ensure_gfx_list(&self, ctx: u64) -> *mut c_void {
        let mut list = unsafe { read_u64(ctx as usize + ctx_field::GFX_LIST) };
        if list == 0 {
            unsafe { (self.title.open_gfx_list)(ctx + ctx_field::GFX_CMDBUF as u64) };
            list = unsafe { read_u64(ctx as usize + ctx_field::GFX_LIST) };
        }
        list as usize as *mut c_void
    }

    #[inline]
    unsafe fn ensure_cmdbuf_list(&self, cmdbuf: u64, is_gfx: bool) -> *mut c_void {
        let mut list = unsafe { read_u64(cmdbuf as usize + cmdbuf_field::LIST) };
        if list == 0 {
            if is_gfx {
                unsafe { (self.title.open_gfx_list)(cmdbuf) };
            } else {
                unsafe { (self.title.open_cmp_list)(cmdbuf) };
            }
            list = unsafe { read_u64(cmdbuf as usize + cmdbuf_field::LIST) };
        }
        list as usize as *mut c_void
    }

    /// Native body of `0x4e31bb0` (`table_slot_raw_buffer_at_address`).
    pub unsafe fn run_table_slot_raw_buffer(&self, table: u64, slot_desc: u64, addr: u64, tls: usize) {
        if unsafe { read_u8(tls + tls_field::INIT_FLAG) } == 0 {
            unsafe { (self.title.init_tls)() };
        }
        let flags = unsafe { read_u32(tls + tls_field::THREAD_FLAGS) };
        let slot_byte = unsafe { read_u8(tls + tls_field::SCRATCH_SLOT) } as usize;
        let idx = slot_byte + (((flags >> 2) & 1) as usize);
        let scratch = unsafe { read_u64(effective_scratch_handles(self.at.scratch_handles) + idx * 8) };
        let remapped = unsafe { self.remap_a_to_b(addr) };
        let (res_desc, srv_desc) = raw_buffer_descs(remapped);
        let device = unsafe { read_u64(self.at.device) } as usize;
        let copies = unsafe { read_u8(device + 0x18) } != 0;
        let slot = DynSlot::buffer(remapped, TABLE_SLOT_BUFFER_BYTES, TABLE_SLOT_BUFFER_BYTES as u32, 0, 0, false);
        if !copies || !unsafe { dynslots::write(scratch, slot) } {
            unsafe {
                (self.bridge.create_placed_shader_resource_view)(
                    device as *mut c_void,
                    res_desc.as_ptr().cast(),
                    srv_desc.as_ptr().cast(),
                    scratch,
                );
            }
        }
        let slot_idx = (unsafe { read_u16(slot_desc as usize + 2) } & 0x3ff) as u32;
        let stride = unsafe { read_u32(self.at.desc_stride) };
        let dst = unsafe { read_u64(table as usize + 0x10) }.wrapping_add(slot_idx.wrapping_mul(stride) as u64);
        let device_copy = unsafe { read_u64(self.at.device) } as usize;
        if unsafe { read_u8(device_copy + 0x18) } == 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(scratch as usize as *const u8, dst as usize as *mut u8, 32);
            }
        } else {
            unsafe { (self.bridge.copy_descriptors_simple)(device_copy as *mut c_void, 1, dst, scratch, 0) };
        }
    }

    /// Native body of `0x6ebaa0` (`gbuf_new_rw`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_buffer_new_rw(
        &self,
        count: u32,
        stride: u32,
        format: u32,
        init_info: u64,
        flags: u32,
        a6: u8,
        a7: u8,
        a8: u8,
        old_buf: u64,
    ) -> u64 {
        let flags_rw = flags | 0x80;
        if old_buf != 0 {
            unsafe { (self.title.buffer_release_old)(old_buf) };
        }
        let mut buf = 0u64;
        unsafe { (self.title.buffer_alloc_obj)(&mut buf, flags_rw) };
        unsafe { (self.title.buffer_init_hdr)(buf, count, stride, format, flags_rw, a6, a7, a8) };
        let ok = unsafe { (self.title.buffer_create_res)(buf, init_info) } as u8;
        if ok == 0 {
            unsafe { (self.title.buffer_free_obj)(buf) };
            return 0;
        }
        if (flags & 8) != 0 {
            let b = buf as usize;
            let view = unsafe { read_u64(b + 0x28) } as usize;
            unsafe {
                write_u64(view + 0x08, buf);
                write_u8(view + 0x10, 0x14);
                write_u32(view + 0x12, u32::MAX);
                write_u16(view + 0x16, u16::MAX);
            }
            let desc = buffer_new_rw_uav_desc(unsafe { read_u32(b + 0x08) }, unsafe { read_u16(b + 0x0c) });
            let view_again = unsafe { read_u64(b + 0x28) };
            unsafe { (self.title.buffer_create_uav)(view_again, buf, &desc) };
        }
        buf
    }

    /// Native body of `0x517a290` (`gfx_transient_vb_alloc_bind`).
    pub unsafe fn run_transient_vb_alloc_bind(
        &self,
        ctx: u64,
        elem_count: u32,
        elem_stride: u32,
        out_base: u64,
    ) -> u64 {
        let c = ctx as usize;
        let ring_base = unsafe { read_u64(self.at.ring_base) };
        let seg2_base = unsafe { read_u64(self.at.ring_seg2_base) };
        let vb_obj = ctx + ctx_field::TRANSIENT_VB as u64;
        let cur_buf = unsafe { read_u64(c + ctx_field::TRANSIENT_VB_PTR) };
        if cur_buf != 0 && unsafe { read_u32(c + ctx_field::TRANSIENT_VB_ELEM_STRIDE) } == elem_stride {
            let old_used = unsafe { read_u32(c + ctx_field::TRANSIENT_VB_USED) };
            let next_used = old_used.wrapping_add(elem_count);
            if next_used <= unsafe { read_u32(c + ctx_field::TRANSIENT_VB_CAP) } {
                unsafe {
                    write_u32(out_base as usize, old_used);
                    write_u32(c + ctx_field::TRANSIENT_VB_USED, next_used);
                }
                let buf = unsafe { read_u64(c + ctx_field::TRANSIENT_VB_PTR) };
                let gpu_va = ((buf.wrapping_sub(ring_base) as u32) as u64).wrapping_add(seg2_base);
                unsafe {
                    write_u64(c + ctx_field::TRANSIENT_VB_GPU_VA, gpu_va);
                    if read_u64(c + ctx_field::VB_SLOT0) != vb_obj
                        || read_u64(c + ctx_field::VB_STRIDE0) != elem_stride as u64
                    {
                        write_u64(c + ctx_field::VB_SLOT0, vb_obj);
                        write_u64(c + ctx_field::VB_STRIDE0, elem_stride as u64);
                        write_u8(c + ctx_field::DIRTY_BYTE, read_u8(c + ctx_field::DIRTY_BYTE) | 0x20);
                    }
                    write_u32(c + ctx_field::VB_SLOT_COUNT, 1);
                }
                return buf.wrapping_add(elem_stride.wrapping_mul(old_used) as u64);
            }
        }
        unsafe { write_u8(c + ctx_field::DIRTY_BYTE, read_u8(c + ctx_field::DIRTY_BYTE) | 0x20) };
        let mut alloc_count = elem_count;
        let mut bytes = elem_stride.wrapping_mul(elem_count);
        if bytes <= 0xfff {
            alloc_count = 0x1000 / elem_stride;
            bytes = alloc_count.wrapping_mul(elem_stride);
        }
        let new_buf = unsafe { (self.title.ring_alloc_vb)(ctx, bytes) };
        let old_buf = unsafe { read_u64(c + ctx_field::TRANSIENT_VB_PTR) };
        if old_buf != 0 {
            unsafe { (self.title.ring_release_page)(ctx, old_buf) };
        }
        let gpu_va = ((new_buf.wrapping_sub(ring_base) as u32) as u64).wrapping_add(seg2_base);
        unsafe {
            write_u64(c + ctx_field::TRANSIENT_VB_PTR, new_buf);
            let old_word = read_u16(c + ctx_field::TRANSIENT_VB_STRIDE_WORD);
            write_u16(c + ctx_field::TRANSIENT_VB_STRIDE_WORD, (old_word & 0xf000) | ((elem_stride as u16) & 0x0fff));
            write_u32(c + ctx_field::TRANSIENT_VB_CAP, alloc_count);
            write_u64(c + ctx_field::TRANSIENT_VB_GPU_VA, gpu_va);
            write_u32(c + ctx_field::TRANSIENT_VB_USED, elem_count);
            write_u32(c + ctx_field::TRANSIENT_VB_ELEM_STRIDE, elem_stride);
            write_u32(out_base as usize, 0);
            if read_u64(c + ctx_field::VB_SLOT0) != vb_obj
                || read_u64(c + ctx_field::VB_STRIDE0) != elem_stride as u64
            {
                write_u64(c + ctx_field::VB_SLOT0, vb_obj);
                write_u64(c + ctx_field::VB_STRIDE0, elem_stride as u64);
                write_u8(c + ctx_field::DIRTY_BYTE, read_u8(c + ctx_field::DIRTY_BYTE) | 0x20);
            }
            write_u32(c + ctx_field::VB_SLOT_COUNT, 1);
        }
        new_buf
    }

    /// Native body of `0x55ac240` (`desc_view_pool_alloc_slot`).
    pub unsafe fn run_view_pool_alloc_slot(&self, out_handle: u64) {
        let slot = unsafe { self.pop_view_slot() }.or_else(|| crate::view_pool::recover(|| unsafe { self.pop_view_slot() }));
        unsafe { write_u64(out_handle as usize, slot.unwrap_or(0)) };
    }

    #[inline(always)]
    unsafe fn pop_view_slot(&self) -> Option<u64> {
        let wrapper = unsafe { read_u64(self.at.view_pool_wrapper) } as usize;
        let pool_base = unsafe { read_u64(self.at.view_pool_base) };
        let stride = unsafe { read_u64(wrapper + 0x30) };
        let head = unsafe { &*(self.at.view_pool_head as *const AtomicU64) };
        let mut cur = head.load(Ordering::Relaxed);
        loop {
            let idx = cur as u32 as u64;
            if idx == u32::MAX as u64 {
                return None;
            }
            let off = idx.wrapping_mul(stride);
            let next_idx = unsafe { read_u32(pool_base.wrapping_add(off) as usize) } as u64;
            let next_head = (cur & 0xffff_ffff_0000_0000) | next_idx;
            match head.compare_exchange(cur, next_head, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(pool_base.wrapping_add(off)),
                Err(actual) => cur = actual,
            }
        }
    }

    /// Native body of `0x524dab0` (`gbuf_ring_lock_read_wrapper`).
    pub unsafe fn run_ring_lock_read_wrapper(&self, ring: u64, lock: u64, tls: usize) -> u64 {
        unsafe { (self.title.ring_lock_prep)(ring) };
        let r = ring as usize;
        let ebx = unsafe { read_u32(r + 0x4c) };
        let mut ebp = unsafe { read_u32(r + 0x54) };
        if (ebp & 8) == 0 {
            let idx = unsafe { (self.title.ring_slot_index)(ebp, ebx) };
            let stamp = unsafe { read_u32(r + 0x40 + (idx as usize) * 4) };
            let ready = if (stamp & 1) == 0 {
                false
            } else {
                if unsafe { read_u8(tls + tls_field::INIT_FLAG) } == 0 {
                    unsafe { (self.title.init_tls)() };
                }
                let tls_flags = unsafe { read_u32(tls + tls_field::THREAD_FLAGS) };
                let is_main = ((tls_flags & 6) == 0) as u32;
                let frame = if (tls_flags & 6) != 0 {
                    let ptr = unsafe { read_u64(self.at.frame_counter_ptr) } as usize;
                    unsafe { read_u32(ptr) }
                } else {
                    unsafe { read_u32(self.at.frame_counter_main) }
                };
                ebp = unsafe { read_u32(r + 0x54) };
                let limit = is_main * 2 + 4;
                let age = frame.wrapping_mul(2).wrapping_sub(stamp).wrapping_add(1);
                age >= limit
            };
            if !ready && (ebp & 2) == 0 {
                return 0;
            }
        }
        let idx = unsafe { (self.title.ring_slot_index)(ebp, ebx) };
        let buf = unsafe { read_u64(r + (idx as usize) * 8) };
        let l = lock as usize;
        unsafe {
            write_u64(l + 0x30, buf);
            write_u32(l + 0x38, 0);
            write_u8(l + 0x3c, 1);
            (self.title.tex_lock)(lock)
        }
    }

    /// Native body of `0x4fd2940` (`tex_cpu_address_of_q`).
    pub unsafe fn run_tex_cpu_address_of(&self, addr: u64, res: u64) -> u64 {
        let raw = unsafe { (self.title.tex_gpu_addr_inner)(addr, res) };
        unsafe { self.remap_b_to_a(raw) }
    }

    /// Native body of `0xb96f50` (`gbuf_staged_lock_wrapper`).
    pub unsafe fn run_staged_lock_wrapper(&self, wrapper: u64, ctx: u64, lock: u64) -> u64 {
        let w = wrapper as usize;
        let mut buf = unsafe { read_u64(w + 8) };
        if buf == 0 {
            buf = unsafe { read_u64(w) };
        } else if unsafe { read_u8(w + 0x18) } == 1 {
            let src = unsafe { read_u64(w) };
            if src != 0 {
                let pool_idx = unsafe { read_u16(src as usize + 0x12) }.wrapping_sub(1);
                if pool_idx < unsafe { read_u16(self.at.pool_resident_count) } {
                    unsafe { write_u8(ctx as usize + ctx_field::RECORDED_FLAG, 1) };
                    let subres = [0xffu8; 6];
                    unsafe { (self.title.transition_barrier)(ctx, 0, src, subres.as_ptr(), 0x118) };
                }
            }
            let src = unsafe { read_u64(w) };
            let dst = unsafe { read_u64(w + 8) };
            unsafe { write_u8(ctx as usize + ctx_field::RECORDED_FLAG, 1) };
            let src_reg = CopyRegion::whole(src);
            let dst_reg = CopyRegion::whole(dst);
            unsafe {
                (self.title.copy_region_helper)(ctx, &dst_reg, &src_reg);
                write_u8(w + 0x18, 0);
            }
            buf = unsafe { read_u64(w + 8) };
        }
        let l = lock as usize;
        unsafe {
            write_u64(l + 0x30, buf);
            write_u32(l + 0x38, 0);
            write_u8(l + 0x3c, 1);
            (self.title.tex_lock)(lock)
        }
    }

    // A mapped context spans both root blocks, so the five adjacent retail
    // loops cannot wrap. Only issue CLZERO on lines wholly inside the span.
    unsafe fn zero_span(ptr: *mut u8, len: usize, clzero: bool) {
        #[cfg(target_arch = "x86_64")]
        if clzero {
            let head = ptr.align_offset(64).min(len);
            let end = head + (len - head) / 64 * 64;
            unsafe {
                ptr.write_bytes(0, head);
                for offset in (head..end).step_by(64) {
                    core::arch::asm!("clzero", in("rax") ptr.add(offset), options(nostack, preserves_flags));
                }
                ptr.add(end).write_bytes(0, len - end);
            }
            return;
        }
        unsafe { ptr.write_bytes(0, len) };
    }

    fn has_clzero() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            use core::arch::x86_64::__cpuid;
            static SUPPORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *SUPPORTED.get_or_init(|| {
                __cpuid(0x8000_0000).eax >= 0x8000_0008 && __cpuid(0x8000_0008).ebx & 1 != 0
            })
        }
        #[cfg(not(target_arch = "x86_64"))]
        false
    }

    /// Native body of `0x4e8aa10`. The caller supplies a writable context.
    pub unsafe fn run_context_state_reset(ctx: u64) {
        use ctx_field::{CLEAR_START, CLEAR_END};
        let c = ctx as usize;
        unsafe {
            Self::zero_span((c + CLEAR_START) as *mut u8, CLEAR_END - CLEAR_START, Self::has_clzero());
            std::ptr::write_bytes((c + ctx_field::ROOT_SRV_GFX) as *mut u8, 0, 32);
            std::ptr::write_bytes((c + ctx_field::ROOT_SRV_CMP) as *mut u8, 0, 32);
            // Retail 0x4e8ab1a orders both blocks and all streaming stores before dirty.
            #[cfg(target_arch = "x86_64")]
            core::arch::x86_64::_mm_sfence();
            #[cfg(not(target_arch = "x86_64"))]
            std::sync::atomic::fence(Ordering::Release);
            write_u64(c + ctx_field::PENDING_DIRTY, 0x00ff_ffff_ffff);
        }
    }

    /// Native body of `0x4f55040` (`gfx_begin_query`).
    pub unsafe fn run_gfx_begin_query(&self, ctx: u64, query: u64, index: u32) {
        let q = query as usize;
        if unsafe { read_u8(q + query_field::KIND_BYTE) } == 2 {
            return;
        }
        let pool = unsafe { read_u64(q + query_field::POOL) };
        let slot = unsafe { (self.title.query_begin_slot)(pool, index, ctx + ctx_field::QUERY_STATE as u64) };
        let list = unsafe { self.ensure_gfx_list(ctx) };
        let heap = unsafe { read_u64(q + query_field::HEAP_OR_TS_ADDR) };
        let d3d_type = unsafe { read_u32(q + query_field::D3D_QUERY_TYPE) };
        unsafe { (self.bridge.begin_query)(list, heap, d3d_type, slot) };
    }

    /// Native body of `0x2482ae0` (`gfx_end_query`).
    pub unsafe fn run_gfx_end_query(&self, ctx: u64, query: u64, index: u32) {
        let q = query as usize;
        let c = ctx as usize;
        if unsafe { read_u8(q + query_field::KIND_BYTE) } == 2 {
            let list = unsafe { self.ensure_gfx_list(ctx) };
            let addr = unsafe { read_u64(q + query_field::HEAP_OR_TS_ADDR) }.wrapping_add((index as u64) * 8);
            unsafe { (self.bridge.write_value64)(list, addr, 0, 0, 1) };
            let owner = unsafe { read_u64(c + ctx_field::QUERY_TRACKER_OWNER) };
            unsafe { (self.title.end_ts_query)(owner, ctx + ctx_field::QUERY_TRACKER as u64, index) };
        } else {
            let pool = unsafe { read_u64(q + query_field::POOL) };
            let slot = unsafe { (self.title.query_end_slot)(pool, index, ctx + ctx_field::QUERY_STATE as u64) };
            let list = unsafe { self.ensure_gfx_list(ctx) };
            let heap = unsafe { read_u64(q + query_field::HEAP_OR_TS_ADDR) };
            let d3d_type = unsafe { read_u32(q + query_field::D3D_QUERY_TYPE) };
            unsafe { (self.bridge.end_query)(list, heap, d3d_type, slot) };
            let owner = unsafe { read_u64(c + ctx_field::QUERY_TRACKER_OWNER) };
            unsafe { (self.title.end_occ_query)(owner, ctx + ctx_field::QUERY_TRACKER as u64, index) };
        }
    }

    /// Native body of `0x2484330` (`gfx_resolve_query_data`).
    pub unsafe fn run_gfx_resolve_query_data(&self, ctx: u64, query: u64) {
        let q = query as usize;
        if unsafe { read_u8(q + query_field::KIND_BYTE) } == 2 {
            return;
        }
        let pool = unsafe { read_u64(q + query_field::POOL) } as usize;
        if pool != 0 {
            let count = unsafe { read_u32(pool + 0x30) };
            if count == 0 {
                return;
            }
            let list = unsafe { self.ensure_gfx_list(ctx) };
            let heap = unsafe { read_u64(q + query_field::HEAP_OR_TS_ADDR) };
            let dst = unsafe { read_u64(q + query_field::RESOLVE_DST) };
            let d3d_type = unsafe { read_u32(q + query_field::D3D_QUERY_TYPE) };
            unsafe { (self.bridge.resolve_query_data)(list, heap, d3d_type, 0, count, dst, 0) };
        } else {
            let list = unsafe { self.ensure_gfx_list(ctx) };
            let n = unsafe { read_u32(q + query_field::COUNT) } as usize;
            if n == 0 {
                return;
            }
            let flags_ptr = unsafe { read_u64(q + query_field::ACTIVE_FLAGS) } as usize as *const u8;
            let flags = unsafe { std::slice::from_raw_parts(flags_ptr, n) };
            for_each_query_run(flags, |start, count| {
                let heap = unsafe { read_u64(q + query_field::HEAP_OR_TS_ADDR) };
                let dst = unsafe { read_u64(q + query_field::RESOLVE_DST) };
                let d3d_type = unsafe { read_u32(q + query_field::D3D_QUERY_TYPE) };
                unsafe {
                    (self.bridge.resolve_query_data)(list, heap, d3d_type, start, count, dst, (start as u64) * 8);
                }
            });
        }
    }

    /// Native body of `0x2484ad0` (gfx) & `0x248ff40` (compute).
    pub unsafe fn run_wait_value64(&self, cmdbuf: u64, addr: u64, value: u64, is_gfx: bool) {
        let list = unsafe { self.ensure_cmdbuf_list(cmdbuf, is_gfx) };
        unsafe { (self.bridge.wait_value64)(list, addr, 7, value, u32::from(is_gfx)) };
    }

    /// Native body of `0x4ed4670` (`gfx_write_value32`).
    pub unsafe fn run_gfx_write_value32(&self, cmdbuf: u64, value: u32) {
        let list = unsafe { self.ensure_cmdbuf_list(cmdbuf, true) };
        let slot = unsafe { read_u32(cmdbuf as usize + cmdbuf_field::MARKER_SLOT) };
        let addr = unsafe { (self.title.marker_addr)(slot) };
        unsafe { (self.bridge.write_value32)(list, addr, value, 0, 0) };
    }

    /// Native body of `0x248ffd0` (`cmp_write_value32`).
    pub unsafe fn run_cmp_write_value32(&self, cmdbuf: u64, value: u32) {
        let cb = cmdbuf as usize;
        let mut slot = unsafe { read_u32(cb + cmdbuf_field::MARKER_SLOT) };
        if slot == u32::MAX {
            slot = unsafe { (self.title.alloc_marker_slot)() };
            unsafe { write_u32(cb + cmdbuf_field::MARKER_SLOT, slot) };
            if slot == u32::MAX {
                return;
            }
        }
        let list = unsafe { self.ensure_cmdbuf_list(cmdbuf, false) };
        let slot_now = unsafe { read_u32(cb + cmdbuf_field::MARKER_SLOT) };
        let addr = unsafe { (self.title.marker_addr)(slot_now) };
        unsafe { (self.bridge.write_value32)(list, addr, value, 0, 0) };
    }

    /// Native body of `0x6c6630` (gfx) & `0x7d2150` (compute).
    pub unsafe fn run_write_fence64(&self, cmdbuf: u64, fence_obj: u64, is_gfx: bool) {
        if is_gfx {
            unsafe { (self.title.flush_gfx_barriers)(cmdbuf) };
        } else {
            unsafe { (self.title.flush_cmp_barriers)(cmdbuf) };
        }
        let list = unsafe { self.ensure_cmdbuf_list(cmdbuf, is_gfx) };
        let addr = unsafe { read_u64(fence_obj as usize + 0x50) };
        let val = unsafe { read_u32(self.at.fence_value) } as u64;
        unsafe { (self.bridge.write_value64)(list, addr, val, 0x800, 0) };
        let fence_slot = unsafe { read_u64(cmdbuf as usize + cmdbuf_field::FENCE_SLOT) };
        let state = unsafe { (self.title.fence_state_lookup)(fence_slot) };
        unsafe { write_u8(state as usize + 1, 1) };
    }

    /// Native body of `0x555e570` (`gfx_alloc_bind_root_srv_100`).
    pub unsafe fn run_gfx_alloc_bind_root_srv_100(&self, ctx: u64) -> u64 {
        let ring_base = unsafe { read_u32(self.at.ring_base) };
        let ptr = unsafe { (self.title.ring_take_gfx)(ctx, 0x64, 0x10) };
        let gpu_va = ((ptr as u32).wrapping_sub(ring_base) as u64)
            .wrapping_add(unsafe { read_u64(self.at.ring_seg2_base) });
        unsafe {
            (self.title.set_root_srv_gfx)(ctx, gpu_va, 0x64);
            write_u64(ctx as usize + ctx_field::ROOT_SRV_RING_PTR, ptr);
        }
        ptr
    }

    /// Native body of `0x1a0e040` (`desc_table_aligned_slot_count`).
    pub unsafe fn run_desc_table_aligned_slot_count(&self, ids: u64) -> u32 {
        let stride = unsafe { read_u32(self.at.desc_stride) };
        if stride == 0 {
            return 0;
        }
        let align = 0x80u32 / stride;
        let add = align.wrapping_sub(1);
        let mask = align.wrapping_neg();
        let mut total = 0u32;
        for i in 0..0x3e_usize {
            let id = unsafe { read_u32(ids as usize + i * 4) };
            let ptr = unsafe { (self.title.layout_lookup)(id) };
            if !ptr.is_null() {
                let count = unsafe { read_u16(ptr as usize + 8) } as u32;
                total = total.wrapping_add(count.wrapping_add(add) & mask);
            }
        }
        total.wrapping_add(total)
    }
}

pub mod entry {
    use super::*;

    #[inline(always)]
    fn rt() -> &'static Step5Runtime {
        unsafe { RUNTIME.get_unchecked() }
    }

    pub unsafe extern "win64" fn table_slot_raw_buffer(table: u64, slot_desc: u64, addr: u64) {
        let tls = unsafe { crate::sync::current_title_tls_block() } as usize;
        unsafe { rt().run_table_slot_raw_buffer(table, slot_desc, addr, tls) };
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "win64" fn buffer_new_rw(
        count: u32,
        stride: u32,
        format: u32,
        init_info: u64,
        flags: u32,
        a6: u8,
        a7: u8,
        a8: u8,
        old_buf: u64,
    ) -> u64 {
        unsafe { rt().run_buffer_new_rw(count, stride, format, init_info, flags, a6, a7, a8, old_buf) }
    }

    pub unsafe extern "win64" fn transient_vb_alloc_bind(
        ctx: u64,
        elem_count: u32,
        elem_stride: u32,
        out_base: u64,
    ) -> u64 {
        unsafe { rt().run_transient_vb_alloc_bind(ctx, elem_count, elem_stride, out_base) }
    }

    pub unsafe extern "win64" fn view_pool_alloc_slot(out_handle: u64) {
        unsafe { rt().run_view_pool_alloc_slot(out_handle) };
    }

    pub unsafe extern "win64" fn ring_lock_read_wrapper(ring: u64, lock: u64) -> u64 {
        let tls = unsafe { crate::sync::current_title_tls_block() } as usize;
        unsafe { rt().run_ring_lock_read_wrapper(ring, lock, tls) }
    }

    pub unsafe extern "win64" fn tex_cpu_address_of(addr: u64, res: u64) -> u64 {
        unsafe { rt().run_tex_cpu_address_of(addr, res) }
    }

    pub unsafe extern "win64" fn staged_lock_wrapper(wrapper: u64, ctx: u64, lock: u64) -> u64 {
        unsafe { rt().run_staged_lock_wrapper(wrapper, ctx, lock) }
    }

    pub unsafe extern "win64" fn context_state_reset(ctx: u64) {
        unsafe { Step5Runtime::run_context_state_reset(ctx) };
    }

    pub unsafe extern "win64" fn gfx_begin_query(ctx: u64, query: u64, index: u32) {
        unsafe { rt().run_gfx_begin_query(ctx, query, index) };
    }

    pub unsafe extern "win64" fn gfx_end_query(ctx: u64, query: u64, index: u32) {
        unsafe { rt().run_gfx_end_query(ctx, query, index) };
    }

    pub unsafe extern "win64" fn gfx_resolve_query_data(ctx: u64, query: u64) {
        unsafe { rt().run_gfx_resolve_query_data(ctx, query) };
    }

    pub unsafe extern "win64" fn gfx_wait_value64(cmdbuf: u64, addr: u64, value: u64) {
        unsafe { rt().run_wait_value64(cmdbuf, addr, value, true) };
    }

    pub unsafe extern "win64" fn cmp_wait_value64(cmdbuf: u64, addr: u64, value: u64) {
        unsafe { rt().run_wait_value64(cmdbuf, addr, value, false) };
    }

    pub unsafe extern "win64" fn gfx_write_value32(cmdbuf: u64, value: u32) {
        unsafe { rt().run_gfx_write_value32(cmdbuf, value) };
    }

    pub unsafe extern "win64" fn cmp_write_value32(cmdbuf: u64, value: u32) {
        unsafe { rt().run_cmp_write_value32(cmdbuf, value) };
    }

    pub unsafe extern "win64" fn gfx_write_fence64(cmdbuf: u64, fence_obj: u64) {
        unsafe { rt().run_write_fence64(cmdbuf, fence_obj, true) };
    }

    pub unsafe extern "win64" fn cmp_write_fence64(cmdbuf: u64, fence_obj: u64) {
        unsafe { rt().run_write_fence64(cmdbuf, fence_obj, false) };
    }

    pub unsafe extern "win64" fn gfx_alloc_bind_root_srv_100(ctx: u64) -> u64 {
        unsafe { rt().run_gfx_alloc_bind_root_srv_100(ctx) }
    }

    pub unsafe extern "win64" fn desc_table_aligned_slot_count(ids: u64) -> u32 {
        unsafe { rt().run_desc_table_aligned_slot_count(ids) }
    }
}

/// One Step 5 Batch 1 native target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step5Target {
    pub baked: Baked,
    pub kind: Step5Kind,
    /// Bytes verified by `verify_target` (21 for `0x4e31bb0` so it stops right before
    /// `mov rdx, gs:[0x58]` at `+0x15`, passing both before and after `tls::redirect`; 24 otherwise).
    pub verify_len: usize,
    /// Retail byte length for frameless leaf functions lacking `.pdata` (`0x4e8aa10` = 433 B).
    pub fallback_len: Option<usize>,
}

impl Step5Target {
    pub const fn verify_prologue(&self) -> &[u8] {
        self.baked.prologue.split_at(self.verify_len).0
    }
}

pub static NATIVE_TARGETS: [Step5Target; 19] = [
    Step5Target {
        baked: Baked {
            rva: title_rva::TABLE_SLOT_RAW_BUFFER,
            export: "nvi_sga_table_slot_raw_buffer_at_address_4e31bb0",
            prologue: [0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0xa8, 0x00, 0x00, 0x00, 0x48, 0x89, 0xd7, 0x8b, 0x05, 0x67, 0x6f, 0xfd, 0x01, 0x65, 0x48, 0x8b],
        },
        kind: Step5Kind::TableSlotRawBuffer,
        verify_len: 21,
        fallback_len: None,
    },
    Step5Target {
        baked: Baked {
            rva: title_rva::BUFFER_NEW_RW,
            export: "nvi_sga_gbuf_new_rw_6ebaa0",
            prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x58, 0x44, 0x8b, 0xbc, 0x24, 0xc0, 0x00, 0x00, 0x00],
        },
        kind: Step5Kind::BufferNewRw,
        verify_len: 24,
        fallback_len: None,
    },
    Step5Target {
        baked: Baked {
            rva: title_rva::TRANSIENT_VB_ALLOC_BIND,
            export: "nvi_sga_gfx_transient_vb_alloc_bind_517a290",
            prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x48, 0x83, 0xb9, 0xb0, 0x26, 0x01, 0x00, 0x00],
        },
        kind: Step5Kind::TransientVbAllocBind,
        verify_len: 24,
        fallback_len: None,
    },
    Step5Target {
        baked: Baked {
            rva: title_rva::VIEW_POOL_ALLOC_SLOT,
            export: "nvi_sga_desc_view_pool_alloc_slot_55ac240",
            prologue: [0x56, 0x57, 0x53, 0x48, 0x8b, 0x05, 0x96, 0xb2, 0x03, 0x02, 0x4c, 0x8b, 0x0d, 0x97, 0xb2, 0x03, 0x02, 0x45, 0x31, 0xc0, 0x41, 0xbb, 0xff, 0xff],
        },
        kind: Step5Kind::ViewPoolAllocSlot,
        verify_len: 24,
        fallback_len: None,
    },
    Step5Target {
        baked: Baked {
            rva: title_rva::RING_LOCK_READ_WRAPPER,
            export: "nvi_sga_gbuf_ring_lock_read_wrapper_524dab0",
            prologue: [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xd6, 0x48, 0x89, 0xcf, 0xe8, 0x29, 0x01, 0x00, 0x00, 0x8b],
        },
        kind: Step5Kind::RingLockReadWrapper,
        verify_len: 24,
        fallback_len: None,
    },
    Step5Target {
        baked: Baked {
            rva: title_rva::TEX_CPU_ADDRESS_OF,
            export: "nvi_sga_tex_cpu_address_of_4fd2940",
            prologue: [0x48, 0x83, 0xec, 0x28, 0xe8, 0x37, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x0d, 0x80, 0xb1, 0xe4, 0x04, 0x48, 0x39, 0xc1, 0x77, 0x0f, 0x48, 0x8b, 0x15],
        },
        kind: Step5Kind::TexCpuAddressOf,
        verify_len: 24,
        fallback_len: None,
    },
    Step5Target {
        baked: Baked {
            rva: title_rva::STAGED_LOCK_WRAPPER,
            export: "nvi_sga_gbuf_staged_lock_wrapper_b96f50",
            prologue: [0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0xa8, 0x00, 0x00, 0x00, 0x4c, 0x8b, 0x49, 0x08, 0x4c, 0x89, 0xc6, 0x48, 0x89, 0xcf, 0x4d, 0x85],
        },
        kind: Step5Kind::StagedLockWrapper,
        verify_len: 24,
        fallback_len: None,
    },
    Step5Target {
        baked: Baked {
            rva: title_rva::CONTEXT_STATE_RESET,
            export: "nvi_sga_context_state_reset_4e8aa10",
            prologue: [0x48, 0x8d, 0x41, 0x40, 0x4c, 0x8d, 0x91, 0xc0, 0x39, 0x00, 0x00, 0x4c, 0x8d, 0x89, 0x40, 0x55, 0x00, 0x00, 0x4c, 0x8d, 0x81, 0x00, 0x62, 0x00],
        },
        kind: Step5Kind::ContextStateReset,
        verify_len: 24,
        fallback_len: Some(433),
    },
    Step5Target {
        baked: Baked {
            rva: title_rva::GFX_BEGIN_QUERY,
            export: "nvi_sga_gfx_begin_query_4f55040",
            prologue: [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x80, 0x7a, 0x3a, 0x02, 0x74, 0x46, 0x48, 0x89, 0xcf, 0x48, 0x8b, 0x4a, 0x40, 0x44, 0x89, 0xc0, 0x48],
        },
        kind: Step5Kind::GfxBeginQuery,
        verify_len: 24,
        fallback_len: None,
    },
    Step5Target {
        baked: Baked {
            rva: title_rva::GFX_END_QUERY,
            export: "nvi_sga_gfx_end_query_2482ae0",
            prologue: [0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x80, 0x7a, 0x3a, 0x02, 0x44, 0x89, 0xc6, 0x48, 0x89, 0xd3, 0x48, 0x89, 0xcf, 0x75, 0x61, 0x48],
        },
        kind: Step5Kind::GfxEndQuery,
        verify_len: 24,
        fallback_len: None,
    },
    Step5Target {
        baked: Baked {
            rva: title_rva::GFX_RESOLVE_QUERY_DATA,
            export: "nvi_sga_gfx_resolve_query_data_2484330",
            prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x38, 0x80, 0x7a, 0x3a, 0x02, 0x0f, 0x84, 0x15, 0x01, 0x00, 0x00, 0x48],
        },
        kind: Step5Kind::GfxResolveQueryData,
        verify_len: 24,
        fallback_len: None,
    },
    Step5Target {
        baked: Baked {
            rva: title_rva::GFX_WAIT_VALUE64,
            export: "nvi_sga_gfx_wait_value64_2484ad0",
            prologue: [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0x48, 0x89, 0xcf, 0x48, 0x8b, 0x49, 0x48, 0x4c, 0x89, 0xc6, 0x48, 0x85, 0xc9, 0x75, 0x12, 0x48, 0x89],
        },
        kind: Step5Kind::GfxWaitValue64,
        verify_len: 24,
        fallback_len: None,
    },
    Step5Target {
        baked: Baked {
            rva: title_rva::CMP_WAIT_VALUE64,
            export: "nvi_sga_cmp_wait_value64_248ff40",
            prologue: [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0x48, 0x89, 0xcf, 0x48, 0x8b, 0x49, 0x48, 0x4c, 0x89, 0xc6, 0x48, 0x85, 0xc9, 0x75, 0x12, 0x48, 0x89],
        },
        kind: Step5Kind::CmpWaitValue64,
        verify_len: 24,
        fallback_len: None,
    },
    Step5Target {
        baked: Baked {
            rva: title_rva::GFX_WRITE_VALUE32,
            export: "nvi_sga_gfx_write_value32_4ed4670",
            prologue: [0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x8b, 0x79, 0x48, 0x89, 0xd6, 0x48, 0x85, 0xff, 0x74, 0x31, 0x8b, 0x89, 0xc4, 0xf9, 0x01, 0x00, 0xe8],
        },
        kind: Step5Kind::GfxWriteValue32,
        verify_len: 24,
        fallback_len: None,
    },
    Step5Target {
        baked: Baked {
            rva: title_rva::CMP_WRITE_VALUE32,
            export: "nvi_sga_cmp_write_value32_248ffd0",
            prologue: [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0x48, 0x89, 0xcf, 0x8b, 0x89, 0xc4, 0xf9, 0x01, 0x00, 0x89, 0xd6, 0x83, 0xf9, 0xff, 0x75, 0x12, 0xe8],
        },
        kind: Step5Kind::CmpWriteValue32,
        verify_len: 24,
        fallback_len: None,
    },
    Step5Target {
        baked: Baked {
            rva: title_rva::GFX_WRITE_FENCE64,
            export: "nvi_sga_gfx_write_fence64_6c6630",
            prologue: [0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xd7, 0x48, 0x89, 0xce, 0xe8, 0xcf, 0xd9, 0x76, 0x04, 0x48, 0x8b, 0x4e, 0x48, 0x48, 0x85, 0xc9],
        },
        kind: Step5Kind::GfxWriteFence64,
        verify_len: 24,
        fallback_len: None,
    },
    Step5Target {
        baked: Baked {
            rva: title_rva::CMP_WRITE_FENCE64,
            export: "nvi_sga_cmp_write_fence64_7d2150",
            prologue: [0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xd7, 0x48, 0x89, 0xce, 0xe8, 0x2f, 0x40, 0x5d, 0x04, 0x48, 0x8b, 0x4e, 0x48, 0x48, 0x85, 0xc9],
        },
        kind: Step5Kind::CmpWriteFence64,
        verify_len: 24,
        fallback_len: None,
    },
    Step5Target {
        baked: Baked {
            rva: title_rva::GFX_ALLOC_BIND_ROOT_SRV_100,
            export: "nvi_sga_gfx_alloc_bind_root_srv_100_555e570",
            prologue: [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x8b, 0x1d, 0x3b, 0x0c, 0x08, 0x02, 0xba, 0x64, 0x00, 0x00, 0x00, 0x41, 0xb8, 0x10, 0x00, 0x00, 0x00],
        },
        kind: Step5Kind::GfxAllocBindRootSrv100,
        verify_len: 24,
        fallback_len: None,
    },
    Step5Target {
        baked: Baked {
            rva: title_rva::DESC_TABLE_ALIGNED_SLOT_COUNT,
            export: "nvi_sga_desc_table_aligned_slot_count_1a0e040",
            prologue: [0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x20, 0xb8, 0x80, 0x00, 0x00, 0x00, 0x31, 0xd2, 0x48, 0x89, 0xcf, 0x31, 0xf6, 0x45, 0x31],
        },
        kind: Step5Kind::DescTableAlignedSlotCount,
        verify_len: 24,
        fallback_len: None,
    },
];

pub fn native_target(rva: usize) -> Option<&'static Step5Target> {
    NATIVE_TARGETS.iter().find(|t| t.baked.rva == rva)
}

pub fn is_tls_independent_rva(rva: usize) -> bool {
    native_target(rva).is_some_and(|t| !t.kind.needs_title_tls())
        || super::sga_step5_b2::is_tls_independent_rva(rva)
}

pub fn native_entry(rva: usize) -> Option<usize> {
    let target = native_target(rva)?;
    Some(match target.kind {
        Step5Kind::TableSlotRawBuffer => entry::table_slot_raw_buffer as *const () as usize,
        Step5Kind::BufferNewRw => entry::buffer_new_rw as *const () as usize,
        Step5Kind::TransientVbAllocBind => entry::transient_vb_alloc_bind as *const () as usize,
        Step5Kind::ViewPoolAllocSlot => entry::view_pool_alloc_slot as *const () as usize,
        Step5Kind::RingLockReadWrapper => entry::ring_lock_read_wrapper as *const () as usize,
        Step5Kind::TexCpuAddressOf => entry::tex_cpu_address_of as *const () as usize,
        Step5Kind::StagedLockWrapper => entry::staged_lock_wrapper as *const () as usize,
        Step5Kind::ContextStateReset => entry::context_state_reset as *const () as usize,
        Step5Kind::GfxBeginQuery => entry::gfx_begin_query as *const () as usize,
        Step5Kind::GfxEndQuery => entry::gfx_end_query as *const () as usize,
        Step5Kind::GfxResolveQueryData => entry::gfx_resolve_query_data as *const () as usize,
        Step5Kind::GfxWaitValue64 => entry::gfx_wait_value64 as *const () as usize,
        Step5Kind::CmpWaitValue64 => entry::cmp_wait_value64 as *const () as usize,
        Step5Kind::GfxWriteValue32 => entry::gfx_write_value32 as *const () as usize,
        Step5Kind::CmpWriteValue32 => entry::cmp_write_value32 as *const () as usize,
        Step5Kind::GfxWriteFence64 => entry::gfx_write_fence64 as *const () as usize,
        Step5Kind::CmpWriteFence64 => entry::cmp_write_fence64 as *const () as usize,
        Step5Kind::GfxAllocBindRootSrv100 => entry::gfx_alloc_bind_root_srv_100 as *const () as usize,
        Step5Kind::DescTableAlignedSlotCount => entry::desc_table_aligned_slot_count as *const () as usize,
    })
}

/// Applies `LARP_SGA_STEP5=off|check|native` from the environment.
///
/// # Safety
/// The mapped title image of `size` bytes at `base` must be live and idle.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize, bridge: Option<Step5Bridge>) -> Report {
    unsafe { apply_all(mode_from_env(), base, size, bridge) }
}

/// Applies `mode` to Batches 1+2 and then to Batches 3, 4, 5 and 6, each fail-closed on its own
/// prologues, and returns the summed report. `Off` touches nothing.
///
/// # Safety
/// The title image of `size` bytes must be mapped at `base` with no title thread running yet.
#[cfg(windows)]
pub unsafe fn apply_all(mode: SgaStep4Mode, base: usize, size: usize, bridge: Option<Step5Bridge>) -> Report {
    if mode == SgaStep4Mode::Off {
        return Report { mode, ..Report::default() };
    }
    let batches = unsafe {
        [
            apply(mode, base, size, bridge),
            super::sga_step5_b3::apply(mode, base, size, bridge.map(|bridge| bridge.b3)),
            super::sga_step5_b4::apply(mode, base, size),
            super::sga_step5_b5::apply(mode, base, size),
            super::sga_step5_b6::apply(mode, base, size, bridge.map(|bridge| bridge.b6)),
        ]
    };
    let report = sum_reports(mode, &batches);
    tracing::info!(
        ?mode,
        verified = report.verified,
        mismatched = report.mismatched,
        installed = report.installed,
        refused = report.refused,
        "sga step 5: batches 1-6 applied"
    );
    report
}

fn sum_reports(mode: SgaStep4Mode, batches: &[Report]) -> Report {
    batches.iter().fold(Report { mode, ..Report::default() }, |sum, batch| Report {
        mode,
        verified: sum.verified + batch.verified,
        mismatched: sum.mismatched + batch.mismatched,
        deferred_verified: sum.deferred_verified + batch.deferred_verified,
        deferred_mismatched: sum.deferred_mismatched + batch.deferred_mismatched,
        installed: sum.installed + batch.installed,
        refused: sum.refused + batch.refused,
    })
}

/// Logs the `check` counters of Batches 3-6, which keep their own wrappers outside `sga_live`.
pub fn log_batch_check_summaries() {
    super::sga_step5_b3::log_check_summary();
    super::sga_step5_b4::log_check_summary();
    super::sga_step5_b5::log_check_summary();
    super::sga_step5_b6::log_check_summary();
}

#[cfg(windows)]
unsafe fn init_runtime(base: usize, live_scratch: usize, bridge: Step5Bridge) -> Result<(), &'static str> {
    let mut at = Addresses::from_image(base);
    at.scratch_handles = live_scratch;
    let runtime = Step5Runtime { title: unsafe { Step5Title::from_image(base) }, at, bridge };
    let runtime_b2 = super::sga_step5_b2::Step5B2Runtime {
        title: unsafe { super::sga_step5_b2::Step5B2Title::from_image(base) },
        at: super::sga_step5_b2::AddressesB2::from_image(base),
        bridge: bridge.b2,
        packed: &super::sga_step5_b2::PACKED_MATERIALS,
    };
    RUNTIME.set(runtime).map_err(|_| "SGA Step 5 runtime already initialized")?;
    super::sga_step5_b2::set_runtime(runtime_b2).map_err(|_| "SGA Step 5 B2 runtime already initialized")
}

#[cfg(windows)]
pub(crate) unsafe fn init_baked_state(base: usize, size: usize, bridge: Step5Bridge) -> Result<(), &'static str> {
    let mem = unsafe { super::sga_record::ProcessMemory::new() };
    let static_scratch = base + title_rva::SCRATCH_HANDLES;
    let live_scratch = resolve_scratch_handles(&mem, base, size, static_scratch);
    set_live_scratch_handles(static_scratch, live_scratch);
    unsafe {
        init_runtime(base, live_scratch, bridge)?;
        super::sga_step5_b3::init_baked_state(base, bridge.b3)?;
        super::sga_step5_b4::init_baked_state(base, bridge.writeback_gpu_pools)?;
        super::sga_step5_b5::init_baked_state(base)?;
        super::sga_step5_b6::init_baked_state(base, bridge.b6)
    }
}

/// `Off` touches nothing. `Check` verifies all 19 prologues and wraps every entry in `sga_live`.
/// `Native` verifies all 19 prologues first (fail-closed) and detours them onto `Step5Runtime`.
///
/// # Safety
/// The title image of `size` bytes must be mapped at `base` with no title thread running yet.
#[cfg(windows)]
pub unsafe fn apply(mode: SgaStep4Mode, base: usize, size: usize, bridge: Option<Step5Bridge>) -> Report {
    use super::{FunctionTarget, RecompStatus};

    let mut report = Report { mode, ..Report::default() };
    if mode == SgaStep4Mode::Off {
        return report;
    }
    let function = |target: &'static Step5Target, replacement| FunctionTarget {
        name: target.baked.export,
        offset: target.baked.rva,
        prologue: target.verify_prologue(),
        replacement,
    };
    let b2_function = |target: &'static super::sga_step5_b2::Step5B2Target, replacement| FunctionTarget {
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
                tracing::warn!(rva = target.baked.rva, name = target.baked.export, ?status, "sga step 5: prologue differs");
            }
        }
    }
    for target in &super::sga_step5_b2::NATIVE_TARGETS {
        match unsafe { super::verify_target(base, size, &b2_function(target, 0)) } {
            RecompStatus::Done => report.verified += 1,
            status => {
                report.mismatched += 1;
                tracing::warn!(rva = target.baked.rva, name = target.baked.export, ?status, "sga step 5 b2: prologue differs");
            }
        }
    }
    let total_targets = NATIVE_TARGETS.len() + super::sga_step5_b2::NATIVE_TARGETS.len();
    tracing::info!(?mode, verified = report.verified, mismatched = report.mismatched, "sga step 5: prologues checked");
    let mem = unsafe { super::sga_record::ProcessMemory::new() };
    let static_scratch = base + title_rva::SCRATCH_HANDLES;
    let live_scratch = resolve_scratch_handles(&mem, base, size, static_scratch);
    if live_scratch != static_scratch {
        tracing::info!(
            static_scratch = format_args!("{static_scratch:#x}"),
            live_scratch = format_args!("{live_scratch:#x}"),
            "sga step 5: followed relocated slot_staging_srvs table at 0x4e31c39"
        );
    }
    set_live_scratch_handles(static_scratch, live_scratch);
    if mode.installs_checks() {
        let sites = super::sga_live::STEP5_SITES;
        report.installed = unsafe { super::sga_live::install(base, size, sites) };
        report.refused = total_targets.saturating_sub(report.installed);
        tracing::info!(installed = report.installed, refused = report.refused, "sga step 5: live per-call checks installed");
        return report;
    }
    if report.mismatched != 0 {
        tracing::warn!(mismatched = report.mismatched, "sga step 5: native refused, an entry is not the code the targets were cut from");
        return report;
    }
    let Some(bridge) = bridge else {
        tracing::warn!("sga step 5: native refused, no host bridge");
        return report;
    };
    let Some(mut pool) = super::DetourPool::new(base) else {
        tracing::warn!("sga step 5: native refused, no stub memory near the image");
        return report;
    };
    if unsafe { init_runtime(base, live_scratch, bridge) }.is_err() {
        tracing::warn!("sga step 5: native refused, already applied");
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
                tracing::warn!(rva = target.baked.rva, name = target.baked.export, ?status, "sga step 5: native detour refused");
            }
        }
    }
    for target in &super::sga_step5_b2::NATIVE_TARGETS {
        let Some(replacement) = super::sga_step5_b2::native_entry(target.baked.rva) else {
            report.refused += 1;
            continue;
        };
        match unsafe { super::install_detour(base, size, &mut pool, &b2_function(target, replacement)) } {
            RecompStatus::Done => report.installed += 1,
            status => {
                report.refused += 1;
                tracing::warn!(rva = target.baked.rva, name = target.baked.export, ?status, "sga step 5 b2: native detour refused");
            }
        }
    }
    tracing::info!(installed = report.installed, refused = report.refused, "sga step 5: native entries installed");
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sga_record::ProcessMemory;
    use std::cell::RefCell;

    thread_local! {
        static RECORDED: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
        static MOCK_U64: RefCell<u64> = const { RefCell::new(0) };
        static MOCK_U32: RefCell<u32> = const { RefCell::new(0) };
        static MOCK_U64_B: RefCell<u64> = const { RefCell::new(0) };
        static MOCK_OK: RefCell<u8> = const { RefCell::new(1) };
        static MOCK_LAYOUTS: RefCell<Vec<(u32, usize)>> = const { RefCell::new(Vec::new()) };
    }

    fn log(s: String) {
        RECORDED.with(|r| r.borrow_mut().push(s));
    }

    fn take_log() -> Vec<String> {
        RECORDED.with(|r| std::mem::take(&mut *r.borrow_mut()))
    }

    fn aligned_block(bytes: usize) -> usize {
        // Guarantee 64-byte alignment so `clzero`-equivalent cache-line clearing never underflows.
        let mut raw = vec![0u64; (bytes + 128).div_ceil(8)].into_boxed_slice();
        let ptr = raw.as_mut_ptr() as usize;
        std::mem::forget(raw);
        (ptr + 63) & !63
    }

    unsafe extern "system" fn mock_placed_srv(dev: *mut c_void, rdesc: *const c_void, vdesc: *const c_void, handle: u64) {
        let r = unsafe { *(rdesc as *const [u64; 7]) };
        let v = unsafe { *(vdesc as *const [u64; 8]) };
        log(format!("placed_srv:{:#x}:w={:#x}:va={:#x}:h={:#x}", dev as usize, r[2], v[5], handle));
    }

    unsafe extern "system" fn mock_copy_desc(dev: *mut c_void, count: u32, to: u64, from: u64, kind: u32) {
        log(format!("copy_desc:{:#x}:n={count}:to={to:#x}:from={from:#x}:k={kind}", dev as usize));
    }

    unsafe extern "system" fn mock_begin_query(list: *mut c_void, heap: u64, kind: u32, index: u32) {
        log(format!("begin_query:{:#x}:h={heap:#x}:k={kind}:i={index}", list as usize));
    }

    unsafe extern "system" fn mock_end_query(list: *mut c_void, heap: u64, kind: u32, index: u32) {
        log(format!("end_query:{:#x}:h={heap:#x}:k={kind}:i={index}", list as usize));
    }

    unsafe extern "system" fn mock_resolve_query(
        list: *mut c_void,
        heap: u64,
        kind: u32,
        start: u32,
        count: u32,
        dst: u64,
        off: u64,
    ) {
        log(format!("resolve:{:#x}:h={heap:#x}:k={kind}:s={start}:n={count}:d={dst:#x}:o={off}", list as usize));
    }

    unsafe extern "system" fn mock_write32(list: *mut c_void, addr: u64, val: u32, flags: u32, extra: u32) {
        log(format!("w32:{:#x}:a={addr:#x}:v={val:#x}:f={flags}:e={extra}", list as usize));
    }

    unsafe extern "system" fn mock_write64(list: *mut c_void, addr: u64, val: u64, flags: u32, extra: u32) {
        log(format!("w64:{:#x}:a={addr:#x}:v={val:#x}:f={flags:#x}:e={extra}", list as usize));
    }

    unsafe extern "system" fn mock_wait64(list: *mut c_void, addr: u64, op: u32, val: u64, flags: u32) {
        log(format!("wait64:{:#x}:a={addr:#x}:op={op}:v={val:#x}:f={flags}", list as usize));
    }

    unsafe extern "win64" fn mock_init_tls() {
        log("init_tls".into());
    }
    unsafe extern "win64" fn mock_buf_rel(p: u64) {
        log(format!("buf_rel:{p:#x}"));
    }
    unsafe extern "win64" fn mock_buf_alloc(out: *mut u64, flags: u32) {
        let obj = MOCK_U64.with(|v| *v.borrow());
        unsafe { out.write(obj) };
        log(format!("buf_alloc:{flags:#x}"));
    }
    unsafe extern "win64" fn mock_buf_init(buf: u64, count: u32, stride: u32, fmt: u32, flags: u32, a6: u8, a7: u8, a8: u8) {
        unsafe {
            write_u32(buf as usize + 0x08, count);
            write_u16(buf as usize + 0x0c, stride as u16);
        }
        log(format!("buf_init:{count}:{stride}:{fmt}:{flags:#x}:{a6}:{a7}:{a8}"));
    }
    unsafe extern "win64" fn mock_buf_create(buf: u64, info: u64) -> u64 {
        log(format!("buf_create:{buf:#x}:{info:#x}"));
        MOCK_OK.with(|v| *v.borrow()) as u64
    }
    unsafe extern "win64" fn mock_buf_free(buf: u64) {
        log(format!("buf_free:{buf:#x}"));
    }
    unsafe extern "win64" fn mock_buf_uav(view: u64, buf: u64, desc: *const [u32; 3]) {
        let d = unsafe { *desc };
        log(format!("buf_uav:{view:#x}:{buf:#x}:{}:{}:{}", d[0], d[1], d[2]));
    }
    unsafe extern "win64" fn mock_ring_alloc_vb(_ctx: u64, bytes: u32) -> u64 {
        log(format!("ring_alloc_vb:{bytes}"));
        MOCK_U64.with(|v| *v.borrow())
    }
    unsafe extern "win64" fn mock_ring_rel(_ctx: u64, ptr: u64) {
        log(format!("ring_rel:{ptr:#x}"));
    }
    unsafe extern "win64" fn mock_ring_prep(ring: u64) {
        log(format!("ring_prep:{ring:#x}"));
    }
    unsafe extern "win64" fn mock_ring_slot(ebp: u32, ebx: u32) -> u32 {
        (ebp ^ ebx) & 3
    }
    unsafe extern "win64" fn mock_tex_lock(lock: u64) -> u64 {
        let obj = unsafe { read_u64(lock as usize + 0x30) };
        let mode = unsafe { read_u8(lock as usize + 0x3c) };
        log(format!("tex_lock:{obj:#x}:m={mode}"));
        0xabcd_1234
    }
    unsafe extern "win64" fn mock_gpu_addr_inner(addr: u64, res: u64) -> u64 {
        if res != 0 { MOCK_U64.with(|v| *v.borrow()) } else { addr }
    }
    unsafe extern "win64" fn mock_transition(ctx: u64, kind: u32, src: u64, subres: *const u8, state: u16) {
        let b = unsafe { std::slice::from_raw_parts(subres, 6) };
        log(format!("trans:{ctx:#x}:{kind}:{src:#x}:{:02x}:{state:#x}", b[0]));
    }
    unsafe extern "win64" fn mock_copy_region(_ctx: u64, dst: *const CopyRegion, src: *const CopyRegion) {
        let (d, s) = unsafe { (*dst, *src) };
        log(format!("copy:{:#x}<-{:#x}:sz={:#x}:sub={:#x}", d.object, s.object, s.size, s.subresource));
    }
    unsafe extern "win64" fn mock_open_gfx(cb: u64) {
        let list = MOCK_U64.with(|v| *v.borrow());
        unsafe { write_u64(cb as usize + cmdbuf_field::LIST, list) };
        log("open_gfx".into());
    }
    unsafe extern "win64" fn mock_open_cmp(cb: u64) {
        let list = MOCK_U64_B.with(|v| *v.borrow());
        unsafe { write_u64(cb as usize + cmdbuf_field::LIST, list) };
        log("open_cmp".into());
    }
    unsafe extern "win64" fn mock_q_begin(_pool: u64, idx: u32, _state: u64) -> u32 {
        idx + 10
    }
    unsafe extern "win64" fn mock_q_end(_pool: u64, idx: u32, _state: u64) -> u32 {
        idx + 20
    }
    unsafe extern "win64" fn mock_end_ts(owner: u64, _tracker: u64, idx: u32) {
        log(format!("end_ts:{owner:#x}:{idx}"));
    }
    unsafe extern "win64" fn mock_end_occ(owner: u64, _tracker: u64, idx: u32) {
        log(format!("end_occ:{owner:#x}:{idx}"));
    }
    unsafe extern "win64" fn mock_marker_addr(slot: u32) -> u64 {
        0x9000_0000 + (slot as u64) * 4
    }
    unsafe extern "win64" fn mock_alloc_marker() -> u32 {
        MOCK_U32.with(|v| *v.borrow())
    }
    unsafe extern "win64" fn mock_flush_gfx(_cb: u64) {
        log("flush_gfx".into());
    }
    unsafe extern "win64" fn mock_flush_cmp(_cb: u64) {
        log("flush_cmp".into());
    }
    unsafe extern "win64" fn mock_fence_state(slot: u64) -> *mut u8 {
        slot as usize as *mut u8
    }
    unsafe extern "win64" fn mock_ring_take_gfx(_ctx: u64, bytes: u32, align: u32) -> u64 {
        log(format!("ring_take:{bytes}:{align}"));
        MOCK_U64.with(|v| *v.borrow())
    }
    unsafe extern "win64" fn mock_set_root_srv(_ctx: u64, gpu_va: u64, bytes: u32) {
        log(format!("set_root_srv:{gpu_va:#x}:{bytes}"));
    }
    unsafe extern "win64" fn mock_layout_lookup(id: u32) -> *const u8 {
        MOCK_LAYOUTS.with(|v| {
            v.borrow().iter().find(|(k, _)| *k == id).map_or(std::ptr::null(), |(_, p)| *p as *const u8)
        })
    }

    unsafe extern "system" fn mock_b2_alloc_info(
        out: *mut c_void,
        _: *mut c_void,
        _: u32,
        _: u32,
        _: *const c_void,
    ) -> *mut c_void {
        out
    }
    unsafe extern "system" fn mock_b2_190(_: *mut c_void, _: *const c_void, _: u32, _: *const c_void) -> i32 { 0 }
    unsafe extern "system" fn mock_b2_interval(_: *mut c_void, _: *mut c_void, _: u32, _: u32, _: u32) -> i32 { 0 }
    unsafe extern "system" fn mock_b2_sched(_: *mut c_void, _: u32, _: u32, _: *const c_void, _: u32) -> i32 { 0 }
    unsafe extern "system" fn mock_b2_stats(_: *mut c_void, _: u64, _: u32, _: *mut u32, _: *mut c_void) -> i32 { 0 }
    unsafe extern "system" fn mock_b2_ts(_: *mut c_void, _: *mut u64) -> i32 { 0 }
    unsafe extern "system" fn mock_b2_sync(_: *mut c_void, _: u32) {}
    unsafe extern "system" fn mock_b3_release(_: *mut c_void) -> u32 { 0 }
    unsafe extern "system" fn mock_b3_barrier(_: *mut c_void, _: u32, _: *const c_void) {}
    unsafe extern "system" fn mock_b3_pso(_: *mut c_void, _: *const c_void, _: *const c_void, _: *mut *mut c_void) -> i32 { 0 }
    unsafe extern "system" fn mock_b3_wait(_: *mut c_void, _: u32, _: u32, _: *const c_void, _: u32, _: *mut u64) -> i32 { 0 }

    unsafe extern "system" fn mock_b6_contents(_: *mut c_void) {}

    const MOCK_BRIDGE: Step5Bridge = Step5Bridge {
        create_placed_shader_resource_view: mock_placed_srv,
        copy_descriptors_simple: mock_copy_desc,
        begin_query: mock_begin_query,
        end_query: mock_end_query,
        resolve_query_data: mock_resolve_query,
        write_value32: mock_write32,
        write_value64: mock_write64,
        wait_value64: mock_wait64,
        b2: super::super::sga_step5_b2::Step5B2Bridge {
            get_resource_allocation_info: mock_b2_alloc_info,
            device_console_190: mock_b2_190,
            set_frame_interval_x: mock_b2_interval,
            schedule_frame_event_x: mock_b2_sched,
            get_frame_statistics_x: mock_b2_stats,
            queue_get_timestamp_frequency: mock_b2_ts,
            pipeline_sync_wait_u32: mock_b2_sync,
        },
        b3: super::super::sga_step5_b3::Step5B3Bridge {
            release_object: mock_b3_release,
            resource_barrier: mock_b3_barrier,
            get_resource_allocation_info: mock_b2_alloc_info,
            create_pipeline_state_x_218: mock_b3_pso,
            wait_frame_event_x: mock_b3_wait,
        },
        b6: super::super::sga_step5_b6::Step5B6Bridge { texture_contents_created: mock_b6_contents },
        writeback_gpu_pools: None,
    };

    const MOCK_TITLE: Step5Title = Step5Title {
        init_tls: mock_init_tls,
        buffer_release_old: mock_buf_rel,
        buffer_alloc_obj: mock_buf_alloc,
        buffer_init_hdr: mock_buf_init,
        buffer_create_res: mock_buf_create,
        buffer_free_obj: mock_buf_free,
        buffer_create_uav: mock_buf_uav,
        ring_alloc_vb: mock_ring_alloc_vb,
        ring_release_page: mock_ring_rel,
        ring_lock_prep: mock_ring_prep,
        ring_slot_index: mock_ring_slot,
        tex_lock: mock_tex_lock,
        tex_gpu_addr_inner: mock_gpu_addr_inner,
        transition_barrier: mock_transition,
        copy_region_helper: mock_copy_region,
        open_gfx_list: mock_open_gfx,
        open_cmp_list: mock_open_cmp,
        query_begin_slot: mock_q_begin,
        query_end_slot: mock_q_end,
        end_ts_query: mock_end_ts,
        end_occ_query: mock_end_occ,
        marker_addr: mock_marker_addr,
        alloc_marker_slot: mock_alloc_marker,
        flush_gfx_barriers: mock_flush_gfx,
        flush_cmp_barriers: mock_flush_cmp,
        fence_state_lookup: mock_fence_state,
        ring_take_gfx: mock_ring_take_gfx,
        set_root_srv_gfx: mock_set_root_srv,
        layout_lookup: mock_layout_lookup,
    };

    static SCRATCH_GLOBALS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn test_runtime() -> (Step5Runtime, usize) {
        let g = aligned_block(0x400);
        let at = Addresses {
            device: g,
            desc_stride: g + 0x08,
            scratch_handles: g + 0x10,
            view_pool_wrapper: g + 0x50,
            view_pool_base: g + 0x58,
            view_pool_head: g + 0x60,
            ring_seg2_base: g + 0x68,
            ring_base: g + 0x70,
            window_a: g + 0x78,
            window_size: g + 0x80,
            window_b: g + 0x88,
            fence_value: g + 0x90,
            pool_resident_count: g + 0x98,
            frame_counter_main: g + 0xa0,
            frame_counter_ptr: g + 0xa8,
        };
        (Step5Runtime { title: MOCK_TITLE, at, bridge: MOCK_BRIDGE }, g)
    }

    #[test]
    fn table_slot_raw_buffer_follows_subrender_relocated_scratch_table() {
        let _scratch = SCRATCH_GLOBALS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        // Regression test for Wave 7K 5090 live-check bug at 0x4e31bb0:
        // subrender::recording_threads moves slot_staging_srvs (0x75e75a0) via
        // larp_loader::move_data and patches `48 8d 05 <disp32>` at 0x4e31c39,
        // leaving static 0x75e75a0 zeroed while the widened table holds live handles
        // (e.g. 0x25970160).
        struct FakeMem {
            lea_addr: usize,
            lea_bytes: [u8; 7],
            words: std::collections::HashMap<usize, u64>,
            dwords: std::collections::HashMap<usize, u32>,
            bytes: std::collections::HashMap<usize, u8>,
        }
        impl Memory for FakeMem {
            fn u8(&self, at: usize) -> u8 {
                if at >= self.lea_addr && at < self.lea_addr + 7 {
                    return self.lea_bytes[at - self.lea_addr];
                }
                *self.bytes.get(&at).unwrap_or(&0)
            }
            fn u16(&self, at: usize) -> u16 {
                u16::from_le_bytes([self.u8(at), self.u8(at + 1)])
            }
            fn u32(&self, at: usize) -> u32 {
                if at == self.lea_addr + 3 {
                    return u32::from_le_bytes([
                        self.lea_bytes[3],
                        self.lea_bytes[4],
                        self.lea_bytes[5],
                        self.lea_bytes[6],
                    ]);
                }
                *self.dwords.get(&at).unwrap_or(&0)
            }
            fn u64(&self, at: usize) -> u64 {
                *self.words.get(&at).unwrap_or(&0)
            }
        }

        let base = 0x1_4000_0000usize;
        let size = 0x0b00_0000usize;
        let ins = base + title_rva::TABLE_SLOT_RAW_BUFFER_LEA;
        let next_rip = ins + 7;
        let static_table = base + title_rva::SCRATCH_HANDLES;

        // Case 1: unpatched retail displacement (0x027b5960) -> static 0x1_475e_75a0.
        let unpatched_disp = (static_table as isize - next_rip as isize) as i32;
        assert_eq!(unpatched_disp, 0x027b_5960);
        let mut lea_bytes = [0x48, 0x8d, 0x05, 0, 0, 0, 0];
        lea_bytes[3..7].copy_from_slice(&unpatched_disp.to_le_bytes());
        let mem_unpatched = FakeMem {
            lea_addr: ins,
            lea_bytes,
            words: Default::default(),
            dwords: Default::default(),
            bytes: Default::default(),
        };
        assert_eq!(resolve_scratch_handles(&mem_unpatched, base, size, static_table), static_table);

        // Case 2: subrender relocated slot_staging_srvs to a widened near-image block
        // (both negative and positive displacements).
        for relocated in [base - 0x0040_0000, base + 0x0c80_0000] {
            let disp = (relocated as isize - next_rip as isize) as i32;
            let mut patched = [0x48, 0x8d, 0x05, 0, 0, 0, 0];
            patched[3..7].copy_from_slice(&disp.to_le_bytes());
            let mut mem = FakeMem {
                lea_addr: ins,
                lea_bytes: patched,
                words: Default::default(),
                dwords: Default::default(),
                bytes: Default::default(),
            };
            let resolved = resolve_scratch_handles(&mem, base, size, static_table);
            assert_eq!(resolved, relocated);

            // Forecast parity check: static table holds 0x0, relocated table holds 0x25970160.
            let at = Addresses::from_image(base);
            let dev = 0x2_0000_1000usize;
            let tbl = 0x2_0000_2000usize;
            let slot_desc = 0x2_0000_3000usize;
            mem.words.insert(at.device, dev as u64);
            mem.bytes.insert(dev + 0x18, 1);
            mem.dwords.insert(at.desc_stride, 32);
            mem.words.insert(tbl + 0x10, 0x3_0000_0000);
            mem.bytes.insert(slot_desc + 2, 4);
            mem.words.insert(static_table + 8, 0);
            mem.words.insert(relocated + 8, 0x2597_0160);

            set_live_scratch_handles(static_table, resolved);
            let before = Before { tls_scratch_idx: Some(1), ..Before::default() };
            let cmds = forecast_device_calls(&mem, &at, Step5Kind::TableSlotRawBuffer, &[tbl as u64, slot_desc as u64, 0x5000], &before)
                .expect("expected device calls");
            set_live_scratch_handles(0, 0);
            assert_eq!(cmds.len(), 2);
            assert_eq!(cmds[0].1.iter().find(|(k, _, _)| *k == "handle").unwrap().2, 0x2597_0160);
            assert_eq!(cmds[1].1.iter().find(|(k, _, _)| *k == "from").unwrap().2, 0x2597_0160);
        }

        // Case 3: native runtime follows relocated scratch table even when static slot is zero.
        let (rt, _) = test_runtime();
        let dev = aligned_block(0x40);
        let tls = aligned_block(0x1400);
        let table = aligned_block(0x40);
        let table_mem = aligned_block(0x200);
        let slot_desc = aligned_block(0x10);
        let relocated_tbl = aligned_block(0x40);
        let live_handle = 0x2597_0160u64;
        unsafe {
            write_u64(rt.at.device, dev as u64);
            write_u8(dev + 0x18, 1);
            write_u32(rt.at.desc_stride, 32);
            write_u8(tls + tls_field::INIT_FLAG, 1);
            write_u8(tls + tls_field::SCRATCH_SLOT, 1);
            write_u32(tls + tls_field::THREAD_FLAGS, 0);
            write_u64(rt.at.scratch_handles + 8, 0); // static slot zeroed (unpopulated)
            write_u64(relocated_tbl + 8, live_handle);
            write_u64(table + 0x10, table_mem as u64);
            write_u16(slot_desc + 2, 2);
            set_live_scratch_handles(rt.at.scratch_handles, relocated_tbl);
            take_log();
            rt.run_table_slot_raw_buffer(table as u64, slot_desc as u64, 0x9000, tls);
            set_live_scratch_handles(0, 0);
            let logs = take_log();
            assert_eq!(logs, vec![
                format!("placed_srv:{dev:#x}:w=0x7fc:va=0x9000:h={live_handle:#x}"),
                format!("copy_desc:{dev:#x}:n=1:to={:#x}:from={live_handle:#x}:k=0", table_mem + 2 * 32),
            ]);
        }

        // Case 4: truncated image or non-LEA bytes fall back cleanly.
        assert_eq!(resolve_scratch_handles(&mem_unpatched, base, 0x1000, static_table), static_table);
        let mem_other = FakeMem {
            lea_addr: ins,
            lea_bytes: [0x90; 7],
            words: Default::default(),
            dwords: Default::default(),
            bytes: Default::default(),
        };
        assert_eq!(resolve_scratch_handles(&mem_other, base, size, static_table), static_table);
    }

    #[test]
    fn table_slot_raw_buffer_remaps_and_handles_both_copy_modes() {
        let (rt, _) = test_runtime();
        let dev = aligned_block(0x40);
        let tls = aligned_block(0x1400);
        let table = aligned_block(0x40);
        let table_mem = aligned_block(0x200);
        let slot_desc = aligned_block(0x10);
        let scratch = aligned_block(0x40);
        unsafe {
            write_u64(rt.at.device, dev as u64);
            write_u32(rt.at.desc_stride, 32);
            write_u64(rt.at.window_a, 0x1_0000_0000);
            write_u64(rt.at.window_size, 0x1000_0000);
            write_u64(rt.at.window_b, 0x2_0000_0000);
            // slot_byte=2 + bit2(flags)=1 => index 3
            write_u8(tls + tls_field::INIT_FLAG, 1);
            write_u8(tls + tls_field::SCRATCH_SLOT, 2);
            write_u32(tls + tls_field::THREAD_FLAGS, 1 << 2);
            write_u64(rt.at.scratch_handles + 3 * 8, scratch as u64);
            write_u64(table + 0x10, table_mem as u64);
            write_u16(slot_desc + 2, 0xfc05); // masked to slot 5
            write_u64(scratch, 0x1111);
            write_u64(scratch + 8, 0x2222);
            write_u64(scratch + 16, 0x3333);
            write_u64(scratch + 24, 0x4444);

            // Mode 1: device+0x18 == 1 -> CopyDescriptorsSimple
            write_u8(dev + 0x18, 1);
            take_log();
            rt.run_table_slot_raw_buffer(table as u64, slot_desc as u64, 0x1_0000_1234, tls);
            let logs = take_log();
            assert_eq!(logs, vec![
                format!("placed_srv:{dev:#x}:w=0x7fc:va=0x200001234:h={scratch:#x}"),
                format!("copy_desc:{dev:#x}:n=1:to={:#x}:from={scratch:#x}:k=0", table_mem + 5 * 32),
            ]);

            {
                use crate::dynslots::{DYN_SLOT_TAG, KIND_PRESENT, tests::{HEAP, turned_on}};
                let _on = turned_on();
                write_u64(rt.at.window_b, HEAP);
                rt.run_table_slot_raw_buffer(table as u64, slot_desc as u64, 0x1_0000_1230, tls);
                assert_eq!(take_log(), vec![format!("copy_desc:{dev:#x}:n=1:to={:#x}:from={scratch:#x}:k=0", table_mem + 5 * 32)]);
                let at = HEAP + 0x1230;
                let words = std::array::from_fn(|word| read_u32(scratch + 4 * word));
                assert_eq!(words, [DYN_SLOT_TAG, KIND_PRESENT, 0, 0x1230, 0x7fc, 0x7fc, at as u32, (at >> 32) as u32]);
                write_u64(scratch, 0x1111);
                write_u64(scratch + 24, 0x4444);
            }

            // Mode 2: device+0x18 == 0 -> inline 32-byte copy (and address outside Window A stays unchanged)
            write_u8(dev + 0x18, 0);
            rt.run_table_slot_raw_buffer(table as u64, slot_desc as u64, 0x3_0000_5678, tls);
            let logs = take_log();
            assert_eq!(logs, vec![format!("placed_srv:{dev:#x}:w=0x7fc:va=0x300005678:h={scratch:#x}")]);
            assert_eq!(read_u64(table_mem + 5 * 32), 0x1111);
            assert_eq!(read_u64(table_mem + 5 * 32 + 24), 0x4444);
        }
    }

    #[test]
    fn buffer_new_rw_handles_success_uav_and_failure_cleanup() {
        let (rt, _) = test_runtime();
        let buf = aligned_block(0x80);
        let view = aligned_block(0x40);
        unsafe { write_u64(buf + 0x28, view as u64) };
        MOCK_U64.with(|v| *v.borrow_mut() = buf as u64);
        MOCK_OK.with(|v| *v.borrow_mut() = 1);
        take_log();
        let res = unsafe { rt.run_buffer_new_rw(16, 4, 28, 0x5555, 0x08, 1, 2, 3, 0x9999) };
        assert_eq!(res, buf as u64);
        unsafe {
            assert_eq!(read_u64(view + 0x08), buf as u64);
            assert_eq!(read_u8(view + 0x10), 0x14);
            assert_eq!(read_u32(view + 0x12), u32::MAX);
            assert_eq!(read_u16(view + 0x16), u16::MAX);
        }
        assert_eq!(take_log(), vec![
            "buf_rel:0x9999",
            "buf_alloc:0x88",
            "buf_init:16:4:28:0x88:1:2:3",
            &format!("buf_create:{buf:#x}:0x5555"),
            &format!("buf_uav:{view:#x}:{buf:#x}:0:16:0"),
        ]);

        // Zero-size buffer sets first=u32::MAX, count=1 when stride != 0.
        assert_eq!(buffer_new_rw_uav_desc(0, 4), [u32::MAX, 1, 0]);
        assert_eq!(buffer_new_rw_uav_desc(0, 0), [u32::MAX, u32::MAX, 0]);

        // Failure path frees allocated object and returns 0.
        MOCK_OK.with(|v| *v.borrow_mut() = 0);
        let fail = unsafe { rt.run_buffer_new_rw(16, 4, 0, 0, 0x08, 0, 0, 0, 0) };
        assert_eq!(fail, 0);
        assert!(take_log().contains(&format!("buf_free:{buf:#x}")));
    }

    #[test]
    fn transient_vb_alloc_bind_covers_slow_and_fast_paths() {
        let (rt, _) = test_runtime();
        let ctx = aligned_block(0x13000);
        let out_base = aligned_block(0x10);
        unsafe {
            write_u64(rt.at.ring_base, 0x1000_0000);
            write_u64(rt.at.ring_seg2_base, 0x8000_0000);
            write_u16(ctx + ctx_field::TRANSIENT_VB_STRIDE_WORD, 0xa000);
        }
        MOCK_U64.with(|v| *v.borrow_mut() = 0x1000_2000);
        take_log();
        // Slow path: 10 * 16 = 160 <= 0xfff => allocates 0x1000 / 16 = 256 elems (4096 B).
        let p1 = unsafe { rt.run_transient_vb_alloc_bind(ctx as u64, 10, 16, out_base as u64) };
        assert_eq!(p1, 0x1000_2000);
        assert_eq!(take_log(), vec!["ring_alloc_vb:4096"]);
        unsafe {
            assert_eq!(read_u32(out_base), 0);
            assert_eq!(read_u32(ctx + ctx_field::TRANSIENT_VB_CAP), 256);
            assert_eq!(read_u16(ctx + ctx_field::TRANSIENT_VB_STRIDE_WORD), 0xa010);
            assert_eq!(read_u64(ctx + ctx_field::TRANSIENT_VB_GPU_VA), 0x8000_2000);
            assert_eq!(read_u32(ctx + ctx_field::TRANSIENT_VB_USED), 10);
            assert_eq!(read_u64(ctx + ctx_field::VB_SLOT0), (ctx + ctx_field::TRANSIENT_VB) as u64);
            assert_eq!(read_u8(ctx + ctx_field::DIRTY_BYTE), 0x20);
            write_u8(ctx + ctx_field::DIRTY_BYTE, 0);
        }
        // Fast path: 20 more elems with same stride 16 fits inside 256.
        let p2 = unsafe { rt.run_transient_vb_alloc_bind(ctx as u64, 20, 16, out_base as u64) };
        assert_eq!(p2, 0x1000_2000 + 160);
        assert!(take_log().is_empty());
        unsafe {
            assert_eq!(read_u32(out_base), 10);
            assert_eq!(read_u32(ctx + ctx_field::TRANSIENT_VB_USED), 30);
            assert_eq!(read_u8(ctx + ctx_field::DIRTY_BYTE), 0);
        }
        // Overflow triggers slow path + release of old page.
        MOCK_U64.with(|v| *v.borrow_mut() = 0x1000_6000);
        let p3 = unsafe { rt.run_transient_vb_alloc_bind(ctx as u64, 300, 16, out_base as u64) };
        assert_eq!(p3, 0x1000_6000);
        assert_eq!(take_log(), vec!["ring_alloc_vb:4800", "ring_rel:0x10002000"]);
    }

    #[test]
    fn view_pool_alloc_slot_pops_lock_free_and_handles_empty() {
        let (rt, _) = test_runtime();
        let wrapper = aligned_block(0x40);
        let pool = aligned_block(0x100);
        let out = aligned_block(0x10);
        unsafe {
            write_u64(wrapper + 0x30, 32);
            write_u64(rt.at.view_pool_wrapper, wrapper as u64);
            write_u64(rt.at.view_pool_base, pool as u64);
            write_u32(pool + 2 * 32, 5);
            write_u32(pool + 5 * 32, u32::MAX);
            write_u64(rt.at.view_pool_head, (7u64 << 32) | 2);

            rt.run_view_pool_alloc_slot(out as u64);
            assert_eq!(read_u64(out), (pool + 2 * 32) as u64);
            assert_eq!(read_u64(rt.at.view_pool_head), (7u64 << 32) | 5);

            rt.run_view_pool_alloc_slot(out as u64);
            assert_eq!(read_u64(out), (pool + 5 * 32) as u64);
            assert_eq!(read_u64(rt.at.view_pool_head), (7u64 << 32) | (u32::MAX as u64));

            rt.run_view_pool_alloc_slot(out as u64);
            assert_eq!(read_u64(out), 0);
        }
    }

    #[test]
    fn lock_wrappers_and_cpu_address_remap_match_retail() {
        let (rt, _) = test_runtime();
        let ring = aligned_block(0x80);
        let lock = aligned_block(0x60);
        let tls = aligned_block(0x1400);
        unsafe {
            write_u8(tls + tls_field::INIT_FLAG, 1);
            write_u32(tls + tls_field::THREAD_FLAGS, 0); // main thread => limit = 6
            write_u32(rt.at.frame_counter_main, 10);
            write_u64(ring + 8, 0xdead_beef); // slot 1
            write_u32(ring + 0x4c, 1); // ebx = 1
            write_u32(ring + 0x54, 0); // ebp = 0 => slot = 1
            write_u32(ring + 0x40 + 4, 17); // stamp=17 (odd), age = 20 - 17 + 1 = 4 < 6 => skip
            take_log();
            assert_eq!(rt.run_ring_lock_read_wrapper(ring as u64, lock as u64, tls), 0);
            assert_eq!(take_log(), vec![format!("ring_prep:{ring:#x}")]);

            // Advance frame to 11 => age = 22 - 17 + 1 = 6 >= 6 => locks!
            write_u32(rt.at.frame_counter_main, 11);
            assert_eq!(rt.run_ring_lock_read_wrapper(ring as u64, lock as u64, tls), 0xabcd_1234);
            assert_eq!(read_u64(lock + 0x30), 0xdead_beef);
            assert_eq!(read_u32(lock + 0x38), 0);
            assert_eq!(read_u8(lock + 0x3c), 1);
            assert_eq!(take_log(), vec![format!("ring_prep:{ring:#x}"), "tex_lock:0xdeadbeef:m=1".into()]);

            // TexCpuAddressOf B -> A remap
            write_u64(rt.at.window_a, 0x1_0000_0000);
            write_u64(rt.at.window_size, 0x1000_0000);
            write_u64(rt.at.window_b, 0x2_0000_0000);
            assert_eq!(rt.run_tex_cpu_address_of(0x2_0000_4321, 0), 0x1_0000_4321);
            assert_eq!(rt.run_tex_cpu_address_of(0x3_0000_4321, 0), 0x3_0000_4321);

            // StagedLockWrapper dirty transition + copy + lock
            let wrap = aligned_block(0x40);
            let src = aligned_block(0x40);
            let ctx = aligned_block(0x13000);
            write_u16(src + 0x12, 2); // pool_idx = 1 < resident(5)
            write_u16(rt.at.pool_resident_count, 5);
            write_u64(wrap, src as u64);
            write_u64(wrap + 8, 0x5555_0000);
            write_u8(wrap + 0x18, 1);
            take_log();
            assert_eq!(rt.run_staged_lock_wrapper(wrap as u64, ctx as u64, lock as u64), 0xabcd_1234);
            assert_eq!(read_u8(wrap + 0x18), 0);
            assert_eq!(read_u8(ctx + ctx_field::RECORDED_FLAG), 1);
            assert_eq!(read_u64(lock + 0x30), 0x5555_0000);
            assert_eq!(take_log(), vec![
                format!("trans:{ctx:#x}:0:{src:#x}:ff:0x118"),
                format!("copy:0x55550000<-{src:#x}:sz=0xffffffffffffffff:sub=0xffffffff"),
                "tex_lock:0x55550000:m=1".into(),
            ]);
        }
    }

    #[test]
    fn context_state_reset_zero_span_respects_sentinels() {
        #[repr(align(64))]
        struct Lines([u8; 384]);
        for enabled in [false, Step5Runtime::has_clzero()] {
            for (start, len) in [(64, 192), (65, 190), (67, 31), (127, 66), (128, 0)] {
                let mut data = Lines([0xcd; 384]);
                unsafe {
                    Step5Runtime::zero_span(data.0.as_mut_ptr().add(start), len, enabled);
                    #[cfg(target_arch = "x86_64")]
                    core::arch::x86_64::_mm_sfence();
                }
                assert!(data.0[..start].iter().all(|&b| b == 0xcd));
                assert!(data.0[start..start + len].iter().all(|&b| b == 0));
                assert!(data.0[start + len..].iter().all(|&b| b == 0xcd));
            }
        }
    }

    #[test]
    fn context_state_reset_clears_all_five_ranges_and_sets_dirty_mask() {
        let ctx = aligned_block(0xe000);
        unsafe {
            std::ptr::write_bytes(ctx as *mut u8, 0xcc, 0xe000);
            Step5Runtime::run_context_state_reset(ctx as u64);
            assert_eq!(read_u64(ctx + ctx_field::PENDING_DIRTY), 0x00ff_ffff_ffff);
            // Bytes before 0x40 (other than 0x20) are untouched.
            assert_eq!(read_u64(ctx), 0xcccc_cccc_cccc_cccc);
            // 0x40..0x7440 all zeroed.
            for off in (ctx_field::CLEAR_START..ctx_field::CLEAR_END).step_by(8) {
                assert_eq!(read_u64(ctx + off), 0, "offset {off:#x}");
            }
            // Byte right after 0x7440 is untouched.
            assert_eq!(read_u64(ctx + ctx_field::CLEAR_END), 0xcccc_cccc_cccc_cccc);
            // Both 32-byte root SRV blocks zeroed, neighbours untouched.
            for off in (0..32).step_by(8) {
                assert_eq!(read_u64(ctx + ctx_field::ROOT_SRV_GFX + off), 0);
                assert_eq!(read_u64(ctx + ctx_field::ROOT_SRV_CMP + off), 0);
            }
            assert_eq!(read_u64(ctx + ctx_field::ROOT_SRV_GFX + 32), 0xcccc_cccc_cccc_cccc);
            assert_eq!(read_u64(ctx + ctx_field::ROOT_SRV_CMP + 32), 0xcccc_cccc_cccc_cccc);
        }
    }

    #[test]
    fn query_and_fence_list_entries_emit_exact_commands() {
        let (rt, _) = test_runtime();
        let ctx = aligned_block(0x13000);
        let q = aligned_block(0x80);
        let qpool = aligned_block(0x40);
        let cb = aligned_block(0x20000);
        let fence = aligned_block(0x60);
        let fstate = aligned_block(0x10);
        MOCK_U64.with(|v| *v.borrow_mut() = 0x7001);
        MOCK_U64_B.with(|v| *v.borrow_mut() = 0x7002);
        unsafe {
            write_u64(ctx + ctx_field::QUERY_TRACKER_OWNER, 0x4444);
            write_u64(q + query_field::POOL, qpool as u64);
            write_u64(q + query_field::HEAP_OR_TS_ADDR, 0x8800);
            write_u64(q + query_field::RESOLVE_DST, 0x9900);
            write_u32(q + query_field::D3D_QUERY_TYPE, 3);
            write_u32(qpool + 0x30, 12);

            // BeginQuery (non-timestamp opens list & calls 0xe0; timestamp is no-op).
            take_log();
            write_u8(q + query_field::KIND_BYTE, 1);
            rt.run_gfx_begin_query(ctx as u64, q as u64, 5);
            write_u8(q + query_field::KIND_BYTE, 2);
            rt.run_gfx_begin_query(ctx as u64, q as u64, 5);
            assert_eq!(take_log(), vec!["open_gfx", "begin_query:0x7001:h=0x8800:k=3:i=15"]);

            // EndQuery: timestamp -> write64 + end_ts; non-timestamp -> end_query + end_occ.
            rt.run_gfx_end_query(ctx as u64, q as u64, 4);
            write_u8(q + query_field::KIND_BYTE, 1);
            rt.run_gfx_end_query(ctx as u64, q as u64, 4);
            assert_eq!(take_log(), vec![
                "w64:0x7001:a=0x8820:v=0x0:f=0x0:e=1",
                "end_ts:0x4444:4",
                "end_query:0x7001:h=0x8800:k=3:i=24",
                "end_occ:0x4444:4",
            ]);

            // ResolveQueryData: pooled single resolve + unpooled multi-run scan.
            rt.run_gfx_resolve_query_data(ctx as u64, q as u64);
            let flags = [1u8, 1, 0, 0, 1, 1, 1, 0, 1]; // runs: (0,2), (4,3); trailing non-zero omitted by retail loop!
            write_u64(q + query_field::POOL, 0);
            write_u32(q + query_field::COUNT, flags.len() as u32);
            write_u64(q + query_field::ACTIVE_FLAGS, flags.as_ptr() as u64);
            rt.run_gfx_resolve_query_data(ctx as u64, q as u64);
            assert_eq!(take_log(), vec![
                "resolve:0x7001:h=0x8800:k=3:s=0:n=12:d=0x9900:o=0",
                "resolve:0x7001:h=0x8800:k=3:s=0:n=2:d=0x9900:o=0",
                "resolve:0x7001:h=0x8800:k=3:s=4:n=3:d=0x9900:o=32",
            ]);

            // WaitValue64 (gfx=1, cmp=0), WriteValue32 (gfx & cmp alloc), WriteFence64 (gfx & cmp).
            write_u64(cb + cmdbuf_field::LIST, 0);
            rt.run_wait_value64(cb as u64, 0xaa00, 0xbb, true);
            write_u64(cb + cmdbuf_field::LIST, 0);
            rt.run_wait_value64(cb as u64, 0xaa08, 0xcc, false);
            write_u32(cb + cmdbuf_field::MARKER_SLOT, 3);
            rt.run_gfx_write_value32(cb as u64, 0x1234);
            write_u32(cb + cmdbuf_field::MARKER_SLOT, u32::MAX);
            MOCK_U32.with(|v| *v.borrow_mut() = 7);
            rt.run_cmp_write_value32(cb as u64, 0x5678);
            assert_eq!(read_u32(cb + cmdbuf_field::MARKER_SLOT), 7);
            write_u64(fence + 0x50, 0xdd00);
            write_u32(rt.at.fence_value, 0x42);
            write_u64(cb + cmdbuf_field::FENCE_SLOT, fstate as u64);
            write_u8(fstate + 1, 0);
            rt.run_write_fence64(cb as u64, fence as u64, true);
            assert_eq!(read_u8(fstate + 1), 1);
            write_u8(fstate + 1, 0);
            rt.run_write_fence64(cb as u64, fence as u64, false);
            assert_eq!(read_u8(fstate + 1), 1);
            assert_eq!(take_log(), vec![
                "open_gfx",
                "wait64:0x7001:a=0xaa00:op=7:v=0xbb:f=1",
                "open_cmp",
                "wait64:0x7002:a=0xaa08:op=7:v=0xcc:f=0",
                "w32:0x7002:a=0x9000000c:v=0x1234:f=0:e=0",
                "w32:0x7002:a=0x9000001c:v=0x5678:f=0:e=0",
                "flush_gfx",
                "w64:0x7002:a=0xdd00:v=0x42:f=0x800:e=0",
                "flush_cmp",
                "w64:0x7002:a=0xdd00:v=0x42:f=0x800:e=0",
            ]);
        }
    }

    #[test]
    fn root_srv_100_and_aligned_slot_count_match_retail() {
        let (rt, _) = test_runtime();
        let ctx = aligned_block(0x48000);
        unsafe {
            write_u32(rt.at.ring_base, 0x1000_0000);
            write_u64(rt.at.ring_seg2_base, 0x9000_0000);
        }
        MOCK_U64.with(|v| *v.borrow_mut() = 0x1000_0500);
        take_log();
        let ptr = unsafe { rt.run_gfx_alloc_bind_root_srv_100(ctx as u64) };
        assert_eq!(ptr, 0x1000_0500);
        assert_eq!(unsafe { read_u64(ctx + ctx_field::ROOT_SRV_RING_PTR) }, 0x1000_0500);
        assert_eq!(take_log(), vec!["ring_take:100:16", "set_root_srv:0x90000500:100"]);

        // DescTableAlignedSlotCount: stride=32 => align=4; layout1 count=5 -> 8, layout2 count=4 -> 4; doubled = 24.
        let l1 = aligned_block(0x10);
        let l2 = aligned_block(0x10);
        let ids = aligned_block(0x3e * 4);
        unsafe {
            write_u32(rt.at.desc_stride, 32);
            write_u16(l1 + 8, 5);
            write_u16(l2 + 8, 4);
            write_u32(ids, 1);
            write_u32(ids + 4, 2);
        }
        MOCK_LAYOUTS.with(|m| *m.borrow_mut() = vec![(1, l1), (2, l2)]);
        assert_eq!(unsafe { rt.run_desc_table_aligned_slot_count(ids as u64) }, 24);
    }

    #[test]
    fn step5_targets_are_unique_sorted_and_tls_classified() {
        assert_eq!(NATIVE_TARGETS.len(), 19);
        let mut seen = std::collections::BTreeSet::new();
        for t in &NATIVE_TARGETS {
            assert!(seen.insert(t.baked.rva), "duplicate rva {:#x}", t.baked.rva);
            assert!(native_entry(t.baked.rva).is_some());
            assert!(t.verify_len >= 5 && t.verify_len <= 24);
            let tls_indep = is_tls_independent_rva(t.baked.rva);
            assert_eq!(tls_indep, !t.kind.needs_title_tls());
            assert_eq!(crate::target_tls_ready(t.baked.rva, None), tls_indep);
            assert!(crate::target_tls_ready(t.baked.rva, Some(7)));
        }
        assert!(!is_tls_independent_rva(title_rva::TABLE_SLOT_RAW_BUFFER));
        assert!(!is_tls_independent_rva(title_rva::RING_LOCK_READ_WRAPPER));
        assert!(is_tls_independent_rva(title_rva::BUFFER_NEW_RW));
    }

    struct ManifestEntry {
        rva: usize,
        prologue: String,
        export: String,
    }

    fn manifest_entries() -> Vec<ManifestEntry> {
        let text = include_str!("../testdata/sga_step1_to_step5_detours.json");
        let field = |chunk: &str, key: &str| -> String {
            let tag = format!("\"{key}\": \"");
            let at = chunk.find(&tag).unwrap_or_else(|| panic!("manifest entry without {key}")) + tag.len();
            chunk[at..at + chunk[at..].find('"').unwrap()].to_owned()
        };
        text.split('{')
            .skip(1)
            .map(|chunk| ManifestEntry {
                rva: usize::from_str_radix(field(chunk, "rva").trim_start_matches("0x"), 16).unwrap(),
                prologue: field(chunk, "expected_prologue_hex"),
                export: field(chunk, "hal_export_name"),
            })
            .collect()
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn step_1_to_5_targets() -> Vec<(&'static str, &'static crate::sga_record::Baked)> {
        let mut all: Vec<(&'static str, &'static crate::sga_record::Baked)> = Vec::new();
        all.extend(crate::sga_record::STEP1_TARGETS.iter().map(|t| ("step1", &t.baked)));
        all.extend(crate::sga_record::STEP2_TARGETS.iter().map(|t| ("step2", &t.baked)));
        all.extend(crate::sga_step3::NATIVE_TARGETS.iter().map(|t| ("step3", &t.baked)));
        all.extend(crate::sga_step4::NATIVE_TARGETS.iter().map(|t| ("step4", &t.baked)));
        all.extend(crate::sga_step4b::NATIVE_TARGETS.iter().map(|t| ("step4b", &t.baked)));
        all.extend(step5_targets());
        all
    }

    fn step5_targets() -> Vec<(&'static str, &'static crate::sga_record::Baked)> {
        let mut all: Vec<(&'static str, &'static crate::sga_record::Baked)> = Vec::new();
        all.extend(NATIVE_TARGETS.iter().map(|t| ("step5_b1", &t.baked)));
        all.extend(crate::sga_step5_b2::NATIVE_TARGETS.iter().map(|t| ("step5_b2", &t.baked)));
        all.extend(crate::sga_step5_b3::NATIVE_TARGETS.iter().map(|t| ("step5_b3", &t.baked)));
        all.extend(crate::sga_step5_b4::NATIVE_TARGETS.iter().map(|t| ("step5_b4", &t.baked)));
        all.extend(crate::sga_step5_b5::NATIVE_TARGETS.iter().map(|t| ("step5_b5", &t.baked)));
        all.extend(crate::sga_step5_b6::NATIVE_TARGETS.iter().map(|t| ("step5_b6", &t.baked)));
        all
    }

    #[test]
    fn the_manifest_lists_exactly_every_step_1_to_5_detour_with_its_prologue_and_export() {
        let manifest = manifest_entries();
        let targets = step_1_to_5_targets();
        assert_eq!(step5_targets().len(), 92);
        assert_eq!(targets.len(), 166);
        assert_eq!(manifest.len(), targets.len());
        let by_rva: std::collections::BTreeMap<usize, &ManifestEntry> = manifest.iter().map(|e| (e.rva, e)).collect();
        assert_eq!(by_rva.len(), manifest.len(), "manifest lists an rva twice");
        for (step, baked) in &targets {
            let entry = by_rva.get(&baked.rva).unwrap_or_else(|| panic!("{step} {:#x} missing from manifest", baked.rva));
            assert_eq!(entry.prologue, hex(&baked.prologue), "{step} {:#x} prologue", baked.rva);
            assert_eq!(entry.export, baked.export, "{step} {:#x} export", baked.rva);
        }
    }

    #[test]
    fn no_step_1_to_5_target_shares_an_rva_or_a_24_byte_verify_window_with_another() {
        let mut rvas: Vec<(usize, &str)> = step_1_to_5_targets().iter().map(|(step, b)| (b.rva, *step)).collect();
        rvas.sort_unstable();
        for pair in rvas.windows(2) {
            let ((a, step_a), (b, step_b)) = (pair[0], pair[1]);
            assert!(b >= a + 24, "{step_a} {a:#x} and {step_b} {b:#x} overlap");
        }
    }

    #[test]
    fn no_step_5_native_target_is_on_a_host_skip_list() {
        let skipped: std::collections::BTreeSet<usize> = crate::sga_step5_b3::SKIPPED_HOST_OWNED
            .iter()
            .map(|s| s.rva)
            .chain(crate::sga_step5_b4::deferred().iter().map(|d| d.rva))
            .chain(crate::sga_step5_b5::deferred().iter().map(|d| d.rva))
            .chain(crate::sga_step5_b6::host_skipped().iter().map(|d| d.rva))
            .chain(crate::sga_step5_b6::deferred().iter().map(|d| d.rva))
            .collect();
        assert!(!skipped.is_empty());
        for (step, baked) in step5_targets() {
            assert!(!skipped.contains(&baked.rva), "{step} {:#x} is native and host-skipped", baked.rva);
        }
    }

    #[test]
    fn sum_reports_adds_every_batch_field() {
        let batch = |n: usize| Report {
            mode: SgaStep4Mode::Check,
            verified: n,
            mismatched: n + 1,
            deferred_verified: n + 2,
            deferred_mismatched: n + 3,
            installed: n + 4,
            refused: n + 5,
        };
        let sum = sum_reports(SgaStep4Mode::Native, &[batch(0), batch(10), batch(100)]);
        assert_eq!(
            sum,
            Report {
                mode: SgaStep4Mode::Native,
                verified: 110,
                mismatched: 113,
                deferred_verified: 116,
                deferred_mismatched: 119,
                installed: 122,
                refused: 125,
            }
        );
    }

    #[cfg(windows)]
    #[test]
    fn apply_all_off_touches_nothing_and_native_reaches_all_six_batches() {
        let _scratch = SCRATCH_GLOBALS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let image = vec![0xccu8; 0x1000];
        let base = image.as_ptr() as usize;
        let off = unsafe { apply_all(SgaStep4Mode::Off, base, image.len(), None) };
        assert_eq!(off, Report { mode: SgaStep4Mode::Off, ..Report::default() });
        assert!(image.iter().all(|&b| b == 0xcc));

        let native = unsafe { apply_all(SgaStep4Mode::Native, base, image.len(), None) };
        set_live_scratch_handles(0, 0);
        assert_eq!((native.verified, native.mismatched, native.installed), (0, 92, 0));
        assert!(image.iter().all(|&b| b == 0xcc));
    }

    #[test]
    fn resolve_query_runs_matches_retail_edge_cases() {
        assert_eq!(resolve_query_runs(&[]), vec![]);
        assert_eq!(resolve_query_runs(&[0, 0, 0]), vec![]);
        assert_eq!(resolve_query_runs(&[1, 1, 1]), vec![]); // retail loop checks flags[i]==0 to emit!
        assert_eq!(resolve_query_runs(&[1, 1, 0]), vec![(0, 2)]);
        assert_eq!(resolve_query_runs(&[0, 1, 0, 1, 1, 0]), vec![(1, 1), (3, 2)]);
    }

    #[test]
    fn verify_state_catches_drift_and_accepts_exact_match() {
        let (rt, _) = test_runtime();
        let mem = unsafe { ProcessMemory::new() };
        let ctx = aligned_block(0xe000);
        unsafe { Step5Runtime::run_context_state_reset(ctx as u64) };
        assert_eq!(
            verify_state(&mem, &rt.at, Step5Kind::ContextStateReset, &[ctx as u64], &Before::default(), 0),
            StateCheck::Matched
        );
        unsafe { write_u64(ctx + ctx_field::CLEAR_START + 64, 1) };
        assert!(matches!(
            verify_state(&mem, &rt.at, Step5Kind::ContextStateReset, &[ctx as u64], &Before::default(), 0),
            StateCheck::Mismatched(_)
        ));
    }

    #[cfg(windows)]
    fn with_function_table(code: &[u8]) -> Vec<u8> {
        let pdata_rva = (code.len() + 0xfff) & !0xfff;
        let mut entries = Vec::new();
        for t in &NATIVE_TARGETS {
            if t.fallback_len.is_some() {
                continue;
            }
            entries.push((t.baked.rva as u32, (t.baked.rva + 24) as u32));
        }
        for t in &super::super::sga_step5_b2::NATIVE_TARGETS {
            entries.push((t.baked.rva as u32, (t.baked.rva + 24) as u32));
        }
        entries.sort_by_key(|&(start, _)| start);
        let pdata_size = entries.len() * 12;
        let mut img = vec![0u8; pdata_rva + pdata_size];
        img[..code.len()].copy_from_slice(code);
        img[0..2].copy_from_slice(b"MZ");
        img[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        let pe = 0x80usize;
        img[pe..pe + 4].copy_from_slice(b"PE\0\0");
        img[pe + 6..pe + 8].copy_from_slice(&0u16.to_le_bytes());
        img[pe + 20..pe + 22].copy_from_slice(&0xf0u16.to_le_bytes());
        let opt = pe + 24;
        img[opt..opt + 2].copy_from_slice(&0x20bu16.to_le_bytes());
        img[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
        // Exception directory (index 3)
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
    fn apply_wraps_all_19_in_check_mode_and_respects_off_mismatch_and_tls_gate() {
        use SgaStep4Mode::{Check, Native, Off};

        let b2_targets = &super::super::sga_step5_b2::NATIVE_TARGETS;
        let count = NATIVE_TARGETS.len() + b2_targets.len();
        assert_eq!(count, 42);
        let tls_indep_count = NATIVE_TARGETS.iter().filter(|t| !t.kind.needs_title_tls()).count()
            + b2_targets.iter().filter(|t| t.kind.tls_independent()).count();
        assert_eq!(tls_indep_count, 39);

        let end = NATIVE_TARGETS
            .iter()
            .map(|t| t.baked.rva + t.fallback_len.unwrap_or(24))
            .chain(b2_targets.iter().map(|t| t.baked.rva + 24))
            .max()
            .unwrap();
        let mut pristine = vec![0u8; end + 64];
        for t in &NATIVE_TARGETS {
            pristine[t.baked.rva..t.baked.rva + 24].copy_from_slice(&t.baked.prologue);
        }
        for t in b2_targets {
            pristine[t.baked.rva..t.baked.rva + 24].copy_from_slice(&t.baked.prologue);
        }
        // Simulate larp_loader rewriting `mov rdx, gs:[0x58]` at 0x4e31bb0+21 into a TLS thunk call!
        pristine[title_rva::TABLE_SLOT_RAW_BUFFER + 21] = 0xe8;
        pristine[title_rva::TABLE_SLOT_RAW_BUFFER + 22] = 0x11;
        pristine[title_rva::TABLE_SLOT_RAW_BUFFER + 23] = 0x22;

        let mut image = pristine.clone();
        let (base, size) = (image.as_mut_ptr() as usize, image.len());
        let run = |mode, bridge| unsafe { apply(mode, base, size, bridge) };
        let bridge = Some(MOCK_BRIDGE);
        let checked = Report { verified: count, ..Report::default() };

        assert_eq!(run(Off, bridge), Report { mode: Off, ..Report::default() });
        // Raw buffer (no PE header / .pdata) refuses all 19 in Check mode.
        assert_eq!(run(Check, bridge), Report { mode: Check, refused: count, ..checked });
        assert_eq!(run(Native, None), Report { mode: Native, ..checked });
        assert!(image == pristine);

        // Synthetic PE with .pdata for the 18 framed functions and NO .pdata for frameless leaf 0x4e8aa10.
        let mut tabled = with_function_table(&pristine);
        let wrapped = unsafe { apply(Check, tabled.as_mut_ptr() as usize, tabled.len(), bridge) };
        assert_eq!(wrapped, Report { mode: Check, installed: count, ..checked });
        for t in &NATIVE_TARGETS {
            assert_eq!(tabled[t.baked.rva], 0xe9, "entry {:#x} should be wrapped", t.baked.rva);
        }
        for t in b2_targets {
            assert_eq!(tabled[t.baked.rva], 0xe9, "b2 entry {:#x} should be wrapped", t.baked.rva);
        }

        // Single-byte mismatch fails closed across all 19 entries.
        image[title_rva::GFX_BEGIN_QUERY + 7] ^= 0xff;
        assert_eq!(run(Native, bridge), Report { mode: Native, verified: count - 1, mismatched: 1, ..Report::default() });
        image[title_rva::GFX_BEGIN_QUERY + 7] ^= 0xff;
        assert!(image == pristine);

        // Native mode under Wine unit tests has title_tls_index()==None => installs all 17 TLS-independent
        // entries and refuses the 2 TLS-dependent entries (0x4e31bb0, 0x524dab0).
        let native_rep = run(Native, bridge);
        assert_eq!(native_rep, Report { mode: Native, installed: tls_indep_count, refused: count - tls_indep_count, ..checked });
        for t in &NATIVE_TARGETS {
            if t.kind.needs_title_tls() {
                assert_eq!(image[t.baked.rva..t.baked.rva + 24], pristine[t.baked.rva..t.baked.rva + 24]);
            } else {
                assert_eq!(image[t.baked.rva], 0xe9);
            }
        }
        for t in b2_targets {
            if !t.kind.tls_independent() {
                assert_eq!(image[t.baked.rva..t.baked.rva + 24], pristine[t.baked.rva..t.baked.rva + 24]);
            } else {
                assert_eq!(image[t.baked.rva], 0xe9);
            }
        }
    }
}
