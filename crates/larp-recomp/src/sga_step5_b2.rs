use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};

use super::runtime_cell::RuntimeCell;
use super::sga_device_tap::{DeviceCall, device_slot};
use super::sga_record::{Baked, Drift, Memory, Named, scalars};
use super::sga_step3::breakpoint;
use super::sga_step5::StateCheck;
use super::sync::try_critical_section_lock;

pub mod material_create;
mod material_runs;

pub(crate) use material_runs::PackedCursor;
use material_runs::{MaterialUse, Reservation, reserve_run, starts_a_constant_view};

pub type GetResourceAllocationInfoFn =
    unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, *const c_void) -> *mut c_void;
pub type DeviceConsole190Fn =
    unsafe extern "system" fn(*mut c_void, *const c_void, u32, *const c_void) -> i32;
pub type SetFrameIntervalXFn =
    unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32) -> i32;
pub type ScheduleFrameEventXFn =
    unsafe extern "system" fn(*mut c_void, u32, u32, *const c_void, u32) -> i32;
pub type GetFrameStatisticsXFn =
    unsafe extern "system" fn(*mut c_void, u64, u32, *mut u32, *mut c_void) -> i32;
pub type QueueTimestampFrequencyFn = unsafe extern "system" fn(*mut c_void, *mut u64) -> i32;
pub type PipelineSyncWaitU32Fn = unsafe extern "system" fn(*mut c_void, u32);

pub mod title_rva {
    pub const SLAB_BITMAP_ALLOC: usize = 0x00f_9f00;
    pub const VIEW_TABLE_REBUILD_RETURN: usize = 0x249_a8fc;
    pub const VIEW_TABLE_SET_RETURN: usize = 0x4f6_6a6a;
    pub const TEX_ALLOC_INFO: usize = 0x034_3e80;
    pub const TEX_CREATE_OR_REUSE: usize = 0x034_beb0;
    pub const XMEM_UNMAP_SCATTER_BATCH: usize = 0x0b1_8dc0;
    pub const HEAP0_FREE: usize = 0x0bf_ae70;
    pub const BUILD_TEX_RES_DESC1: usize = 0x0c4_b030;
    pub const XG_COPY_SUBRESOURCES: usize = 0x16f_7100;
    pub const GFX_CTX_BEGIN_FRAME: usize = 0x1b4_d9f0;
    pub const XMEM_TRIM_WORKING_SET: usize = 0x221_5fd0;
    pub const XMEM_RESERVE_GPU_2M: usize = 0x221_6390;
    pub const XMEM_MAP_PAGED_POOL_SLOT: usize = 0x221_6940;
    pub const HEAP2_ALLOC: usize = 0x221_ad20;
    pub const HEAP2_FREE: usize = 0x247_2ef0;
    pub const LOW4G_UNMAP_REGIONS: usize = 0x247_3090;
    pub const DEVICE_OOM_DUMP: usize = 0x247_4500;
    pub const HEAP0_ALLOC: usize = 0x247_46d0;
    pub const FRAME_INTERVAL_CONFIGURE: usize = 0x247_ab10;
    pub const CREATE_EMPTY_ROOT_SIG: usize = 0x247_fc40;
    pub const FRAME_STATISTICS_POLL: usize = 0x248_26a0;
    pub const FRAME_BEGIN_FREQ_AND_MARKERS: usize = 0x248_4180;
    pub const BUILD_TEX_RES_DESC: usize = 0x4ec_c940;
    pub const RT_PREBUILD_INFO: usize = 0x4ee_2a00;
    pub const DEFERRED_FREE_ENQUEUE: usize = 0x4fb_0200;

    pub const LOCK_MUTEX: usize = 0x000_4b40;
    pub const HEAP_FREE: usize = 0x009_3420;
    pub const TEX_INIT_OBJ: usize = 0x010_88a0;
    pub const TEX_CONFIGURE: usize = 0x016_4db0;
    pub const TEX_ALLOC_STATE_TRACK: usize = 0x048_d790;
    pub const FRAME_NOTIFY: usize = 0x0a1_c290;
    pub const OOM_PREP: usize = 0x0b5_b6b0;
    pub const TEX_SUBRES_OFFSET: usize = 0x0bc_cab0;
    pub const CREATE_ROOT_SIG_CACHED: usize = 0x0fa_09f0;
    pub const XG_ROW_PITCH: usize = 0x16f_7250;
    pub const XG_SLICE_PITCH: usize = 0x16f_7280;
    pub const TEX_CREATE_D3D_RES: usize = 0x193_de10;
    pub const GFX_CMDBUF_RESET: usize = 0x1c7_44f0;
    pub const FRAME_MARKERS_FLUSH: usize = 0x1f7_7f70;
    pub const LOW4G_RELEASE_ALLOCATORS: usize = 0x247_31c0;
    pub const OOM_AUX_2474620: usize = 0x247_4620;
    pub const OOM_CB_2474630: usize = 0x247_4630;
    pub const TEX_VALIDATE_DESC: usize = 0x247_8140;
    pub const DISPLAY_INFO_QUERY: usize = 0x248_1ca0;
    pub const FRAME_INTERVAL_SET_STATE: usize = 0x248_1e80;
    pub const FRAME_STATS_BEGIN_HELPER: usize = 0x248_4470;
    pub const FRAME_STATS_END_HELPER: usize = 0x248_44d0;
    pub const FREE_OBJ: usize = 0x4d9_c130;
    pub const ALLOC_ALIGNED: usize = 0x4d9_c140;
    pub const UNLOCK_MUTEX: usize = 0x4d9_dab0;
    pub const FMT_BPP: usize = 0x4d9_f3c0;
    pub const CTX_BEGIN_MARKER: usize = 0x4e8_a350;
    pub const CHECK_HR: usize = 0x4e9_b660;
    pub const CTX_WRITE_FRAME_MARKER: usize = 0x4ed_4660;
    pub const HEAP_ALLOC: usize = 0x4fa_c3c0;
    pub const LOW4G_FINI: usize = 0x4fa_fd60;
    pub const TRANSIENT_VB_RESET: usize = 0x4fa_fda0;
    pub const TEX_VIEW_RELEASE: usize = 0x4fa_fef0;
    pub const DEFERRED_FREE_IMMEDIATE: usize = 0x4fb_0330;
    pub const TEX_RELEASE: usize = 0x4fb_0460;
    pub const GET_HEAP_ALLOCATOR: usize = 0x4fc_99c0;
    pub const TEX_SET_NAME: usize = 0x501_f330;
    pub const TEX_ALLOC_OBJ: usize = 0x501_f390;
    pub const TEX_WRITE_SRV: usize = 0x501_f530;
    pub const TEX_VIEW_PARAMS_CLAMP: usize = 0x54d_bda0;
    pub const SCRATCH_FLIP_NOTIFY: usize = 0x55a_cd00;
    pub const GFX_CTX_RESET_STATE: usize = 0x583_6440;
    pub const XMEM_VIRTUAL_ALLOC: usize = 0x5f3_fcc0;
    pub const XMEM_MAP_PHYSICAL_PAGES: usize = 0x5f3_fce0;
    pub const XMEM_QUERY_MEM_INFO: usize = 0x5f3_fcf0;
    pub const XMEM_TRIM_PREP: usize = 0x5f3_fd00;
    pub const XMEM_FREE_PHYSICAL_PAGES: usize = 0x5f3_fd10;
    pub const XMEM_MAP_SCATTER: usize = 0x5f3_fd20;
    pub const XMEM_RELEASE_MEM: usize = 0x5f3_fd70;
    pub const XMEM_ALLOC: usize = 0x5f3_fd90;
    pub const XMEM_FREE: usize = 0x5f3_fda0;
    pub const D3D12_SERIALIZE_ROOT_SIG: usize = 0x5f3_fdb0;
    pub const XG_CREATE_TEX_COMPUTER: usize = 0x5f3_ff40;
    pub const XG_COMPUTE_TILE_MODE: usize = 0x5f3_ff50;
    pub const MEMCPY: usize = 0x5f4_0560;
    pub const MEMMOVE: usize = 0x5f4_0570;

    pub const IAT_OOM_HANDLER_FN: usize = 0x679_39c8;
    pub const IAT_VIRTUAL_FREE: usize = 0x679_3a70;
    pub const IAT_RT_PREBUILD: usize = 0x679_3f98;

    pub const FRAME_ID_RING: usize = 0x689_19e0;
    pub const FRAME_CURRENT_ID: usize = 0x6ce_e308;
    pub const PAGED_POOL_MUTEX: usize = 0x71b_63b8;
    pub const PAGED_POOL_FREE_CNT: usize = 0x71b_63d8;
    pub const PAGED_POOL_TOTAL_CNT: usize = 0x71b_63e0;
    pub const PAGED_POOL_PHYS_ARR: usize = 0x71b_63e8;
    pub const PAGED_POOL_BEGIN: usize = 0x71b_63f0;
    pub const PAGED_POOL_END: usize = 0x71b_63f8;
    pub const PAGED_POOL_NEXT_ARR: usize = 0x71b_6400;
    pub const PAGED_POOL_HEAD: usize = 0x71b_6408;
    pub const PAGED_POOL_PEAK_USED: usize = 0x71b_6410;
    pub const WORKING_SET_MUTEX: usize = 0x71b_fa10;
    pub const SCATTER_UNMAP_COUNT: usize = 0x71b_fef8;
    pub const SCATTER_UNMAP_ARRAY: usize = 0x71b_ff00;
    pub const GFX_FRAME_MARKER: usize = 0x75a_4828;
    pub const FRAME_SLOTS: usize = 0x75d_e4b0;
    pub const OOM_SYNC_OBJ: usize = 0x75d_f048;
    pub const RT_DEVICE_CTX: usize = 0x75d_f0a8;
    pub const LOW4G_ALLOCATOR_OBJ: usize = 0x75d_f0e8;
    pub const RING_SEG1_BASE: usize = 0x75d_f108;
    pub const RING_SEG2_BASE: usize = 0x75d_f138;
    pub const LOW4G_REGION2_BASE: usize = 0x75d_f140;
    pub const LOW4G_REGION1_BASE: usize = 0x75d_f148;
    pub const LOW4G_REGION0_BASE: usize = 0x75d_f150;
    pub const LOW4G_REGION2_SIZE: usize = 0x75d_f168;
    pub const LOW4G_REGION1_SIZE: usize = 0x75d_f170;
    pub const LOW4G_REGION0_SIZE: usize = 0x75d_f178;
    pub const LOW4G_PHYS_PAGES: usize = 0x75d_f180;
    pub const LOW4G_REGION3_BASE: usize = 0x75d_f188;
    pub const LOW4G_REGION3_SIZE: usize = 0x75d_f190;
    pub const FRAME_TOKEN_RING: usize = 0x75d_f270;
    pub const FRAME_TOKEN_RING_IDX: usize = 0x75d_f290;
    pub const FRAME_INTERVAL_CFG: usize = 0x75e_0e90;
    pub const FRAME_PACING_ENABLED: usize = 0x75e_0e93;
    pub const SCRATCH_CUR_PTR: usize = 0x75e_6ef0;
    pub const SCRATCH_OWNER: usize = 0x75e_7088;
    pub const OOM_FLAG: usize = 0x75e_7620;
    pub const SCRATCH_SLOT_BUF: usize = 0x75e_7640;
    pub const OOM_MUTEX: usize = 0x75e_77d8;
    pub const OOM_DUMP_BUF: usize = 0x75e_7a00;
    pub const OOM_DUMP_ATTR: usize = 0x75e_7a08;
    pub const SLAB_BASE: usize = 0x760_e158;
    pub const SLAB_CURSOR: usize = 0x760_e168;
    pub const SLAB_BITMAP_PTR: usize = 0x760_e170;
    pub const SLAB_BITMAP_WORDS: usize = 0x760_e178;
    pub const SLAB_TOTAL_BITS: usize = 0x760_e17c;
    pub const DEFERRED_FREE_MUTEX: usize = 0x760_e180;
    pub const DEFERRED_FREE_BUCKETS: usize = 0x760_e1a0;
    pub const DEFERRED_FREE_BUCKET_COUNT: usize = 0x760_e1d0;
    pub const DEFERRED_FREE_RING_HEAD: usize = 0x760_e1d8;
    pub const DISPLAY_MODE_ROW: usize = 0x760_e660;
    pub const DEVICE: usize = 0x875_9d00;
    pub const GFX_QUEUE: usize = 0x875_9ff8;
    pub const FENCE_VALUE: usize = 0xa94_37ac;
    pub const OOM_DUMP_SRC: usize = 0xa94_3838;
    pub const REFRESH_NUM: usize = 0xa94_38d4;
    pub const REFRESH_DEN: usize = 0xa94_38d8;
    pub const OOM_DUMP_ENABLED: usize = 0xa94_3999;
    pub const GPU_MS_PER_TICK: usize = 0xa94_3a08;
    pub const POOL_RESIDENT_COUNT: usize = 0xa94_3ab8;
}

const SAMPLE_SHIFT_TABLE: [u32; 17] = [1, 2, 3, 4, 0, 0, 1, 1, 2, 0, 1, 2, 3, 1, 2, 3, 4];
const RT_FLAG_TABLE: [u32; 4] = [8, 0, 4, 0];
const FRAME_INTERVAL_TABLE: [[u32; 5]; 2] = [
    [16667, 16667, 33333, 50000, 66667],
    [8333, 8333, 16667, 25000, 33333],
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step5B2Kind {
    SlabBitmapAlloc,
    TexAllocInfo,
    TexCreateOrReuse,
    XmemUnmapScatterBatch,
    Heap0Free,
    BuildTexResDesc1,
    XgCopySubresources,
    GfxCtxBeginFrame,
    XmemTrimWorkingSet,
    XmemReserveGpu2m,
    XmemMapPagedPoolSlot,
    Heap2Alloc,
    Heap2Free,
    Low4gUnmapRegions,
    DeviceOomDump,
    Heap0Alloc,
    FrameIntervalConfigure,
    CreateEmptyRootSig,
    FrameStatisticsPoll,
    FrameBeginFreqAndMarkers,
    BuildTexResDesc,
    RtPrebuildInfo,
    DeferredFreeEnqueue,
}

impl Step5B2Kind {
    pub const fn device_slots(self) -> &'static [usize] {
        match self {
            Self::FrameIntervalConfigure => {
                &[device_slot::SET_FRAME_INTERVAL_X, device_slot::SCHEDULE_FRAME_EVENT_X]
            }
            Self::FrameStatisticsPoll => &[device_slot::GET_FRAME_STATISTICS_X],
            _ => &[],
        }
    }

    pub const fn tls_independent(self) -> bool {
        !matches!(self, Self::FrameBeginFreqAndMarkers)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AddressesB2 {
    pub oom_aux_2474620: usize,
    pub oom_cb_2474630: usize,
    pub iat_oom_handler_fn: usize,
    pub iat_virtual_free: usize,
    pub iat_rt_prebuild: usize,
    pub frame_id_ring: usize,
    pub frame_current_id: usize,
    pub paged_pool_mutex: usize,
    pub paged_pool_free_cnt: usize,
    pub paged_pool_total_cnt: usize,
    pub paged_pool_phys_arr: usize,
    pub paged_pool_begin: usize,
    pub paged_pool_end: usize,
    pub paged_pool_next_arr: usize,
    pub paged_pool_head: usize,
    pub paged_pool_peak_used: usize,
    pub working_set_mutex: usize,
    pub scatter_unmap_count: usize,
    pub scatter_unmap_array: usize,
    pub gfx_frame_marker: usize,
    pub frame_slots: usize,
    pub oom_sync_obj: usize,
    pub rt_device_ctx: usize,
    pub low4g_allocator_obj: usize,
    pub ring_seg1_base: usize,
    pub ring_seg2_base: usize,
    pub low4g_region2_base: usize,
    pub low4g_region1_base: usize,
    pub low4g_region0_base: usize,
    pub low4g_region2_size: usize,
    pub low4g_region1_size: usize,
    pub low4g_region0_size: usize,
    pub low4g_phys_pages: usize,
    pub low4g_region3_base: usize,
    pub low4g_region3_size: usize,
    pub frame_token_ring: usize,
    pub frame_token_ring_idx: usize,
    pub frame_interval_cfg: usize,
    pub frame_pacing_enabled: usize,
    pub scratch_cur_ptr: usize,
    pub scratch_owner: usize,
    pub oom_flag: usize,
    pub scratch_slot_buf: usize,
    pub oom_mutex: usize,
    pub oom_dump_buf: usize,
    pub oom_dump_attr: usize,
    pub slab_base: usize,
    pub slab_cursor: usize,
    pub slab_bitmap_ptr: usize,
    pub slab_bitmap_words: usize,
    pub slab_total_bits: usize,
    pub view_table_returns: [usize; 2],
    pub deferred_free_mutex: usize,
    pub deferred_free_buckets: usize,
    pub deferred_free_bucket_count: usize,
    pub deferred_free_ring_head: usize,
    pub display_mode_row: usize,
    pub device: usize,
    pub gfx_queue: usize,
    pub fence_value: usize,
    pub oom_dump_src: usize,
    pub refresh_num: usize,
    pub refresh_den: usize,
    pub oom_dump_enabled: usize,
    pub gpu_ms_per_tick: usize,
    pub pool_resident_count: usize,
}

impl AddressesB2 {
    pub const fn from_image(base: usize) -> Self {
        Self {
            oom_aux_2474620: base + title_rva::OOM_AUX_2474620,
            oom_cb_2474630: base + title_rva::OOM_CB_2474630,
            iat_oom_handler_fn: base + title_rva::IAT_OOM_HANDLER_FN,
            iat_virtual_free: base + title_rva::IAT_VIRTUAL_FREE,
            iat_rt_prebuild: base + title_rva::IAT_RT_PREBUILD,
            frame_id_ring: base + title_rva::FRAME_ID_RING,
            frame_current_id: base + title_rva::FRAME_CURRENT_ID,
            paged_pool_mutex: base + title_rva::PAGED_POOL_MUTEX,
            paged_pool_free_cnt: base + title_rva::PAGED_POOL_FREE_CNT,
            paged_pool_total_cnt: base + title_rva::PAGED_POOL_TOTAL_CNT,
            paged_pool_phys_arr: base + title_rva::PAGED_POOL_PHYS_ARR,
            paged_pool_begin: base + title_rva::PAGED_POOL_BEGIN,
            paged_pool_end: base + title_rva::PAGED_POOL_END,
            paged_pool_next_arr: base + title_rva::PAGED_POOL_NEXT_ARR,
            paged_pool_head: base + title_rva::PAGED_POOL_HEAD,
            paged_pool_peak_used: base + title_rva::PAGED_POOL_PEAK_USED,
            working_set_mutex: base + title_rva::WORKING_SET_MUTEX,
            scatter_unmap_count: base + title_rva::SCATTER_UNMAP_COUNT,
            scatter_unmap_array: base + title_rva::SCATTER_UNMAP_ARRAY,
            gfx_frame_marker: base + title_rva::GFX_FRAME_MARKER,
            frame_slots: base + title_rva::FRAME_SLOTS,
            oom_sync_obj: base + title_rva::OOM_SYNC_OBJ,
            rt_device_ctx: base + title_rva::RT_DEVICE_CTX,
            low4g_allocator_obj: base + title_rva::LOW4G_ALLOCATOR_OBJ,
            ring_seg1_base: base + title_rva::RING_SEG1_BASE,
            ring_seg2_base: base + title_rva::RING_SEG2_BASE,
            low4g_region2_base: base + title_rva::LOW4G_REGION2_BASE,
            low4g_region1_base: base + title_rva::LOW4G_REGION1_BASE,
            low4g_region0_base: base + title_rva::LOW4G_REGION0_BASE,
            low4g_region2_size: base + title_rva::LOW4G_REGION2_SIZE,
            low4g_region1_size: base + title_rva::LOW4G_REGION1_SIZE,
            low4g_region0_size: base + title_rva::LOW4G_REGION0_SIZE,
            low4g_phys_pages: base + title_rva::LOW4G_PHYS_PAGES,
            low4g_region3_base: base + title_rva::LOW4G_REGION3_BASE,
            low4g_region3_size: base + title_rva::LOW4G_REGION3_SIZE,
            frame_token_ring: base + title_rva::FRAME_TOKEN_RING,
            frame_token_ring_idx: base + title_rva::FRAME_TOKEN_RING_IDX,
            frame_interval_cfg: base + title_rva::FRAME_INTERVAL_CFG,
            frame_pacing_enabled: base + title_rva::FRAME_PACING_ENABLED,
            scratch_cur_ptr: base + title_rva::SCRATCH_CUR_PTR,
            scratch_owner: base + title_rva::SCRATCH_OWNER,
            oom_flag: base + title_rva::OOM_FLAG,
            scratch_slot_buf: base + title_rva::SCRATCH_SLOT_BUF,
            oom_mutex: base + title_rva::OOM_MUTEX,
            oom_dump_buf: base + title_rva::OOM_DUMP_BUF,
            oom_dump_attr: base + title_rva::OOM_DUMP_ATTR,
            slab_base: base + title_rva::SLAB_BASE,
            slab_cursor: base + title_rva::SLAB_CURSOR,
            slab_bitmap_ptr: base + title_rva::SLAB_BITMAP_PTR,
            slab_bitmap_words: base + title_rva::SLAB_BITMAP_WORDS,
            slab_total_bits: base + title_rva::SLAB_TOTAL_BITS,
            view_table_returns: [base + title_rva::VIEW_TABLE_REBUILD_RETURN, base + title_rva::VIEW_TABLE_SET_RETURN],
            deferred_free_mutex: base + title_rva::DEFERRED_FREE_MUTEX,
            deferred_free_buckets: base + title_rva::DEFERRED_FREE_BUCKETS,
            deferred_free_bucket_count: base + title_rva::DEFERRED_FREE_BUCKET_COUNT,
            deferred_free_ring_head: base + title_rva::DEFERRED_FREE_RING_HEAD,
            display_mode_row: base + title_rva::DISPLAY_MODE_ROW,
            device: base + title_rva::DEVICE,
            gfx_queue: base + title_rva::GFX_QUEUE,
            fence_value: base + title_rva::FENCE_VALUE,
            oom_dump_src: base + title_rva::OOM_DUMP_SRC,
            refresh_num: base + title_rva::REFRESH_NUM,
            refresh_den: base + title_rva::REFRESH_DEN,
            oom_dump_enabled: base + title_rva::OOM_DUMP_ENABLED,
            gpu_ms_per_tick: base + title_rva::GPU_MS_PER_TICK,
            pool_resident_count: base + title_rva::POOL_RESIDENT_COUNT,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Step5B2Bridge {
    pub get_resource_allocation_info: GetResourceAllocationInfoFn,
    pub device_console_190: DeviceConsole190Fn,
    pub set_frame_interval_x: SetFrameIntervalXFn,
    pub schedule_frame_event_x: ScheduleFrameEventXFn,
    pub get_frame_statistics_x: GetFrameStatisticsXFn,
    pub queue_get_timestamp_frequency: QueueTimestampFrequencyFn,
    pub pipeline_sync_wait_u32: PipelineSyncWaitU32Fn,
}

pub type VoidFn = unsafe extern "win64" fn();
pub type VoidU32Fn = unsafe extern "win64" fn(u32);
pub type VoidU64Fn = unsafe extern "win64" fn(u64);
pub type VoidU64U32Fn = unsafe extern "win64" fn(u64, u32);
pub type VoidU64U64Fn = unsafe extern "win64" fn(u64, u64);
pub type VoidU64U64U64Fn = unsafe extern "win64" fn(u64, u64, u64);
pub type VoidU64U8U64Fn = unsafe extern "win64" fn(u64, u8, u64);
pub type U8U64Fn = unsafe extern "win64" fn(u64) -> u8;
pub type U32VoidFn = unsafe extern "win64" fn() -> u32;
pub type U32U32Fn = unsafe extern "win64" fn(u32) -> u32;
pub type U32U64U32Fn = unsafe extern "win64" fn(u64, u32) -> u32;
pub type U32U64U32U32Fn = unsafe extern "win64" fn(u64, u32, u32) -> u32;
pub type U32U16U8U32Fn = unsafe extern "win64" fn(u16, u8, u32) -> u32;
pub type U64U32U8Fn = unsafe extern "win64" fn(u32, u8) -> u64;
pub type U64U32U64Fn = unsafe extern "win64" fn(u32, u64) -> u64;
pub type U64U64U64Fn = unsafe extern "win64" fn(u64, u64) -> u64;
pub type U64U64U64U64Fn = unsafe extern "win64" fn(u64, u64, u64) -> u64;
pub type U8U64U64Fn = unsafe extern "win64" fn(u64, u64) -> u8;
pub type U8U64U64U64Fn = unsafe extern "win64" fn(u64, u64, u64) -> u8;
pub type I32U32U64U64Fn = unsafe extern "win64" fn(u32, u64, u64) -> i32;
pub type I32U64U64U64Fn = unsafe extern "win64" fn(u64, u64, u64) -> i32;
pub type I32U64U64Fn = unsafe extern "win64" fn(u64, u64) -> i32;
pub type I32U32Fn = unsafe extern "win64" fn(i32);
pub type TexTrackFn = unsafe extern "win64" fn(u64, u32, u32, u32);
pub type TexConfigureFn = unsafe extern "win64" fn(u64, u64, u32, u32, u8, u32, u64);
pub type TexAllocObjFn = unsafe extern "win64" fn(*mut u64, u32, u64);
pub type XmemVAllocFn = unsafe extern "win64" fn(u64, u64, u32, u32, u32) -> u64;
pub type XmemMapPhysFn = unsafe extern "win64" fn(u64, u64, *const u64) -> u64;
pub type XmemQueryFn = unsafe extern "win64" fn(u32, *mut u8) -> u32;
pub type XmemReleaseFn = unsafe extern "win64" fn(u32, u64) -> u32;
pub type XmemMapScatterFn = unsafe extern "win64" fn(u64, u64, u64) -> u32;
pub type MemCopyFn = unsafe extern "win64" fn(u64, u64, u64) -> u64;

#[derive(Clone, Copy)]
pub struct Step5B2Title {
    pub lock_mutex: VoidU64Fn,
    pub unlock_mutex: VoidU64Fn,
    pub heap_free: VoidU64U64Fn,
    pub heap_alloc: U64U64U64U64Fn,
    pub get_heap_allocator: U64U32U8Fn,
    pub tex_init_obj: VoidU64Fn,
    pub tex_configure: TexConfigureFn,
    pub tex_alloc_state_track: TexTrackFn,
    pub frame_notify: VoidU64U8U64Fn,
    pub oom_prep: VoidFn,
    pub tex_subres_offset: U32U64U32U32Fn,
    pub create_root_sig_cached: I32U32U64U64Fn,
    pub xg_row_pitch: U32U16U8U32Fn,
    pub xg_slice_pitch: U32U64U32Fn,
    pub tex_create_d3d_res: U8U64U64Fn,
    pub gfx_cmdbuf_reset: U8U64Fn,
    pub frame_markers_flush: VoidFn,
    pub low4g_release_allocators: VoidFn,
    pub tex_validate_desc: U8U64Fn,
    pub display_info_query: VoidFn,
    pub frame_interval_set_state: VoidU32Fn,
    pub frame_stats_begin_helper: VoidFn,
    pub frame_stats_end_helper: VoidU64Fn,
    pub free_obj: VoidU64Fn,
    pub alloc_aligned: U64U32U64Fn,
    pub fmt_bpp: U32U32Fn,
    pub ctx_begin_marker: VoidU64U64Fn,
    pub check_hr: I32U32Fn,
    pub ctx_write_frame_marker: VoidU64U32Fn,
    pub low4g_fini: VoidU64Fn,
    pub transient_vb_reset: VoidU64Fn,
    pub tex_view_release: VoidU64Fn,
    pub deferred_free_immediate: VoidU64U64U64Fn,
    pub tex_release: VoidU64Fn,
    pub tex_set_name: VoidU64U64Fn,
    pub tex_alloc_obj: TexAllocObjFn,
    pub tex_write_srv: U8U64U64U64Fn,
    pub tex_view_params_clamp: VoidU64U64U64Fn,
    pub scratch_flip_notify: VoidU64Fn,
    pub gfx_ctx_reset_state: VoidU64U32Fn,
    pub xmem_virtual_alloc: XmemVAllocFn,
    pub xmem_map_physical_pages: XmemMapPhysFn,
    pub xmem_query_mem_info: XmemQueryFn,
    pub xmem_trim_prep: U32VoidFn,
    pub xmem_free_physical_pages: VoidU64U64Fn,
    pub xmem_map_scatter: XmemMapScatterFn,
    pub xmem_release_mem: XmemReleaseFn,
    pub xmem_alloc: U64U32U64Fn,
    pub xmem_free: VoidU64U64Fn,
    pub d3d12_serialize_root_sig: I32U64U64U64Fn,
    pub xg_create_tex_computer: I32U64U64Fn,
    pub xg_compute_tile_mode: I32U64U64U64Fn,
    pub memcpy: MemCopyFn,
    pub memmove: MemCopyFn,
    pub frame_statistics_poll: VoidU64U64Fn,
    pub trap: fn(),
}

impl Step5B2Title {
    pub unsafe fn from_image(base: usize) -> Self {
        use std::mem::transmute;
        unsafe {
            Self {
                lock_mutex: transmute::<usize, VoidU64Fn>(base + title_rva::LOCK_MUTEX),
                unlock_mutex: transmute::<usize, VoidU64Fn>(base + title_rva::UNLOCK_MUTEX),
                heap_free: transmute::<usize, VoidU64U64Fn>(base + title_rva::HEAP_FREE),
                heap_alloc: transmute::<usize, U64U64U64U64Fn>(base + title_rva::HEAP_ALLOC),
                get_heap_allocator: transmute::<usize, U64U32U8Fn>(base + title_rva::GET_HEAP_ALLOCATOR),
                tex_init_obj: transmute::<usize, VoidU64Fn>(base + title_rva::TEX_INIT_OBJ),
                tex_configure: transmute::<usize, TexConfigureFn>(base + title_rva::TEX_CONFIGURE),
                tex_alloc_state_track: transmute::<usize, TexTrackFn>(base + title_rva::TEX_ALLOC_STATE_TRACK),
                frame_notify: transmute::<usize, VoidU64U8U64Fn>(base + title_rva::FRAME_NOTIFY),
                oom_prep: transmute::<usize, VoidFn>(base + title_rva::OOM_PREP),
                tex_subres_offset: transmute::<usize, U32U64U32U32Fn>(base + title_rva::TEX_SUBRES_OFFSET),
                create_root_sig_cached: transmute::<usize, I32U32U64U64Fn>(base + title_rva::CREATE_ROOT_SIG_CACHED),
                xg_row_pitch: transmute::<usize, U32U16U8U32Fn>(base + title_rva::XG_ROW_PITCH),
                xg_slice_pitch: transmute::<usize, U32U64U32Fn>(base + title_rva::XG_SLICE_PITCH),
                tex_create_d3d_res: transmute::<usize, U8U64U64Fn>(base + title_rva::TEX_CREATE_D3D_RES),
                gfx_cmdbuf_reset: transmute::<usize, U8U64Fn>(base + title_rva::GFX_CMDBUF_RESET),
                frame_markers_flush: transmute::<usize, VoidFn>(base + title_rva::FRAME_MARKERS_FLUSH),
                low4g_release_allocators: transmute::<usize, VoidFn>(base + title_rva::LOW4G_RELEASE_ALLOCATORS),
                tex_validate_desc: transmute::<usize, U8U64Fn>(base + title_rva::TEX_VALIDATE_DESC),
                display_info_query: transmute::<usize, VoidFn>(base + title_rva::DISPLAY_INFO_QUERY),
                frame_interval_set_state: transmute::<usize, VoidU32Fn>(base + title_rva::FRAME_INTERVAL_SET_STATE),
                frame_stats_begin_helper: transmute::<usize, VoidFn>(base + title_rva::FRAME_STATS_BEGIN_HELPER),
                frame_stats_end_helper: transmute::<usize, VoidU64Fn>(base + title_rva::FRAME_STATS_END_HELPER),
                free_obj: transmute::<usize, VoidU64Fn>(base + title_rva::FREE_OBJ),
                alloc_aligned: transmute::<usize, U64U32U64Fn>(base + title_rva::ALLOC_ALIGNED),
                fmt_bpp: transmute::<usize, U32U32Fn>(base + title_rva::FMT_BPP),
                ctx_begin_marker: transmute::<usize, VoidU64U64Fn>(base + title_rva::CTX_BEGIN_MARKER),
                check_hr: transmute::<usize, I32U32Fn>(base + title_rva::CHECK_HR),
                ctx_write_frame_marker: transmute::<usize, VoidU64U32Fn>(base + title_rva::CTX_WRITE_FRAME_MARKER),
                low4g_fini: transmute::<usize, VoidU64Fn>(base + title_rva::LOW4G_FINI),
                transient_vb_reset: transmute::<usize, VoidU64Fn>(base + title_rva::TRANSIENT_VB_RESET),
                tex_view_release: transmute::<usize, VoidU64Fn>(base + title_rva::TEX_VIEW_RELEASE),
                deferred_free_immediate: transmute::<usize, VoidU64U64U64Fn>(base + title_rva::DEFERRED_FREE_IMMEDIATE),
                tex_release: transmute::<usize, VoidU64Fn>(base + title_rva::TEX_RELEASE),
                tex_set_name: transmute::<usize, VoidU64U64Fn>(base + title_rva::TEX_SET_NAME),
                tex_alloc_obj: transmute::<usize, TexAllocObjFn>(base + title_rva::TEX_ALLOC_OBJ),
                tex_write_srv: transmute::<usize, U8U64U64U64Fn>(base + title_rva::TEX_WRITE_SRV),
                tex_view_params_clamp: transmute::<usize, VoidU64U64U64Fn>(base + title_rva::TEX_VIEW_PARAMS_CLAMP),
                scratch_flip_notify: transmute::<usize, VoidU64Fn>(base + title_rva::SCRATCH_FLIP_NOTIFY),
                gfx_ctx_reset_state: transmute::<usize, VoidU64U32Fn>(base + title_rva::GFX_CTX_RESET_STATE),
                xmem_virtual_alloc: transmute::<usize, XmemVAllocFn>(base + title_rva::XMEM_VIRTUAL_ALLOC),
                xmem_map_physical_pages: transmute::<usize, XmemMapPhysFn>(base + title_rva::XMEM_MAP_PHYSICAL_PAGES),
                xmem_query_mem_info: transmute::<usize, XmemQueryFn>(base + title_rva::XMEM_QUERY_MEM_INFO),
                xmem_trim_prep: transmute::<usize, U32VoidFn>(base + title_rva::XMEM_TRIM_PREP),
                xmem_free_physical_pages: transmute::<usize, VoidU64U64Fn>(base + title_rva::XMEM_FREE_PHYSICAL_PAGES),
                xmem_map_scatter: transmute::<usize, XmemMapScatterFn>(base + title_rva::XMEM_MAP_SCATTER),
                xmem_release_mem: transmute::<usize, XmemReleaseFn>(base + title_rva::XMEM_RELEASE_MEM),
                xmem_alloc: transmute::<usize, U64U32U64Fn>(base + title_rva::XMEM_ALLOC),
                xmem_free: transmute::<usize, VoidU64U64Fn>(base + title_rva::XMEM_FREE),
                d3d12_serialize_root_sig: transmute::<usize, I32U64U64U64Fn>(base + title_rva::D3D12_SERIALIZE_ROOT_SIG),
                xg_create_tex_computer: transmute::<usize, I32U64U64Fn>(base + title_rva::XG_CREATE_TEX_COMPUTER),
                xg_compute_tile_mode: transmute::<usize, I32U64U64U64Fn>(base + title_rva::XG_COMPUTE_TILE_MODE),
                memcpy: transmute::<usize, MemCopyFn>(base + title_rva::MEMCPY),
                memmove: transmute::<usize, MemCopyFn>(base + title_rva::MEMMOVE),
                frame_statistics_poll: transmute::<usize, VoidU64U64Fn>(base + title_rva::FRAME_STATISTICS_POLL),
                trap: breakpoint,
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct Step5B2Runtime {
    pub title: Step5B2Title,
    pub at: AddressesB2,
    pub bridge: Step5B2Bridge,
    pub(crate) packed: &'static PackedCursor,
}

pub(crate) static PACKED_MATERIALS: PackedCursor = PackedCursor::new();
static RUNTIME: RuntimeCell<Step5B2Runtime> = RuntimeCell::new();

pub(crate) fn set_runtime(rt: Step5B2Runtime) -> Result<(), ()> {
    RUNTIME.set(rt).map_err(|_| ())
}

#[inline(always)]
fn rt() -> &'static Step5B2Runtime {
    unsafe { RUNTIME.get_unchecked() }
}

#[inline]
unsafe fn rd<T: Copy>(addr: usize) -> T {
    unsafe { (addr as *const T).read_unaligned() }
}

#[inline]
unsafe fn wr<T>(addr: usize, value: T) {
    unsafe { (addr as *mut T).write_unaligned(value) }
}

#[inline]
fn is_bc_format(fmt: u32) -> bool {
    let ebp = fmt.wrapping_sub(0x46) as u8;
    if ebp < 0x0f {
        return true;
    }
    let idx = (fmt as u8).wrapping_sub(0x5e) as u32;
    idx <= 0x1e && ((0x7800_003fu32 >> idx) & 1) != 0
}

#[inline]
fn is_depth_mask_format(fmt: u32) -> bool {
    (fmt <= 0x37 && ((0x0080_0100_0010_0000u64 >> fmt) & 1) != 0) || fmt == 0x76
}

#[inline]
fn is_bc_desc_format(fmt: u32) -> bool {
    let d1 = fmt.wrapping_sub(0x46) as u8;
    if d1 < 0x0f {
        return true;
    }
    let d2 = fmt.wrapping_sub(0x5e);
    if d2 < 6 {
        return true;
    }
    let d3 = fmt.wrapping_sub(0x79);
    d3 <= 3
}

#[inline]
fn view_tag_for_tex_desc(kind: u8, array_or_depth: u16, sample_field: u8, flags_0d: u8) -> u8 {
    let (cl, dl) = match kind {
        0 => {
            let cl = if array_or_depth > 1 || (flags_0d as i8) < 0 { 0x30 } else { 0x20 };
            (cl, 0u8)
        }
        1 => {
            let cl = if sample_field != 0 {
                if array_or_depth > 1 || (flags_0d as i8) < 0 { 0x70 } else { 0x50 }
            } else if array_or_depth > 1 || (flags_0d as i8) < 0 {
                0x60
            } else {
                0x40
            };
            (cl, 1u8)
        }
        2 => {
            let cl = if array_or_depth > 6 || (flags_0d as i8) < 0 { 0x90 } else { 0x80 };
            (cl, 2u8)
        }
        3 => (0xa0, 3u8),
        _ => (0x10, 4u8),
    };
    cl | dl
}

#[inline]
pub fn compute_frame_interval_params(
    cfg_target_fps: u16,
    cfg_interval_byte: u8,
    cfg_origin_mode: u8,
    cfg_origin_us: u32,
    refresh_num: u32,
    refresh_den: u32,
    display_mode_row: u8,
) -> (u32, u32, u32, u32) {
    let mut interval_idx = cfg_interval_byte as u32;
    if interval_idx == 0xff {
        let refresh = ((refresh_num as f32) / (refresh_den as f32)) as i64 as u32;
        let target = cfg_target_fps as u32;
        if target <= refresh && target != 0 {
            interval_idx = (refresh / target).min(4);
        } else {
            interval_idx = 1;
        }
    }
    let row = (display_mode_row as usize).min(FRAME_INTERVAL_TABLE.len() - 1);
    let col = (interval_idx as usize).min(4);
    let interval_us = FRAME_INTERVAL_TABLE[row][col];
    let mut offset = 0u32;
    let mut period = 3u32;
    if cfg_origin_mode == 1 && cfg_origin_us != 0 && interval_us != 0 {
        let q = cfg_origin_us / interval_us;
        let r = cfg_origin_us % interval_us;
        offset = if r == 0 { 0 } else { interval_us.wrapping_sub(r) };
        let p = q.wrapping_add(u32::from(offset >= 1));
        period = if p >= 3 { p } else { 2 };
    }
    (interval_idx, interval_us, period, offset)
}

static MATERIAL_CAPACITY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MATERIAL_PEAK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MATERIAL_LAST_CLAIMED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MATERIAL_SAMPLES: AtomicU32 = AtomicU32::new(0);
static MATERIAL_COUNTS: larp_core::thread_tally::ThreadTally<5> = larp_core::thread_tally::ThreadTally::new();

fn bitmap_words(total: u32, words: u32, ptr: usize) -> Option<usize> {
    let len = total.div_ceil(32);
    (total > 0 && len <= words && ptr != 0 && ptr.is_multiple_of(4)).then_some(len as usize)
}

fn free_bits(bitmap: &[AtomicU32], total: u32) -> u32 {
    bitmap.iter().enumerate().map(|(index, word)| {
        let valid = (total - index as u32 * 32).min(32);
        (word.load(Ordering::Relaxed) & (u32::MAX >> (32 - valid))).count_ones()
    }).sum()
}

pub unsafe fn material_pool(image: usize) -> Option<(u64, u64)> {
    let base = unsafe { rd::<u64>(image + title_rva::SLAB_BASE) };
    let units = unsafe { rd::<i32>(image + title_rva::SLAB_TOTAL_BITS) };
    if base == 0 || units <= 0 {
        return None;
    }
    Some((base, base.checked_add(units as u64 * 16)?))
}

pub unsafe fn sample_material_pool(image: usize) {
    let at = AddressesB2::from_image(image);
    unsafe {
        let total = rd::<i32>(at.slab_total_bits).max(0) as u32;
        let ptr = rd::<usize>(at.slab_bitmap_ptr);
        let words = rd::<u32>(at.slab_bitmap_words);
        let Some(len) = bitmap_words(total, words, ptr) else { return };
        let bitmap = std::slice::from_raw_parts(ptr as *const AtomicU32, len);
        let capacity = u64::from(total) * 16;
        let claimed = u64::from(total - free_bits(bitmap, total)) * 16;
        MATERIAL_CAPACITY.store(capacity, Ordering::Relaxed);
        MATERIAL_LAST_CLAIMED.store(claimed, Ordering::Relaxed);
        MATERIAL_SAMPLES.fetch_add(1, Ordering::Relaxed);
        let peak = MATERIAL_PEAK.fetch_max(claimed, Ordering::Relaxed);
        if reaches_next_high_water_step(peak, claimed, capacity)
            && let Some(state) = live_material_pool()
        {
            tracing::info!("material pool high water: {state}");
        }
    }
}

fn reaches_next_high_water_step(peak: u64, claimed: u64, capacity: u64) -> bool {
    let step = |bytes: u64| bytes * MATERIAL_HIGH_WATER_STEPS / capacity;
    step(claimed) > step(peak)
}

fn live_material_pool() -> Option<MaterialPoolState> {
    RUNTIME.get().and_then(|runtime| unsafe { runtime.material_pool_state() })
}

pub fn report_material_pool() {
    let [allocated_units, allocation_failures, fragmented, retries, unaligned_fallbacks] = MATERIAL_COUNTS.totals();
    let live = live_material_pool();
    let state = live.unwrap_or_else(MaterialPoolState::last_sampled);
    tracing::info!(
        live = live.is_some(),
        samples = MATERIAL_SAMPLES.load(Ordering::Relaxed),
        allocated_total_bytes = allocated_units * 16,
        allocation_failures,
        fragmented,
        retries,
        unaligned_fallbacks,
        "material bitmap: {state}"
    );
}

fn word_mask(start: u32, end: u32) -> u32 {
    let n = (end - start).min(32 - (start & 31));
    (u32::MAX >> (32 - n)) << (start & 31)
}

fn claim_run(bitmap: &[AtomicU32], start: u32, end: u32) -> bool {
    let mut bit = start;
    while bit < end {
        let mask = word_mask(bit, end);
        let word = &bitmap[(bit / 32) as usize];
        if word.fetch_update(Ordering::SeqCst, Ordering::Acquire, |old| {
            (old & mask == mask).then_some(old & !mask)
        }).is_err() {
            release_run(bitmap, start, bit);
            return false;
        }
        bit = (bit & !31) + 32;
    }
    true
}

fn release_run(bitmap: &[AtomicU32], start: u32, end: u32) {
    let mut bit = start;
    while bit < end {
        bitmap[(bit / 32) as usize].fetch_or(word_mask(bit, end), Ordering::SeqCst);
        bit = (bit & !31) + 32;
    }
}

fn longest_free_run(bitmap: &[AtomicU32], total: u32) -> u32 {
    let (mut longest, mut run) = (0, 0);
    for (index, word) in bitmap.iter().enumerate() {
        let valid = (total - index as u32 * 32).min(32);
        let mut bits = word.load(Ordering::Relaxed) & (u32::MAX >> (32 - valid));
        if bits == u32::MAX {
            run += 32;
            continue;
        }
        let mut left = 32;
        while left > 0 {
            let free = bits.trailing_ones().min(left);
            run += free;
            left -= free;
            if left == 0 {
                break;
            }
            longest = longest.max(run);
            run = 0;
            bits >>= free;
            let taken = bits.trailing_zeros().min(left);
            left -= taken;
            bits = bits.checked_shr(taken).unwrap_or(0);
        }
    }
    longest.max(run)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaterialPoolReason {
    BitmapMissing,
    LargerThanPool,
    Saturated,
    Fragmented,
    Contended,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeferredFreeBacklog {
    Queued { frees: u32, bytes: u64 },
    LockedByCallerOrOther,
    Unknown,
}

impl std::fmt::Display for DeferredFreeBacklog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Queued { frees, bytes } => write!(f, "{frees} deferred_free_bytes={bytes}"),
            Self::LockedByCallerOrOther => f.write_str("locked_by_caller_or_other"),
            Self::Unknown => f.write_str("unknown"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaterialPoolState {
    pub capacity: u64,
    pub free_bytes: u64,
    pub longest_free_run: Option<u64>,
    pub deferred_free_backlog: DeferredFreeBacklog,
    pub sampled_peak_lower_bound: u64,
}

impl MaterialPoolState {
    fn last_sampled() -> Self {
        let capacity = MATERIAL_CAPACITY.load(Ordering::Relaxed);
        Self {
            capacity,
            free_bytes: capacity.saturating_sub(MATERIAL_LAST_CLAIMED.load(Ordering::Relaxed)),
            longest_free_run: None,
            deferred_free_backlog: DeferredFreeBacklog::Unknown,
            sampled_peak_lower_bound: MATERIAL_PEAK.load(Ordering::Relaxed),
        }
    }
}

impl std::fmt::Display for MaterialPoolState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self { capacity, free_bytes, longest_free_run, deferred_free_backlog, sampled_peak_lower_bound } = self;
        let claimed_bytes = capacity - free_bytes;
        write!(f, "capacity={capacity} claimed_bytes={claimed_bytes} free_bytes={free_bytes} longest_free_run=")?;
        match longest_free_run {
            Some(bytes) => write!(f, "{bytes}")?,
            None => f.write_str("unknown")?,
        }
        write!(
            f,
            " sampled_peak_lower_bound={sampled_peak_lower_bound} deferred_free_backlog={deferred_free_backlog}"
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaterialPoolFailure {
    pub reason: MaterialPoolReason,
    pub request_bytes: u64,
    pub state: MaterialPoolState,
}

const MATERIAL_FAILURES_LOGGED_MOST: u32 = 8;
const MATERIAL_HIGH_WATER_STEPS: u64 = 16;
const DEFERRED_FREE_BUCKETS_MOST: u32 = 3;

#[cold]
fn stop_without_material_block() -> ! {
    tracing::error!("a title material writer cannot take a null block; stopping");
    larp_core::logging::flush(larp_core::logging::FLUSH_LIMIT);
    std::process::abort()
}

impl Step5B2Runtime {
    unsafe fn material_bitmap(&self, total: u32) -> Option<&'static [AtomicU32]> {
        unsafe {
            let words = rd::<u32>(self.at.slab_bitmap_words);
            let ptr = rd::<usize>(self.at.slab_bitmap_ptr);
            let len = bitmap_words(total, words, ptr)?;
            Some(std::slice::from_raw_parts(ptr as *const AtomicU32, len))
        }
    }

    unsafe fn deferred_free_backlog(&self) -> DeferredFreeBacklog {
        unsafe {
            if !try_critical_section_lock(self.at.deferred_free_mutex as *mut u8) {
                return DeferredFreeBacklog::LockedByCallerOrOther;
            }
            let (mut frees, mut bytes) = (0, 0);
            for bucket in 0..rd::<u32>(self.at.deferred_free_bucket_count).min(DEFERRED_FREE_BUCKETS_MOST) {
                let bucket = self.at.deferred_free_buckets + bucket as usize * 0x10;
                let (count, first) = (rd::<u32>(bucket + 4), rd::<usize>(bucket + 8));
                if first == 0 {
                    continue;
                }
                frees += count;
                bytes += (0..count as usize).map(|entry| rd::<u64>(first + entry * 0x20 + 0x10)).sum::<u64>();
            }
            (self.title.unlock_mutex)(self.at.deferred_free_mutex as u64);
            DeferredFreeBacklog::Queued { frees, bytes }
        }
    }

    unsafe fn material_pool_state(&self) -> Option<MaterialPoolState> {
        unsafe {
            let total = rd::<i32>(self.at.slab_total_bits).max(0) as u32;
            let bitmap = self.material_bitmap(total)?;
            let capacity = u64::from(total) * 16;
            let free_bytes = u64::from(free_bits(bitmap, total)) * 16;
            let claimed = capacity - free_bytes;
            Some(MaterialPoolState {
                capacity,
                free_bytes,
                longest_free_run: Some(u64::from(longest_free_run(bitmap, total)) * 16),
                deferred_free_backlog: self.deferred_free_backlog(),
                sampled_peak_lower_bound: MATERIAL_PEAK.fetch_max(claimed, Ordering::Relaxed).max(claimed),
            })
        }
    }

    unsafe fn material_pool_failure(&self, request_bytes: u64) -> MaterialPoolFailure {
        let Some(state) = (unsafe { self.material_pool_state() }) else {
            let state = MaterialPoolState::last_sampled();
            return MaterialPoolFailure { reason: MaterialPoolReason::BitmapMissing, request_bytes, state };
        };
        let wanted = request_bytes.min(state.capacity).next_multiple_of(16);
        let reason = if request_bytes > state.capacity {
            MaterialPoolReason::LargerThanPool
        } else if state.free_bytes < wanted {
            MaterialPoolReason::Saturated
        } else if state.longest_free_run.is_some_and(|run| run < wanted) {
            MaterialPoolReason::Fragmented
        } else {
            MaterialPoolReason::Contended
        };
        MaterialPoolFailure { reason, request_bytes, state }
    }

    #[cold]
    #[inline(never)]
    unsafe fn material_exhausted(&self, bytes: u64) -> Option<u64> {
        MATERIAL_COUNTS.add([(1, 1)]);
        static LOGGED: AtomicU32 = AtomicU32::new(0);
        if LOGGED.fetch_add(1, Ordering::Relaxed) < MATERIAL_FAILURES_LOGGED_MOST {
            let MaterialPoolFailure { reason, request_bytes, state } = unsafe { self.material_pool_failure(bytes) };
            tracing::error!(?reason, request_bytes, "material pool allocation failed: {state}");
        }
        None
    }

    #[inline]
    unsafe fn material_alloc(&self, bytes: u64, wanted: MaterialUse) -> Option<u64> {
        unsafe {
            let total_bits = rd::<i32>(self.at.slab_total_bits);
            let base = rd::<u64>(self.at.slab_base);
            let total = total_bits.max(0) as u32;
            let capacity = u64::from(total) * 16;
            if MATERIAL_CAPACITY.load(Ordering::Relaxed) != capacity {
                MATERIAL_CAPACITY.store(capacity, Ordering::Relaxed);
            }
            if bytes > capacity {
                return self.material_exhausted(bytes);
            }
            let units = bytes.div_ceil(16) as u32;
            let cursor = &*(self.at.slab_cursor as *const AtomicU32);
            let start = if units == 0 {
                loop {
                    let old = cursor.load(Ordering::Relaxed);
                    let next = if (old as i32) < total_bits { old } else { 0 };
                    if cursor.compare_exchange(old, next, Ordering::SeqCst, Ordering::Relaxed).is_ok() {
                        break old as i32;
                    }
                }
            } else {
                let Some(bitmap) = self.material_bitmap(total) else {
                    return self.material_exhausted(bytes);
                };
                let Reservation { start, retries } = reserve_run(bitmap, total, base, cursor, self.packed, units, wanted);
                let Some(start) = start else {
                    MATERIAL_COUNTS.add([(2, u64::from(free_bits(bitmap, total) >= units)), (3, retries)]);
                    return self.material_exhausted(bytes);
                };
                let unaligned = wanted == MaterialUse::Constants && !starts_a_constant_view(base, start);
                MATERIAL_COUNTS.add([(0, u64::from(units)), (3, retries), (4, u64::from(unaligned))]);
                start as i32
            };
            Some(base.wrapping_add(((start as i64) << 4) as u64))
        }
    }

    unsafe fn material_release_unpublished(&self, block: u64, bytes: u64) {
        unsafe {
            let total = rd::<i32>(self.at.slab_total_bits).max(0) as u32;
            let start = (block - rd::<u64>(self.at.slab_base)) >> 4;
            let end = start + bytes.div_ceil(16);
            if let Some(bitmap) = self.material_bitmap(total)
                && end <= u64::from(total)
            {
                release_run(bitmap, start as u32, end as u32);
            }
        }
    }

    pub unsafe fn run_slab_bitmap_alloc(&self, out: u64, bytes: u64, returns_to: usize, stop: fn() -> !) {
        let wanted =
            if self.at.view_table_returns.contains(&returns_to) { MaterialUse::ViewTable } else { MaterialUse::Constants };
        unsafe {
            let Some(block) = self.material_alloc(bytes, wanted) else { stop() };
            wr::<u64>(out as usize, block);
            wr::<u64>(out as usize + 8, 0);
        }
    }

    pub unsafe fn run_tex_alloc_info(&self, out: u64, desc: u64) {
        unsafe {
            let desc_p = desc as usize;
            let out_p = out as usize;
            let fmt = rd::<u32>(desc_p + 0x20);
            let w_raw = rd::<u64>(desc_p + 0x10);
            let h_raw = rd::<u32>(desc_p + 0x18);
            let d_raw = rd::<u16>(desc_p + 0x1c) as u64;
            let bc = is_bc_format(fmt);
            let (w_use, h_use) = if bc {
                let wa = w_raw.wrapping_add(3) & !3u64;
                let ha = h_raw.wrapping_add(3) & !3u32;
                wr::<u64>(desc_p + 0x10, wa);
                wr::<u32>(desc_p + 0x18, ha);
                (wa, ha)
            } else {
                (w_raw, h_raw)
            };
            let mut dim = rd::<u32>(desc_p);
            let voxels: u64 = if dim == 3 {
                let bpp = (self.title.fmt_bpp)(fmt);
                let (tw, th) = match bpp {
                    4 => (0x80u32, 0x40u32),
                    8 => (0x40, 0x40),
                    16 => (0x40, 0x20),
                    32 => (0x20, 0x20),
                    64 => (0x20, 0x10),
                    128 => (0x10, 0x10),
                    _ => (0x400, 0x400),
                };
                let wa = (w_use as u32).wrapping_add(tw - 1) & tw.wrapping_neg();
                let ha = h_use.wrapping_add(th - 1) & th.wrapping_neg();
                ha.wrapping_mul(d_raw as u32).wrapping_mul(wa) as u64
            } else if dim == 4 {
                let ebp = fmt.wrapping_sub(0x46) as u8;
                let (tw, th, td) = if ebp < 0x0c && ((0x0e07u32 >> ebp) & 1) != 0 {
                    (0x20u32, 0x20u32, 8u32)
                } else {
                    let b_fmt = fmt as u8;
                    if b_fmt.wrapping_sub(0x49) < 0x0c || b_fmt.wrapping_sub(0x5e) < 6 {
                        (0x20u32, 0x20u32, 4u32)
                    } else {
                        let bpp = (self.title.fmt_bpp)(fmt);
                        match bpp {
                            8 => (0x10, 0x10, 0x10),
                            16 => (0x10, 0x10, 8),
                            32 => (0x10, 8, 8),
                            64 => (8, 8, 8),
                            128 => (8, 8, 4),
                            _ => (0x200, 0x200, 0x100),
                        }
                    }
                };
                let wa = (w_use as u32).wrapping_add(tw - 1) & tw.wrapping_neg();
                let ha = h_use.wrapping_add(th - 1) & th.wrapping_neg();
                let da = (d_raw as u32).wrapping_add(td - 1) & td.wrapping_neg();
                da.wrapping_mul(ha).wrapping_mul(wa) as u64
            } else {
                w_raw.wrapping_mul(h_raw as u64).wrapping_mul(d_raw)
            };
            let bpp2 = (self.title.fmt_bpp)(fmt);
            if (rd::<u8>(desc_p + 0x30) & 3) != 0 && bc {
                (self.title.trap)();
                dim = rd::<u32>(desc_p);
            }
            if dim == 4 && rd::<u32>(desc_p + 0x2c) == 0 {
                wr::<u32>(desc_p + 0x2c, 0x105);
            }
            let mut got_4k = false;
            if (rd::<u8>(desc_p + 0x30) & 3) == 0 && voxels.wrapping_mul(bpp2 as u64) <= 0x8_0007 {
                wr::<u64>(desc_p + 0x08, 0x1000);
                let dev = rd::<*mut c_void>(self.at.device);
                let mut tmp = [0u64; 2];
                (self.bridge.get_resource_allocation_info)(
                    tmp.as_mut_ptr().cast(),
                    dev,
                    1,
                    1,
                    desc_p as *const c_void,
                );
                wr::<u64>(out_p, tmp[0]);
                wr::<u64>(out_p + 8, tmp[1]);
                if rd::<u64>(out_p + 8) == 0x1000 {
                    got_4k = true;
                } else {
                    wr::<u64>(desc_p + 0x08, 0);
                }
            }
            if !got_4k {
                let dev = rd::<*mut c_void>(self.at.device);
                let mut tmp = [0u64; 2];
                (self.bridge.get_resource_allocation_info)(
                    tmp.as_mut_ptr().cast(),
                    dev,
                    1,
                    1,
                    desc_p as *const c_void,
                );
                wr::<u64>(out_p, tmp[0]);
                wr::<u64>(out_p + 8, tmp[1]);
            }
            if rd::<u32>(out_p + 4) != 0 {
                (self.title.trap)();
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_tex_create_or_reuse(
        &self,
        name: u64,
        desc: u64,
        usage: u32,
        slot: u32,
        init_data: u64,
        flags: u32,
        extra_byte: u8,
        aux_ptr: u64,
        tag_ptr: u64,
        reuse: u64,
    ) -> u64 {
        unsafe {
            if (self.title.tex_validate_desc)(desc) == 0 {
                return 0;
            }
            let desc_p = desc as usize;
            let tex: u64;
            if reuse != 0 {
                let saved_46 = rd::<u16>(reuse as usize + 0x46);
                let old_view = rd::<u64>(reuse as usize + 0x28);
                if old_view != 0 {
                    (self.title.tex_view_release)(old_view);
                }
                (self.title.tex_release)(reuse);
                let slot_idx = rd::<u16>(reuse as usize + 0x12).wrapping_sub(1);
                let resident = rd::<u16>(self.at.pool_resident_count);
                if slot_idx < resident {
                    (self.title.tex_init_obj)(reuse);
                    let arr_or_one = if rd::<u8>(desc_p + 6) == 3 {
                        1u32
                    } else {
                        rd::<u16>(desc_p + 4) as u32
                    };
                    let mips = rd::<u8>(desc_p + 0x0a) as u32;
                    (self.title.tex_alloc_state_track)(reuse, mips, arr_or_one, flags);
                }
                (self.title.tex_configure)(reuse, desc, usage, flags, extra_byte, slot, aux_ptr);
                wr::<u16>(reuse as usize + 0x46, saved_46);
                tex = reuse;
            } else {
                let mut allocated = 0u64;
                (self.title.tex_alloc_obj)(&mut allocated, flags, desc);
                tex = allocated;
                (self.title.tex_set_name)(tex, name);
                let tag_val = if tag_ptr != 0 { rd::<u32>(tag_ptr as usize) } else { 0 };
                wr::<u32>(tex as usize + 0x48, tag_val);
                (self.title.tex_configure)(tex, desc, usage, flags, extra_byte, slot, aux_ptr);
            }
            if (self.title.tex_create_d3d_res)(tex, init_data) == 0 {
                (self.title.free_obj)(tex);
                return 0;
            }
            if (flags & 8) != 0 {
                let mut params = [0u8; 0x28];
                let p_base = params.as_mut_ptr() as usize;
                wr::<u32>(p_base, slot);
                wr::<u32>(p_base + 0x04, 0);
                wr::<u32>(p_base + 0x08, 15);
                wr::<u32>(p_base + 0x0c, 0);
                wr::<u32>(p_base + 0x10, 4095);
                wr::<u64>(p_base + 0x14, 0);
                let fmt = rd::<u8>(desc_p + 7) as u32;
                if is_depth_mask_format(fmt) {
                    wr::<u8>(p_base + 0x18, 1);
                }
                (self.title.tex_view_params_clamp)(tex, (p_base + 0x1e) as u64, p_base as u64);
                let view = rd::<usize>(tex as usize + 0x28);
                let tag = view_tag_for_tex_desc(
                    rd::<u8>(desc_p + 6),
                    rd::<u16>(desc_p + 4),
                    rd::<u8>(desc_p + 9),
                    rd::<u8>(desc_p + 0x0d),
                );
                wr::<u64>(view + 0x08, tex);
                wr::<u8>(view + 0x10, tag);
                wr::<u32>(view + 0x12, u32::MAX);
                wr::<u16>(view + 0x16, u16::MAX);
                if (self.title.tex_write_srv)(view as u64, tex, p_base as u64) == 0 {
                    (self.title.trap)();
                }
            }
            tex
        }
    }

    pub unsafe fn run_xmem_unmap_scatter_batch(&self) {
        unsafe {
            let count = rd::<u32>(self.at.scatter_unmap_count) as u64;
            if count == 0 {
                return;
            }
            if (self.title.xmem_map_scatter)(self.at.scatter_unmap_array as u64, count, 0) == 0 {
                (self.title.trap)();
            }
            wr::<u32>(self.at.scatter_unmap_count, 0);
        }
    }

    pub unsafe fn run_heap0_free(&self, ptr: u64) {
        unsafe {
            let alloc = (self.title.get_heap_allocator)(0, 0);
            (self.title.heap_free)(alloc, ptr);
        }
    }

    pub unsafe fn run_heap2_alloc(&self, size: u64, align: u64) -> u64 {
        unsafe {
            let alloc = (self.title.get_heap_allocator)(0, 2);
            (self.title.heap_alloc)(alloc, size, align)
        }
    }

    pub unsafe fn run_heap2_free(&self, ptr: u64) {
        unsafe {
            let alloc = (self.title.get_heap_allocator)(0, 2);
            (self.title.heap_free)(alloc, ptr);
        }
    }

    pub unsafe fn run_heap0_alloc(&self, size: u64, align: u64) -> u64 {
        unsafe {
            let alloc = (self.title.get_heap_allocator)(0, 0);
            (self.title.heap_alloc)(alloc, size, align)
        }
    }

    pub unsafe fn run_build_tex_res_desc1(
        &self,
        out: u64,
        desc: u64,
        flag_r8: u8,
        flags: u32,
        extra: u8,
    ) {
        unsafe {
            let out_p = out as usize;
            let desc_p = desc as usize;
            let kind = rd::<u8>(desc_p + 6);
            let (dim, depth_or_arr, height_u16, samples) = match kind {
                3 => (4u32, rd::<u16>(desc_p + 4), rd::<u16>(desc_p + 2), 1u32),
                0 => (2u32, rd::<u16>(desc_p + 4), 1u16, 1u32),
                _ => {
                    let s_in = rd::<u8>(desc_p + 9).wrapping_sub(1);
                    let shift = if s_in <= 0x10 { SAMPLE_SHIFT_TABLE[s_in as usize] } else { 0 };
                    let arr = rd::<u16>(desc_p + 4);
                    (3u32, arr, rd::<u16>(desc_p + 2), 1u32 << (shift & 31))
                }
            };
            let mut width = rd::<u16>(desc_p) as u64;
            let mut height = height_u16 as u32;
            let mips = rd::<u8>(desc_p + 0x0a) as u16;
            let fmt = rd::<u8>(desc_p + 7) as u32;
            let mut res_flags = (flags >> 5) & 7;
            wr::<u32>(out_p, dim);
            wr::<u64>(out_p + 0x08, 0);
            wr::<u64>(out_p + 0x10, width);
            wr::<u32>(out_p + 0x18, height);
            wr::<u16>(out_p + 0x1c, depth_or_arr);
            wr::<u16>(out_p + 0x1e, mips);
            wr::<u32>(out_p + 0x20, fmt);
            wr::<u32>(out_p + 0x24, samples);
            wr::<u64>(out_p + 0x28, 0);
            wr::<u64>(out_p + 0x30, 0);
            wr::<u64>(out_p + 0x38, 0);
            wr::<u32>(out_p + 0x30, res_flags);

            let f0d = rd::<u8>(desc_p + 0x0d);
            if (f0d & 1) != 0 {
                res_flags |= 0x40_0000;
                wr::<u32>(out_p + 0x30, res_flags);
            }
            let f0d2 = rd::<u8>(desc_p + 0x0d);
            if (f0d2 & 2) != 0 {
                res_flags |= 0x80_0000;
                wr::<u32>(out_p + 0x30, res_flags);
            }
            let is_depth = is_depth_mask_format(fmt);
            let f0b = rd::<u8>(desc_p + 0x0b);
            let f0c = rd::<u8>(desc_p + 0x0c);
            if is_depth {
                let no_fast_clear = (f0b & 1) != 0
                    || ((fmt == 0x14 || fmt == 0x76) && (f0c & 1) != 0);
                if no_fast_clear {
                    if flag_r8 != 0 {
                        res_flags |= 0x0100_0000;
                        wr::<u32>(out_p + 0x30, res_flags);
                    }
                    let apply_400 = (f0b & 1) != 0
                        && ((fmt != 0x14 && fmt != 0x76) || (f0c & 1) == 0);
                    if (f0b & 1) == 0 {
                        res_flags |= 0x10_0000;
                        wr::<u32>(out_p + 0x30, res_flags);
                    } else if apply_400 && (fmt == 0x14 || fmt == 0x76) {
                        res_flags |= 0x0400_0000;
                        wr::<u32>(out_p + 0x30, res_flags);
                    }
                } else {
                    res_flags |= 0x8030_0000;
                    wr::<u32>(out_p + 0x30, res_flags);
                }
            } else if (rd::<u8>(desc_p + 0x0d) & 1) == 0 {
                if fmt == 0x14 || (f0b & 1) == 0 {
                    let s_dec = rd::<u8>(desc_p + 9).wrapping_sub(1);
                    if s_dec >= 0x0d {
                        res_flags |= 0x30_0000;
                        wr::<u32>(out_p + 0x30, res_flags);
                    }
                }
            }

            if is_bc_desc_format(fmt) {
                width = (width.wrapping_add(3)) & !3u64;
                height = (height.wrapping_add(3)) & !3u32;
                wr::<u64>(out_p + 0x10, width);
                wr::<u32>(out_p + 0x18, height);
            }
            if (flags & 8) != 0 {
                let mapped = match fmt {
                    0x37 => Some(0x35u32),
                    0x14 => Some(0x13u32),
                    0x28 => Some(0x27u32),
                    _ => None,
                };
                if let Some(m) = mapped {
                    wr::<u32>(out_p + 0x20, m);
                }
            }
            let tile_in = rd::<u8>(desc_p + 8);
            let mut tile_out = 0u32;
            let mut tile_byte = tile_in;
            if tile_in == 0 {
                wr::<u32>(out_p + 0x2c, 0x100);
                if (flags & 0x20) != 0 {
                    res_flags = (res_flags & 0xff2f_ffff) | 0x10_0000;
                    wr::<u32>(out_p + 0x30, res_flags);
                }
                tile_byte = rd::<u8>(desc_p + 8);
                tile_out = 0x100;
            }
            if (flags & 0xe0) == 0x80 && tile_in != 0 && tile_byte == 0xff && rd::<u8>(desc_p + 6) == 1 {
                tile_out = 0x102;
                wr::<u32>(out_p + 0x2c, 0x102);
            }
            if extra != 0 {
                let c = rd::<u8>(desc_p + 0x0c);
                if (c & 8) == 0 {
                    if (c & 0x10) != 0 {
                        wr::<u32>(out_p + 0x2c, 0x10a);
                    } else if tile_out == 0 {
                        if tile_byte == 0xff {
                            let hr = (self.title.xg_compute_tile_mode)(out, 0, out + 0x2c);
                            (self.title.check_hr)(hr);
                        } else {
                            wr::<u32>(out_p + 0x2c, (tile_byte as u32) | 0x100);
                        }
                    }
                }
            }
        }
    }

    pub unsafe fn run_build_tex_res_desc(&self, out: u64, desc: u64, flags: u32, extra: u8) {
        unsafe {
            let out_p = out as usize;
            let desc_p = desc as usize;
            let kind = rd::<u8>(desc_p + 6);
            let (dim, depth_or_arr, height_u16, samples) = match kind {
                0 => (2u32, rd::<u16>(desc_p + 4), 1u16, 1u32),
                3 => (4u32, rd::<u16>(desc_p + 4), rd::<u16>(desc_p + 2), 1u32),
                _ => {
                    let s_in = rd::<u8>(desc_p + 9).wrapping_sub(1);
                    let shift = if s_in <= 0x10 { SAMPLE_SHIFT_TABLE[s_in as usize] } else { 0 };
                    (3u32, rd::<u16>(desc_p + 4), rd::<u16>(desc_p + 2), 1u32 << (shift & 31))
                }
            };
            let mut width = rd::<u16>(desc_p) as u64;
            let mut height = height_u16 as u32;
            let mips = rd::<u8>(desc_p + 0x0a) as u16;
            let fmt = rd::<u8>(desc_p + 7) as u32;
            let mut res_flags = (flags >> 5) & 7;
            wr::<u32>(out_p, dim);
            wr::<u64>(out_p + 0x08, 0);
            wr::<u64>(out_p + 0x10, width);
            wr::<u32>(out_p + 0x18, height);
            wr::<u16>(out_p + 0x1c, depth_or_arr);
            wr::<u16>(out_p + 0x1e, mips);
            wr::<u32>(out_p + 0x20, fmt);
            wr::<u32>(out_p + 0x24, samples);
            wr::<u64>(out_p + 0x28, 0);
            wr::<u32>(out_p + 0x30, res_flags);

            if (rd::<u8>(desc_p + 0x0d) & 1) != 0 {
                res_flags |= 0x40_0000;
                wr::<u32>(out_p + 0x30, res_flags);
            }
            if (rd::<u8>(desc_p + 0x0d) & 2) != 0 {
                res_flags |= 0x80_0000;
                wr::<u32>(out_p + 0x30, res_flags);
            }
            let is_depth = is_depth_mask_format(fmt);
            let f0b = rd::<u8>(desc_p + 0x0b);
            let f0c = rd::<u8>(desc_p + 0x0c);
            if is_depth {
                let no_fast_clear = (f0b & 1) != 0
                    || ((fmt == 0x14 || fmt == 0x76) && (f0c & 1) != 0);
                if no_fast_clear {
                    if (f0b & 1) == 0 {
                        res_flags |= 0x10_0000;
                        wr::<u32>(out_p + 0x30, res_flags);
                    } else if ((fmt != 0x14 && fmt != 0x76) || (f0c & 1) == 0)
                        && (fmt == 0x14 || fmt == 0x76)
                    {
                        res_flags |= 0x0400_0000;
                        wr::<u32>(out_p + 0x30, res_flags);
                    }
                } else {
                    res_flags |= 0x8030_0000;
                    wr::<u32>(out_p + 0x30, res_flags);
                }
            } else if (rd::<u8>(desc_p + 0x0d) & 1) == 0 {
                if fmt == 0x14 || (f0b & 1) == 0 {
                    let s_dec = rd::<u8>(desc_p + 9).wrapping_sub(1);
                    if s_dec >= 0x0d {
                        res_flags |= 0x30_0000;
                        wr::<u32>(out_p + 0x30, res_flags);
                    }
                }
            }

            if is_bc_desc_format(fmt) {
                width = (width.wrapping_add(3)) & !3u64;
                height = (height.wrapping_add(3)) & !3u32;
                wr::<u64>(out_p + 0x10, width);
                wr::<u32>(out_p + 0x18, height);
            }
            let (tile_nonzero, mut tile_out, tile_byte) = if (flags & 0x28) == 8 {
                let mapped = match fmt {
                    0x37 => Some(0x35u32),
                    0x14 => Some(0x13u32),
                    0x28 => Some(0x27u32),
                    _ => None,
                };
                if let Some(m) = mapped {
                    wr::<u32>(out_p + 0x20, m);
                }
                let t = rd::<u8>(desc_p + 8);
                if t == 0 {
                    wr::<u32>(out_p + 0x2c, 0x100);
                    (false, 0x100u32, rd::<u8>(desc_p + 8))
                } else {
                    (true, 0u32, t)
                }
            } else {
                if (flags & 8) != 0 {
                    let mapped = match fmt {
                        0x37 => Some(0x35u32),
                        0x14 => Some(0x13u32),
                        0x28 => Some(0x27u32),
                        _ => None,
                    };
                    if let Some(m) = mapped {
                        wr::<u32>(out_p + 0x20, m);
                    }
                }
                let t = rd::<u8>(desc_p + 8);
                if t == 0 {
                    wr::<u32>(out_p + 0x2c, 0x100);
                    if (flags & 0x20) != 0 {
                        res_flags = (res_flags & 0xff2f_ffff) | 0x10_0000;
                        wr::<u32>(out_p + 0x30, res_flags);
                    }
                    (false, 0x100u32, rd::<u8>(desc_p + 8))
                } else {
                    (true, 0u32, t)
                }
            };
            if (flags & 0xe0) == 0x80 && tile_nonzero && tile_byte == 0xff && rd::<u8>(desc_p + 6) == 1 {
                tile_out = 0x102;
                wr::<u32>(out_p + 0x2c, 0x102);
            }
            if extra != 0 {
                let c = rd::<u8>(desc_p + 0x0c);
                if (c & 8) == 0 {
                    if (c & 0x10) != 0 {
                        wr::<u32>(out_p + 0x2c, 0x10a);
                    } else if tile_out == 0 {
                        if tile_byte == 0xff {
                            let hr = (self.title.xg_compute_tile_mode)(out, 0, out + 0x2c);
                            (self.title.check_hr)(hr);
                        } else {
                            wr::<u32>(out_p + 0x2c, (tile_byte as u32) | 0x100);
                        }
                    }
                }
            }
        }
    }

    pub unsafe fn run_xg_copy_subresources(&self, dst: u64, src: u64, tex_desc: u64, xg_desc: u64) {
        type XgCopySubresFn = unsafe extern "win64" fn(u64, u64, u32, u32, u64, u32, u32) -> i32;
        type XgReleaseFn = unsafe extern "win64" fn(u64) -> u32;
        unsafe {
            let mut xg_copy = [0u8; 56];
            std::ptr::copy_nonoverlapping(xg_desc as *const u8, xg_copy.as_mut_ptr(), 56);
            let mut computer = 0u64;
            (self.title.xg_create_tex_computer)(
                xg_copy.as_ptr() as u64,
                (&mut computer as *mut u64) as u64,
            );
            let desc_p = tex_desc as usize;
            let fmt = rd::<u8>(desc_p + 7);
            let is_bc = fmt.wrapping_sub(0x46) < 0x0f
                || fmt.wrapping_sub(0x5e) < 6
                || fmt.wrapping_add(0x87) < 4;
            let shift = u32::from(is_bc) * 2;
            let kind = rd::<u8>(desc_p + 6);
            let arr = rd::<u16>(desc_p + 4);
            if !(kind != 3 && arr == 0) {
                let mut base_subres = 0u32;
                let mut slice = 0u32;
                loop {
                    let mips = rd::<u8>(desc_p + 0x0a) as u32;
                    if mips != 0 {
                        let mut mip = 0u32;
                        while mip < mips {
                            let width = rd::<u16>(desc_p);
                            let fmt_cur = rd::<u8>(desc_p + 7);
                            let subres = base_subres.wrapping_add(mip);
                            let row = (self.title.xg_row_pitch)(width, fmt_cur, mip) << shift;
                            let sl = (self.title.xg_slice_pitch)(tex_desc, mip);
                            let off = (self.title.tex_subres_offset)(tex_desc, mip, slice) as u64;
                            let vtbl = rd::<usize>(computer as usize);
                            let copy_fn: XgCopySubresFn =
                                std::mem::transmute(rd::<usize>(vtbl + 0x40));
                            copy_fn(computer, dst, 0, subres, src.wrapping_add(off), row, sl);
                            mip += 1;
                        }
                        base_subres = base_subres.wrapping_add(mips);
                    }
                    let kind_cur = rd::<u8>(desc_p + 6);
                    if kind_cur == 3 {
                        break;
                    }
                    let arr_cur = rd::<u16>(desc_p + 4) as u32;
                    slice += 1;
                    if slice >= arr_cur {
                        break;
                    }
                }
            }
            let vtbl = rd::<usize>(computer as usize);
            let rel_fn: XgReleaseFn = std::mem::transmute(rd::<usize>(vtbl + 0x08));
            rel_fn(computer);
        }
    }

    pub unsafe fn run_gfx_ctx_begin_frame(&self, ctx: u64, flags: u32) -> u8 {
        unsafe {
            let ctx_p = ctx as usize;
            wr::<u64>(ctx_p + 0x12198, self.at.gfx_frame_marker as u64);
            let ok = (self.title.gfx_cmdbuf_reset)(ctx.wrapping_add(0x12780));
            if ok != 0 {
                (self.title.gfx_ctx_reset_state)(ctx, flags);
                wr::<u8>(ctx_p + 0x0c, 0);
                (self.title.transient_vb_reset)(ctx.wrapping_add(0x12698));
                wr::<u8>(ctx_p + 0x126a8, rd::<u8>(ctx_p + 0x126a8) & 0xbf);
                wr::<u64>(ctx_p + 0x126b8, rd::<u64>(self.at.ring_seg1_base));
                wr::<u64>(ctx_p + 0x126d0, rd::<u64>(self.at.ring_seg2_base));
                wr::<u64>(ctx_p + 0x126b0, 0);
                wr::<u16>(ctx_p + 0x47a20, 0);
                wr::<u64>(ctx_p + 0x47a28, 0);
                wr::<u32>(ctx_p + 0x47a30, 0);
            }
            ok
        }
    }

    pub unsafe fn run_xmem_trim_working_set(&self) {
        unsafe {
            if (self.title.xmem_trim_prep)() == 0 {
                (self.title.trap)();
            }
            let mut info1 = [0u8; 0x78];
            if (self.title.xmem_query_mem_info)(0x2000_000a, info1.as_mut_ptr()) == 0 {
                (self.title.trap)();
            }
            (self.title.lock_mutex)(self.at.working_set_mutex as u64);
            let mut info2 = [0u8; 0x78];
            if (self.title.xmem_query_mem_info)(0x2000_000a, info2.as_mut_ptr()) == 0 {
                (self.title.trap)();
            }
            let v1 = rd::<u32>(info1.as_ptr() as usize + 0x4c);
            let v2 = rd::<u32>(info2.as_ptr() as usize + 0x4c);
            let base2 = rd::<u32>(info2.as_ptr() as usize + 0x48);
            if v1 == v2 || v2.wrapping_sub(base2) <= 0x00ff_ffff {
                let avail = rd::<u64>(info2.as_ptr() as usize + 0x10)
                    .wrapping_sub(rd::<u64>(info2.as_ptr() as usize + 0x18));
                let aligned = avail.wrapping_add(0x1f_ffff) & !0x1f_ffffu64;
                let amt = aligned.min(0x100_0000);
                if (self.title.xmem_release_mem)(1, amt) == 0 {
                    (self.title.trap)();
                }
            }
            (self.title.unlock_mutex)(self.at.working_set_mutex as u64);
        }
    }

    pub unsafe fn run_xmem_reserve_gpu_2m(&self, size: u64) -> u64 {
        unsafe {
            let ptr = (self.title.xmem_virtual_alloc)(0, size, 0x2040_2000, 0x21, 0x04);
            if ptr == 0 {
                (self.title.trap)();
            }
            ptr
        }
    }

    pub unsafe fn run_xmem_map_paged_pool_slot(&self, va: u64) -> u8 {
        unsafe {
            (self.title.lock_mutex)(self.at.paged_pool_mutex as u64);
            let free_cnt = rd::<u64>(self.at.paged_pool_free_cnt);
            if free_cnt != 0 {
                let new_free = free_cnt.wrapping_sub(1);
                wr::<u64>(self.at.paged_pool_free_cnt, new_free);
                let used = rd::<u64>(self.at.paged_pool_total_cnt).wrapping_sub(new_free);
                if used > rd::<u64>(self.at.paged_pool_peak_used) {
                    wr::<u64>(self.at.paged_pool_peak_used, used);
                }
                let end = rd::<usize>(self.at.paged_pool_end);
                let mut pos = rd::<usize>(self.at.paged_pool_begin);
                let mut len = ((end.wrapping_sub(pos)) as isize) >> 3;
                while len > 0 {
                    let half = (len as usize) >> 1;
                    let mid_next = pos + (half + 1) * 8;
                    if rd::<u64>(mid_next - 8) < va {
                        pos = mid_next;
                        len = len - (half as isize) - 1;
                    } else {
                        len = half as isize;
                    }
                }
                let tail_bytes = end.wrapping_sub(pos) as u64;
                (self.title.memmove)((pos + 8) as u64, pos as u64, tail_bytes);
                let head = rd::<u16>(self.at.paged_pool_head) as u64;
                wr::<usize>(self.at.paged_pool_end, end + 8);
                wr::<u64>(pos, va | head);
                let phys_arr = rd::<usize>(self.at.paged_pool_phys_arr);
                let phys_page = rd::<u64>(phys_arr + (head as usize) * 8);
                if (self.title.xmem_map_physical_pages)(va, 1, &phys_page) == 0 {
                    (self.title.trap)();
                }
                let head2 = rd::<u16>(self.at.paged_pool_head) as usize;
                let next_arr = rd::<usize>(self.at.paged_pool_next_arr);
                wr::<u16>(self.at.paged_pool_head, rd::<u16>(next_arr + head2 * 2));
            }
            (self.title.unlock_mutex)(self.at.paged_pool_mutex as u64);
            u8::from(free_cnt != 0)
        }
    }

    pub unsafe fn run_low4g_unmap_regions(&self) {
        type VirtualFreeFn = unsafe extern "win64" fn(u64, u64, u32) -> i32;
        unsafe {
            (self.title.low4g_release_allocators)();
            let pages = rd::<u64>(self.at.low4g_phys_pages);
            if pages != 0 {
                let n0 = rd::<u64>(self.at.low4g_region0_size) >> 16;
                let n1 = rd::<u64>(self.at.low4g_region1_size) >> 16;
                let n2 = rd::<u64>(self.at.low4g_region2_size) >> 16;
                let n3 = rd::<u64>(self.at.low4g_region3_size) >> 16;
                (self.title.xmem_map_physical_pages)(
                    rd::<u64>(self.at.low4g_region0_base),
                    n0,
                    std::ptr::null(),
                );
                (self.title.xmem_map_physical_pages)(
                    rd::<u64>(self.at.low4g_region1_base),
                    n1,
                    std::ptr::null(),
                );
                (self.title.xmem_map_physical_pages)(
                    rd::<u64>(self.at.low4g_region2_base),
                    n2,
                    std::ptr::null(),
                );
                (self.title.xmem_map_physical_pages)(
                    rd::<u64>(self.at.low4g_region3_base),
                    n3,
                    std::ptr::null(),
                );
                let total = n0.wrapping_add(n1).wrapping_add(n2.wrapping_add(n3));
                (self.title.xmem_free_physical_pages)(total, pages);
                (self.title.free_obj)(pages);
            }
            let vfree_addr = rd::<usize>(self.at.iat_virtual_free);
            if vfree_addr != 0 {
                let vfree: VirtualFreeFn = std::mem::transmute(vfree_addr);
                for reg_addr in [
                    self.at.low4g_region0_base,
                    self.at.low4g_region1_base,
                    self.at.low4g_region2_base,
                    self.at.low4g_region3_base,
                ] {
                    let base = rd::<u64>(reg_addr);
                    if base != 0 {
                        vfree(base, 0, 0x8000);
                    }
                }
            }
            (self.title.low4g_fini)(self.at.low4g_allocator_obj as u64);
        }
    }

    pub unsafe fn run_device_oom_dump(&self) {
        type OomSwapFn = unsafe extern "win64" fn(u64) -> u64;
        unsafe {
            wr::<u8>(self.at.oom_flag, 1);
            (self.title.lock_mutex)(self.at.oom_mutex as u64);
            (self.title.oom_prep)();
            if rd::<u8>(self.at.oom_dump_enabled) == 1 {
                let swap_addr = rd::<usize>(self.at.iat_oom_handler_fn);
                let prev = if swap_addr != 0 {
                    let swap: OomSwapFn = std::mem::transmute(swap_addr);
                    let p = swap(0);
                    swap(p);
                    p
                } else {
                    0
                };
                let mut mem_info = [0u8; 0x78];
                (self.title.xmem_query_mem_info)(0x2000_0001, mem_info.as_mut_ptr());
                let free_bytes = rd::<u64>(mem_info.as_ptr() as usize)
                    .wrapping_sub(rd::<u64>(mem_info.as_ptr() as usize + 8));
                if free_bytes >= 0x640_0001 {
                    let attr = rd::<u64>(self.at.oom_dump_attr);
                    let buf = (self.title.xmem_alloc)(0x80, attr);
                    wr::<u64>(self.at.oom_dump_buf, buf);
                    std::ptr::copy_nonoverlapping(
                        self.at.oom_dump_src as *const u8,
                        buf as *mut u8,
                        0x80,
                    );
                    let dev = rd::<*mut c_void>(self.at.device);
                    (self.bridge.device_console_190)(
                        dev,
                        self.at.oom_cb_2474630 as *const c_void,
                        0,
                        self.at.oom_aux_2474620 as *const c_void,
                    );
                    let sync_obj = rd::<*mut c_void>(self.at.oom_sync_obj);
                    (self.bridge.pipeline_sync_wait_u32)(sync_obj, 3);
                    (self.title.xmem_free)(
                        rd::<u64>(self.at.oom_dump_buf),
                        rd::<u64>(self.at.oom_dump_attr),
                    );
                }
                if swap_addr != 0 {
                    let swap: OomSwapFn = std::mem::transmute(swap_addr);
                    swap(prev);
                }
            }
            (self.title.trap)();
            (self.title.unlock_mutex)(self.at.oom_mutex as u64);
        }
    }

    pub unsafe fn run_frame_interval_configure(&self, cfg: u64) {
        unsafe {
            (self.title.display_info_query)();
            let cfg_p = cfg as usize;
            let (interval_idx, interval_us, period, offset) = compute_frame_interval_params(
                rd::<u16>(cfg_p),
                rd::<u8>(cfg_p + 2),
                rd::<u8>(cfg_p + 3),
                rd::<u32>(cfg_p + 4),
                rd::<u32>(self.at.refresh_num),
                rd::<u32>(self.at.refresh_den),
                rd::<u8>(self.at.display_mode_row),
            );
            (self.title.frame_interval_set_state)(interval_idx);
            let dev = rd::<*mut c_void>(self.at.device);
            let hr1 = (self.bridge.set_frame_interval_x)(dev, std::ptr::null_mut(), interval_us, period, 0);
            if hr1 >= 0 {
                let hr2 =
                    (self.bridge.schedule_frame_event_x)(dev, 0, offset, std::ptr::null(), 0);
                if hr2 >= 0 {
                    wr::<u64>(self.at.frame_interval_cfg, rd::<u64>(cfg_p));
                }
            }
        }
    }

    pub unsafe fn run_create_empty_root_sig(&self, desc: u64) -> u64 {
        type BlobSizeFn = unsafe extern "win64" fn(u64) -> usize;
        type BlobPtrFn = unsafe extern "win64" fn(u64) -> u64;
        type ComReleaseFn = unsafe extern "win64" fn(u64) -> u32;
        unsafe {
            let mut rs_desc = [0u8; 48];
            let p = rs_desc.as_mut_ptr() as usize;
            wr::<u32>(p, 2);
            wr::<u32>(p + 0x28, 0x80);
            let mut blob = 0u64;
            let mut err_blob = 0u64;
            let mut out_rs = 0u64;
            let hr = (self.title.d3d12_serialize_root_sig)(
                p as u64,
                (&mut blob as *mut u64) as u64,
                (&mut err_blob as *mut u64) as u64,
            );
            (self.title.check_hr)(hr);
            if hr < 0 {
                let vtbl = rd::<usize>(err_blob as usize);
                let rel: ComReleaseFn = std::mem::transmute(rd::<usize>(vtbl + 0x10));
                rel(err_blob);
                return 0;
            }
            let b_vtbl = rd::<usize>(blob as usize);
            let get_size: BlobSizeFn = std::mem::transmute(rd::<usize>(b_vtbl + 0x20));
            let _ = get_size(blob);
            let b_vtbl2 = rd::<usize>(blob as usize);
            let get_ptr: BlobPtrFn = std::mem::transmute(rd::<usize>(b_vtbl2 + 0x18));
            let data_ptr = get_ptr(blob);
            let key = rd::<u32>(desc as usize);
            let hr2 = (self.title.create_root_sig_cached)(
                key,
                data_ptr,
                (&mut out_rs as *mut u64) as u64,
            );
            (self.title.check_hr)(hr2);
            if err_blob != 0 {
                let vtbl = rd::<usize>(err_blob as usize);
                let rel: ComReleaseFn = std::mem::transmute(rd::<usize>(vtbl + 0x10));
                rel(err_blob);
            }
            if blob != 0 {
                let vtbl = rd::<usize>(blob as usize);
                let rel: ComReleaseFn = std::mem::transmute(rd::<usize>(vtbl + 0x10));
                rel(blob);
            }
            out_rs
        }
    }

    pub unsafe fn run_frame_statistics_poll(&self, token: u64, frame_id: u64) {
        unsafe {
            let idx = rd::<u32>(self.at.frame_token_ring_idx) as usize;
            let old_token = rd::<u64>(self.at.frame_token_ring + idx * 8);
            let old_id = rd::<u64>(self.at.frame_id_ring + idx * 8);
            wr::<u64>(self.at.frame_id_ring + idx * 8, frame_id);
            wr::<u64>(self.at.frame_token_ring + idx * 8, token);
            wr::<u32>(self.at.frame_token_ring_idx, ((idx as u32).wrapping_add(1)) & 3);
            if old_token == 0 {
                return;
            }
            let dev = rd::<*mut c_void>(self.at.device);
            let mut count = 6u32;
            let mut events = [0u8; 6 * 0x38];
            let hr = (self.bridge.get_frame_statistics_x)(
                dev,
                old_token,
                0x1_1100,
                &mut count,
                events.as_mut_ptr().cast(),
            );
            if hr == 0 && count != 0 {
                let mut i = 0usize;
                while i < count as usize {
                    let base = events.as_ptr() as usize + i * 0x38;
                    let kind = rd::<u32>(base);
                    if kind == 0x1000 && rd::<u8>(base + 8) == 0 {
                        (self.title.frame_notify)(old_id, 9, rd::<u64>(base + 0x18));
                    } else if kind == 0x10000 && rd::<u8>(base + 8) == 0 {
                        (self.title.frame_notify)(old_id, 10, rd::<u64>(base + 0x18));
                    }
                    i += 1;
                }
            }
        }
    }

    pub unsafe fn run_frame_begin_freq_and_markers(&self, tls_block: usize) {
        unsafe {
            let queue = rd::<*mut c_void>(self.at.gfx_queue);
            let frame_val = rd::<u32>(self.at.fence_value);
            let mut freq = 0u64;
            let hr = (self.bridge.queue_get_timestamp_frequency)(queue, &mut freq);
            (self.title.check_hr)(hr);
            if hr >= 0 && freq != 0 {
                let ms_per_tick = 1000.0f32 / (freq as f32);
                wr::<f32>(self.at.gpu_ms_per_tick, ms_per_tick);
            }
            (self.title.frame_stats_begin_helper)();
            let slot_ptr = self.at.scratch_slot_buf + (((frame_val & 1) as usize) << 7);
            std::ptr::write_bytes(slot_ptr as *mut u8, 0xff, 0x80);
            wr::<u64>(self.at.scratch_cur_ptr, slot_ptr as u64);
            (self.title.scratch_flip_notify)(rd::<u64>(self.at.scratch_owner));
            let ctx = rd::<usize>(tls_block + 0x12a8);
            (self.title.ctx_begin_marker)(ctx as u64, rd::<u64>(ctx + 0x12198));
            let saved = rd::<u32>(ctx + 0x32144);
            wr::<u32>(ctx + 0x32144, 0);
            (self.title.ctx_write_frame_marker)(ctx as u64, frame_val);
            wr::<u32>(ctx + 0x32144, saved);
            (self.title.frame_markers_flush)();
            (self.title.frame_notify)(rd::<u64>(self.at.frame_current_id), 7, 0);
            let pacing_on = rd::<u8>(self.at.frame_pacing_enabled) != 0;
            let cur_id = rd::<u64>(self.at.frame_current_id);
            let final_token = if pacing_on {
                if cur_id == u64::MAX {
                    (self.title.trap)();
                    (self.title.frame_statistics_poll)(0, rd::<u64>(self.at.frame_current_id));
                    0u64
                } else {
                    let slot = (cur_id as usize) & 0x0f;
                    let tok = rd::<u64>(self.at.frame_slots + slot * 0x90 + 8);
                    if tok == 0 {
                        (self.title.trap)();
                        (self.title.frame_statistics_poll)(0, rd::<u64>(self.at.frame_current_id));
                        0u64
                    } else {
                        (self.title.frame_statistics_poll)(tok, cur_id);
                        tok
                    }
                }
            } else if cur_id == u64::MAX {
                0u64
            } else {
                let slot = (cur_id as usize) & 0x0f;
                let tok = rd::<u64>(self.at.frame_slots + slot * 0x90 + 8);
                if tok == 0 {
                    0u64
                } else {
                    (self.title.frame_statistics_poll)(tok, cur_id);
                    tok
                }
            };
            (self.title.frame_stats_end_helper)(final_token);
        }
    }

    pub unsafe fn run_rt_prebuild_info(
        &self,
        geoms: u64,
        count_and_flags: u32,
        out_result: u64,
        out_scratch: u64,
    ) {
        type RtPrebuildFn = unsafe extern "win64" fn(u64, *const u8, u64, *mut u64);
        unsafe {
            let mode_bits = ((count_and_flags >> 26) & 3) as usize;
            let flag_bits = (count_and_flags >> 29) & 3;
            let count = (count_and_flags & 0x03ff_ffff) as usize;
            let flags = flag_bits | RT_FLAG_TABLE[mode_bits];
            let mut descs = vec![0u8; count * 0x38];
            for i in 0..count {
                let src = geoms as usize + i * 0x30;
                let dst = descs.as_mut_ptr() as usize + i * 0x38;
                wr::<u32>(dst, 0);
                wr::<u32>(dst + 0x04, (rd::<u32>(src) >> 1) & 1);
                wr::<u64>(dst + 0x08, if rd::<u64>(src + 0x28) != 0 { u64::MAX } else { 0 });
                let mut idx_fmt = rd::<u8>(src + 0x19) as u32;
                if idx_fmt == 0x35 {
                    idx_fmt = 0x39;
                }
                wr::<u32>(dst + 0x10, idx_fmt);
                wr::<u32>(dst + 0x14, rd::<u8>(src + 0x18) as u32);
                wr::<u32>(dst + 0x18, rd::<u32>(src + 0x20));
                wr::<u32>(dst + 0x1c, rd::<u32>(src + 0x1c));
                wr::<u64>(dst + 0x20, rd::<u64>(src + 0x10));
                wr::<u64>(
                    dst + 0x28,
                    (rd::<u32>(src + 0x24) as u64).wrapping_add(rd::<u64>(src + 0x08)),
                );
                wr::<u64>(dst + 0x30, rd::<u16>(src + 0x1a) as u64);
            }
            let mut inputs = [0u8; 24];
            let inp = inputs.as_mut_ptr() as usize;
            wr::<u32>(inp, 1);
            wr::<u32>(inp + 4, flags);
            wr::<u32>(inp + 8, count as u32);
            wr::<u32>(inp + 12, 0);
            wr::<u64>(inp + 16, descs.as_ptr() as u64);
            let mut info = [0u64; 3];
            let fn_addr = rd::<usize>(self.at.iat_rt_prebuild);
            if fn_addr != 0 {
                let prebuild: RtPrebuildFn = std::mem::transmute(fn_addr);
                prebuild(rd::<u64>(self.at.rt_device_ctx), inputs.as_ptr(), 0, info.as_mut_ptr());
            }
            wr::<u64>(out_result as usize, info[0]);
            wr::<u64>(out_scratch as usize, info[1]);
        }
    }

    pub unsafe fn run_deferred_free_enqueue(&self, slot: u64, size: u64) {
        unsafe {
            let slot_p = slot as usize;
            let cutoff = rd::<u32>(self.at.fence_value).wrapping_sub(3);
            let item_fence = rd::<u64>(slot_p + 8);
            if item_fence <= cutoff as u64 {
                (self.title.deferred_free_immediate)(rd::<u64>(slot_p), size, 0x10);
                return;
            }
            (self.title.lock_mutex)(self.at.deferred_free_mutex as u64);
            let diff = rd::<u32>(slot_p + 8).wrapping_sub(cutoff);
            let delta = diff.min(2);
            let b_count = rd::<u32>(self.at.deferred_free_bucket_count);
            let head = rd::<u8>(self.at.deferred_free_ring_head) as u32;
            let bucket = if b_count != 0 { head.wrapping_add(delta) % b_count } else { 0 };
            let vec_p = self.at.deferred_free_buckets + (bucket as usize) * 0x10;
            let entry_lo = rd::<u64>(slot_p);
            let entry_hi = rd::<u64>(slot_p + 8);
            let len = rd::<u32>(vec_p + 4);
            let cap = rd::<u32>(vec_p);
            if len == cap {
                let grow = if len >= 2 { len >> 1 } else { 1 };
                let new_cap = len.wrapping_add(grow);
                let new_buf = (self.title.alloc_aligned)(8, (new_cap as u64) << 5);
                let cur_len = rd::<u32>(vec_p + 4);
                let old_buf = rd::<u64>(vec_p + 8);
                if cur_len != 0 {
                    (self.title.memcpy)(new_buf, old_buf, (cur_len as u64) << 5);
                }
                if old_buf != 0 {
                    (self.title.free_obj)(old_buf);
                }
                wr::<u64>(vec_p + 8, new_buf);
                wr::<u32>(vec_p, new_cap);
            }
            let cur_len = rd::<u32>(vec_p + 4);
            let buf = rd::<u64>(vec_p + 8);
            wr::<u32>(vec_p + 4, cur_len.wrapping_add(1));
            let dst = buf as usize + (cur_len as usize) * 0x20;
            wr::<u64>(dst, entry_lo);
            wr::<u64>(dst + 8, entry_hi);
            wr::<u64>(dst + 0x10, size);
            wr::<u64>(dst + 0x18, 0x10);
            (self.title.unlock_mutex)(self.at.deferred_free_mutex as u64);
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct BeforeB2 {
    pub fence_value: u32,
    pub ring_idx: u32,
    pub old_token: u64,
    pub ring_seg1: u64,
    pub ring_seg2: u64,
    pub paged_free_cnt: u64,
    pub paged_end: usize,
    pub desc_w: u64,
    pub desc_h: u32,
    pub desc_fmt: u32,
    pub cfg_target_fps: u16,
    pub cfg_interval_byte: u8,
    pub cfg_origin_mode: u8,
    pub cfg_origin_us: u32,
    pub refresh_num: u32,
    pub refresh_den: u32,
    pub display_mode_row: u8,
    pub deferred_bucket_len: u32,
    pub deferred_bucket_idx: u32,
    pub deferred_is_immediate: bool,
}

pub fn snapshot(
    mem: &impl Memory,
    at: &AddressesB2,
    kind: Step5B2Kind,
    args: &[u64],
) -> BeforeB2 {
    let mut b = BeforeB2::default();
    match kind {
        Step5B2Kind::TexAllocInfo => {
            let desc = args[1] as usize;
            if desc != 0 {
                b.desc_w = mem.u64(desc + 0x10);
                b.desc_h = mem.u32(desc + 0x18);
                b.desc_fmt = mem.u32(desc + 0x20);
            }
        }
        Step5B2Kind::GfxCtxBeginFrame => {
            b.ring_seg1 = mem.u64(at.ring_seg1_base);
            b.ring_seg2 = mem.u64(at.ring_seg2_base);
        }
        Step5B2Kind::XmemMapPagedPoolSlot => {
            b.paged_free_cnt = mem.u64(at.paged_pool_free_cnt);
            b.paged_end = mem.u64(at.paged_pool_end) as usize;
        }
        Step5B2Kind::FrameIntervalConfigure => {
            let cfg = args[0] as usize;
            if cfg != 0 {
                b.cfg_target_fps = mem.u16(cfg);
                b.cfg_interval_byte = mem.u8(cfg + 2);
                b.cfg_origin_mode = mem.u8(cfg + 3);
                b.cfg_origin_us = mem.u32(cfg + 4);
                b.refresh_num = mem.u32(at.refresh_num);
                b.refresh_den = mem.u32(at.refresh_den);
                b.display_mode_row = mem.u8(at.display_mode_row);
            }
        }
        Step5B2Kind::FrameStatisticsPoll => {
            let idx = mem.u32(at.frame_token_ring_idx);
            b.ring_idx = idx;
            b.old_token = mem.u64(at.frame_token_ring + (idx as usize) * 8);
        }
        Step5B2Kind::FrameBeginFreqAndMarkers => {
            b.fence_value = mem.u32(at.fence_value);
        }
        Step5B2Kind::DeferredFreeEnqueue => {
            let slot = args[0] as usize;
            if slot != 0 {
                let cutoff = mem.u32(at.fence_value).wrapping_sub(3);
                let item_fence = mem.u64(slot + 8);
                b.deferred_is_immediate = item_fence <= cutoff as u64;
                if !b.deferred_is_immediate {
                    let delta = (mem.u32(slot + 8).wrapping_sub(cutoff)).min(2);
                    let b_count = mem.u32(at.deferred_free_bucket_count);
                    let head = mem.u8(at.deferred_free_ring_head) as u32;
                    let bucket = if b_count != 0 { head.wrapping_add(delta) % b_count } else { 0 };
                    b.deferred_bucket_idx = bucket;
                    b.deferred_bucket_len =
                        mem.u32(at.deferred_free_buckets + (bucket as usize) * 0x10 + 4);
                }
            }
        }
        _ => {}
    }
    b
}

pub fn expected_device(
    kind: Step5B2Kind,
    before: &BeforeB2,
) -> Option<Vec<Named>> {
    match kind {
        Step5B2Kind::FrameIntervalConfigure => {
            let (_, interval_us, period, offset) = compute_frame_interval_params(
                before.cfg_target_fps,
                before.cfg_interval_byte,
                before.cfg_origin_mode,
                before.cfg_origin_us,
                before.refresh_num,
                before.refresh_den,
                before.display_mode_row,
            );
            Some(vec![
                (
                    "SetFrameIntervalX",
                    scalars([
                        ("output", 0),
                        ("interval_us", interval_us as u64),
                        ("period", period as u64),
                        ("flags", 0),
                    ]),
                ),
                (
                    "ScheduleFrameEventX",
                    scalars([("kind", 0), ("offset", offset as u64), ("list", 0), ("flags", 0)]),
                ),
            ])
        }
        Step5B2Kind::FrameStatisticsPoll => {
            if before.old_token == 0 {
                Some(Vec::new())
            } else {
                Some(vec![(
                    "GetFrameStatisticsX",
                    scalars([("token", before.old_token), ("kinds", 0x1_1100)]),
                )])
            }
        }
        _ => None,
    }
}

pub fn decode_device(call: &DeviceCall, _mem: &dyn Memory) -> Named {
    match call.slot {
        device_slot::SET_FRAME_INTERVAL_X => (
            "SetFrameIntervalX",
            scalars([
                ("output", call.args[0]),
                ("interval_us", call.args[1] as u32 as u64),
                ("period", call.args[2] as u32 as u64),
                ("flags", call.args[3] as u32 as u64),
            ]),
        ),
        device_slot::SCHEDULE_FRAME_EVENT_X => (
            "ScheduleFrameEventX",
            scalars([
                ("kind", call.args[0] as u32 as u64),
                ("offset", call.args[1] as u32 as u64),
                ("list", call.args[2]),
                ("flags", call.args[3] as u32 as u64),
            ]),
        ),
        device_slot::GET_FRAME_STATISTICS_X => (
            "GetFrameStatisticsX",
            scalars([("token", call.args[0]), ("kinds", call.args[1] as u32 as u64)]),
        ),
        _ => ("DeviceUnknown", scalars([("arg0", call.args[0])])),
    }
}

pub fn verify_state(
    mem: &impl Memory,
    at: &AddressesB2,
    kind: Step5B2Kind,
    args: &[u64],
    before: &BeforeB2,
    result: u64,
) -> StateCheck {
    let mut drifts = Vec::new();
    let mut eq = |field: &'static str, native: u64, xbox: u64| {
        if native != xbox {
            drifts.push(Drift { command: 0, field, element: 0, native, xbox });
        }
    };
    match kind {
        Step5B2Kind::SlabBitmapAlloc => {
            let out = args[0] as usize;
            if out == 0 {
                return StateCheck::Unverified;
            }
            eq("out_hi_zero", 0, mem.u64(out + 8));
        }
        Step5B2Kind::TexAllocInfo => {
            let out = args[0] as usize;
            let desc = args[1] as usize;
            if out == 0 || desc == 0 {
                return StateCheck::Unverified;
            }
            if is_bc_format(before.desc_fmt) {
                eq("desc_w_bc", before.desc_w.wrapping_add(3) & !3, mem.u64(desc + 0x10));
                eq("desc_h_bc", (before.desc_h.wrapping_add(3) & !3) as u64, mem.u32(desc + 0x18) as u64);
            }
            eq("alloc_hi_zero", 0, mem.u32(out + 4) as u64);
        }
        Step5B2Kind::TexCreateOrReuse => {
            let desc = args[1] as usize;
            let flags = args.get(5).copied().unwrap_or(0) as u32;
            if result != 0 && desc != 0 && (flags & 8) != 0 {
                let view = mem.u64(result as usize + 0x28) as usize;
                if view == 0 {
                    return StateCheck::Unverified;
                }
                let expected_tag = view_tag_for_tex_desc(
                    mem.u8(desc + 6),
                    mem.u16(desc + 4),
                    mem.u8(desc + 9),
                    mem.u8(desc + 0x0d),
                );
                eq("view_owner", result, mem.u64(view + 0x08));
                eq("view_tag", expected_tag as u64, mem.u8(view + 0x10) as u64);
                eq("view_sentinel_lo", u32::MAX as u64, mem.u32(view + 0x12) as u64);
                eq("view_sentinel_hi", u16::MAX as u64, mem.u16(view + 0x16) as u64);
            }
        }
        Step5B2Kind::XmemUnmapScatterBatch => {
            eq("scatter_unmap_count", 0, mem.u32(at.scatter_unmap_count) as u64);
        }
        Step5B2Kind::GfxCtxBeginFrame => {
            let ctx = args[0] as usize;
            if ctx == 0 {
                return StateCheck::Unverified;
            }
            eq("frame_marker", at.gfx_frame_marker as u64, mem.u64(ctx + 0x12198));
            if (result as u8) != 0 {
                eq("flag_0c", 0, mem.u8(ctx + 0x0c) as u64);
                eq("ring_seg1", before.ring_seg1, mem.u64(ctx + 0x126b8));
                eq("ring_seg2", before.ring_seg2, mem.u64(ctx + 0x126d0));
                eq("vb_ptr_zero", 0, mem.u64(ctx + 0x126b0));
                eq("cached_47a20", 0, mem.u16(ctx + 0x47a20) as u64);
                eq("cached_47a28", 0, mem.u64(ctx + 0x47a28));
                eq("cached_47a30", 0, mem.u32(ctx + 0x47a30) as u64);
            }
        }
        Step5B2Kind::XmemMapPagedPoolSlot => {
            let expected_ret = u64::from(before.paged_free_cnt != 0);
            eq("mapped_ret", expected_ret, (result as u8) as u64);
            if before.paged_free_cnt != 0 {
                eq("free_cnt", before.paged_free_cnt - 1, mem.u64(at.paged_pool_free_cnt));
                eq("end_ptr", (before.paged_end + 8) as u64, mem.u64(at.paged_pool_end));
            }
        }
        Step5B2Kind::BuildTexResDesc1 | Step5B2Kind::BuildTexResDesc => {
            let out = args[0] as usize;
            let desc = args[1] as usize;
            if out == 0 || desc == 0 {
                return StateCheck::Unverified;
            }
            let kind_b = mem.u8(desc + 6);
            let expected_dim = match kind_b {
                0 => 2u64,
                3 => 4u64,
                _ => 3u64,
            };
            eq("dim", expected_dim, mem.u32(out) as u64);
            eq("align_zero", 0, mem.u64(out + 8));
            eq("mips", mem.u8(desc + 0x0a) as u64, mem.u16(out + 0x1e) as u64);
        }
        Step5B2Kind::FrameStatisticsPoll => {
            let next_idx = (before.ring_idx.wrapping_add(1)) & 3;
            eq("ring_idx", next_idx as u64, mem.u32(at.frame_token_ring_idx) as u64);
            eq("stored_token", args[0], mem.u64(at.frame_token_ring + (before.ring_idx as usize) * 8));
            eq("stored_id", args[1], mem.u64(at.frame_id_ring + (before.ring_idx as usize) * 8));
        }
        Step5B2Kind::FrameBeginFreqAndMarkers => {
            let expected_ptr = (at.scratch_slot_buf + (((before.fence_value & 1) as usize) << 7)) as u64;
            eq("scratch_cur_ptr", expected_ptr, mem.u64(at.scratch_cur_ptr));
        }
        Step5B2Kind::DeferredFreeEnqueue => {
            if !before.deferred_is_immediate {
                let vec_p = at.deferred_free_buckets + (before.deferred_bucket_idx as usize) * 0x10;
                eq("bucket_len", before.deferred_bucket_len.wrapping_add(1) as u64, mem.u32(vec_p + 4) as u64);
            }
        }
        Step5B2Kind::XmemReserveGpu2m => {
            if result == 0 {
                return StateCheck::Unverified;
            }
        }
        Step5B2Kind::Heap0Free
        | Step5B2Kind::Heap2Alloc
        | Step5B2Kind::Heap2Free
        | Step5B2Kind::Heap0Alloc
        | Step5B2Kind::XgCopySubresources
        | Step5B2Kind::XmemTrimWorkingSet
        | Step5B2Kind::Low4gUnmapRegions
        | Step5B2Kind::DeviceOomDump
        | Step5B2Kind::FrameIntervalConfigure
        | Step5B2Kind::CreateEmptyRootSig
        | Step5B2Kind::RtPrebuildInfo => {}
    }
    if drifts.is_empty() { StateCheck::Matched } else { StateCheck::Mismatched(drifts) }
}

pub mod entry {
    use super::rt;

    #[unsafe(naked)]
    pub unsafe extern "win64" fn slab_bitmap_alloc(out: u64, bytes: u64) {
        core::arch::naked_asm!("mov r8, [rsp]", "jmp {alloc}", alloc = sym slab_bitmap_alloc_for)
    }

    unsafe extern "win64" fn slab_bitmap_alloc_for(out: u64, bytes: u64, returns_to: usize) {
        unsafe { rt().run_slab_bitmap_alloc(out, bytes, returns_to, super::stop_without_material_block) }
    }

    pub unsafe extern "win64" fn tex_alloc_info(out: u64, desc: u64) {
        unsafe { rt().run_tex_alloc_info(out, desc) }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "win64" fn tex_create_or_reuse(
        name: u64,
        desc: u64,
        usage: u32,
        slot: u32,
        init_data: u64,
        flags: u32,
        extra_byte: u8,
        aux_ptr: u64,
        tag_ptr: u64,
        reuse: u64,
    ) -> u64 {
        unsafe {
            rt().run_tex_create_or_reuse(
                name, desc, usage, slot, init_data, flags, extra_byte, aux_ptr, tag_ptr, reuse,
            )
        }
    }

    pub unsafe extern "win64" fn xmem_unmap_scatter_batch() {
        unsafe { rt().run_xmem_unmap_scatter_batch() }
    }

    pub unsafe extern "win64" fn heap0_free(ptr: u64) {
        unsafe { rt().run_heap0_free(ptr) }
    }

    pub unsafe extern "win64" fn build_tex_res_desc1(
        out: u64,
        desc: u64,
        flag_r8: u8,
        flags: u32,
        extra: u8,
    ) {
        unsafe { rt().run_build_tex_res_desc1(out, desc, flag_r8, flags, extra) }
    }

    pub unsafe extern "win64" fn xg_copy_subresources(dst: u64, src: u64, tex_desc: u64, xg_desc: u64) {
        unsafe { rt().run_xg_copy_subresources(dst, src, tex_desc, xg_desc) }
    }

    pub unsafe extern "win64" fn gfx_ctx_begin_frame(ctx: u64, flags: u32) -> u8 {
        unsafe { rt().run_gfx_ctx_begin_frame(ctx, flags) }
    }

    pub unsafe extern "win64" fn xmem_trim_working_set() {
        unsafe { rt().run_xmem_trim_working_set() }
    }

    pub unsafe extern "win64" fn xmem_reserve_gpu_2m(size: u64) -> u64 {
        unsafe { rt().run_xmem_reserve_gpu_2m(size) }
    }

    pub unsafe extern "win64" fn xmem_map_paged_pool_slot(va: u64) -> u8 {
        unsafe { rt().run_xmem_map_paged_pool_slot(va) }
    }

    pub unsafe extern "win64" fn heap2_alloc(size: u64, align: u64) -> u64 {
        unsafe { rt().run_heap2_alloc(size, align) }
    }

    pub unsafe extern "win64" fn heap2_free(ptr: u64) {
        unsafe { rt().run_heap2_free(ptr) }
    }

    pub unsafe extern "win64" fn low4g_unmap_regions() {
        unsafe { rt().run_low4g_unmap_regions() }
    }

    pub unsafe extern "win64" fn device_oom_dump() {
        unsafe { rt().run_device_oom_dump() }
    }

    pub unsafe extern "win64" fn heap0_alloc(size: u64, align: u64) -> u64 {
        unsafe { rt().run_heap0_alloc(size, align) }
    }

    pub unsafe extern "win64" fn frame_interval_configure(cfg: u64) {
        unsafe { rt().run_frame_interval_configure(cfg) }
    }

    pub unsafe extern "win64" fn create_empty_root_sig(desc: u64) -> u64 {
        unsafe { rt().run_create_empty_root_sig(desc) }
    }

    pub unsafe extern "win64" fn frame_statistics_poll(token: u64, frame_id: u64) {
        unsafe { rt().run_frame_statistics_poll(token, frame_id) }
    }

    pub unsafe extern "win64" fn frame_begin_freq_and_markers() {
        unsafe {
            let tls_block = crate::sync::current_title_tls_block() as usize;
            rt().run_frame_begin_freq_and_markers(tls_block);
        }
    }

    pub unsafe extern "win64" fn build_tex_res_desc(out: u64, desc: u64, flags: u32, extra: u8) {
        unsafe { rt().run_build_tex_res_desc(out, desc, flags, extra) }
    }

    pub unsafe extern "win64" fn rt_prebuild_info(
        geoms: u64,
        count_and_flags: u32,
        out_result: u64,
        out_scratch: u64,
    ) {
        unsafe { rt().run_rt_prebuild_info(geoms, count_and_flags, out_result, out_scratch) }
    }

    pub unsafe extern "win64" fn deferred_free_enqueue(slot: u64, size: u64) {
        unsafe { rt().run_deferred_free_enqueue(slot, size) }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step5B2Target {
    pub baked: Baked,
    pub kind: Step5B2Kind,
    pub verify_len: usize,
    pub fallback_len: Option<usize>,
}

impl Step5B2Target {
    pub const fn verify_prologue(&self) -> &[u8] {
        self.baked.prologue.split_at(self.verify_len).0
    }
}

pub const NATIVE_TARGET_COUNT: usize = 23;

pub static NATIVE_TARGETS: [Step5B2Target; NATIVE_TARGET_COUNT] = [
    Step5B2Target {
        baked: Baked {
            rva: title_rva::SLAB_BITMAP_ALLOC,
            export: "nvi_sga_slab_bitmap_alloc_f9f00",
            prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x44, 0x8b, 0x0d, 0x6b, 0x42, 0x51, 0x07, 0x48, 0x83, 0xc2, 0x0f, 0x48, 0xc1, 0xea],
        },
        kind: Step5B2Kind::SlabBitmapAlloc,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B2Target {
        baked: Baked {
            rva: title_rva::TEX_ALLOC_INFO,
            export: "nvi_sga_tex_alloc_info_343e80",
            prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x48, 0x8b, 0x5a, 0x20, 0x4c, 0x8b, 0x62, 0x10, 0x8b],
        },
        kind: Step5B2Kind::TexAllocInfo,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B2Target {
        baked: Baked {
            rva: title_rva::TEX_CREATE_OR_REUSE,
            export: "nvi_sga_tex_create_or_reuse_34beb0",
            prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x68, 0x49, 0x89, 0xcc, 0x48, 0x89, 0xd1, 0x44, 0x89],
        },
        kind: Step5B2Kind::TexCreateOrReuse,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B2Target {
        baked: Baked {
            rva: title_rva::XMEM_UNMAP_SCATTER_BATCH,
            export: "nvi_sga_xmem_unmap_scatter_batch_b18dc0",
            prologue: [0x48, 0x83, 0xec, 0x28, 0x8b, 0x15, 0x2e, 0x71, 0x6a, 0x06, 0x48, 0x85, 0xd2, 0x75, 0x05, 0x48, 0x83, 0xc4, 0x28, 0xc3, 0x48, 0x8d, 0x0d, 0x25],
        },
        kind: Step5B2Kind::XmemUnmapScatterBatch,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B2Target {
        baked: Baked {
            rva: title_rva::HEAP0_FREE,
            export: "nvi_sga_heap0_free_bfae70",
            prologue: [0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0xce, 0x31, 0xc9, 0x31, 0xd2, 0xe8, 0x3f, 0xeb, 0x3c, 0x04, 0x48, 0x89, 0xc1, 0x48, 0x89, 0xf2, 0x48],
        },
        kind: Step5B2Kind::Heap0Free,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B2Target {
        baked: Baked {
            rva: title_rva::BUILD_TEX_RES_DESC1,
            export: "nvi_sga_build_tex_res_desc1_c4b030",
            prologue: [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x0f, 0xb6, 0x42, 0x06, 0x83, 0xf8, 0x03, 0x0f, 0x84, 0x9c, 0x02, 0x00],
        },
        kind: Step5B2Kind::BuildTexResDesc1,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B2Target {
        baked: Baked {
            rva: title_rva::XG_COPY_SUBRESOURCES,
            export: "nvi_sga_xg_copy_subresources_16f7100",
            prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xec, 0x88, 0x00, 0x00, 0x00, 0xc4, 0xc1, 0x7c, 0x10, 0x01],
        },
        kind: Step5B2Kind::XgCopySubresources,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B2Target {
        baked: Baked {
            rva: title_rva::GFX_CTX_BEGIN_FRAME,
            export: "nvi_sga_gfx_ctx_begin_frame_1b4d9f0",
            prologue: [0x56, 0x53, 0x48, 0x83, 0xec, 0x28, 0x48, 0x8d, 0x05, 0x2b, 0x6e, 0xa5, 0x05, 0x48, 0x89, 0xce, 0x89, 0xd3, 0x48, 0x89, 0x81, 0x98, 0x21, 0x01],
        },
        kind: Step5B2Kind::GfxCtxBeginFrame,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B2Target {
        baked: Baked {
            rva: title_rva::XMEM_TRIM_WORKING_SET,
            export: "nvi_sga_xmem_trim_working_set_2215fd0",
            prologue: [0x48, 0x81, 0xec, 0x18, 0x01, 0x00, 0x00, 0xe8, 0x24, 0x9d, 0xd2, 0x03, 0x85, 0xc0, 0x75, 0x01, 0xcc, 0xc5, 0xf8, 0x57, 0xc0, 0x48, 0x8d, 0x94],
        },
        kind: Step5B2Kind::XmemTrimWorkingSet,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B2Target {
        baked: Baked {
            rva: title_rva::XMEM_RESERVE_GPU_2M,
            export: "nvi_sga_xmem_reserve_gpu_2m_2216390",
            prologue: [0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xca, 0x41, 0xb9, 0x21, 0x00, 0x00, 0x00, 0x31, 0xc9, 0x41, 0xb8, 0x00, 0x20, 0x40, 0x20, 0xc7, 0x44, 0x24],
        },
        kind: Step5B2Kind::XmemReserveGpu2m,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B2Target {
        baked: Baked {
            rva: title_rva::XMEM_MAP_PAGED_POOL_SLOT,
            export: "nvi_sga_xmem_map_paged_pool_slot_2216940",
            prologue: [0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce, 0x48, 0x8d, 0x0d, 0x65, 0xfa, 0xf9, 0x04, 0xe8, 0xe8, 0xe1, 0xde, 0xfd],
        },
        kind: Step5B2Kind::XmemMapPagedPoolSlot,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B2Target {
        baked: Baked {
            rva: title_rva::HEAP2_ALLOC,
            export: "nvi_sga_heap2_alloc_221ad20",
            prologue: [0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xcf, 0x48, 0x89, 0xd6, 0x31, 0xc9, 0xb2, 0x02, 0xe8, 0x8b, 0xec, 0xda, 0x02, 0x48, 0x89, 0xc1],
        },
        kind: Step5B2Kind::Heap2Alloc,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B2Target {
        baked: Baked {
            rva: title_rva::HEAP2_FREE,
            export: "nvi_sga_heap2_free_2472ef0",
            prologue: [0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0xce, 0x31, 0xc9, 0xb2, 0x02, 0xe8, 0xbf, 0x6a, 0xb5, 0x02, 0x48, 0x89, 0xc1, 0x48, 0x89, 0xf2, 0x48],
        },
        kind: Step5B2Kind::Heap2Free,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B2Target {
        baked: Baked {
            rva: title_rva::LOW4G_UNMAP_REGIONS,
            export: "nvi_sga_low4g_unmap_regions_2473090",
            prologue: [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0xe8, 0x20, 0x01, 0x00, 0x00, 0x48, 0x8b, 0x35, 0xd9, 0xc0, 0x16, 0x05, 0x48],
        },
        kind: Step5B2Kind::Low4gUnmapRegions,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B2Target {
        baked: Baked {
            rva: title_rva::DEVICE_OOM_DUMP,
            export: "nvi_sga_device_oom_dump_2474500",
            prologue: [0x56, 0x57, 0x48, 0x81, 0xec, 0x98, 0x00, 0x00, 0x00, 0x48, 0x8d, 0x0d, 0xc8, 0x32, 0x17, 0x05, 0xc6, 0x05, 0x09, 0x31, 0x17, 0x05, 0x01, 0xe8],
        },
        kind: Step5B2Kind::DeviceOomDump,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B2Target {
        baked: Baked {
            rva: title_rva::HEAP0_ALLOC,
            export: "nvi_sga_heap0_alloc_24746d0",
            prologue: [0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xd6, 0x48, 0x89, 0xcf, 0x31, 0xc9, 0x31, 0xd2, 0xe8, 0xdb, 0x52, 0xb5, 0x02, 0x48, 0x89, 0xc1],
        },
        kind: Step5B2Kind::Heap0Alloc,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B2Target {
        baked: Baked {
            rva: title_rva::FRAME_INTERVAL_CONFIGURE,
            export: "nvi_sga_frame_interval_configure_247ab10",
            prologue: [0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce, 0xe8, 0x82, 0x71, 0x00, 0x00, 0x0f, 0xb6, 0x7e, 0x02, 0x81, 0xff, 0xff, 0x00, 0x00, 0x00],
        },
        kind: Step5B2Kind::FrameIntervalConfigure,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B2Target {
        baked: Baked {
            rva: title_rva::CREATE_EMPTY_ROOT_SIG,
            export: "nvi_sga_create_empty_root_sig_247fc40",
            prologue: [0x56, 0x57, 0x48, 0x83, 0xec, 0x68, 0x48, 0x89, 0xce, 0x31, 0xc0, 0x48, 0x8d, 0x4c, 0x24, 0x38, 0x48, 0x8d, 0x54, 0x24, 0x20, 0x4c, 0x8d, 0x44],
        },
        kind: Step5B2Kind::CreateEmptyRootSig,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B2Target {
        baked: Baked {
            rva: title_rva::FRAME_STATISTICS_POLL,
            export: "nvi_sga_frame_statistics_poll_24826a0",
            prologue: [0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0x80, 0x01, 0x00, 0x00, 0x44, 0x8b, 0x05, 0xdf, 0xcb, 0x15, 0x05, 0x4c, 0x8d, 0x15, 0x28, 0xf3, 0x40, 0x04],
        },
        kind: Step5B2Kind::FrameStatisticsPoll,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B2Target {
        baked: Baked {
            rva: title_rva::FRAME_BEGIN_FREQ_AND_MARKERS,
            export: "nvi_sga_frame_begin_freq_and_markers_2484180",
            prologue: [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0x48, 0x8b, 0x0d, 0x6a, 0x5e, 0x2d, 0x06, 0x48, 0x8d, 0x7c, 0x24, 0x28, 0x8b, 0x35, 0x13, 0xf6, 0x4b],
        },
        kind: Step5B2Kind::FrameBeginFreqAndMarkers,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B2Target {
        baked: Baked {
            rva: title_rva::BUILD_TEX_RES_DESC,
            export: "nvi_sga_build_tex_res_desc_4ecc940",
            prologue: [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x0f, 0xb6, 0x42, 0x06, 0x85, 0xc0, 0x0f, 0x84, 0x31, 0x02, 0x00, 0x00],
        },
        kind: Step5B2Kind::BuildTexResDesc,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B2Target {
        baked: Baked {
            rva: title_rva::RT_PREBUILD_INFO,
            export: "nvi_sga_rt_prebuild_info_4ee2a00",
            prologue: [0x55, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x38, 0x48, 0x8d, 0x6c, 0x24, 0x30, 0xb8, 0x1a, 0x02, 0x00, 0x00, 0x4c, 0x89, 0xce, 0x41, 0xb9, 0x1d],
        },
        kind: Step5B2Kind::RtPrebuildInfo,
        verify_len: 24,
        fallback_len: None,
    },
    Step5B2Target {
        baked: Baked {
            rva: title_rva::DEFERRED_FREE_ENQUEUE,
            export: "nvi_sga_deferred_free_enqueue_4fb0200",
            prologue: [0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x38, 0x8b, 0x35, 0x9d, 0x35, 0x99, 0x05, 0x83, 0xc6, 0xfd, 0x48, 0x39, 0x71, 0x08, 0x77, 0x17],
        },
        kind: Step5B2Kind::DeferredFreeEnqueue,
        verify_len: 24,
        fallback_len: None,
    },
];

pub fn is_tls_independent_rva(rva: usize) -> bool {
    NATIVE_TARGETS.iter().any(|t| t.baked.rva == rva && t.kind.tls_independent())
}

pub fn native_entry(rva: usize) -> Option<usize> {
    Some(match rva {
        title_rva::SLAB_BITMAP_ALLOC => entry::slab_bitmap_alloc as *const () as usize,
        title_rva::TEX_ALLOC_INFO => entry::tex_alloc_info as *const () as usize,
        title_rva::TEX_CREATE_OR_REUSE => entry::tex_create_or_reuse as *const () as usize,
        title_rva::XMEM_UNMAP_SCATTER_BATCH => entry::xmem_unmap_scatter_batch as *const () as usize,
        title_rva::HEAP0_FREE => entry::heap0_free as *const () as usize,
        title_rva::BUILD_TEX_RES_DESC1 => entry::build_tex_res_desc1 as *const () as usize,
        title_rva::XG_COPY_SUBRESOURCES => entry::xg_copy_subresources as *const () as usize,
        title_rva::GFX_CTX_BEGIN_FRAME => entry::gfx_ctx_begin_frame as *const () as usize,
        title_rva::XMEM_TRIM_WORKING_SET => entry::xmem_trim_working_set as *const () as usize,
        title_rva::XMEM_RESERVE_GPU_2M => entry::xmem_reserve_gpu_2m as *const () as usize,
        title_rva::XMEM_MAP_PAGED_POOL_SLOT => entry::xmem_map_paged_pool_slot as *const () as usize,
        title_rva::HEAP2_ALLOC => entry::heap2_alloc as *const () as usize,
        title_rva::HEAP2_FREE => entry::heap2_free as *const () as usize,
        title_rva::LOW4G_UNMAP_REGIONS => entry::low4g_unmap_regions as *const () as usize,
        title_rva::DEVICE_OOM_DUMP => entry::device_oom_dump as *const () as usize,
        title_rva::HEAP0_ALLOC => entry::heap0_alloc as *const () as usize,
        title_rva::FRAME_INTERVAL_CONFIGURE => entry::frame_interval_configure as *const () as usize,
        title_rva::CREATE_EMPTY_ROOT_SIG => entry::create_empty_root_sig as *const () as usize,
        title_rva::FRAME_STATISTICS_POLL => entry::frame_statistics_poll as *const () as usize,
        title_rva::FRAME_BEGIN_FREQ_AND_MARKERS => {
            entry::frame_begin_freq_and_markers as *const () as usize
        }
        title_rva::BUILD_TEX_RES_DESC => entry::build_tex_res_desc as *const () as usize,
        title_rva::RT_PREBUILD_INFO => entry::rt_prebuild_info as *const () as usize,
        title_rva::DEFERRED_FREE_ENQUEUE => entry::deferred_free_enqueue as *const () as usize,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sga_record::ProcessMemory;
    use std::cell::RefCell;
    use std::collections::BTreeSet;

    thread_local! {
        static LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
        static MOCK_U64: RefCell<u64> = const { RefCell::new(0x1234_0000) };
        static MOCK_U32: RefCell<u32> = const { RefCell::new(1) };
        static MOCK_I32: RefCell<i32> = const { RefCell::new(0) };
        static MOCK_ALLOC_INFO: RefCell<[u64; 2]> = const { RefCell::new([0x4000, 0x1000]) };
        static MOCK_STATS: RefCell<Vec<(u32, u8, u64)>> = const { RefCell::new(Vec::new()) };
        static MOCK_BPP: RefCell<u32> = const { RefCell::new(32) };
        static MOCK_VALIDATE: RefCell<u8> = const { RefCell::new(1) };
        static MOCK_CREATE_RES: RefCell<u8> = const { RefCell::new(1) };
        static MOCK_WRITE_SRV: RefCell<u8> = const { RefCell::new(1) };
        static MOCK_TEX_OBJ: RefCell<u64> = const { RefCell::new(0) };
        static MOCK_ALLOC_BUF: RefCell<u64> = const { RefCell::new(0) };
    }

    fn log(s: String) {
        LOG.with(|l| l.borrow_mut().push(s));
    }

    pub(super) fn take_log() -> Vec<String> {
        LOG.with(|l| std::mem::take(&mut *l.borrow_mut()))
    }

    pub(super) fn leak_zeroed(bytes: usize) -> usize {
        let raw = vec![0u64; bytes.div_ceil(8)].into_boxed_slice();
        let ptr = raw.as_ptr() as usize;
        std::mem::forget(raw);
        ptr
    }

    unsafe extern "win64" fn m_lock(m: u64) { log(format!("lock:{m:#x}")); }
    unsafe extern "win64" fn m_unlock(m: u64) { log(format!("unlock:{m:#x}")); }
    unsafe extern "win64" fn m_heap_free(a: u64, p: u64) { log(format!("heap_free:{a:#x}:{p:#x}")); }
    unsafe extern "win64" fn m_heap_alloc(a: u64, s: u64, al: u64) -> u64 {
        log(format!("heap_alloc:{a:#x}:{s:#x}:{al:#x}"));
        MOCK_U64.with(|v| *v.borrow())
    }
    unsafe extern "win64" fn m_get_alloc(a: u32, b: u8) -> u64 {
        log(format!("get_alloc:{a}:{b}"));
        0xaaaa_0000 + b as u64
    }
    unsafe extern "win64" fn m_tex_init(p: u64) { log(format!("tex_init:{p:#x}")); }
    unsafe extern "win64" fn m_tex_cfg(t: u64, _d: u64, u: u32, f: u32, e: u8, s: u32, a: u64) {
        log(format!("tex_cfg:{t:#x}:{u}:{f:#x}:{e}:{s}:{a:#x}"));
    }
    unsafe extern "win64" fn m_tex_track(t: u64, m: u32, a: u32, f: u32) {
        log(format!("tex_track:{t:#x}:{m}:{a}:{f:#x}"));
    }
    unsafe extern "win64" fn m_frame_notify(id: u64, ev: u8, ts: u64) {
        log(format!("notify:{id:#x}:{ev}:{ts:#x}"));
    }
    unsafe extern "win64" fn m_oom_prep() { log("oom_prep".into()); }
    unsafe extern "win64" fn m_subres_off(_d: u64, mip: u32, sl: u32) -> u32 {
        (sl << 8) + mip * 0x10
    }
    unsafe extern "win64" fn m_create_rs(key: u32, ptr: u64, out: u64) -> i32 {
        log(format!("create_rs:{key:#x}:{ptr:#x}"));
        unsafe { wr::<u64>(out as usize, 0xbeef_1111) };
        0
    }
    unsafe extern "win64" fn m_xg_row(w: u16, fmt: u8, mip: u32) -> u32 {
        ((w as u32) >> mip).max(1) + (fmt as u32)
    }
    unsafe extern "win64" fn m_xg_slice(_d: u64, mip: u32) -> u32 { 0x100 + mip }
    unsafe extern "win64" fn m_tex_create_res(t: u64, init: u64) -> u8 {
        log(format!("tex_create_res:{t:#x}:{init:#x}"));
        MOCK_CREATE_RES.with(|v| *v.borrow())
    }
    unsafe extern "win64" fn m_cmdbuf_reset(cb: u64) -> u8 {
        log(format!("cmdbuf_reset:{cb:#x}"));
        MOCK_U32.with(|v| *v.borrow() as u8)
    }
    unsafe extern "win64" fn m_markers_flush() { log("markers_flush".into()); }
    unsafe extern "win64" fn m_low4g_rel() { log("low4g_rel".into()); }
    unsafe extern "win64" fn m_tex_val(_d: u64) -> u8 { MOCK_VALIDATE.with(|v| *v.borrow()) }
    unsafe extern "win64" fn m_disp_query() { log("disp_query".into()); }
    unsafe extern "win64" fn m_interval_state(i: u32) { log(format!("interval_state:{i}")); }
    unsafe extern "win64" fn m_stats_begin() { log("stats_begin".into()); }
    unsafe extern "win64" fn m_stats_end(t: u64) { log(format!("stats_end:{t:#x}")); }
    unsafe extern "win64" fn m_free_obj(p: u64) { log(format!("free_obj:{p:#x}")); }
    unsafe extern "win64" fn m_alloc_aligned(a: u32, sz: u64) -> u64 {
        log(format!("alloc_aligned:{a}:{sz:#x}"));
        let p = MOCK_ALLOC_BUF.with(|v| *v.borrow());
        if p != 0 { p } else { leak_zeroed(sz as usize) as u64 }
    }
    unsafe extern "win64" fn m_fmt_bpp(_f: u32) -> u32 { MOCK_BPP.with(|v| *v.borrow()) }
    unsafe extern "win64" fn m_ctx_marker(c: u64, m: u64) { log(format!("ctx_marker:{c:#x}:{m:#x}")); }
    unsafe extern "win64" fn m_check_hr(hr: i32) { log(format!("check_hr:{hr:#x}")); }
    unsafe extern "win64" fn m_write_fmarker(c: u64, f: u32) { log(format!("write_fmarker:{c:#x}:{f}")); }
    unsafe extern "win64" fn m_low4g_fini(o: u64) { log(format!("low4g_fini:{o:#x}")); }
    unsafe extern "win64" fn m_tvb_reset(p: u64) { log(format!("tvb_reset:{p:#x}")); }
    unsafe extern "win64" fn m_tex_vrel(v: u64) { log(format!("tex_vrel:{v:#x}")); }
    unsafe extern "win64" fn m_dfree_imm(p: u64, sz: u64, a: u64) {
        log(format!("dfree_imm:{p:#x}:{sz:#x}:{a:#x}"));
    }
    unsafe extern "win64" fn m_tex_rel(t: u64) { log(format!("tex_rel:{t:#x}")); }
    unsafe extern "win64" fn m_tex_name(t: u64, n: u64) { log(format!("tex_name:{t:#x}:{n:#x}")); }
    unsafe extern "win64" fn m_tex_alloc_obj(out: *mut u64, f: u32, _d: u64) {
        let obj = MOCK_TEX_OBJ.with(|v| *v.borrow());
        log(format!("tex_alloc_obj:{f:#x}:{obj:#x}"));
        unsafe { out.write(obj) };
    }
    unsafe extern "win64" fn m_tex_write_srv(v: u64, t: u64, p: u64) -> u8 {
        let depth_flag = unsafe { rd::<u8>(p as usize + 0x18) };
        // Verify 6-byte clamp write at +0x1e..+0x24 landed intact inside `[0u8; 0x28]`.
        assert_eq!(unsafe { rd::<u32>(p as usize + 0x1e) }, 0x4433_2211);
        assert_eq!(unsafe { rd::<u16>(p as usize + 0x22) }, 0x6655);
        log(format!("tex_write_srv:{v:#x}:{t:#x}:depth={depth_flag}"));
        MOCK_WRITE_SRV.with(|v| *v.borrow())
    }
    unsafe extern "win64" fn m_tex_clamp(_t: u64, out: u64, p: u64) {
        let slot = unsafe { rd::<u32>(p as usize) };
        assert_eq!(out - p, 0x1e);
        unsafe {
            wr::<u32>(out as usize, 0x4433_2211);
            wr::<u16>(out as usize + 4, 0x6655);
        }
        log(format!("tex_clamp:slot={slot}"));
    }
    unsafe extern "win64" fn m_scratch_flip(o: u64) { log(format!("scratch_flip:{o:#x}")); }
    unsafe extern "win64" fn m_ctx_reset(c: u64, f: u32) { log(format!("ctx_reset:{c:#x}:{f:#x}")); }
    unsafe extern "win64" fn m_valloc(a: u64, sz: u64, fl: u32, attr: u32, prot: u32) -> u64 {
        log(format!("valloc:{a:#x}:{sz:#x}:{fl:#x}:{attr:#x}:{prot:#x}"));
        MOCK_U64.with(|v| *v.borrow())
    }
    unsafe extern "win64" fn m_map_phys(va: u64, cnt: u64, pages: *const u64) -> u64 {
        let p0 = if pages.is_null() { 0 } else { unsafe { pages.read() } };
        log(format!("map_phys:{va:#x}:{cnt}:{p0:#x}"));
        MOCK_U64.with(|v| *v.borrow())
    }
    unsafe extern "win64" fn m_query_mem(kind: u32, out: *mut u8) -> u32 {
        log(format!("query_mem:{kind:#x}"));
        unsafe {
            if kind == 0x2000_0001 {
                wr::<u64>(out as usize, 0x1000_0000);
                wr::<u64>(out as usize + 8, 0x0100_0000);
            } else {
                wr::<u64>(out as usize + 0x10, 0x0080_0000);
                wr::<u64>(out as usize + 0x18, 0x0030_0000);
                wr::<u32>(out as usize + 0x48, 100);
                wr::<u32>(out as usize + 0x4c, 100);
            }
        }
        1
    }
    unsafe extern "win64" fn m_trim_prep() -> u32 { log("trim_prep".into()); 1 }
    unsafe extern "win64" fn m_free_phys(cnt: u64, p: u64) { log(format!("free_phys:{cnt}:{p:#x}")); }
    unsafe extern "win64" fn m_map_scatter(arr: u64, cnt: u64, f: u64) -> u32 {
        log(format!("map_scatter:{arr:#x}:{cnt}:{f}"));
        MOCK_U32.with(|v| *v.borrow())
    }
    unsafe extern "win64" fn m_rel_mem(k: u32, amt: u64) -> u32 {
        log(format!("rel_mem:{k}:{amt:#x}"));
        1
    }
    unsafe extern "win64" fn m_xmem_alloc(sz: u32, attr: u64) -> u64 {
        log(format!("xmem_alloc:{sz:#x}:{attr:#x}"));
        leak_zeroed(sz as usize) as u64
    }
    unsafe extern "win64" fn m_xmem_free(p: u64, attr: u64) {
        log(format!("xmem_free:{p:#x}:{attr:#x}"));
    }
    unsafe extern "win64" fn m_ser_rs(d: u64, b: u64, e: u64) -> i32 {
        let ver = unsafe { rd::<u32>(d as usize) };
        let fl = unsafe { rd::<u32>(d as usize + 0x28) };
        log(format!("ser_rs:{ver}:{fl:#x}"));
        let hr = MOCK_I32.with(|v| *v.borrow());
        let obj = MOCK_U64.with(|v| *v.borrow());
        unsafe {
            if hr < 0 {
                wr::<u64>(e as usize, obj);
            } else {
                wr::<u64>(b as usize, obj);
            }
        }
        hr
    }
    unsafe extern "win64" fn m_xg_create(_d: u64, out: u64) -> i32 {
        let comp = MOCK_U64.with(|v| *v.borrow());
        unsafe { wr::<u64>(out as usize, comp) };
        log("xg_create".into());
        0
    }
    unsafe extern "win64" fn m_xg_tile(_d: u64, _z: u64, out: u64) -> i32 {
        unsafe { wr::<u32>(out as usize, 0x107) };
        log("xg_tile".into());
        0
    }
    unsafe extern "win64" fn m_memcpy(d: u64, s: u64, n: u64) -> u64 {
        unsafe { std::ptr::copy_nonoverlapping(s as *const u8, d as *mut u8, n as usize) };
        d
    }
    unsafe extern "win64" fn m_memmove(d: u64, s: u64, n: u64) -> u64 {
        unsafe { std::ptr::copy(s as *const u8, d as *mut u8, n as usize) };
        d
    }
    unsafe extern "win64" fn m_fstats_poll(tok: u64, id: u64) {
        log(format!("fstats_poll:{tok:#x}:{id:#x}"));
    }
    fn m_trap() { log("trap".into()); }

    unsafe extern "system" fn b_alloc_info(
        out: *mut c_void,
        _dev: *mut c_void,
        vis: u32,
        cnt: u32,
        desc: *const c_void,
    ) -> *mut c_void {
        let al = unsafe { rd::<u64>(desc as usize + 8) };
        log(format!("b_alloc_info:{vis}:{cnt}:al={al:#x}"));
        let info = MOCK_ALLOC_INFO.with(|v| *v.borrow());
        unsafe {
            out.cast::<u64>().write(info[0]);
            out.cast::<u64>().add(1).write(info[1]);
        }
        out
    }
    unsafe extern "system" fn b_dev190(_d: *mut c_void, cb: *const c_void, f: u32, aux: *const c_void) -> i32 {
        log(format!("b_dev190:{:#x}:{f}:{:#x}", cb as usize, aux as usize));
        0
    }
    unsafe extern "system" fn b_set_interval(_d: *mut c_void, _o: *mut c_void, len: u32, per: u32, fl: u32) -> i32 {
        log(format!("b_set_interval:{len}:{per}:{fl}"));
        MOCK_I32.with(|v| *v.borrow())
    }
    unsafe extern "system" fn b_schedule(_d: *mut c_void, k: u32, off: u32, _l: *const c_void, fl: u32) -> i32 {
        log(format!("b_schedule:{k}:{off}:{fl}"));
        0
    }
    unsafe extern "system" fn b_stats(_d: *mut c_void, tok: u64, kinds: u32, cnt: *mut u32, out: *mut c_void) -> i32 {
        log(format!("b_stats:{tok:#x}:{kinds:#x}"));
        MOCK_STATS.with(|s| {
            let items = s.borrow();
            unsafe { cnt.write(items.len() as u32) };
            for (i, &(k, fl, ts)) in items.iter().enumerate() {
                let p = out as usize + i * 0x38;
                unsafe {
                    wr::<u32>(p, k);
                    wr::<u8>(p + 8, fl);
                    wr::<u64>(p + 0x18, ts);
                }
            }
        });
        0
    }
    unsafe extern "system" fn b_ts_freq(_q: *mut c_void, out: *mut u64) -> i32 {
        unsafe { out.write(100_000_000) };
        log("b_ts_freq".into());
        0
    }
    unsafe extern "system" fn b_sync_wait(_l: *mut c_void, mode: u32) {
        log(format!("b_sync_wait:{mode}"));
    }

    pub(super) fn make_runtime() -> (Step5B2Runtime, usize) {
        let g = leak_zeroed(0x2000);
        let at = AddressesB2 {
            oom_aux_2474620: g + 0x000,
            oom_cb_2474630: g + 0x010,
            iat_oom_handler_fn: g + 0x020,
            iat_virtual_free: g + 0x028,
            iat_rt_prebuild: g + 0x030,
            frame_id_ring: g + 0x040,
            frame_current_id: g + 0x060,
            paged_pool_mutex: g + 0x070,
            paged_pool_free_cnt: g + 0x080,
            paged_pool_total_cnt: g + 0x088,
            paged_pool_phys_arr: g + 0x090,
            paged_pool_begin: g + 0x098,
            paged_pool_end: g + 0x0a0,
            paged_pool_next_arr: g + 0x0a8,
            paged_pool_head: g + 0x0b0,
            paged_pool_peak_used: g + 0x0b8,
            working_set_mutex: g + 0x0c0,
            scatter_unmap_count: g + 0x0c8,
            scatter_unmap_array: g + 0x0d0,
            gfx_frame_marker: g + 0x100,
            frame_slots: g + 0x120,
            oom_sync_obj: g + 0xa40,
            rt_device_ctx: g + 0xa48,
            low4g_allocator_obj: g + 0xa50,
            ring_seg1_base: g + 0xa60,
            ring_seg2_base: g + 0xa68,
            low4g_region2_base: g + 0xa70,
            low4g_region1_base: g + 0xa78,
            low4g_region0_base: g + 0xa80,
            low4g_region2_size: g + 0xa88,
            low4g_region1_size: g + 0xa90,
            low4g_region0_size: g + 0xa98,
            low4g_phys_pages: g + 0xaa0,
            low4g_region3_base: g + 0xaa8,
            low4g_region3_size: g + 0xab0,
            frame_token_ring: g + 0xac0,
            frame_token_ring_idx: g + 0xae0,
            frame_interval_cfg: g + 0xae8,
            frame_pacing_enabled: g + 0xaf0,
            scratch_cur_ptr: g + 0xaf8,
            scratch_owner: g + 0xb00,
            oom_flag: g + 0xb08,
            scratch_slot_buf: g + 0xb10,
            oom_mutex: g + 0xc10,
            oom_dump_buf: g + 0xc18,
            oom_dump_attr: g + 0xc20,
            slab_base: g + 0xc28,
            slab_cursor: g + 0xc30,
            slab_bitmap_ptr: g + 0xc38,
            slab_bitmap_words: g + 0xc40,
            slab_total_bits: g + 0xc44,
            view_table_returns: [g + 0xc98, g + 0xc9c],
            deferred_free_mutex: g + 0xc48,
            deferred_free_buckets: g + 0xc50,
            deferred_free_bucket_count: g + 0xc90,
            deferred_free_ring_head: g + 0xc94,
            display_mode_row: g + 0xc98,
            device: g + 0xca0,
            gfx_queue: g + 0xca8,
            fence_value: g + 0xcb0,
            oom_dump_src: g + 0xcc0,
            refresh_num: g + 0xd40,
            refresh_den: g + 0xd44,
            oom_dump_enabled: g + 0xd48,
            gpu_ms_per_tick: g + 0xd50,
            pool_resident_count: g + 0xd58,
        };
        let rt = Step5B2Runtime {
            title: Step5B2Title {
                lock_mutex: m_lock,
                unlock_mutex: m_unlock,
                heap_free: m_heap_free,
                heap_alloc: m_heap_alloc,
                get_heap_allocator: m_get_alloc,
                tex_init_obj: m_tex_init,
                tex_configure: m_tex_cfg,
                tex_alloc_state_track: m_tex_track,
                frame_notify: m_frame_notify,
                oom_prep: m_oom_prep,
                tex_subres_offset: m_subres_off,
                create_root_sig_cached: m_create_rs,
                xg_row_pitch: m_xg_row,
                xg_slice_pitch: m_xg_slice,
                tex_create_d3d_res: m_tex_create_res,
                gfx_cmdbuf_reset: m_cmdbuf_reset,
                frame_markers_flush: m_markers_flush,
                low4g_release_allocators: m_low4g_rel,
                tex_validate_desc: m_tex_val,
                display_info_query: m_disp_query,
                frame_interval_set_state: m_interval_state,
                frame_stats_begin_helper: m_stats_begin,
                frame_stats_end_helper: m_stats_end,
                free_obj: m_free_obj,
                alloc_aligned: m_alloc_aligned,
                fmt_bpp: m_fmt_bpp,
                ctx_begin_marker: m_ctx_marker,
                check_hr: m_check_hr,
                ctx_write_frame_marker: m_write_fmarker,
                low4g_fini: m_low4g_fini,
                transient_vb_reset: m_tvb_reset,
                tex_view_release: m_tex_vrel,
                deferred_free_immediate: m_dfree_imm,
                tex_release: m_tex_rel,
                tex_set_name: m_tex_name,
                tex_alloc_obj: m_tex_alloc_obj,
                tex_write_srv: m_tex_write_srv,
                tex_view_params_clamp: m_tex_clamp,
                scratch_flip_notify: m_scratch_flip,
                gfx_ctx_reset_state: m_ctx_reset,
                xmem_virtual_alloc: m_valloc,
                xmem_map_physical_pages: m_map_phys,
                xmem_query_mem_info: m_query_mem,
                xmem_trim_prep: m_trim_prep,
                xmem_free_physical_pages: m_free_phys,
                xmem_map_scatter: m_map_scatter,
                xmem_release_mem: m_rel_mem,
                xmem_alloc: m_xmem_alloc,
                xmem_free: m_xmem_free,
                d3d12_serialize_root_sig: m_ser_rs,
                xg_create_tex_computer: m_xg_create,
                xg_compute_tile_mode: m_xg_tile,
                memcpy: m_memcpy,
                memmove: m_memmove,
                frame_statistics_poll: m_fstats_poll,
                trap: m_trap,
            },
            at,
            bridge: Step5B2Bridge {
                get_resource_allocation_info: b_alloc_info,
                device_console_190: b_dev190,
                set_frame_interval_x: b_set_interval,
                schedule_frame_event_x: b_schedule,
                get_frame_statistics_x: b_stats,
                queue_get_timestamp_frequency: b_ts_freq,
                pipeline_sync_wait_u32: b_sync_wait,
            },
            packed: Box::leak(Box::new(PackedCursor::new())),
        };
        (rt, g)
    }

    #[test]
    fn targets_are_sorted_unique_and_tls_classified() {
        assert_eq!(NATIVE_TARGETS.len(), 23);
        let mut rvas = BTreeSet::new();
        let mut prev = 0usize;
        for t in &NATIVE_TARGETS {
            assert!(t.baked.rva > prev, "unsorted RVA {:#x}", t.baked.rva);
            prev = t.baked.rva;
            assert!(rvas.insert(t.baked.rva));
            assert!(native_entry(t.baked.rva).is_some());
            assert_eq!(t.verify_prologue().len(), 24);
        }
        assert!(!is_tls_independent_rva(title_rva::FRAME_BEGIN_FREQ_AND_MARKERS));
        assert!(is_tls_independent_rva(title_rva::SLAB_BITMAP_ALLOC));
        assert!(is_tls_independent_rva(title_rva::TEX_CREATE_OR_REUSE));
    }

    #[test]
    fn a_bitmap_masks_its_last_word_and_must_cover_the_pool() {
        let words = [AtomicU32::new(u32::MAX), AtomicU32::new(u32::MAX)];
        assert_eq!(free_bits(&words, 35), 35);
        assert_eq!(bitmap_words(35, 2, 0x1000), Some(2));
        assert_eq!(bitmap_words(35, 1, 0x1000), None);
        assert_eq!(bitmap_words(0, 0, 0), None);
    }

    #[test]
    fn bitmap_claim_conflict_restores_only_its_prefix() {
        let words = [AtomicU32::new(0xffff_0000), AtomicU32::new(0xfe)];
        assert!(!claim_run(&words, 16, 36));
        assert_eq!(words[0].load(Ordering::Relaxed), 0xffff_0000);
        assert_eq!(words[1].load(Ordering::Relaxed), 0xfe);
    }

    pub(super) static FALLBACK_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn longest_free_run_matches_a_bit_by_bit_scan() {
        let patterns = [
            [0, 0, 0],
            [u32::MAX, u32::MAX, u32::MAX],
            [0x8000_0000, u32::MAX, 1],
            [0xffff_0000, 0x0000_ffff, 0xf0f0_f0f0],
            [0x7fff_ffff, 0xffff_fffe, 0x0000_0001],
            [0x1234_5678, 0x9abc_def0, 0x0f1e_2d3c],
        ];
        for words in patterns {
            let bitmap = words.map(AtomicU32::new);
            for total in 65..=96 {
                let (mut longest, mut run) = (0, 0);
                for bit in 0..total {
                    run = if words[bit / 32] >> (bit % 32) & 1 != 0 { run + 1 } else { 0 };
                    longest = longest.max(run);
                }
                assert_eq!(longest_free_run(&bitmap, total as u32), longest, "{words:x?} {total}");
            }
        }
    }

    const UNLOCKED: u64 = 0xffff_ffff_0000_0000;

    unsafe extern "win64" fn title_unlock(mutex: u64) {
        crate::sync::recomp_critical_section_unlock(mutex as *mut u8);
    }

    unsafe extern "win64" fn blocking_lock(_: u64) {
        panic!("a pool diagnostic waited for the deferred-free mutex");
    }

    fn pool_runtime(units: u32, free: [u32; 2]) -> (Step5B2Runtime, usize) {
        let (mut rt, _) = make_runtime();
        rt.title.lock_mutex = blocking_lock;
        rt.title.unlock_mutex = title_unlock;
        rt.at.deferred_free_mutex = leak_zeroed(0x20);
        let bitmap = leak_zeroed(16);
        let deferred = leak_zeroed(0x60);
        unsafe {
            wr::<u64>(rt.at.deferred_free_mutex, UNLOCKED);
            wr::<u64>(rt.at.slab_base, 0x5000_0000);
            wr::<u64>(rt.at.slab_bitmap_ptr, bitmap as u64);
            wr::<u32>(rt.at.slab_bitmap_words, 2);
            wr::<u32>(rt.at.slab_total_bits, units);
            wr::<[u32; 2]>(bitmap, free);
            wr::<u32>(rt.at.deferred_free_bucket_count, 3);
            for (bucket, entries, first) in [(0, 1, deferred), (1, 0, 0), (2, 2, deferred + 0x20)] {
                wr::<u32>(rt.at.deferred_free_buckets + bucket * 0x10 + 4, entries);
                wr::<usize>(rt.at.deferred_free_buckets + bucket * 0x10 + 8, first);
            }
            for (entry, bytes) in [(0, 512u64), (1, 32), (2, 256)] {
                wr::<u64>(deferred + entry * 0x20 + 0x10, bytes);
            }
        }
        (rt, bitmap)
    }

    #[test]
    fn a_failure_tells_saturation_fragmentation_contention_and_a_missing_bitmap_apart() {
        let _guard = FALLBACK_TEST.lock().unwrap();
        let (rt, bitmap) = pool_runtime(64, [0x0000_00ff, 0]);
        let check = |reason, request_bytes, free_bytes, longest_free_run| {
            let failure = unsafe { rt.material_pool_failure(request_bytes) };
            assert!(failure.state.sampled_peak_lower_bound >= 1024 - free_bytes);
            let state = MaterialPoolState {
                capacity: 1024,
                free_bytes,
                longest_free_run: Some(longest_free_run),
                deferred_free_backlog: DeferredFreeBacklog::Queued { frees: 3, bytes: 800 },
                sampled_peak_lower_bound: failure.state.sampled_peak_lower_bound,
            };
            assert_eq!(failure, MaterialPoolFailure { reason, request_bytes, state });
            assert_eq!(unsafe { rd::<u64>(rt.at.deferred_free_mutex) }, UNLOCKED);
        };
        check(MaterialPoolReason::Saturated, 512, 128, 128);
        unsafe { wr::<[u32; 2]>(bitmap, [0xffff_00ff, 0x0000_ffff]) };
        check(MaterialPoolReason::Fragmented, 513, 640, 512);
        check(MaterialPoolReason::Contended, 512, 640, 512);
        check(MaterialPoolReason::LargerThanPool, 1040, 640, 512);
        unsafe {
            wr::<u64>(rt.at.slab_bitmap_ptr, 0);
            assert_eq!(rt.material_pool_state(), None);
            let missing = rt.material_pool_failure(512);
            assert_eq!(missing.reason, MaterialPoolReason::BitmapMissing);
            assert_eq!(missing.state.deferred_free_backlog, DeferredFreeBacklog::Unknown);
            assert_eq!(missing.state.longest_free_run, None);
        }
    }

    #[test]
    fn a_failure_under_a_held_deferred_free_mutex_reports_it_and_leaves_it_held() {
        let _guard = FALLBACK_TEST.lock().unwrap();
        let (rt, _) = pool_runtime(64, [0x0000_00ff, 0]);
        for held in [0x0000_1234_0000_0001u64, 0x0000_1234_0000_0003, 0xffff_ffff_0000_0001, 0] {
            unsafe {
                wr::<u64>(rt.at.deferred_free_mutex, held);
                wr::<u32>(rt.at.deferred_free_mutex + 0x10, 2);
                let failure = rt.material_pool_failure(512);
                assert_eq!(failure.reason, MaterialPoolReason::Saturated);
                assert_eq!(failure.state.deferred_free_backlog, DeferredFreeBacklog::LockedByCallerOrOther);
                assert_eq!(rd::<u64>(rt.at.deferred_free_mutex), held);
                assert_eq!(rd::<u32>(rt.at.deferred_free_mutex + 0x10), 2);
            }
        }
    }

    #[test]
    fn the_pool_line_names_every_figure_a_leak_check_needs() {
        let state = MaterialPoolState {
            capacity: 1024,
            free_bytes: 640,
            longest_free_run: Some(512),
            deferred_free_backlog: DeferredFreeBacklog::Queued { frees: 3, bytes: 800 },
            sampled_peak_lower_bound: 900,
        };
        let pool = "capacity=1024 claimed_bytes=384 free_bytes=640";
        assert_eq!(
            state.to_string(),
            format!(
                "{pool} longest_free_run=512 sampled_peak_lower_bound=900 deferred_free_backlog=3 deferred_free_bytes=800"
            )
        );
        let locked = MaterialPoolState { deferred_free_backlog: DeferredFreeBacklog::LockedByCallerOrOther, ..state };
        assert!(locked.to_string().ends_with(" deferred_free_backlog=locked_by_caller_or_other"));
        let released = MaterialPoolState {
            longest_free_run: None,
            deferred_free_backlog: DeferredFreeBacklog::Unknown,
            ..state
        };
        assert_eq!(
            released.to_string(),
            format!("{pool} longest_free_run=unknown sampled_peak_lower_bound=900 deferred_free_backlog=unknown")
        );
    }

    #[test]
    fn a_growing_pool_reports_each_sixteenth_once() {
        let mut peak = 0;
        let mut reported = Vec::new();
        for claimed in (0..=1600).step_by(20).chain([700, 1600]) {
            if reaches_next_high_water_step(peak, claimed, 1600) {
                reported.push(claimed);
            }
            peak = peak.max(claimed);
        }
        assert_eq!(reported, (1..=16).map(|step| step * 100).collect::<Vec<_>>());
    }

    #[test]
    fn a_retail_writer_is_stopped_before_it_sees_a_block_it_cannot_copy_to() {
        fn stop() -> ! {
            panic!("stopped")
        }
        let _guard = FALLBACK_TEST.lock().unwrap();
        let (rt, bitmap) = pool_runtime(64, [0x0000_00ff, 0]);
        let out = leak_zeroed(16);
        unsafe {
            for bytes in [144, 1040] {
                wr::<[u64; 2]>(out, [!0; 2]);
                assert_eq!(rt.material_alloc(bytes, MaterialUse::Constants), None);
                let stopped = std::panic::catch_unwind(|| rt.run_slab_bitmap_alloc(out as u64, bytes, 0, stop));
                assert_eq!(stopped.unwrap_err().downcast_ref::<&str>(), Some(&"stopped"));
                assert_eq!(rd::<[u64; 2]>(out), [!0; 2]);
                assert_eq!(rd::<[u32; 2]>(bitmap), [0x0000_00ff, 0]);
            }
            rt.run_slab_bitmap_alloc(out as u64, 128, 0, stop);
            assert_eq!(rd::<[u64; 2]>(out), [0x5000_0000, 0]);
        }
    }

    #[test]
    fn slab_bitmap_alloc_handles_contiguous_wrap_exhausted_and_zero() {
        fn never_stops() -> ! {
            panic!("an allocation that fits was refused")
        }
        let _guard = FALLBACK_TEST.lock().unwrap();
        let (rt, _) = make_runtime();
        let bitmap = leak_zeroed(16);
        let out = leak_zeroed(16);
        unsafe {
            wr::<u64>(rt.at.slab_base, 0x5000_0000);
            wr::<u64>(rt.at.slab_bitmap_ptr, bitmap as u64);
            wr::<u32>(rt.at.slab_bitmap_words, 2);
            wr::<u32>(rt.at.slab_total_bits, 40);
            wr::<u32>(rt.at.slab_cursor, 0);
            wr::<u32>(bitmap, 0b1111_0001 | (7 << 16));
            wr::<u32>(bitmap + 4, 0b0000_0011);
            rt.run_slab_bitmap_alloc(out as u64, 48, 0, never_stops);
            assert_eq!(rd::<u64>(out), 0x5000_0000 + (16 * 16));
            assert_eq!(rd::<u64>(out + 8), 0);
            assert_eq!(rd::<u32>(bitmap), 0b1111_0001);
            assert_eq!(rd::<u32>(rt.at.slab_cursor), 19);

            wr::<u32>(rt.at.slab_cursor, 30);
            rt.run_slab_bitmap_alloc(out as u64, 32, 0, never_stops);
            assert_eq!(rd::<u64>(out), 0x5000_0000 + (32 * 16));
            assert_eq!(rd::<u32>(bitmap + 4), 0);

            let kept = rd::<[u32; 2]>(bitmap);
            for bytes in [80, 0x1000] {
                assert_eq!(rt.material_alloc(bytes, MaterialUse::Constants), None);
                assert_eq!(rd::<[u32; 2]>(bitmap), kept);
            }
            rt.run_slab_bitmap_alloc(out as u64, 16, 0, never_stops);
            assert_eq!(rd::<u64>(out), 0x5000_0000);
            let before = MATERIAL_COUNTS.totals()[4];
            rt.run_slab_bitmap_alloc(out as u64, 16, 0, never_stops);
            assert_eq!(rd::<[u64; 2]>(out), [0x5000_0000 + 7 * 16, 0]);
            assert_eq!(rd::<u32>(bitmap), 0b0111_0000);
            assert_eq!(MATERIAL_COUNTS.totals()[4] - before, 1);
            rt.run_slab_bitmap_alloc(out as u64, 48, 0, never_stops);
            assert_eq!(rd::<u64>(out), 0x5000_0000 + 4 * 16);
            assert_eq!(rd::<u32>(bitmap), 0);
            assert_eq!(rt.material_alloc(16, MaterialUse::Constants), None);

            wr::<u32>(rt.at.slab_cursor, 10);
            rt.run_slab_bitmap_alloc(out as u64, 0, 0, never_stops);
            assert_eq!(rd::<u64>(out), 0x5000_0000 + 160);
        }
    }

    #[unsafe(naked)]
    unsafe extern "win64" fn title_writer(out: u64, bytes: u64, alloc: usize, returned_to: *mut usize) {
        core::arch::naked_asm!(
            "sub rsp, 40",
            "lea rax, [rip + 2f]",
            "mov [r9], rax",
            "call r8",
            "2:",
            "add rsp, 40",
            "ret",
        )
    }

    #[test]
    fn a_title_view_table_writer_is_told_apart_by_where_it_returns() {
        let _guard = FALLBACK_TEST.lock().unwrap();
        let (mut rt, _) = pool_runtime(64, [u32::MAX; 2]);
        let out = leak_zeroed(16);
        let mut returned_to = 0;
        let mut write = |rt: &Step5B2Runtime| unsafe {
            let before = RUNTIME.swap(std::ptr::from_ref(rt).cast_mut());
            title_writer(out as u64, 32, entry::slab_bitmap_alloc as *const () as usize, &mut returned_to);
            RUNTIME.swap(before);
            (rd::<[u64; 2]>(out), returned_to)
        };
        let (constants, writer) = write(&rt);
        assert_eq!(constants, [0x5000_0000, 0]);
        for known in 0..2 {
            rt.at.view_table_returns = [0; 2];
            rt.at.view_table_returns[known] = writer;
            assert_eq!(write(&rt), ([0x5000_0000 + (62 - 2 * known as u64) * 16, 0], writer));
        }
        rt.at.view_table_returns = [writer - 1, writer + 1];
        assert_eq!(write(&rt), ([0x5000_0000 + 16 * 16, 0], writer));
        let image = AddressesB2::from_image(0x1_4000_0000);
        assert_eq!(image.view_table_returns, [0x1_4249_a8fc, 0x1_44f6_6a6a]);
    }

    #[test]
    fn tex_alloc_info_rounds_bc_tries_4k_and_falls_back() {
        let (rt, _) = make_runtime();
        let desc = leak_zeroed(0x40);
        let out = leak_zeroed(0x10);
        MOCK_BPP.with(|v| *v.borrow_mut() = 32);
        MOCK_ALLOC_INFO.with(|v| *v.borrow_mut() = [0x3000, 0x1000]);
        take_log();
        unsafe {
            wr::<u32>(desc, 3);
            wr::<u64>(desc + 0x10, 5);
            wr::<u32>(desc + 0x18, 6);
            wr::<u16>(desc + 0x1c, 1);
            wr::<u32>(desc + 0x20, 0x47);
            rt.run_tex_alloc_info(out as u64, desc as u64);
            assert_eq!(rd::<u64>(desc + 0x10), 8);
            assert_eq!(rd::<u32>(desc + 0x18), 8);
            assert_eq!(rd::<u64>(out), 0x3000);
            assert_eq!(rd::<u64>(out + 8), 0x1000);
            assert_eq!(take_log(), vec!["b_alloc_info:1:1:al=0x1000"]);

            MOCK_ALLOC_INFO.with(|v| *v.borrow_mut() = [0x10000, 0x10000]);
            wr::<u32>(desc, 4);
            wr::<u32>(desc + 0x20, 0x1c);
            wr::<u32>(desc + 0x2c, 0);
            rt.run_tex_alloc_info(out as u64, desc as u64);
            assert_eq!(rd::<u32>(desc + 0x2c), 0x105);
            assert_eq!(rd::<u64>(desc + 0x08), 0);
            assert_eq!(take_log(), vec!["b_alloc_info:1:1:al=0x1000", "b_alloc_info:1:1:al=0x0"]);
        }
    }

    #[test]
    fn tex_create_or_reuse_covers_new_reuse_srv_and_failure() {
        let (rt, _) = make_runtime();
        let desc = leak_zeroed(0x20);
        let tex = leak_zeroed(0x60);
        let view = leak_zeroed(0x20);
        let tag_in = leak_zeroed(8);
        MOCK_VALIDATE.with(|v| *v.borrow_mut() = 1);
        MOCK_CREATE_RES.with(|v| *v.borrow_mut() = 1);
        MOCK_WRITE_SRV.with(|v| *v.borrow_mut() = 1);
        MOCK_TEX_OBJ.with(|v| *v.borrow_mut() = tex as u64);
        take_log();
        unsafe {
            wr::<u16>(desc + 4, 2);
            wr::<u8>(desc + 6, 1);
            wr::<u8>(desc + 7, 0x76);
            wr::<u8>(desc + 9, 0);
            wr::<u8>(desc + 0x0a, 4);
            wr::<u32>(tag_in, 0x55aa);
            wr::<u64>(tex + 0x28, view as u64);
            let got = rt.run_tex_create_or_reuse(
                0x111, desc as u64, 2, 7, 0x222, 8, 1, 0x333, tag_in as u64, 0,
            );
            assert_eq!(got, tex as u64);
            assert_eq!(rd::<u32>(tex + 0x48), 0x55aa);
            assert_eq!(rd::<u64>(view + 0x08), tex as u64);
            assert_eq!(rd::<u8>(view + 0x10), 0x61);
            assert_eq!(rd::<u32>(view + 0x12), u32::MAX);
            assert_eq!(rd::<u16>(view + 0x16), u16::MAX);
            let logs = take_log();
            assert!(logs.iter().any(|s| s == &format!("tex_write_srv:{view:#x}:{tex:#x}:depth=1")));

            wr::<u16>(tex + 0x46, 0x77);
            wr::<u16>(tex + 0x12, 2);
            wr::<u16>(rt.at.pool_resident_count, 4);
            let got2 = rt.run_tex_create_or_reuse(
                0, desc as u64, 1, 3, 0, 0, 0, 0, 0, tex as u64,
            );
            assert_eq!(got2, tex as u64);
            assert_eq!(rd::<u16>(tex + 0x46), 0x77);
            let logs2 = take_log();
            assert!(logs2.iter().any(|s| s.starts_with("tex_vrel:")));
            assert!(logs2.iter().any(|s| s.starts_with("tex_track:")));

            MOCK_CREATE_RES.with(|v| *v.borrow_mut() = 0);
            let fail = rt.run_tex_create_or_reuse(0, desc as u64, 1, 3, 0, 0, 0, 0, 0, tex as u64);
            assert_eq!(fail, 0);
            assert!(take_log().iter().any(|s| s.starts_with("free_obj:")));
        }
    }

    #[test]
    fn heap_alloc_free_and_xmem_wrappers_route_exact_arguments() {
        let (rt, _) = make_runtime();
        MOCK_U64.with(|v| *v.borrow_mut() = 0x7777_0000);
        MOCK_U32.with(|v| *v.borrow_mut() = 1);
        take_log();
        unsafe {
            assert_eq!(rt.run_heap0_alloc(0x100, 0x20), 0x7777_0000);
            assert_eq!(rt.run_heap2_alloc(0x200, 0x40), 0x7777_0000);
            rt.run_heap0_free(0x1111);
            rt.run_heap2_free(0x2222);
            assert_eq!(rt.run_xmem_reserve_gpu_2m(0x20_0000), 0x7777_0000);
            wr::<u32>(rt.at.scatter_unmap_count, 3);
            rt.run_xmem_unmap_scatter_batch();
            assert_eq!(rd::<u32>(rt.at.scatter_unmap_count), 0);
            rt.run_xmem_trim_working_set();
            let logs = take_log();
            assert!(logs.contains(&"get_alloc:0:0".into()));
            assert!(logs.contains(&"get_alloc:0:2".into()));
            assert!(logs.contains(&"heap_free:0xaaaa0000:0x1111".into()));
            assert!(logs.contains(&"heap_free:0xaaaa0002:0x2222".into()));
            assert!(logs.contains(&"valloc:0x0:0x200000:0x20402000:0x21:0x4".into()));
            assert!(logs.contains(&"rel_mem:1:0x600000".into()));
        }
    }

    #[test]
    fn build_tex_res_desc_both_variants_match_retail_rules() {
        let (rt, _) = make_runtime();
        let desc = leak_zeroed(0x20);
        let out1 = leak_zeroed(0x40);
        let out2 = leak_zeroed(0x40);
        take_log();
        unsafe {
            wr::<u16>(desc, 13);
            wr::<u16>(desc + 2, 17);
            wr::<u16>(desc + 4, 2);
            wr::<u8>(desc + 6, 1);
            wr::<u8>(desc + 7, 0x47);
            wr::<u8>(desc + 8, 0xff);
            wr::<u8>(desc + 9, 2);
            wr::<u8>(desc + 0x0a, 5);
            wr::<u8>(desc + 0x0c, 0);
            wr::<u8>(desc + 0x0d, 3);
            rt.run_build_tex_res_desc1(out1 as u64, desc as u64, 1, 0x20, 1);
            rt.run_build_tex_res_desc(out2 as u64, desc as u64, 0x20, 1);
            assert_eq!(rd::<u32>(out1), 3);
            assert_eq!(rd::<u64>(out1 + 0x10), 16);
            assert_eq!(rd::<u32>(out1 + 0x18), 20);
            assert_eq!(rd::<u32>(out1 + 0x24), 4);
            assert_eq!(rd::<u32>(out1 + 0x2c), 0x107);
            assert_eq!(rd::<u32>(out1 + 0x30), 0x00c0_0001);
            assert_eq!(rd::<u32>(out2 + 0x2c), 0x107);
            assert_eq!(rd::<u32>(out2 + 0x30), 0x00c0_0001);

            wr::<u8>(desc + 7, 0x37);
            wr::<u8>(desc + 8, 0);
            wr::<u8>(desc + 0x0b, 1);
            wr::<u8>(desc + 0x0d, 0);
            rt.run_build_tex_res_desc1(out1 as u64, desc as u64, 1, 0x28, 0);
            assert_eq!(rd::<u32>(out1 + 0x20), 0x35);
            assert_eq!(rd::<u32>(out1 + 0x2c), 0x100);
            assert_ne!(rd::<u32>(out1 + 0x30) & 0x0100_0000, 0);
        }
    }

    #[test]
    fn xg_copy_subresources_and_gfx_ctx_begin_frame_work() {
        let (rt, _) = make_runtime();
        let desc = leak_zeroed(0x20);
        let xg = leak_zeroed(64);
        unsafe extern "win64" fn fake_xg_rel(_c: u64) -> u32 { log("xg_rel".into()); 0 }
        unsafe extern "win64" fn fake_xg_copy(_c: u64, dst: u64, _z: u32, sub: u32, src: u64, row: u32, sl: u32) -> i32 {
            log(format!("xg_copy:{dst:#x}:{sub}:{src:#x}:{row}:{sl}"));
            0
        }
        let mut vtbl = [0usize; 16];
        vtbl[1] = fake_xg_rel as *const () as usize;
        vtbl[8] = fake_xg_copy as *const () as usize;
        let mut comp_obj = vtbl.as_ptr() as usize;
        MOCK_U64.with(|v| *v.borrow_mut() = (&mut comp_obj as *mut usize) as u64);
        take_log();
        unsafe {
            wr::<u16>(desc, 64);
            wr::<u16>(desc + 4, 2);
            wr::<u8>(desc + 6, 1);
            wr::<u8>(desc + 7, 0x47);
            wr::<u8>(desc + 0x0a, 2);
            rt.run_xg_copy_subresources(0x9000, 0x8000, desc as u64, xg as u64);
            let logs = take_log();
            assert_eq!(logs.iter().filter(|s| s.starts_with("xg_copy:")).count(), 4);
            assert!(logs.last().unwrap() == "xg_rel");

            let ctx = leak_zeroed(0x4_8000);
            wr::<u64>(rt.at.ring_seg1_base, 0x1111_2222);
            wr::<u64>(rt.at.ring_seg2_base, 0x3333_4444);
            wr::<u8>(ctx + 0x0c, 1);
            wr::<u8>(ctx + 0x126a8, 0xff);
            wr::<u64>(ctx + 0x126b0, 99);
            wr::<u16>(ctx + 0x47a20, 9);
            wr::<u64>(ctx + 0x47a28, 8);
            wr::<u32>(ctx + 0x47a30, 7);
            MOCK_U32.with(|v| *v.borrow_mut() = 1);
            assert_eq!(rt.run_gfx_ctx_begin_frame(ctx as u64, 5), 1);
            assert_eq!(rd::<u64>(ctx + 0x12198), rt.at.gfx_frame_marker as u64);
            assert_eq!(rd::<u8>(ctx + 0x0c), 0);
            assert_eq!(rd::<u8>(ctx + 0x126a8), 0xbf);
            assert_eq!(rd::<u64>(ctx + 0x126b8), 0x1111_2222);
            assert_eq!(rd::<u64>(ctx + 0x126d0), 0x3333_4444);
            assert_eq!(rd::<u64>(ctx + 0x126b0), 0);
            assert_eq!(rd::<u16>(ctx + 0x47a20), 0);
            assert_eq!(rd::<u64>(ctx + 0x47a28), 0);
            assert_eq!(rd::<u32>(ctx + 0x47a30), 0);
        }
    }

    #[test]
    fn paged_pool_low4g_oom_and_empty_root_sig_work() {
        let (rt, _) = make_runtime();
        let arr = leak_zeroed(64);
        let phys = leak_zeroed(64);
        let next = leak_zeroed(32);
        MOCK_U64.with(|v| *v.borrow_mut() = 1);
        take_log();
        unsafe {
            wr::<u64>(arr, 0x1000_0000);
            wr::<u64>(arr + 8, 0x3000_0000);
            wr::<u64>(phys + 16, 0x9999);
            wr::<u16>(next + 4, 5);
            wr::<u64>(rt.at.paged_pool_free_cnt, 4);
            wr::<u64>(rt.at.paged_pool_total_cnt, 10);
            wr::<u64>(rt.at.paged_pool_peak_used, 2);
            wr::<u64>(rt.at.paged_pool_begin, arr as u64);
            wr::<u64>(rt.at.paged_pool_end, (arr + 16) as u64);
            wr::<u64>(rt.at.paged_pool_phys_arr, phys as u64);
            wr::<u64>(rt.at.paged_pool_next_arr, next as u64);
            wr::<u16>(rt.at.paged_pool_head, 2);
            assert_eq!(rt.run_xmem_map_paged_pool_slot(0x2000_0000), 1);
            assert_eq!(rd::<u64>(arr + 8), 0x2000_0002);
            assert_eq!(rd::<u64>(arr + 16), 0x3000_0000);
            assert_eq!(rd::<u64>(rt.at.paged_pool_free_cnt), 3);
            assert_eq!(rd::<u64>(rt.at.paged_pool_peak_used), 7);
            assert_eq!(rd::<u16>(rt.at.paged_pool_head), 5);

            unsafe extern "win64" fn fake_vfree(p: u64, _s: u64, t: u32) -> i32 {
                log(format!("vfree:{p:#x}:{t:#x}"));
                1
            }
            wr::<usize>(rt.at.iat_virtual_free, fake_vfree as *const () as usize);
            wr::<u64>(rt.at.low4g_phys_pages, 0xabcd);
            wr::<u64>(rt.at.low4g_region0_base, 0x10000);
            wr::<u64>(rt.at.low4g_region0_size, 0x20000);
            wr::<u64>(rt.at.low4g_region1_base, 0x20000);
            wr::<u64>(rt.at.low4g_region1_size, 0x10000);
            take_log();
            rt.run_low4g_unmap_regions();
            let logs = take_log();
            assert!(logs.contains(&"free_phys:3:0xabcd".into()));
            assert!(logs.contains(&"vfree:0x10000:0x8000".into()));

            unsafe extern "win64" fn fake_oom_swap(v: u64) -> u64 {
                log(format!("oom_swap:{v:#x}"));
                0x55
            }
            wr::<usize>(rt.at.iat_oom_handler_fn, fake_oom_swap as *const () as usize);
            wr::<u8>(rt.at.oom_dump_enabled, 1);
            wr::<u64>(rt.at.oom_dump_attr, 0x77);
            take_log();
            rt.run_device_oom_dump();
            let oom_logs = take_log();
            assert_eq!(rd::<u8>(rt.at.oom_flag), 1);
            assert!(oom_logs.iter().any(|s| s.starts_with("b_dev190:")));
            assert!(oom_logs.contains(&"b_sync_wait:3".into()));
            assert!(oom_logs.contains(&"trap".into()));

            unsafe extern "win64" fn fake_rel(_o: u64) -> u32 { log("com_rel".into()); 0 }
            unsafe extern "win64" fn fake_ptr(_o: u64) -> u64 { 0xdead_beef }
            unsafe extern "win64" fn fake_sz(_o: u64) -> usize { 64 }
            let mut bvt = [0usize; 8];
            bvt[2] = fake_rel as *const () as usize;
            bvt[3] = fake_ptr as *const () as usize;
            bvt[4] = fake_sz as *const () as usize;
            let mut blob_obj = bvt.as_ptr() as usize;
            MOCK_I32.with(|v| *v.borrow_mut() = 0);
            MOCK_U64.with(|v| *v.borrow_mut() = (&mut blob_obj as *mut usize) as u64);
            let rs_key = 0x42u32;
            take_log();
            assert_eq!(rt.run_create_empty_root_sig((&rs_key as *const u32) as u64), 0xbeef_1111);
            assert!(take_log().contains(&"create_rs:0x42:0xdeadbeef".into()));
        }
    }

    #[test]
    fn frame_interval_stats_begin_rt_prebuild_and_deferred_free_work() {
        let (rt, _) = make_runtime();
        let cfg = leak_zeroed(16);
        let tls = leak_zeroed(0x2000);
        let ctx = leak_zeroed(0x3_3000);
        take_log();
        unsafe {
            wr::<u16>(cfg, 30);
            wr::<u8>(cfg + 2, 0xff);
            wr::<u8>(cfg + 3, 1);
            wr::<u32>(cfg + 4, 40000);
            wr::<u32>(rt.at.refresh_num, 60000);
            wr::<u32>(rt.at.refresh_den, 1000);
            wr::<u8>(rt.at.display_mode_row, 0);
            MOCK_I32.with(|v| *v.borrow_mut() = 0);
            rt.run_frame_interval_configure(cfg as u64);
            assert_eq!(rd::<u64>(rt.at.frame_interval_cfg), rd::<u64>(cfg));
            let logs = take_log();
            assert!(logs.contains(&"b_set_interval:33333:2:0".into()));
            assert!(logs.contains(&"b_schedule:0:26666:0".into()));

            wr::<u32>(rt.at.frame_token_ring_idx, 1);
            wr::<u64>(rt.at.frame_token_ring + 8, 0x999);
            wr::<u64>(rt.at.frame_id_ring + 8, 0x55);
            MOCK_STATS.with(|s| {
                *s.borrow_mut() = vec![(0x1000, 0, 0x1111), (0x10000, 0, 0x2222), (0x1000, 1, 0x3333)];
            });
            take_log();
            rt.run_frame_statistics_poll(0xaaa, 0x66);
            assert_eq!(rd::<u32>(rt.at.frame_token_ring_idx), 2);
            assert_eq!(rd::<u64>(rt.at.frame_token_ring + 8), 0xaaa);
            assert_eq!(rd::<u64>(rt.at.frame_id_ring + 8), 0x66);
            let slogs = take_log();
            assert!(slogs.contains(&"notify:0x55:9:0x1111".into()));
            assert!(slogs.contains(&"notify:0x55:10:0x2222".into()));
            assert!(!slogs.iter().any(|s| s.contains("0x3333")));

            wr::<u32>(rt.at.fence_value, 11);
            wr::<u64>(tls + 0x12a8, ctx as u64);
            wr::<u32>(ctx + 0x32144, 0x77);
            wr::<u64>(rt.at.frame_current_id, 2);
            wr::<u8>(rt.at.frame_pacing_enabled, 1);
            wr::<u64>(rt.at.frame_slots + 2 * 0x90 + 8, 0x7777);
            take_log();
            rt.run_frame_begin_freq_and_markers(tls);
            assert!((rd::<f32>(rt.at.gpu_ms_per_tick) - 0.00001f32).abs() < 1e-8);
            assert_eq!(rd::<u64>(rt.at.scratch_cur_ptr), (rt.at.scratch_slot_buf + 0x80) as u64);
            assert_eq!(rd::<u8>(rt.at.scratch_slot_buf + 0x80), 0xff);
            assert_eq!(rd::<u32>(ctx + 0x32144), 0x77);
            assert!(take_log().contains(&"stats_end:0x7777".into()));

            unsafe extern "win64" fn fake_rt_prebuild(_ctx: u64, inp: *const u8, _z: u64, out: *mut u64) {
                unsafe {
                    let fl = rd::<u32>(inp as usize + 4);
                    let cnt = rd::<u32>(inp as usize + 8);
                    let arr = rd::<usize>(inp as usize + 16);
                    let idx_fmt = rd::<u32>(arr + 0x10);
                    let vtx_cnt = rd::<u32>(arr + 0x18);
                    let idx_cnt = rd::<u32>(arr + 0x1c);
                    out.write(((fl as u64) << 32) | (idx_fmt as u64));
                    out.add(1).write(((cnt as u64) << 32) | ((vtx_cnt as u64) << 16) | (idx_cnt as u64));
                }
            }
            wr::<usize>(rt.at.iat_rt_prebuild, fake_rt_prebuild as *const () as usize);
            let geom = leak_zeroed(0x30);
            wr::<u32>(geom, 2);
            wr::<u64>(geom + 0x08, 0x1000);
            wr::<u64>(geom + 0x10, 0x2000);
            wr::<u8>(geom + 0x18, 0x06);
            wr::<u8>(geom + 0x19, 0x35);
            wr::<u16>(geom + 0x1a, 0x18);
            wr::<u32>(geom + 0x1c, 3);
            wr::<u32>(geom + 0x20, 9);
            wr::<u32>(geom + 0x24, 0x40);
            wr::<u64>(geom + 0x28, 1);
            let mut out_r = 0u64;
            let mut out_s = 0u64;
            rt.run_rt_prebuild_info(
                geom as u64,
                (2 << 26) | (1 << 29) | 1,
                (&mut out_r as *mut u64) as u64,
                (&mut out_s as *mut u64) as u64,
            );
            assert_eq!(out_r, (5u64 << 32) | 0x39);
            assert_eq!(out_s, (1u64 << 32) | (9u64 << 16) | 3);

            let slot = leak_zeroed(16);
            wr::<u32>(rt.at.fence_value, 10);
            wr::<u64>(slot, 0x8888);
            wr::<u64>(slot + 8, 5);
            take_log();
            rt.run_deferred_free_enqueue(slot as u64, 0x200);
            assert_eq!(take_log(), vec!["dfree_imm:0x8888:0x200:0x10"]);

            wr::<u64>(slot + 8, 9);
            wr::<u32>(rt.at.deferred_free_bucket_count, 3);
            wr::<u8>(rt.at.deferred_free_ring_head, 1);
            MOCK_ALLOC_BUF.with(|v| *v.borrow_mut() = 0);
            rt.run_deferred_free_enqueue(slot as u64, 0x300);
            let vec_p = rt.at.deferred_free_buckets;
            assert_eq!(rd::<u32>(vec_p), 1);
            assert_eq!(rd::<u32>(vec_p + 4), 1);
            let buf = rd::<usize>(vec_p + 8);
            assert_eq!(rd::<u64>(buf), 0x8888);
            assert_eq!(rd::<u64>(buf + 0x10), 0x300);
            assert_eq!(rd::<u64>(buf + 0x18), 0x10);
        }
    }

    #[test]
    fn verify_state_and_device_forecast_accept_match_and_catch_drift() {
        let (rt, _) = make_runtime();
        let mem = unsafe { ProcessMemory::new() };
        let out = leak_zeroed(0x40);
        let desc = leak_zeroed(0x20);
        unsafe {
            wr::<u8>(desc + 6, 1);
            wr::<u8>(desc + 0x0a, 4);
            rt.run_build_tex_res_desc(out as u64, desc as u64, 0, 0);
            let before = snapshot(&mem, &rt.at, Step5B2Kind::BuildTexResDesc, &[out as u64, desc as u64, 0, 0]);
            assert_eq!(
                verify_state(&mem, &rt.at, Step5B2Kind::BuildTexResDesc, &[out as u64, desc as u64, 0, 0], &before, 0),
                StateCheck::Matched
            );
            wr::<u32>(out, 99);
            assert!(matches!(
                verify_state(&mem, &rt.at, Step5B2Kind::BuildTexResDesc, &[out as u64, desc as u64, 0, 0], &before, 0),
                StateCheck::Mismatched(_)
            ));

            let cfg = leak_zeroed(16);
            wr::<u8>(cfg + 2, 2);
            wr::<u8>(cfg + 3, 0);
            wr::<u8>(rt.at.display_mode_row, 0);
            let b_fi = snapshot(&mem, &rt.at, Step5B2Kind::FrameIntervalConfigure, &[cfg as u64]);
            let exp = expected_device(Step5B2Kind::FrameIntervalConfigure, &b_fi).unwrap();
            assert_eq!(exp.len(), 2);
            let heard0 = decode_device(
                &DeviceCall { slot: device_slot::SET_FRAME_INTERVAL_X, args: [0, 33333, 3, 0, 0, 0, 0] },
                &mem,
            );
            assert_eq!(exp[0], heard0);
        }
    }
}
