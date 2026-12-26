//! Step 2 native `sga` recording: clean-room replacements for the title's draw, dispatch,
//! indirect and state-flush entries that hand D3D12-shaped commands to a host recording bridge
//! instead of serialising put/limit packets. Opt-in through `LARP_SGA_RECORD=off|check|native`,
//! default `off`; `check` runs every entry as the title wrote it and compares each call live.

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

/// How the Step 2 recording path is engaged; anything but `check` or `native` means `Off`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SgaRecordMode {
    #[default]
    Off,
    Check,
    Native,
}

impl SgaRecordMode {
    pub const ENV: &'static str = "LARP_SGA_RECORD";

    pub fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some(text) if text.eq_ignore_ascii_case("check") => Self::Check,
            Some(text) if text.eq_ignore_ascii_case("native") => Self::Native,
            _ => Self::Off,
        }
    }

    pub fn from_env() -> Self {
        Self::parse(std::env::var(Self::ENV).ok().as_deref())
    }

    pub const fn installs_detours(self) -> bool {
        matches!(self, Self::Native)
    }

    pub const fn installs_checks(self) -> bool {
        matches!(self, Self::Check)
    }
}

/// The two title context layouts: a compute context is a graphics context without the
/// `0x12300..0x12780` block, so every field at or above the graphics command buffer sits `0x480` lower.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextClass {
    Gfx,
    Compute,
}

pub const GFX_ONLY_BLOCK_START: usize = 0x12300;
pub const GFX_ONLY_BLOCK_END: usize = 0x12780;
pub const COMPUTE_CONTEXT_SHIFT: usize = GFX_ONLY_BLOCK_END - GFX_ONLY_BLOCK_START;
pub const COMMAND_LIST_IN_BUFFER: usize = 0x48;

impl ContextClass {
    pub const fn tls_slot(self) -> usize {
        match self {
            Self::Gfx => 0x12a8,
            Self::Compute => 0x1108,
        }
    }

    pub const fn command_buffer(self) -> usize {
        match self {
            Self::Gfx => GFX_ONLY_BLOCK_END,
            Self::Compute => GFX_ONLY_BLOCK_START,
        }
    }

    pub const fn command_list(self) -> usize {
        self.command_buffer() + COMMAND_LIST_IN_BUFFER
    }

    pub const fn root_headers(self) -> usize {
        match self {
            Self::Gfx => 0x144,
            Self::Compute => 0x344,
        }
    }

    pub const fn field(self, gfx_offset: usize) -> Option<usize> {
        match self {
            Self::Gfx => Some(gfx_offset),
            Self::Compute if gfx_offset < GFX_ONLY_BLOCK_START => Some(gfx_offset),
            Self::Compute if gfx_offset < GFX_ONLY_BLOCK_END => None,
            Self::Compute => Some(gfx_offset - COMPUTE_CONTEXT_SHIFT),
        }
    }
}

pub mod ctx_field {
    pub const PENDING_DIRTY: usize = 0x20;
    pub const CALLBACK_GUARD_PTR: usize = 0x12198;
    pub const RECORDED_FLAG: usize = 0x121a4;
    pub const DIRTY_CALLBACK: usize = 0x122c0;
    pub const DIRTY_CALLBACK_USER: usize = 0x122c8;
    pub const GFX_PIPELINE_LAYOUT: usize = 0x12328;
    pub const STENCIL_REF: usize = 0x12368;
    pub const TOPOLOGY: usize = 0x1237d;
    pub const STENCIL_REF_APPLIED: usize = 0x123e8;
    pub const STATE_APPLIED_HEAD: usize = 0x123b0;
    pub const TOPOLOGY_APPLIED: usize = 0x123fd;
    pub const VERTEX_BUFFERS: usize = 0x12420;
    pub const DIRTY_LO: usize = 0x12520;
    pub const INDEX_BUFFER_DIRTY_BYTE: usize = 0x12523;
    pub const DIRTY_HI: usize = 0x12528;
    pub const VERTEX_SLOT_COUNT: usize = 0x12530;
    pub const VERTEX_PACKED: usize = 0x12538;
    pub const INDEX_BUFFER: usize = 0x12638;
    pub const COMPUTE_LAYOUT: usize = 0x10;
    pub const GFX_ROOT_SRVS: usize = 0xda40;
    pub const GFX_ROOT_UAVS: usize = 0xda80;
    pub const COMPUTE_ROOT_SRVS: usize = 0xdac0;
    pub const COMPUTE_ROOT_UAVS: usize = 0xdb00;
    pub const PIPELINE: usize = 0x32148;
    pub const COMPUTE_SIGNATURE: usize = 0x32150;
    pub const PERSISTENT_TABLES: usize = 0x32160;
    pub const GFX_CACHED_TABLES: usize = 0x32180;
    pub const COMPUTE_ROOT_CONSTANTS: usize = 0x475a0;
    pub const GFX_ROOT_CONSTANTS: usize = 0x47a48;
    pub const CACHED_STATE: usize = 0x479e0;
    pub const CACHED_STATE_LEN: usize = 0x20;
    pub const CACHED_RESOURCE: usize = 0x47a28;
    pub const CACHED_SLOT: usize = 0x47a88;
}

pub mod buffer_field {
    pub const ELEMENT_COUNT: usize = 0x8;
    pub const ELEMENT_SIZE: usize = 0xc;
    pub const ELEMENT_SIZE_MASK: u16 = 0xfff;
    pub const GPU_ADDRESS: usize = 0x38;
}

pub mod indirect_item {
    pub const FLAGS: usize = 0x10;
    pub const OFFSET_FLAGS: u16 = 0x2040;
    pub const OFFSET: usize = 0x14;
    pub const ARGUMENTS: usize = 0x20;
}

pub mod cached_object {
    pub const RESOURCE: usize = 0x20;
}

pub mod list_field {
    pub const PUT: usize = 0x18;
    pub const LIMIT: usize = 0x30;
    pub const PIPELINE_WORDS: usize = 0x544;
    pub const PIPELINE_WORDS_LEN: usize = 32;
}

/// Offsets in the pipeline layout object a context points at: the graphics root arguments
/// from `+0x30` and the compute ones from `+0xe8`.
pub mod layout_field {
    pub const GFX_TABLE_LAYOUTS: usize = 0x30;
    pub const GFX_TABLE_INDICES: usize = 0x50;
    pub const GFX_ROOT_BYTES: usize = 0x50;
    pub const GFX_CONSTANTS_INDEX: usize = 0x56;
    pub const GFX_CONSTANTS_COUNT: usize = 0x57;
    pub const GFX_SRV_INDEX: usize = 0x58;
    pub const GFX_SRV_COUNT: usize = 0x59;
    pub const GFX_UAV_INDEX: usize = 0x5a;
    pub const GFX_UAV_COUNT: usize = 0x5b;
    pub const COMPUTE_TABLE_LAYOUTS: usize = 0xe8;
    pub const COMPUTE_TABLE_INDICES: usize = 0x108;
    pub const COMPUTE_CONSTANTS_INDEX: usize = 0x10e;
    pub const COMPUTE_CONSTANTS_COUNT: usize = 0x10f;
    pub const COMPUTE_SRV_INDEX: usize = 0x110;
    pub const COMPUTE_SRV_COUNT: usize = 0x111;
    pub const COMPUTE_UAV_INDEX: usize = 0x112;
    pub const COMPUTE_UAV_COUNT: usize = 0x113;
    pub const COMPUTE_SIGNATURE: usize = 0x118;
    pub const COMPUTE_PIPELINE: usize = 0x120;
    pub const TABLE_DESCRIPTORS: usize = 0x8;
    pub const PIPELINE_WORDS: usize = 0x10;
}

pub mod list_slot {
    pub const DRAW_INSTANCED: usize = 0x60;
    pub const DRAW_INDEXED_INSTANCED: usize = 0x68;
    pub const DISPATCH: usize = 0x70;
    pub const PRIMITIVE_TOPOLOGY: usize = 0xa0;
    pub const STENCIL_REF: usize = 0xc0;
    pub const PIPELINE_STATE: usize = 0xc8;
    pub const COMPUTE_ROOT_SIGNATURE: usize = 0x108;
    pub const COMPUTE_ROOT_TABLE: usize = 0x118;
    pub const GRAPHICS_ROOT_TABLE: usize = 0x120;
    pub const COMPUTE_ROOT_CONSTANTS: usize = 0x138;
    pub const GRAPHICS_ROOT_CONSTANTS: usize = 0x140;
    pub const COMPUTE_ROOT_SRV: usize = 0x158;
    pub const GRAPHICS_ROOT_SRV: usize = 0x160;
    pub const COMPUTE_ROOT_UAV: usize = 0x168;
    pub const GRAPHICS_ROOT_UAV: usize = 0x170;
    pub const INDEX_BUFFER: usize = 0x178;
    pub const VERTEX_BUFFERS: usize = 0x180;
    pub const EXECUTE_INDIRECT: usize = 0x1e8;
    /// Provisionally `ID3D12GraphicsCommandList5::RSSetShadingRateImage`, named by position and call
    /// shape: one resource, between `RSSetShadingRate` at `+0x3f0` and the shading-rate group at `+0x400`.
    pub const SHADING_RATE_IMAGE: usize = 0x3f8;
    pub const DISPATCH_MESH: usize = 0x408;
}

pub mod title_rva {
    pub const ENSURE_GFX_LIST: usize = 0x018_8430;
    pub const ENSURE_COMPUTE_LIST: usize = 0x247_4a90;
    pub const FLUSH_GFX_STATE: usize = 0x003_2520;
    pub const FLUSH_GFX_ROOT_ARGS: usize = 0x003_2130;
    pub const FLUSH_COMPUTE_STATE_GFX_LIST: usize = 0x248_c2a0;
    pub const FLUSH_COMPUTE_STATE_COMPUTE_LIST: usize = 0x248_c6b0;
    pub const GFX_PRE_BIND: usize = 0x4e3_4010;
    pub const COMPUTE_PRE_DISPATCH: usize = 0x4da_6190;
    pub const CACHED_STATE_TAIL: usize = 0x4e4_ca80;
    pub const ALLOC_GFX_TABLE: usize = 0x248_4aa0;
    pub const ALLOC_COMPUTE_TABLE: usize = 0x248_ca60;
    pub const FILL_GFX_TABLE: usize = 0x4d9_efd0;
    pub const FILL_COMPUTE_TABLE: usize = 0x4ee_c8e0;
    pub const TABLE_GPU_OFFSET: usize = 0x75e_73b0;
    pub const SIGNATURE_DRAW: usize = 0x75e_75d8;
    pub const SIGNATURE_DRAW_INDEXED: usize = 0x75e_75e0;
    pub const SIGNATURE_DISPATCH_COMPUTE_LIST: usize = 0x75e_75e8;
    pub const SIGNATURE_DISPATCH_GFX_LIST: usize = 0x75e_75f0;
    pub const SIGNATURE_MESH: usize = 0x75e_75f8;
    pub const INDIRECT_HEAP_BUFFER: usize = 0x75d_f108;
    pub const INDIRECT_HEAP_BASE: usize = 0x75d_f140;
    pub const QUAD_STRIP_INDEX_BUFFER: usize = 0x75e_77c8;
    pub const QUAD_LIST_INDEX_BUFFER: usize = 0x75e_77d0;
    pub const TOPOLOGY_TABLE: usize = 0x61e_cf30;
}

pub const DIRTY_MASK_LO: u64 = 0x0000_03ff_fffd_ffff;
pub const DIRTY_MASK_HI: u64 = 0x0000_0372_0002_f0ff;
pub const DIRTY_TABLE_BITS: u64 = 0x0000_0070_0000_f0ff;
pub const DIRTY_CALLBACK_BITS: u64 = 0x0000_0300_0000_0000;
pub const DIRTY_INDEX_BUFFER: u64 = 1 << 24;
pub const DIRTY_STENCIL_REF: u64 = 1 << 25;
pub const DIRTY_VERTEX_BUFFERS: u64 = 1 << 29;
pub const DIRTY_IA_STATE: u64 = DIRTY_INDEX_BUFFER | DIRTY_STENCIL_REF | DIRTY_VERTEX_BUFFERS;
pub const DIRTY_TABLE_0: u64 = 0x1011;
pub const DIRTY_GFX_TABLES_REBIND: u64 = 1 << 16;
pub const DIRTY_COMPUTE_TABLES_REBIND: u64 = 1 << 17;
pub const DIRTY_ROOT_SRVS: u64 = 1 << 36;
pub const DIRTY_ROOT_UAVS: u64 = 1 << 37;
pub const DIRTY_ROOT_CONSTANTS: u64 = 1 << 38;
pub const DIRTY_ROOT_ARGS: u64 = DIRTY_ROOT_SRVS | DIRTY_ROOT_UAVS | DIRTY_ROOT_CONSTANTS;
pub const KEEPS_PIPELINE_MASK: u64 = 0x0300_0000_0000_0000;
pub const KEEPS_PIPELINE_BITS: u64 = 0x0200_0000_0000_0000;
pub const ROOT_TABLES: usize = 4;
pub const ROOT_INDEX_UNUSED: u8 = 0xff;
pub const CALLBACK_GUARD: u32 = 0x0400_0000;
pub const VERTEX_SLOT_CAPACITY: u32 = 32;
pub const TOPOLOGY_QUAD_LIST: u8 = 0x06;
pub const TOPOLOGY_QUAD_STRIP: u8 = 0x13;
pub const TOPOLOGY_TRIANGLE_LIST: u32 = 4;
pub const FORMAT_R16_UINT: u32 = 0x39;
pub const FORMAT_R32_UINT: u32 = 0x2a;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MergedDirty {
    pub lo: u64,
    pub hi: u64,
}

pub const fn merge_dirty(pending: u64, lo: u64, hi: u64) -> MergedDirty {
    MergedDirty { lo: (pending & DIRTY_MASK_LO) | lo, hi: (pending & DIRTY_MASK_HI) | hi }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrawFlush {
    None,
    RootArgs,
    FullState,
}

pub const fn draw_flush(bits: u64) -> DrawFlush {
    if bits & !DIRTY_TABLE_BITS != 0 {
        DrawFlush::FullState
    } else if bits != 0 {
        DrawFlush::RootArgs
    } else {
        DrawFlush::None
    }
}

/// `D3D12_VERTEX_BUFFER_VIEW`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VertexBufferView {
    pub location: u64,
    pub size: u32,
    pub stride: u32,
}

/// `D3D12_INDEX_BUFFER_VIEW`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IndexBufferView {
    pub location: u64,
    pub size: u32,
    pub format: u32,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootStage {
    Graphics = 0,
    Compute = 1,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootViewKind {
    Srv = 0,
    Uav = 1,
}

/// One native recording command, shaped like the D3D12 call the host recorder makes for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordCmd {
    PrimitiveTopology { topology: u32 },
    StencilRef { value: u32 },
    IndexBuffer { view: Option<IndexBufferView> },
    VertexBuffers { start_slot: u32, views: Vec<VertexBufferView> },
    DrawInstanced { vertex_count: u32, instance_count: u32, start_vertex: u32, start_instance: u32 },
    DrawIndexedInstanced { index_count: u32, instance_count: u32, start_index: u32, base_vertex: i32, start_instance: u32 },
    Dispatch { x: u32, y: u32, z: u32 },
    DispatchMesh { x: u32, y: u32, z: u32 },
    ExecuteIndirect { signature: u64, max_count: u32, arguments: u64, arguments_offset: u64, count_buffer: u64, count_offset: u64 },
    ShadingRateImage { resource: u64 },
    PipelineState { pipeline: u64 },
    ComputeRootSignature { signature: u64 },
    RootDescriptorTable { stage: RootStage, index: u32, base: u64 },
    RootConstants { stage: RootStage, index: u32, values: Vec<u32>, dest_offset: u32 },
    RootView { stage: RootStage, kind: RootViewKind, index: u32, address: u64 },
}

/// The host recorder's entry points; `apps/larp` fills it from `larp_gpu::sga_bridge`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Bridge {
    pub draw_instanced: unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32),
    pub draw_indexed_instanced: unsafe extern "system" fn(*mut c_void, u32, u32, u32, i32, u32),
    pub dispatch: unsafe extern "system" fn(*mut c_void, u32, u32, u32),
    pub dispatch_mesh: unsafe extern "system" fn(*mut c_void, u32, u32, u32),
    pub execute_indirect: unsafe extern "system" fn(*mut c_void, u64, u32, u64, u64, u64, u64),
    pub ia_set_primitive_topology: unsafe extern "system" fn(*mut c_void, u32),
    pub ia_set_index_buffer: unsafe extern "system" fn(*mut c_void, *const IndexBufferView),
    pub ia_set_vertex_buffers: unsafe extern "system" fn(*mut c_void, u32, u32, *const VertexBufferView),
    pub om_set_stencil_ref: unsafe extern "system" fn(*mut c_void, u32),
    pub rs_set_shading_rate_image: unsafe extern "system" fn(*mut c_void, u64),
    pub set_pipeline_state: unsafe extern "system" fn(*mut c_void, u64),
    pub set_compute_root_signature: unsafe extern "system" fn(*mut c_void, u64),
    pub set_root_descriptor_table: unsafe extern "system" fn(*mut c_void, u32, u32, u64),
    pub set_root_constants: unsafe extern "system" fn(*mut c_void, u32, u32, u32, *const u32, u32),
    pub set_root_view: unsafe extern "system" fn(*mut c_void, u32, u32, u32, u64),
}

impl RecordCmd {
    /// Hands this command to the host recorder for `list`.
    ///
    /// # Safety
    /// `list` must be a live command list the bridge accepts.
    pub unsafe fn replay(&self, bridge: &Bridge, list: *mut c_void) {
        unsafe {
            match self {
                Self::PrimitiveTopology { topology } => (bridge.ia_set_primitive_topology)(list, *topology),
                Self::StencilRef { value } => (bridge.om_set_stencil_ref)(list, *value),
                Self::IndexBuffer { view: Some(view) } => (bridge.ia_set_index_buffer)(list, view),
                Self::IndexBuffer { view: None } => (bridge.ia_set_index_buffer)(list, std::ptr::null()),
                Self::VertexBuffers { start_slot, views } => {
                    (bridge.ia_set_vertex_buffers)(list, *start_slot, views.len() as u32, views.as_ptr())
                }
                Self::DrawInstanced { vertex_count, instance_count, start_vertex, start_instance } => {
                    (bridge.draw_instanced)(list, *vertex_count, *instance_count, *start_vertex, *start_instance)
                }
                Self::DrawIndexedInstanced { index_count, instance_count, start_index, base_vertex, start_instance } => {
                    (bridge.draw_indexed_instanced)(list, *index_count, *instance_count, *start_index, *base_vertex, *start_instance)
                }
                Self::Dispatch { x, y, z } => (bridge.dispatch)(list, *x, *y, *z),
                Self::DispatchMesh { x, y, z } => (bridge.dispatch_mesh)(list, *x, *y, *z),
                Self::ExecuteIndirect { signature, max_count, arguments, arguments_offset, count_buffer, count_offset } => {
                    (bridge.execute_indirect)(list, *signature, *max_count, *arguments, *arguments_offset, *count_buffer, *count_offset)
                }
                Self::ShadingRateImage { resource } => (bridge.rs_set_shading_rate_image)(list, *resource),
                Self::PipelineState { pipeline } => (bridge.set_pipeline_state)(list, *pipeline),
                Self::ComputeRootSignature { signature } => (bridge.set_compute_root_signature)(list, *signature),
                Self::RootDescriptorTable { stage, index, base } => {
                    (bridge.set_root_descriptor_table)(list, *stage as u32, *index, *base)
                }
                Self::RootConstants { stage, index, values, dest_offset } => {
                    (bridge.set_root_constants)(list, *stage as u32, *index, values.len() as u32, values.as_ptr(), *dest_offset)
                }
                Self::RootView { stage, kind, index, address } => {
                    (bridge.set_root_view)(list, *stage as u32, *kind as u32, *index, *address)
                }
            }
        }
    }
}

/// Absolute-address reads of title memory, so decoders run on a live process or on a test image.
pub trait Memory {
    fn u8(&self, address: usize) -> u8;
    fn u16(&self, address: usize) -> u16;
    fn u32(&self, address: usize) -> u32;
    fn u64(&self, address: usize) -> u64;
}

pub struct ProcessMemory(());

impl ProcessMemory {
    /// # Safety
    /// Every address later read through the value must be mapped and readable.
    pub const unsafe fn new() -> Self {
        Self(())
    }
}

impl Memory for ProcessMemory {
    fn u8(&self, address: usize) -> u8 {
        unsafe { (address as *const u8).read() }
    }

    fn u16(&self, address: usize) -> u16 {
        unsafe { (address as *const u16).read_unaligned() }
    }

    fn u32(&self, address: usize) -> u32 {
        unsafe { (address as *const u32).read_unaligned() }
    }

    fn u64(&self, address: usize) -> u64 {
        unsafe { (address as *const u64).read_unaligned() }
    }
}

pub fn decode_topology(mem: &dyn Memory, ctx: usize) -> Option<u32> {
    let wanted = mem.u8(ctx + ctx_field::TOPOLOGY);
    if wanted == mem.u8(ctx + ctx_field::TOPOLOGY_APPLIED) {
        return None;
    }
    Some(match wanted {
        TOPOLOGY_QUAD_LIST | TOPOLOGY_QUAD_STRIP => TOPOLOGY_TRIANGLE_LIST,
        other => other as u32,
    })
}

pub fn packet_topology(mem: &dyn Memory, image: usize, topology: u32) -> u32 {
    mem.u8(image + title_rva::TOPOLOGY_TABLE + topology as usize) as u32
}

fn buffer_bytes(mem: &dyn Memory, buffer: usize) -> (u32, u32) {
    let element = (mem.u16(buffer + buffer_field::ELEMENT_SIZE) & buffer_field::ELEMENT_SIZE_MASK) as u32;
    (element, element.wrapping_mul(mem.u32(buffer + buffer_field::ELEMENT_COUNT)))
}

pub fn decode_index_buffer(mem: &dyn Memory, ctx: usize) -> Option<IndexBufferView> {
    let buffer = mem.u64(ctx + ctx_field::INDEX_BUFFER) as usize;
    if buffer == 0 {
        return None;
    }
    let (element, size) = buffer_bytes(mem, buffer);
    let format = if element == 4 { FORMAT_R32_UINT } else { FORMAT_R16_UINT };
    Some(IndexBufferView { location: mem.u64(buffer + buffer_field::GPU_ADDRESS), size, format })
}

pub fn decode_vertex_buffers(mem: &dyn Memory, ctx: usize) -> Vec<VertexBufferView> {
    let slots = mem.u32(ctx + ctx_field::VERTEX_SLOT_COUNT).min(VERTEX_SLOT_CAPACITY) as usize;
    let mut views = Vec::with_capacity(slots);
    for slot in 0..slots {
        let buffer = mem.u64(ctx + ctx_field::VERTEX_BUFFERS + 8 * slot) as usize;
        if buffer == 0 {
            continue;
        }
        let packed = mem.u64(ctx + ctx_field::VERTEX_PACKED + 8 * slot);
        let byte_offset = (packed >> 32) as u32;
        let (_, bytes) = buffer_bytes(mem, buffer);
        views.push(VertexBufferView {
            location: mem.u64(buffer + buffer_field::GPU_ADDRESS).wrapping_add(byte_offset as u64),
            size: bytes.wrapping_sub(byte_offset),
            stride: packed as u32,
        });
    }
    views
}

/// The input-assembler and stencil commands the title's graphics state flush records for
/// `dirty`, in its emission order: topology, index buffer, vertex buffers, stencil reference.
pub fn decode_ia_state(mem: &dyn Memory, ctx: usize, dirty: u64) -> Vec<RecordCmd> {
    let mut cmds = Vec::new();
    if let Some(topology) = decode_topology(mem, ctx) {
        cmds.push(RecordCmd::PrimitiveTopology { topology });
    }
    if dirty & DIRTY_INDEX_BUFFER != 0 {
        cmds.push(RecordCmd::IndexBuffer { view: decode_index_buffer(mem, ctx) });
    }
    if dirty & DIRTY_VERTEX_BUFFERS != 0 {
        let views = decode_vertex_buffers(mem, ctx);
        if !views.is_empty() {
            cmds.push(RecordCmd::VertexBuffers { start_slot: 0, views });
        }
    }
    if dirty & DIRTY_STENCIL_REF != 0 {
        cmds.push(RecordCmd::StencilRef { value: mem.u32(ctx + ctx_field::STENCIL_REF) });
    }
    cmds
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuadIndices {
    List,
    Strip,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrawPlan {
    pub quad_indices: Option<QuadIndices>,
    pub cmd: RecordCmd,
}

pub fn plan_draw(topology: u8, count: u32, instance_count: u32, start: u32) -> DrawPlan {
    let indexed = |index_count| RecordCmd::DrawIndexedInstanced {
        index_count,
        instance_count,
        start_index: 0,
        base_vertex: start as i32,
        start_instance: 0,
    };
    match topology {
        TOPOLOGY_QUAD_LIST => DrawPlan {
            quad_indices: Some(QuadIndices::List),
            cmd: indexed(count.wrapping_mul(3).wrapping_sub(6)),
        },
        TOPOLOGY_QUAD_STRIP => DrawPlan {
            quad_indices: Some(QuadIndices::Strip),
            cmd: indexed(count.wrapping_mul(6) >> 2),
        },
        _ => DrawPlan {
            quad_indices: None,
            cmd: RecordCmd::DrawInstanced { vertex_count: count, instance_count, start_vertex: start, start_instance: 0 },
        },
    }
}

pub fn decode_indirect_item(mem: &dyn Memory, item: usize, extra: u32) -> (u64, u64) {
    let base = if mem.u16(item + indirect_item::FLAGS) & indirect_item::OFFSET_FLAGS != 0 {
        mem.u32(item + indirect_item::OFFSET)
    } else {
        0
    };
    (mem.u64(item + indirect_item::ARGUMENTS), base.wrapping_add(extra) as u64)
}

pub const fn single_indirect(signature: u64, arguments: u64, arguments_offset: u64) -> RecordCmd {
    RecordCmd::ExecuteIndirect { signature, max_count: 1, arguments, arguments_offset, count_buffer: 0, count_offset: 0 }
}

pub fn decode_cached_resource(mem: &dyn Memory, object: usize) -> RecordCmd {
    let resource = if object == 0 { 0 } else { mem.u64(object + cached_object::RESOURCE) };
    RecordCmd::ShadingRateImage { resource }
}

pub type ContextFn = unsafe extern "win64" fn(*mut u8);
pub type DirtyFlushFn = unsafe extern "win64" fn(*mut u8, u64);
pub type DirtyCallbackFn = unsafe extern "win64" fn(*mut u8, u64, u64);
pub type TableAllocFn = unsafe extern "win64" fn(*mut u8, *mut u64, u32);
pub type TableFillFn = unsafe extern "win64" fn(*mut u8, *const u8, u64);

/// The title functions and globals the native entries still call or read.
#[derive(Clone, Copy)]
pub struct Title {
    pub ensure_gfx_list: ContextFn,
    pub ensure_compute_list: ContextFn,
    pub flush_gfx_state: DirtyFlushFn,
    pub flush_gfx_root_args: DirtyFlushFn,
    pub flush_compute_state_gfx_list: ContextFn,
    pub flush_compute_state_compute_list: ContextFn,
    pub gfx_pre_bind: ContextFn,
    pub compute_pre_dispatch: ContextFn,
    pub cached_state_tail: ContextFn,
    pub alloc_gfx_table: TableAllocFn,
    pub alloc_compute_table: TableAllocFn,
    pub fill_gfx_table: TableFillFn,
    pub fill_compute_table: TableFillFn,
    pub table_gpu_offset: usize,
    pub signature_mesh: usize,
    pub signature_draw: usize,
    pub signature_draw_indexed: usize,
    pub signature_dispatch_compute_list: usize,
    pub signature_dispatch_gfx_list: usize,
    pub indirect_heap_buffer: usize,
    pub indirect_heap_base: usize,
    pub quad_list_index_buffer: usize,
    pub quad_strip_index_buffer: usize,
}

impl Title {
    /// # Safety
    /// `base` must be the mapped image of the title build the Step 2 targets were cut from.
    pub unsafe fn from_image(base: usize) -> Self {
        let context_fn = |rva: usize| unsafe { std::mem::transmute::<usize, ContextFn>(base + rva) };
        let flush_fn = |rva: usize| unsafe { std::mem::transmute::<usize, DirtyFlushFn>(base + rva) };
        let alloc_fn = |rva: usize| unsafe { std::mem::transmute::<usize, TableAllocFn>(base + rva) };
        let fill_fn = |rva: usize| unsafe { std::mem::transmute::<usize, TableFillFn>(base + rva) };
        Self {
            ensure_gfx_list: context_fn(title_rva::ENSURE_GFX_LIST),
            ensure_compute_list: context_fn(title_rva::ENSURE_COMPUTE_LIST),
            flush_gfx_state: flush_fn(title_rva::FLUSH_GFX_STATE),
            flush_gfx_root_args: flush_fn(title_rva::FLUSH_GFX_ROOT_ARGS),
            flush_compute_state_gfx_list: context_fn(title_rva::FLUSH_COMPUTE_STATE_GFX_LIST),
            flush_compute_state_compute_list: context_fn(title_rva::FLUSH_COMPUTE_STATE_COMPUTE_LIST),
            gfx_pre_bind: context_fn(title_rva::GFX_PRE_BIND),
            compute_pre_dispatch: context_fn(title_rva::COMPUTE_PRE_DISPATCH),
            cached_state_tail: context_fn(title_rva::CACHED_STATE_TAIL),
            alloc_gfx_table: alloc_fn(title_rva::ALLOC_GFX_TABLE),
            alloc_compute_table: alloc_fn(title_rva::ALLOC_COMPUTE_TABLE),
            fill_gfx_table: fill_fn(title_rva::FILL_GFX_TABLE),
            fill_compute_table: fill_fn(title_rva::FILL_COMPUTE_TABLE),
            table_gpu_offset: base + title_rva::TABLE_GPU_OFFSET,
            signature_mesh: base + title_rva::SIGNATURE_MESH,
            signature_draw: base + title_rva::SIGNATURE_DRAW,
            signature_draw_indexed: base + title_rva::SIGNATURE_DRAW_INDEXED,
            signature_dispatch_compute_list: base + title_rva::SIGNATURE_DISPATCH_COMPUTE_LIST,
            signature_dispatch_gfx_list: base + title_rva::SIGNATURE_DISPATCH_GFX_LIST,
            indirect_heap_buffer: base + title_rva::INDIRECT_HEAP_BUFFER,
            indirect_heap_base: base + title_rva::INDIRECT_HEAP_BASE,
            quad_list_index_buffer: base + title_rva::QUAD_LIST_INDEX_BUFFER,
            quad_strip_index_buffer: base + title_rva::QUAD_STRIP_INDEX_BUFFER,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Runtime {
    pub title: Title,
    pub bridge: Bridge,
}

static RUNTIME: OnceLock<Runtime> = OnceLock::new();
static FLUSH_GFX_STATE_REST: AtomicUsize = AtomicUsize::new(0);

unsafe fn load<T: Copy>(base: *mut u8, offset: usize) -> T {
    unsafe { base.add(offset).cast::<T>().read_unaligned() }
}

unsafe fn store<T>(base: *mut u8, offset: usize, value: T) {
    unsafe { base.add(offset).cast::<T>().write_unaligned(value) }
}

unsafe fn global(address: usize) -> u64 {
    unsafe { (address as *const u64).read_unaligned() }
}

unsafe fn command_list(rt: &Runtime, ctx: *mut u8, class: ContextClass) -> *mut u8 {
    unsafe {
        let list: *mut u8 = load(ctx, class.command_list());
        if !list.is_null() {
            return list;
        }
        match class {
            ContextClass::Gfx => (rt.title.ensure_gfx_list)(ctx.add(class.command_buffer())),
            ContextClass::Compute => (rt.title.ensure_compute_list)(ctx.add(class.command_buffer())),
        }
        load(ctx, class.command_list())
    }
}

unsafe fn run_dirty_callback(ctx: *mut u8, bits: u64) -> bool {
    unsafe {
        if bits & DIRTY_CALLBACK_BITS == 0 {
            return false;
        }
        let callback: usize = load(ctx, ctx_field::DIRTY_CALLBACK);
        if callback == 0 {
            return false;
        }
        let guard = &*load::<*const AtomicU32>(ctx, ctx_field::CALLBACK_GUARD_PTR);
        guard.fetch_add(CALLBACK_GUARD, Ordering::AcqRel);
        let callback = std::mem::transmute::<usize, DirtyCallbackFn>(callback);
        callback(ctx, bits, load(ctx, ctx_field::DIRTY_CALLBACK_USER));
        guard.fetch_sub(CALLBACK_GUARD, Ordering::AcqRel);
        true
    }
}

unsafe fn merge_pending_dirty(ctx: *mut u8) -> MergedDirty {
    unsafe {
        let merged = merge_dirty(load(ctx, ctx_field::PENDING_DIRTY), load(ctx, ctx_field::DIRTY_LO), load(ctx, ctx_field::DIRTY_HI));
        store(ctx, ctx_field::DIRTY_LO, merged.lo);
        store(ctx, ctx_field::DIRTY_HI, merged.hi);
        store(ctx, ctx_field::PENDING_DIRTY, 0u64);
        merged
    }
}

unsafe fn or_field(ctx: *mut u8, offset: usize, bits: u64) {
    unsafe { store(ctx, offset, load::<u64>(ctx, offset) | bits) }
}

unsafe fn take_draw_dirty(ctx: *mut u8, bits: u64) -> u64 {
    unsafe {
        let late: u64 = load(ctx, ctx_field::PENDING_DIRTY);
        store(ctx, ctx_field::PENDING_DIRTY, 0u64);
        or_field(ctx, ctx_field::DIRTY_HI, late);
        store(ctx, ctx_field::DIRTY_LO, 0u64);
        bits | late
    }
}

unsafe fn gfx_draw_prefix(rt: &Runtime, ctx: *mut u8) -> bool {
    unsafe {
        let merged = merge_pending_dirty(ctx);
        let bits = if run_dirty_callback(ctx, merged.lo) { load(ctx, ctx_field::DIRTY_LO) } else { merged.lo };
        match draw_flush(bits) {
            DrawFlush::FullState => (rt.title.flush_gfx_state)(ctx, take_draw_dirty(ctx, bits)),
            DrawFlush::RootArgs => (rt.title.flush_gfx_root_args)(ctx, take_draw_dirty(ctx, bits)),
            DrawFlush::None => {}
        }
        if merged.lo & DIRTY_TABLE_BITS != 0 {
            or_field(ctx, ctx_field::DIRTY_HI, DIRTY_TABLE_BITS);
        }
        store(ctx, ctx_field::RECORDED_FLAG, 1u8);
        (rt.title.gfx_pre_bind)(ctx.add(ContextClass::Gfx.command_buffer()));
        load::<u64>(ctx, ctx_field::PIPELINE) != 0
    }
}

unsafe fn compute_on_gfx_prefix(rt: &Runtime, ctx: *mut u8) {
    unsafe {
        let merged = merge_pending_dirty(ctx);
        let bits = if run_dirty_callback(ctx, merged.hi) { load(ctx, ctx_field::DIRTY_HI) } else { merged.hi };
        if bits != 0 {
            (rt.title.flush_compute_state_gfx_list)(ctx);
        }
        if merged.hi & DIRTY_TABLE_BITS != 0 {
            or_field(ctx, ctx_field::DIRTY_LO, DIRTY_TABLE_BITS);
        }
    }
}

unsafe fn compute_prefix(rt: &Runtime, ctx: *mut u8) {
    unsafe {
        let pending: u64 = load(ctx, ctx_field::PENDING_DIRTY);
        let bits = if run_dirty_callback(ctx, pending) { load(ctx, ctx_field::PENDING_DIRTY) } else { pending };
        if bits != 0 {
            (rt.title.flush_compute_state_compute_list)(ctx);
        }
    }
}

unsafe fn item_indirect(signature: usize, item: *const u8, extra: u32) -> RecordCmd {
    unsafe {
        let (arguments, offset) = decode_indirect_item(&ProcessMemory::new(), item as usize, extra);
        single_indirect(global(signature), arguments, offset)
    }
}

unsafe fn heap_indirect(rt: &Runtime, signature: usize, address: u64) -> RecordCmd {
    unsafe {
        single_indirect(
            global(signature),
            global(rt.title.indirect_heap_buffer),
            address.wrapping_sub(global(rt.title.indirect_heap_base)),
        )
    }
}

unsafe fn gfx_draw(rt: &Runtime, ctx: *mut u8, cmd: impl FnOnce() -> RecordCmd) {
    unsafe {
        let list = command_list(rt, ctx, ContextClass::Gfx);
        if gfx_draw_prefix(rt, ctx) {
            cmd().replay(&rt.bridge, list.cast());
        }
    }
}

unsafe fn gfx_dispatch(rt: &Runtime, ctx: *mut u8, cmd: impl FnOnce() -> RecordCmd) {
    unsafe {
        let list = command_list(rt, ctx, ContextClass::Gfx);
        compute_on_gfx_prefix(rt, ctx);
        cmd().replay(&rt.bridge, list.cast());
    }
}

unsafe fn compute_dispatch(rt: &Runtime, ctx: *mut u8, guarded: bool, cmd: impl FnOnce() -> RecordCmd) {
    unsafe {
        let list = command_list(rt, ctx, ContextClass::Compute);
        if guarded {
            (rt.title.compute_pre_dispatch)(ctx.add(ContextClass::Compute.command_buffer()));
        }
        compute_prefix(rt, ctx);
        cmd().replay(&rt.bridge, list.cast());
    }
}

const fn class_offset(class: ContextClass, gfx_offset: usize) -> usize {
    match class {
        ContextClass::Gfx => gfx_offset,
        ContextClass::Compute => gfx_offset - COMPUTE_CONTEXT_SHIFT,
    }
}

pub(crate) trait FlushEnv {
    fn u8(&self, address: usize) -> u8;
    fn u16(&self, address: usize) -> u16;
    fn u32(&self, address: usize) -> u32;
    fn u64(&self, address: usize) -> u64;
    fn set_u64(&mut self, address: usize, value: u64);
    fn copy(&mut self, from: usize, to: usize, len: usize);
    fn command_list(&mut self, ctx: usize, class: ContextClass) -> usize;
    fn pre_bind(&mut self, ctx: usize, class: ContextClass);
    fn fresh_table(&mut self, ctx: usize, class: ContextClass, layout: usize, descriptors: u32, cached_at: usize) -> u64;
    fn emit(&mut self, list: usize, cmd: RecordCmd);
}

struct LiveFlush<'a> {
    rt: &'a Runtime,
    mem: ProcessMemory,
}

impl<'a> LiveFlush<'a> {
    unsafe fn new(rt: &'a Runtime) -> Self {
        Self { rt, mem: unsafe { ProcessMemory::new() } }
    }
}

impl FlushEnv for LiveFlush<'_> {
    fn u8(&self, address: usize) -> u8 {
        self.mem.u8(address)
    }

    fn u16(&self, address: usize) -> u16 {
        self.mem.u16(address)
    }

    fn u32(&self, address: usize) -> u32 {
        self.mem.u32(address)
    }

    fn u64(&self, address: usize) -> u64 {
        self.mem.u64(address)
    }

    fn set_u64(&mut self, address: usize, value: u64) {
        unsafe { (address as *mut u64).write_unaligned(value) }
    }

    fn copy(&mut self, from: usize, to: usize, len: usize) {
        unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, len) }
    }

    fn command_list(&mut self, ctx: usize, class: ContextClass) -> usize {
        unsafe { command_list(self.rt, ctx as *mut u8, class) as usize }
    }

    fn pre_bind(&mut self, ctx: usize, class: ContextClass) {
        unsafe {
            let buffer = (ctx as *mut u8).add(class.command_buffer());
            match class {
                ContextClass::Gfx => (self.rt.title.gfx_pre_bind)(buffer),
                ContextClass::Compute => (self.rt.title.compute_pre_dispatch)(buffer),
            }
        }
    }

    fn fresh_table(&mut self, ctx: usize, class: ContextClass, layout: usize, descriptors: u32, _cached_at: usize) -> u64 {
        let title = &self.rt.title;
        let (alloc, fill) = match class {
            ContextClass::Gfx => (title.alloc_gfx_table, title.fill_gfx_table),
            ContextClass::Compute => (title.alloc_compute_table, title.fill_compute_table),
        };
        unsafe {
            let buffer = (ctx as *mut u8).add(class.command_buffer());
            let mut space = 0u64;
            alloc(buffer, &mut space, descriptors);
            fill(buffer, layout as *const u8, space);
            space.wrapping_add(global(title.table_gpu_offset))
        }
    }

    fn emit(&mut self, list: usize, cmd: RecordCmd) {
        unsafe { cmd.replay(&self.rt.bridge, list as *mut c_void) }
    }
}

#[derive(Clone, Copy)]
enum DirtyBits {
    Passed(u64),
    Field(usize),
}

impl DirtyBits {
    fn read(self, env: &dyn FlushEnv) -> u64 {
        match self {
            Self::Passed(bits) => bits,
            Self::Field(at) => env.u64(at),
        }
    }
}

#[derive(Clone, Copy)]
struct RootRun {
    index_at: usize,
    count_at: usize,
    values: usize,
}

struct RootArgs {
    stage: RootStage,
    class: ContextClass,
    dirty: DirtyBits,
    table_layouts: usize,
    table_indices: usize,
    cached_tables: usize,
    rebind: u64,
    skips_empty_tables: bool,
    srvs: RootRun,
    uavs: RootRun,
    constants: RootRun,
}

fn flush_tables(env: &mut dyn FlushEnv, ctx: usize, list: usize, args: &RootArgs) {
    let stage = args.stage;
    for table in 0..ROOT_TABLES {
        let index_at = args.table_indices + table;
        let index = env.u8(index_at);
        if index == ROOT_INDEX_UNUSED {
            continue;
        }
        let bits = args.dirty.read(env);
        let cached_at = args.cached_tables + 8 * table;
        let cached = env.u64(cached_at);
        if (bits >> table) & DIRTY_TABLE_0 == 0 && cached != 0 {
            if bits & args.rebind != 0 {
                env.emit(list, RecordCmd::RootDescriptorTable { stage, index: u32::from(index), base: cached });
            }
            continue;
        }
        let persistent = env.u64(ctx + class_offset(args.class, ctx_field::PERSISTENT_TABLES) + 8 * table);
        let base = if persistent != 0 {
            persistent
        } else {
            let layout = env.u64(args.table_layouts + 8 * table) as usize;
            let descriptors = u32::from(env.u16(layout + layout_field::TABLE_DESCRIPTORS));
            if descriptors == 0 && args.skips_empty_tables {
                continue;
            }
            env.fresh_table(ctx, args.class, layout, descriptors, cached_at)
        };
        env.set_u64(cached_at, base);
        let index = u32::from(env.u8(index_at));
        env.emit(list, RecordCmd::RootDescriptorTable { stage, index, base });
    }
}

fn flush_views(env: &mut dyn FlushEnv, list: usize, stage: RootStage, kind: RootViewKind, run: RootRun) {
    let mut view = 0;
    while view < usize::from(env.u8(run.count_at)) {
        let index = u32::from(env.u8(run.index_at)) + view as u32;
        let address = env.u64(run.values + 8 * view);
        env.emit(list, RecordCmd::RootView { stage, kind, index, address });
        view += 1;
    }
}

fn flush_constants(env: &mut dyn FlushEnv, list: usize, stage: RootStage, run: RootRun) {
    let count = usize::from(env.u8(run.count_at));
    if count == 0 {
        return;
    }
    let index = u32::from(env.u8(run.index_at));
    let values = (0..count).map(|word| env.u32(run.values + 4 * word)).collect();
    env.emit(list, RecordCmd::RootConstants { stage, index, values, dest_offset: 0 });
}

fn flush_root_runs(env: &mut dyn FlushEnv, list: usize, args: &RootArgs) {
    if args.dirty.read(env) & DIRTY_ROOT_SRVS != 0 {
        flush_views(env, list, args.stage, RootViewKind::Srv, args.srvs);
    }
    if args.dirty.read(env) & DIRTY_ROOT_UAVS != 0 {
        flush_views(env, list, args.stage, RootViewKind::Uav, args.uavs);
    }
    if args.dirty.read(env) & DIRTY_ROOT_CONSTANTS != 0 {
        flush_constants(env, list, args.stage, args.constants);
    }
}

pub(crate) fn flush_root_args(env: &mut dyn FlushEnv, ctx: usize, dirty: u64) {
    let layout = env.u64(ctx + ctx_field::GFX_PIPELINE_LAYOUT) as usize;
    let list = env.command_list(ctx, ContextClass::Gfx);
    let run = |index: usize, count: usize, values: usize| RootRun { index_at: layout + index, count_at: layout + count, values: ctx + values };
    let args = RootArgs {
        stage: RootStage::Graphics,
        class: ContextClass::Gfx,
        dirty: DirtyBits::Passed(dirty),
        table_layouts: layout + layout_field::GFX_TABLE_LAYOUTS,
        table_indices: layout + layout_field::GFX_TABLE_INDICES,
        cached_tables: ctx + ctx_field::GFX_CACHED_TABLES,
        rebind: DIRTY_GFX_TABLES_REBIND,
        skips_empty_tables: true,
        srvs: run(layout_field::GFX_SRV_INDEX, layout_field::GFX_SRV_COUNT, ctx_field::GFX_ROOT_SRVS),
        uavs: run(layout_field::GFX_UAV_INDEX, layout_field::GFX_UAV_COUNT, ctx_field::GFX_ROOT_UAVS),
        constants: run(layout_field::GFX_CONSTANTS_INDEX, layout_field::GFX_CONSTANTS_COUNT, ctx_field::GFX_ROOT_CONSTANTS),
    };
    flush_tables(env, ctx, list, &args);
    flush_root_runs(env, list, &args);
}

pub(crate) fn flush_compute_state(env: &mut dyn FlushEnv, ctx: usize, class: ContextClass) {
    let list = env.command_list(ctx, class);
    let layout = env.u64(ctx + ctx_field::COMPUTE_LAYOUT) as usize;
    let is_gfx = class == ContextClass::Gfx;
    let dirty_at = ctx + if is_gfx { ctx_field::DIRTY_HI } else { ctx_field::PENDING_DIRTY };

    let pipeline = env.u64(layout + layout_field::COMPUTE_PIPELINE);
    let pipeline_at = ctx + class_offset(class, ctx_field::PIPELINE);
    let keeps_pipeline = is_gfx && env.u64(layout + layout_field::GFX_ROOT_BYTES) & KEEPS_PIPELINE_MASK == KEEPS_PIPELINE_BITS;
    if env.u64(pipeline_at) != pipeline && !keeps_pipeline {
        env.set_u64(pipeline_at, pipeline);
        env.copy(pipeline as usize + layout_field::PIPELINE_WORDS, list + list_field::PIPELINE_WORDS, list_field::PIPELINE_WORDS_LEN);
        env.emit(list, RecordCmd::PipelineState { pipeline });
        if is_gfx {
            env.set_u64(ctx + ctx_field::STATE_APPLIED_HEAD, 0);
            env.set_u64(ctx + ctx_field::DIRTY_LO, DIRTY_MASK_LO);
        }
    }

    let signature = env.u64(layout + layout_field::COMPUTE_SIGNATURE);
    let signature_at = ctx + class_offset(class, ctx_field::COMPUTE_SIGNATURE);
    if env.u64(signature_at) != signature {
        env.emit(list, RecordCmd::ComputeRootSignature { signature });
        let signature = env.u64(layout + layout_field::COMPUTE_SIGNATURE);
        env.set_u64(signature_at, signature);
        let bits = env.u64(dirty_at);
        env.set_u64(dirty_at, bits | DIRTY_ROOT_ARGS);
    }

    env.pre_bind(ctx, class);

    let run = |index: usize, count: usize, values: usize| RootRun { index_at: layout + index, count_at: layout + count, values: ctx + values };
    let args = RootArgs {
        stage: RootStage::Compute,
        class,
        dirty: DirtyBits::Field(dirty_at),
        table_layouts: layout + layout_field::COMPUTE_TABLE_LAYOUTS,
        table_indices: layout + layout_field::COMPUTE_TABLE_INDICES,
        cached_tables: ctx + if is_gfx { ctx_field::CACHED_STATE } else { class_offset(class, ctx_field::GFX_CACHED_TABLES) },
        rebind: DIRTY_COMPUTE_TABLES_REBIND,
        skips_empty_tables: false,
        srvs: run(layout_field::COMPUTE_SRV_INDEX, layout_field::COMPUTE_SRV_COUNT, ctx_field::COMPUTE_ROOT_SRVS),
        uavs: run(layout_field::COMPUTE_UAV_INDEX, layout_field::COMPUTE_UAV_COUNT, ctx_field::COMPUTE_ROOT_UAVS),
        constants: run(
            layout_field::COMPUTE_CONSTANTS_INDEX,
            layout_field::COMPUTE_CONSTANTS_COUNT,
            class_offset(class, ctx_field::COMPUTE_ROOT_CONSTANTS),
        ),
    };
    if !(is_gfx && env.u32(layout + layout_field::COMPUTE_TABLE_INDICES) == u32::MAX) {
        flush_tables(env, ctx, list, &args);
    }
    flush_root_runs(env, list, &args);
    env.set_u64(dirty_at, 0);
}

/// Clean-room bodies of the twenty-two entries `sga_record` owns, one per title function.
///
/// # Safety
/// Each takes the live title context of the class the entry belongs to, on a title render thread.
#[allow(clippy::missing_safety_doc)]
pub mod native {
    use super::*;

    pub unsafe fn dispatch_gfx_list(rt: &Runtime, ctx: *mut u8, x: u32, y: u32, z: u32) {
        unsafe { gfx_dispatch(rt, ctx, || RecordCmd::Dispatch { x, y, z }) }
    }

    pub unsafe fn dispatch_compute_list(rt: &Runtime, ctx: *mut u8, x: u32, y: u32, z: u32) {
        unsafe { compute_dispatch(rt, ctx, false, || RecordCmd::Dispatch { x, y, z }) }
    }

    pub unsafe fn draw_indexed_single(rt: &Runtime, ctx: *mut u8, index_count: u32, start_index: u32, base_vertex: i32) {
        unsafe { draw_indexed(rt, ctx, index_count, 1, start_index, base_vertex) }
    }

    pub unsafe fn draw_indexed(rt: &Runtime, ctx: *mut u8, index_count: u32, instance_count: u32, start_index: u32, base_vertex: i32) {
        unsafe {
            gfx_draw(rt, ctx, || RecordCmd::DrawIndexedInstanced { index_count, instance_count, start_index, base_vertex, start_instance: 0 })
        }
    }

    pub unsafe fn draw(rt: &Runtime, ctx: *mut u8, count: u32, instance_count: u32, start: u32) {
        unsafe {
            let plan = plan_draw(load(ctx, ctx_field::TOPOLOGY), count, instance_count, start);
            let list = command_list(rt, ctx, ContextClass::Gfx);
            let Some(quad) = plan.quad_indices else {
                if gfx_draw_prefix(rt, ctx) {
                    plan.cmd.replay(&rt.bridge, list.cast());
                }
                return;
            };
            let saved: u64 = load(ctx, ctx_field::INDEX_BUFFER);
            swap_index_buffer(ctx, global(match quad {
                QuadIndices::List => rt.title.quad_list_index_buffer,
                QuadIndices::Strip => rt.title.quad_strip_index_buffer,
            }));
            if gfx_draw_prefix(rt, ctx) {
                plan.cmd.replay(&rt.bridge, list.cast());
            }
            swap_index_buffer(ctx, saved);
        }
    }

    unsafe fn swap_index_buffer(ctx: *mut u8, buffer: u64) {
        unsafe {
            if load::<u64>(ctx, ctx_field::INDEX_BUFFER) != buffer {
                store(ctx, ctx_field::INDEX_BUFFER, buffer);
                store(ctx, ctx_field::INDEX_BUFFER_DIRTY_BYTE, load::<u8>(ctx, ctx_field::INDEX_BUFFER_DIRTY_BYTE) | 1);
            }
        }
    }

    pub unsafe fn dispatch_mesh(rt: &Runtime, ctx: *mut u8, count: u32) {
        unsafe {
            if gfx_draw_prefix(rt, ctx) {
                let list = command_list(rt, ctx, ContextClass::Gfx);
                RecordCmd::DispatchMesh { x: count, y: 1, z: 1 }.replay(&rt.bridge, list.cast());
            }
        }
    }

    pub unsafe fn indirect_dispatch_item(rt: &Runtime, ctx: *mut u8, item: *const u8, extra: u32) {
        unsafe { gfx_dispatch(rt, ctx, || item_indirect(rt.title.signature_dispatch_gfx_list, item, extra)) }
    }

    pub unsafe fn indirect_dispatch_heap(rt: &Runtime, ctx: *mut u8, address: u64, offset: u32) {
        unsafe {
            gfx_dispatch(rt, ctx, || heap_indirect(rt, rt.title.signature_dispatch_gfx_list, address.wrapping_add(offset as u64)))
        }
    }

    pub unsafe fn indirect_dispatch_compute_heap(rt: &Runtime, ctx: *mut u8, address: u64) {
        unsafe { compute_dispatch(rt, ctx, false, || heap_indirect(rt, rt.title.signature_dispatch_compute_list, address)) }
    }

    pub unsafe fn indirect_dispatch_compute_item(rt: &Runtime, ctx: *mut u8, item: *const u8, extra: u32) {
        unsafe { compute_dispatch(rt, ctx, true, || item_indirect(rt.title.signature_dispatch_compute_list, item, extra)) }
    }

    pub unsafe fn indirect_draw_item(rt: &Runtime, ctx: *mut u8, item: *const u8, extra: u32) {
        unsafe { gfx_draw(rt, ctx, || item_indirect(rt.title.signature_draw, item, extra)) }
    }

    pub unsafe fn indirect_draw_heap(rt: &Runtime, ctx: *mut u8, address: u64) {
        unsafe { gfx_draw(rt, ctx, || heap_indirect(rt, rt.title.signature_draw, address)) }
    }

    pub unsafe fn indirect_draw_indexed_item(rt: &Runtime, ctx: *mut u8, item: *const u8, extra: u32) {
        unsafe { gfx_draw(rt, ctx, || item_indirect(rt.title.signature_draw_indexed, item, extra)) }
    }

    pub unsafe fn indirect_draw_indexed_heap(rt: &Runtime, ctx: *mut u8, address: u64) {
        unsafe { gfx_draw(rt, ctx, || heap_indirect(rt, rt.title.signature_draw_indexed, address)) }
    }

    pub unsafe fn reapply_cached_state(rt: &Runtime, ctx: *mut u8) {
        unsafe {
            ctx.add(ctx_field::CACHED_STATE).write_bytes(0, ctx_field::CACHED_STATE_LEN);
            let list: *mut u8 = load(ctx, ContextClass::Gfx.command_list());
            let object: usize = load(ctx, ctx_field::CACHED_RESOURCE);
            if !list.is_null() && object != 0 {
                decode_cached_resource(&ProcessMemory::new(), object).replay(&rt.bridge, list.cast());
            }
            store(ctx, ctx_field::CACHED_SLOT, 0xffu8);
            (rt.title.cached_state_tail)(ctx.add(ContextClass::Gfx.command_buffer()));
        }
    }

    pub unsafe fn set_cached_resource(rt: &Runtime, ctx: *mut u8, object: usize) {
        unsafe {
            if load::<usize>(ctx, ctx_field::CACHED_RESOURCE) == object {
                return;
            }
            store(ctx, ctx_field::CACHED_RESOURCE, object);
            let list = command_list(rt, ctx, ContextClass::Gfx);
            let object: usize = load(ctx, ctx_field::CACHED_RESOURCE);
            decode_cached_resource(&ProcessMemory::new(), object).replay(&rt.bridge, list.cast());
        }
    }

    pub unsafe fn indirect_mesh_item(rt: &Runtime, ctx: *mut u8, item: *const u8, extra: u32) {
        unsafe { gfx_draw(rt, ctx, || item_indirect(rt.title.signature_mesh, item, extra)) }
    }

    pub unsafe fn indirect_mesh_heap(rt: &Runtime, ctx: *mut u8, address: u64) {
        unsafe { gfx_draw(rt, ctx, || heap_indirect(rt, rt.title.signature_mesh, address)) }
    }

    pub unsafe fn flush_gfx_root_args(rt: &Runtime, ctx: *mut u8, dirty: u64) {
        unsafe { flush_root_args(&mut LiveFlush::new(rt), ctx as usize, dirty) }
    }

    pub unsafe fn flush_compute_state_gfx_list(rt: &Runtime, ctx: *mut u8) {
        unsafe { flush_compute_state(&mut LiveFlush::new(rt), ctx as usize, ContextClass::Gfx) }
    }

    pub unsafe fn flush_compute_state_compute_list(rt: &Runtime, ctx: *mut u8) {
        unsafe { flush_compute_state(&mut LiveFlush::new(rt), ctx as usize, ContextClass::Compute) }
    }

    /// Records the input-assembler and stencil half of the graphics state flush, then lets
    /// `rest`, the title's own body, flush every other state with those dirty bits cleared.
    pub unsafe fn flush_gfx_state(rt: &Runtime, ctx: *mut u8, dirty: u64, rest: DirtyFlushFn) {
        unsafe {
            let list = command_list(rt, ctx, ContextClass::Gfx);
            for cmd in decode_ia_state(&ProcessMemory::new(), ctx as usize, dirty) {
                match cmd {
                    RecordCmd::PrimitiveTopology { .. } => {
                        store(ctx, ctx_field::TOPOLOGY_APPLIED, load::<u8>(ctx, ctx_field::TOPOLOGY));
                    }
                    RecordCmd::StencilRef { value } => store(ctx, ctx_field::STENCIL_REF_APPLIED, value),
                    _ => {}
                }
                cmd.replay(&rt.bridge, list.cast());
            }
            rest(ctx, dirty & !DIRTY_IA_STATE);
        }
    }
}

macro_rules! title_entries {
    ($($entry:ident => $native:ident($($arg:ident: $ty:ty),*);)*) => {
        /// The `extern "win64"` entries the detours jump to, named after the native body each runs.
        pub mod entry {
            use super::{RUNTIME, native};
            $(
                pub extern "win64" fn $entry(ctx: *mut u8 $(, $arg: $ty)*) {
                    if let Some(rt) = RUNTIME.get() {
                        unsafe { native::$native(rt, ctx $(, $arg)*) }
                    }
                }
            )*
        }
    };
}

title_entries! {
    dispatch_gfx_list => dispatch_gfx_list(x: u32, y: u32, z: u32);
    dispatch_compute_list => dispatch_compute_list(x: u32, y: u32, z: u32);
    draw_indexed_single => draw_indexed_single(index_count: u32, start_index: u32, base_vertex: i32);
    draw_indexed => draw_indexed(index_count: u32, instance_count: u32, start_index: u32, base_vertex: i32);
    draw => draw(count: u32, instance_count: u32, start: u32);
    dispatch_mesh => dispatch_mesh(count: u32);
    indirect_dispatch_item => indirect_dispatch_item(item: *const u8, extra: u32);
    indirect_dispatch_heap => indirect_dispatch_heap(address: u64, offset: u32);
    indirect_dispatch_compute_heap => indirect_dispatch_compute_heap(address: u64);
    indirect_dispatch_compute_item => indirect_dispatch_compute_item(item: *const u8, extra: u32);
    indirect_draw_item => indirect_draw_item(item: *const u8, extra: u32);
    indirect_draw_heap => indirect_draw_heap(address: u64);
    indirect_draw_indexed_item => indirect_draw_indexed_item(item: *const u8, extra: u32);
    indirect_draw_indexed_heap => indirect_draw_indexed_heap(address: u64);
    reapply_cached_state => reapply_cached_state();
    set_cached_resource => set_cached_resource(object: usize);
    indirect_mesh_item => indirect_mesh_item(item: *const u8, extra: u32);
    indirect_mesh_heap => indirect_mesh_heap(address: u64);
    flush_gfx_root_args => flush_gfx_root_args(dirty: u64);
    flush_compute_state_gfx_list => flush_compute_state_gfx_list();
    flush_compute_state_compute_list => flush_compute_state_compute_list();
}

/// The detour entry of the graphics state flush; it needs the title body `apply` kept reachable.
pub extern "win64" fn flush_gfx_state_entry(ctx: *mut u8, dirty: u64) {
    let rest = super::bridge::host_original(title_rva::FLUSH_GFX_STATE).unwrap_or_else(|| FLUSH_GFX_STATE_REST.load(Ordering::Acquire));
    if let Some(rt) = RUNTIME.get().filter(|_| rest != 0) {
        unsafe { native::flush_gfx_state(rt, ctx, dirty, std::mem::transmute::<usize, DirtyFlushFn>(rest)) }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Owner {
    Title,
    Tables,
    Render,
    SgaRecord,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetKind {
    RootFlush,
    StateFlush,
    Dispatch,
    Draw,
    DrawIndexed,
    DispatchMesh,
    ExecuteIndirect,
    CachedState,
}

pub const PROLOGUE_LEN: usize = 24;

/// One detour the baked image carries: the title RVA, its first 24 bytes and the HAL export it lands on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Baked {
    pub rva: usize,
    pub export: &'static str,
    pub prologue: [u8; PROLOGUE_LEN],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step1Target {
    pub baked: Baked,
    pub owner: Owner,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step2Target {
    pub baked: Baked,
    pub class: ContextClass,
    pub kind: TargetKind,
    pub owner: Owner,
}

pub static STEP1_TARGETS: [Step1Target; 8] = [
    Step1Target { baked: Baked { rva: 0x33cc0, export: "nvi_sga_bind_draw_vertex_streams_33cc0", prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x48, 0x48, 0x89, 0x54, 0x24, 0x38, 0x49, 0x89, 0xce] }, owner: Owner::Render },
    Step1Target { baked: Baked { rva: 0x4d9efd0, export: "nvi_sga_fill_gfx_tables_4d9efd0", prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x80, 0x7a, 0x0b, 0x00, 0x4c, 0x89, 0xc6, 0x48] }, owner: Owner::Tables },
    Step1Target { baked: Baked { rva: 0x4da8bd0, export: "nvi_sga_bind_shader_params_4da8bd0", prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x41, 0x0f, 0xb6, 0x28, 0x4c, 0x89, 0xc6, 0x48] }, owner: Owner::Render },
    Step1Target { baked: Baked { rva: 0x4da9ec0, export: "nvi_sga_clear_bound_slots_4da9ec0", prologue: [0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce, 0xe8, 0x42, 0x0b, 0x0e, 0x00, 0xbf, 0x40, 0xdb, 0x00, 0x00, 0x66, 0x66, 0x66, 0x66, 0x2e] }, owner: Owner::Render },
    Step1Target { baked: Baked { rva: 0x4eec8e0, export: "nvi_sga_fill_cmp_tables_4eec8e0", prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x80, 0x7a, 0x0b, 0x00, 0x4c, 0x8d, 0xa9, 0x00] }, owner: Owner::Tables },
    Step1Target { baked: Baked { rva: 0x4fd2b50, export: "nvi_sga_copy_srv_gated_4fd2b50", prologue: [0x48, 0x83, 0xec, 0x28, 0x4d, 0x85, 0xc0, 0x74, 0x44, 0x8b, 0x02, 0x49, 0x83, 0xc0, 0x18, 0xba, 0x10, 0x0a, 0x00, 0x00, 0x4d, 0x8b, 0x08, 0xc4] }, owner: Owner::Tables },
    Step1Target { baked: Baked { rva: 0x4fd2bf0, export: "nvi_sga_copy_cbv_gated_4fd2bf0", prologue: [0x48, 0x83, 0xec, 0x28, 0x49, 0x8d, 0x40, 0x38, 0x4d, 0x85, 0xc0, 0x4c, 0x8d, 0x05, 0x96, 0x49, 0x61, 0x02, 0x4c, 0x0f, 0x45, 0xc0, 0xb8, 0x10] }, owner: Owner::Tables },
    Step1Target { baked: Baked { rva: 0x4fd2c60, export: "nvi_sga_copy_uav_gated_4fd2c60", prologue: [0x48, 0x83, 0xec, 0x28, 0x4d, 0x85, 0xc0, 0x74, 0x44, 0x8b, 0x02, 0x49, 0x83, 0xc0, 0x18, 0xba, 0x10, 0x0a, 0x00, 0x00, 0x4d, 0x8b, 0x08, 0xc4] }, owner: Owner::Tables },
];

pub static STEP2_TARGETS: [Step2Target; 22] = [
    Step2Target { baked: Baked { rva: 0x32130, export: "nvi_sga_flush_gfx_root_args_32130", prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x38, 0x48, 0x8b, 0xa9, 0x28, 0x23, 0x01, 0x00, 0x48] }, class: ContextClass::Gfx, kind: TargetKind::RootFlush, owner: Owner::SgaRecord },
    Step2Target { baked: Baked { rva: 0x32520, export: "nvi_sga_flush_gfx_state_32520", prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xec, 0x18, 0x03, 0x00, 0x00, 0x4c, 0x8b, 0xb1, 0xc8, 0x27] }, class: ContextClass::Gfx, kind: TargetKind::StateFlush, owner: Owner::SgaRecord },
    Step2Target { baked: Baked { rva: 0x56a20, export: "nvi_sga_dispatch_gfx_list_56a20", prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x4c, 0x8b, 0xb1, 0xc8, 0x27, 0x01, 0x00, 0x44] }, class: ContextClass::Gfx, kind: TargetKind::Dispatch, owner: Owner::SgaRecord },
    Step2Target { baked: Baked { rva: 0x575f0, export: "nvi_sga_reapply_cached_state_575f0", prologue: [0x56, 0x48, 0x83, 0xec, 0x20, 0xc5, 0xf8, 0x57, 0xc0, 0xc5, 0xfc, 0x29, 0x81, 0xe0, 0x79, 0x04, 0x00, 0x48, 0x8b, 0x81, 0xc8, 0x27, 0x01, 0x00] }, class: ContextClass::Gfx, kind: TargetKind::CachedState, owner: Owner::SgaRecord },
    Step2Target { baked: Baked { rva: 0x94360, export: "nvi_sga_indirect_dispatch_cmp_item_94360", prologue: [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40, 0x48, 0x8b, 0xb9, 0x48, 0x23, 0x01, 0x00, 0x44, 0x89, 0xc6, 0x48, 0x89, 0xd3] }, class: ContextClass::Compute, kind: TargetKind::ExecuteIndirect, owner: Owner::SgaRecord },
    Step2Target { baked: Baked { rva: 0xbfa70, export: "nvi_sga_draw_bfa70", prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x38, 0x48, 0x8b, 0xb9, 0xc8, 0x27, 0x01, 0x00, 0x45] }, class: ContextClass::Gfx, kind: TargetKind::Draw, owner: Owner::SgaRecord },
    Step2Target { baked: Baked { rva: 0x13e340, export: "nvi_sga_dispatch_cmp_list_13e340", prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x4c, 0x8b, 0xb1, 0x48, 0x23, 0x01, 0x00, 0x44, 0x89, 0xce, 0x44] }, class: ContextClass::Compute, kind: TargetKind::Dispatch, owner: Owner::SgaRecord },
    Step2Target { baked: Baked { rva: 0x274750, export: "nvi_sga_draw_indexed_single_274750", prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x38, 0x4c, 0x8b, 0xb1, 0xc8, 0x27, 0x01, 0x00, 0x44] }, class: ContextClass::Gfx, kind: TargetKind::DrawIndexed, owner: Owner::SgaRecord },
    Step2Target { baked: Baked { rva: 0x248c140, export: "nvi_sga_set_cached_resource_248c140", prologue: [0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x39, 0x91, 0x28, 0x7a, 0x04, 0x00, 0x74, 0x3b, 0x48, 0x89, 0x91, 0x28, 0x7a, 0x04, 0x00, 0x48, 0x89, 0xce] }, class: ContextClass::Gfx, kind: TargetKind::CachedState, owner: Owner::SgaRecord },
    Step2Target { baked: Baked { rva: 0x248c2a0, export: "nvi_sga_flush_cmp_state_gfx_list_248c2a0", prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x38, 0x48, 0x8b, 0xb9, 0xc8, 0x27, 0x01, 0x00, 0x48] }, class: ContextClass::Gfx, kind: TargetKind::RootFlush, owner: Owner::SgaRecord },
    Step2Target { baked: Baked { rva: 0x248c6b0, export: "nvi_sga_flush_cmp_state_cmp_list_248c6b0", prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x38, 0x48, 0x8b, 0xb9, 0x48, 0x23, 0x01, 0x00, 0x48] }, class: ContextClass::Compute, kind: TargetKind::RootFlush, owner: Owner::SgaRecord },
    Step2Target { baked: Baked { rva: 0x248ca90, export: "nvi_sga_indirect_dispatch_item_248ca90", prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40, 0x48, 0x8b, 0xb9, 0xc8, 0x27, 0x01, 0x00, 0x44, 0x89] }, class: ContextClass::Gfx, kind: TargetKind::ExecuteIndirect, owner: Owner::SgaRecord },
    Step2Target { baked: Baked { rva: 0x248cbe0, export: "nvi_sga_indirect_dispatch_heap_248cbe0", prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40, 0x48, 0x8b, 0xb9, 0xc8, 0x27, 0x01, 0x00, 0x44, 0x89] }, class: ContextClass::Gfx, kind: TargetKind::ExecuteIndirect, owner: Owner::SgaRecord },
    Step2Target { baked: Baked { rva: 0x248cd20, export: "nvi_sga_indirect_dispatch_cmp_heap_248cd20", prologue: [0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x38, 0x48, 0x8b, 0xb9, 0x48, 0x23, 0x01, 0x00, 0x48, 0x89, 0xd6, 0x48, 0x89, 0xcb, 0x48, 0x85] }, class: ContextClass::Compute, kind: TargetKind::ExecuteIndirect, owner: Owner::SgaRecord },
    Step2Target { baked: Baked { rva: 0x248ce00, export: "nvi_sga_draw_indexed_248ce00", prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x38, 0x4c, 0x8b, 0xb1, 0xc8, 0x27, 0x01, 0x00, 0x44] }, class: ContextClass::Gfx, kind: TargetKind::DrawIndexed, owner: Owner::SgaRecord },
    Step2Target { baked: Baked { rva: 0x248d000, export: "nvi_sga_indirect_draw_item_248d000", prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40, 0x48, 0x8b, 0xb9, 0xc8, 0x27, 0x01, 0x00, 0x44, 0x89] }, class: ContextClass::Gfx, kind: TargetKind::ExecuteIndirect, owner: Owner::SgaRecord },
    Step2Target { baked: Baked { rva: 0x248d1b0, export: "nvi_sga_indirect_draw_heap_248d1b0", prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x38, 0x48, 0x8b, 0xb9, 0xc8, 0x27, 0x01, 0x00, 0x48, 0x89, 0xd6, 0x48] }, class: ContextClass::Gfx, kind: TargetKind::ExecuteIndirect, owner: Owner::SgaRecord },
    Step2Target { baked: Baked { rva: 0x248d350, export: "nvi_sga_indirect_draw_indexed_item_248d350", prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40, 0x48, 0x8b, 0xb9, 0xc8, 0x27, 0x01, 0x00, 0x44, 0x89] }, class: ContextClass::Gfx, kind: TargetKind::ExecuteIndirect, owner: Owner::SgaRecord },
    Step2Target { baked: Baked { rva: 0x248d500, export: "nvi_sga_indirect_draw_indexed_heap_248d500", prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x38, 0x48, 0x8b, 0xb9, 0xc8, 0x27, 0x01, 0x00, 0x48, 0x89, 0xd6, 0x48] }, class: ContextClass::Gfx, kind: TargetKind::ExecuteIndirect, owner: Owner::SgaRecord },
    Step2Target { baked: Baked { rva: 0x4e33e10, export: "nvi_sga_indirect_mesh_item_4e33e10", prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40, 0x48, 0x8b, 0xb9, 0xc8, 0x27, 0x01, 0x00, 0x44, 0x89] }, class: ContextClass::Gfx, kind: TargetKind::ExecuteIndirect, owner: Owner::SgaRecord },
    Step2Target { baked: Baked { rva: 0x555e640, export: "nvi_sga_dispatch_mesh_555e640", prologue: [0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0xc4, 0xe2, 0x79, 0x59, 0x41, 0x20, 0x89, 0xd6, 0x48, 0x89, 0xcf, 0x48, 0xb8, 0x00, 0x00] }, class: ContextClass::Gfx, kind: TargetKind::DispatchMesh, owner: Owner::SgaRecord },
    Step2Target { baked: Baked { rva: 0x555e800, export: "nvi_sga_indirect_mesh_heap_555e800", prologue: [0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x38, 0x48, 0x8b, 0xb9, 0xc8, 0x27, 0x01, 0x00, 0x48, 0x89, 0xd6, 0x48] }, class: ContextClass::Gfx, kind: TargetKind::ExecuteIndirect, owner: Owner::SgaRecord },
];

pub fn baked_targets() -> impl Iterator<Item = &'static Baked> {
    STEP1_TARGETS.iter().map(|target| &target.baked).chain(STEP2_TARGETS.iter().map(|target| &target.baked))
}

pub fn step2_target(rva: usize) -> Option<&'static Step2Target> {
    STEP2_TARGETS.iter().find(|target| target.baked.rva == rva)
}

pub fn native_entry(rva: usize) -> Option<usize> {
    let entry = match rva {
        0x5_6a20 => entry::dispatch_gfx_list as *const (),
        0x13_e340 => entry::dispatch_compute_list as *const (),
        0x27_4750 => entry::draw_indexed_single as *const (),
        0x248_ce00 => entry::draw_indexed as *const (),
        0xb_fa70 => entry::draw as *const (),
        0x555_e640 => entry::dispatch_mesh as *const (),
        0x248_ca90 => entry::indirect_dispatch_item as *const (),
        0x248_cbe0 => entry::indirect_dispatch_heap as *const (),
        0x248_cd20 => entry::indirect_dispatch_compute_heap as *const (),
        0x9_4360 => entry::indirect_dispatch_compute_item as *const (),
        0x248_d000 => entry::indirect_draw_item as *const (),
        0x248_d1b0 => entry::indirect_draw_heap as *const (),
        0x248_d350 => entry::indirect_draw_indexed_item as *const (),
        0x248_d500 => entry::indirect_draw_indexed_heap as *const (),
        0x5_75f0 => entry::reapply_cached_state as *const (),
        0x248_c140 => entry::set_cached_resource as *const (),
        0x4e3_3e10 => entry::indirect_mesh_item as *const (),
        0x555_e800 => entry::indirect_mesh_heap as *const (),
        0x3_2130 => entry::flush_gfx_root_args as *const (),
        0x248_c2a0 => entry::flush_compute_state_gfx_list as *const (),
        0x248_c6b0 => entry::flush_compute_state_compute_list as *const (),
        title_rva::FLUSH_GFX_STATE => flush_gfx_state_entry as *const (),
        _ => return None,
    };
    Some(entry as usize)
}

pub fn is_native_rva(rva: usize) -> bool {
    step2_target(rva).is_some_and(|target| target.owner == Owner::SgaRecord)
}

pub fn owner_installs(owner: Owner, config: &super::Config, mode: SgaRecordMode) -> bool {
    match owner {
        Owner::Title => false,
        Owner::Tables => config.tables,
        Owner::Render => config.render,
        Owner::SgaRecord => mode.installs_detours(),
    }
}

/// What `apply` did: prologues that matched or differed in the live image, and detours installed or refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Report {
    pub mode: SgaRecordMode,
    pub verified: usize,
    pub mismatched: usize,
    pub installed: usize,
    pub refused: usize,
}

/// Applies the mode read from `LARP_SGA_RECORD`.
///
/// # Safety
/// The title image of `size` bytes must be mapped at `base` with no title thread running yet.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize, bridge: Option<Bridge>) -> Report {
    unsafe { apply(SgaRecordMode::from_env(), base, size, bridge) }
}

/// `Off` touches nothing. `Check` verifies every baked prologue and wraps each Step 2 entry in the
/// live per-call comparison of `sga_live`, which always runs the title's own body. `Native` detours
/// the twenty-two entries this module owns onto the recording bridge.
///
/// # Safety
/// The title image of `size` bytes must be mapped at `base` with no title thread running yet.
#[cfg(windows)]
pub unsafe fn apply(mode: SgaRecordMode, base: usize, size: usize, bridge: Option<Bridge>) -> Report {
    use super::{FunctionTarget, RecompStatus};

    let mut report = Report { mode, ..Report::default() };
    if mode == SgaRecordMode::Off {
        return report;
    }
    let function = |baked: &'static Baked, replacement| FunctionTarget {
        name: baked.export,
        offset: baked.rva,
        prologue: &baked.prologue,
        replacement,
    };
    let mut owned_mismatched = 0;
    for baked in baked_targets() {
        match unsafe { super::verify_target(base, size, &function(baked, 0)) } {
            RecompStatus::Done => report.verified += 1,
            status => {
                report.mismatched += 1;
                owned_mismatched += usize::from(is_native_rva(baked.rva));
                tracing::warn!(rva = baked.rva, name = baked.export, ?status, "sga record: prologue differs");
            }
        }
    }
    tracing::info!(?mode, verified = report.verified, mismatched = report.mismatched, "sga record: prologues checked");
    if mode.installs_checks() {
        let sites = super::sga_live::STEP2_SITES;
        report.installed = unsafe { super::sga_live::install(base, size, sites.clone()) };
        report.refused = sites.len() - report.installed;
        tracing::info!(installed = report.installed, refused = report.refused, "sga record: live per-call checks installed");
        return report;
    }
    if owned_mismatched != 0 {
        tracing::warn!(owned_mismatched, "sga record: native refused, an owned entry is not the code the targets were cut from");
        return report;
    }
    let Some(bridge) = bridge else {
        tracing::warn!("sga record: native refused, no host recording bridge");
        return report;
    };
    let Some(mut pool) = super::DetourPool::new(base) else {
        tracing::warn!("sga record: native refused, no stub memory near the image");
        return report;
    };
    if RUNTIME.set(Runtime { title: unsafe { Title::from_image(base) }, bridge }).is_err() {
        tracing::warn!("sga record: native refused, already applied");
        return report;
    }
    for target in STEP2_TARGETS.iter().filter(|target| target.owner == Owner::SgaRecord) {
        let Some(replacement) = native_entry(target.baked.rva) else {
            report.refused += 1;
            continue;
        };
        let function = function(&target.baked, replacement);
        let status = if target.baked.rva == title_rva::FLUSH_GFX_STATE {
            unsafe { super::install_wrapper(base, size, &function, &FLUSH_GFX_STATE_REST) }
        } else {
            unsafe { super::install_detour(base, size, &mut pool, &function) }
        };
        match status {
            RecompStatus::Done => report.installed += 1,
            status => {
                report.refused += 1;
                tracing::warn!(rva = target.baked.rva, name = target.baked.export, ?status, "sga record: detour refused");
            }
        }
    }
    tracing::info!(installed = report.installed, refused = report.refused, "sga record: native entries installed");
    report
}

/// One command packet of the title's original stream: a header and the dwords it announces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XboxPacket {
    pub header: u32,
    pub payload: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParityError {
    TruncatedStream { offset: usize },
    UnknownOpcode { header: u32 },
    UnknownSlot { slot: usize },
    UnknownRootHeader { header: u32 },
    AmbiguousRootHeader { header: u32 },
    PayloadLength { header: u32, dwords: usize },
}

pub mod packet {
    pub const DISPATCH: u8 = 0xc4;
    pub const DISPATCH_ALT: u8 = 0xe8;
    pub const DRAW_INDEXED: u8 = 0xc2;
    pub const DRAW_INDEXED_ALT: u8 = 0xe7;
    pub const DRAW: u8 = 0xc3;
    pub const DRAW_ALT: u8 = 0xe6;
    pub const TOPOLOGY: u8 = 0xb6;
    pub const INDEX_BUFFER: u8 = 0xb7;
    pub const STENCIL_REF: u8 = 0xb8;
    pub const VERTEX_BUFFERS: u8 = 0xc6;
    pub const COUNT_MASK: u32 = 0x3fff_0000;
    pub const ADDRESS_MASK: u64 = 0x0000_ffff_ffff_ffff;

    pub const fn payload_dwords(header: u32) -> usize {
        (((header & COUNT_MASK) >> 16) + 1) as usize
    }

    pub const fn opcode(header: u32) -> u8 {
        (header >> 8) as u8
    }
}

pub fn parse_packets(bytes: &[u8]) -> Result<Vec<XboxPacket>, ParityError> {
    let dword = |at: usize| bytes.get(at..at + 4).map(|raw| u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]));
    let mut packets = Vec::new();
    let mut offset = 0;
    while offset < bytes.len() {
        let header = dword(offset).ok_or(ParityError::TruncatedStream { offset })?;
        let payload = (0..packet::payload_dwords(header))
            .map(|index| dword(offset + 4 + 4 * index).ok_or(ParityError::TruncatedStream { offset }))
            .collect::<Result<Vec<_>, _>>()?;
        offset += 4 + 4 * payload.len();
        packets.push(XboxPacket { header, payload });
    }
    Ok(packets)
}

/// The per-root-index packet headers a list keeps at `+0x144` (graphics) and `+0x344` (compute).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RootHeaders {
    pub graphics: Vec<u32>,
    pub compute: Vec<u32>,
}

impl RootHeaders {
    pub fn read(mem: &dyn Memory, list: usize, count: usize) -> Self {
        let table = |class: ContextClass| (0..count).map(|index| mem.u32(list + class.root_headers() + 4 * index)).collect();
        Self { graphics: table(ContextClass::Gfx), compute: table(ContextClass::Compute) }
    }

    pub fn resolve(&self, header: u32) -> Result<(RootStage, u32), ParityError> {
        let id = header & !packet::COUNT_MASK;
        let mut matches = root_matches(RootStage::Graphics, &self.graphics, id).chain(root_matches(RootStage::Compute, &self.compute, id));
        let found = matches.next().ok_or(ParityError::UnknownRootHeader { header })?;
        if matches.next().is_some() {
            return Err(ParityError::AmbiguousRootHeader { header });
        }
        Ok(found)
    }
}

fn root_matches(stage: RootStage, table: &[u32], id: u32) -> impl Iterator<Item = (RootStage, u32)> {
    table.iter().enumerate().filter(move |(_, known)| **known & !packet::COUNT_MASK == id).map(move |(index, _)| (stage, index as u32))
}

/// What an original packet carries of a command: no view sizes, 32 bits of a table address,
/// and root arguments only as the dwords behind a root-index header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Wire {
    PrimitiveTopology { topology: u32 },
    StencilRef { value: u32 },
    IndexBuffer { location: u64, format: u32 },
    VertexBuffers { views: Vec<(u64, u32)> },
    DrawInstanced { vertex_count: u32, instance_count: u32, start_vertex: u32, start_instance: u32 },
    DrawIndexedInstanced { index_count: u32, instance_count: u32, start_index: u32, base_vertex: i32, start_instance: u32 },
    Dispatch { x: u32, y: u32, z: u32 },
    RootArg { stage: RootStage, index: u32, words: Vec<u32> },
}

fn exact<const N: usize>(packet: &XboxPacket) -> Result<[u32; N], ParityError> {
    <[u32; N]>::try_from(packet.payload.as_slice())
        .map_err(|_| ParityError::PayloadLength { header: packet.header, dwords: packet.payload.len() })
}

const fn wide(lo: u32, hi: u32) -> u64 {
    (hi as u64) << 32 | lo as u64
}

impl Wire {
    pub fn from_packet(packet: &XboxPacket, headers: &RootHeaders) -> Result<Self, ParityError> {
        match headers.resolve(packet.header) {
            Ok((stage, index)) => return Ok(Self::RootArg { stage, index, words: packet.payload.clone() }),
            Err(ParityError::UnknownRootHeader { .. }) => {}
            Err(error) => return Err(error),
        }
        Ok(match packet::opcode(packet.header) {
            packet::DISPATCH | packet::DISPATCH_ALT => {
                let [x, y, z] = exact(packet)?;
                Self::Dispatch { x, y, z }
            }
            packet::DRAW_INDEXED | packet::DRAW_INDEXED_ALT => {
                let [instance_count, start_index, index_count, base_vertex, start_instance] = exact(packet)?;
                Self::DrawIndexedInstanced { index_count, instance_count, start_index, base_vertex: base_vertex as i32, start_instance }
            }
            packet::DRAW | packet::DRAW_ALT => {
                let [instance_count, vertex_count, start_vertex, start_instance] = exact(packet)?;
                Self::DrawInstanced { vertex_count, instance_count, start_vertex, start_instance }
            }
            packet::TOPOLOGY => {
                let [topology] = exact(packet)?;
                Self::PrimitiveTopology { topology }
            }
            packet::STENCIL_REF => {
                let [value] = exact(packet)?;
                Self::StencilRef { value }
            }
            packet::INDEX_BUFFER => {
                let [lo, hi] = exact(packet)?;
                Self::IndexBuffer { location: wide(lo, hi), format: packet.header & 0xff }
            }
            packet::VERTEX_BUFFERS => {
                if !packet.payload.len().is_multiple_of(2) {
                    return Err(ParityError::PayloadLength { header: packet.header, dwords: packet.payload.len() });
                }
                let views = packet.payload.chunks_exact(2).map(|pair| {
                    let packed = wide(pair[0], pair[1]);
                    (packed & packet::ADDRESS_MASK, (packed >> 48) as u32)
                });
                Self::VertexBuffers { views: views.collect() }
            }
            _ => return Err(ParityError::UnknownOpcode { header: packet.header }),
        })
    }
}

pub(crate) type Fields = Vec<(&'static str, u32, u64)>;

pub(crate) type Named = (&'static str, Fields);

pub(crate) fn scalars<const N: usize>(fields: [(&'static str, u64); N]) -> Fields {
    fields.into_iter().map(|(name, value)| (name, 0, value)).collect()
}

pub(crate) fn elements<T>(items: &[T], fields: impl Fn(&T) -> Vec<(&'static str, u64)>) -> Fields {
    items
        .iter()
        .enumerate()
        .flat_map(|(element, item)| fields(item).into_iter().map(move |(name, value)| (name, element as u32, value)))
        .collect()
}

impl Wire {
    pub(crate) fn fields(&self) -> Named {
        match self {
            Self::PrimitiveTopology { topology } => ("PrimitiveTopology", scalars([("topology", *topology as u64)])),
            Self::StencilRef { value } => ("StencilRef", scalars([("value", *value as u64)])),
            Self::IndexBuffer { location, format } => {
                ("IndexBuffer", scalars([("location", *location), ("format", *format as u64)]))
            }
            Self::VertexBuffers { views } => (
                "VertexBuffers",
                elements(views, |(location, stride)| vec![("location", *location), ("stride", *stride as u64)]),
            ),
            Self::DrawInstanced { vertex_count, instance_count, start_vertex, start_instance } => (
                "DrawInstanced",
                scalars([
                    ("vertex_count", *vertex_count as u64),
                    ("instance_count", *instance_count as u64),
                    ("start_vertex", *start_vertex as u64),
                    ("start_instance", *start_instance as u64),
                ]),
            ),
            Self::DrawIndexedInstanced { index_count, instance_count, start_index, base_vertex, start_instance } => (
                "DrawIndexedInstanced",
                scalars([
                    ("index_count", *index_count as u64),
                    ("instance_count", *instance_count as u64),
                    ("start_index", *start_index as u64),
                    ("base_vertex", *base_vertex as u32 as u64),
                    ("start_instance", *start_instance as u64),
                ]),
            ),
            Self::Dispatch { x, y, z } => ("Dispatch", scalars([("x", *x as u64), ("y", *y as u64), ("z", *z as u64)])),
            Self::RootArg { stage, index, words } => {
                let mut fields = scalars([("stage", *stage as u64), ("index", *index as u64)]);
                fields.extend(elements(words, |word| vec![("word", *word as u64)]));
                ("RootArg", fields)
            }
        }
    }
}

impl RecordCmd {
    /// The packet-level view of this command, or `None` when the original has no inline packet for it.
    pub fn wire(&self, mem: &dyn Memory, image: usize) -> Option<Wire> {
        match self {
            Self::PrimitiveTopology { topology } => {
                Some(Wire::PrimitiveTopology { topology: packet_topology(mem, image, *topology) })
            }
            other => other.verbatim_wire(),
        }
    }

    fn verbatim_wire(&self) -> Option<Wire> {
        Some(match self {
            Self::StencilRef { value } => Wire::StencilRef { value: *value },
            Self::IndexBuffer { view: Some(view) } => Wire::IndexBuffer { location: view.location, format: view.format },
            Self::VertexBuffers { views, .. } if !views.is_empty() => Wire::VertexBuffers {
                views: views.iter().map(|view| (view.location & packet::ADDRESS_MASK, view.stride & 0xffff)).collect(),
            },
            Self::DrawInstanced { vertex_count, instance_count, start_vertex, start_instance } => Wire::DrawInstanced {
                vertex_count: *vertex_count,
                instance_count: *instance_count,
                start_vertex: *start_vertex,
                start_instance: *start_instance,
            },
            Self::DrawIndexedInstanced { index_count, instance_count, start_index, base_vertex, start_instance } => {
                Wire::DrawIndexedInstanced {
                    index_count: *index_count,
                    instance_count: *instance_count,
                    start_index: *start_index,
                    base_vertex: *base_vertex,
                    start_instance: *start_instance,
                }
            }
            Self::Dispatch { x, y, z } => Wire::Dispatch { x: *x, y: *y, z: *z },
            Self::RootDescriptorTable { stage, index, base } => {
                Wire::RootArg { stage: *stage, index: *index, words: vec![*base as u32] }
            }
            Self::RootConstants { stage, index, values, .. } => {
                Wire::RootArg { stage: *stage, index: *index, words: values.clone() }
            }
            Self::RootView { stage, index, address, .. } => {
                Wire::RootArg { stage: *stage, index: *index, words: vec![*address as u32, (*address >> 32) as u32] }
            }
            Self::PrimitiveTopology { .. }
            | Self::IndexBuffer { view: None }
            | Self::VertexBuffers { .. }
            | Self::DispatchMesh { .. }
            | Self::ExecuteIndirect { .. }
            | Self::ShadingRateImage { .. }
            | Self::PipelineState { .. }
            | Self::ComputeRootSignature { .. } => return None,
        })
    }

    pub(crate) fn fields(&self) -> Named {
        match self {
            Self::IndexBuffer { view: None } => ("IndexBuffer", scalars([("bound", 0)])),
            Self::IndexBuffer { view: Some(view) } => (
                "IndexBuffer",
                scalars([("bound", 1), ("location", view.location), ("size", view.size as u64), ("format", view.format as u64)]),
            ),
            Self::VertexBuffers { start_slot, views } => {
                let mut fields = scalars([("start_slot", *start_slot as u64)]);
                fields.extend(elements(views, |view| {
                    vec![("location", view.location), ("size", view.size as u64), ("stride", view.stride as u64)]
                }));
                ("VertexBuffers", fields)
            }
            Self::DispatchMesh { x, y, z } => ("DispatchMesh", scalars([("x", *x as u64), ("y", *y as u64), ("z", *z as u64)])),
            Self::ExecuteIndirect { signature, max_count, arguments, arguments_offset, count_buffer, count_offset } => (
                "ExecuteIndirect",
                scalars([
                    ("signature", *signature),
                    ("max_count", *max_count as u64),
                    ("arguments", *arguments),
                    ("arguments_offset", *arguments_offset),
                    ("count_buffer", *count_buffer),
                    ("count_offset", *count_offset),
                ]),
            ),
            Self::ShadingRateImage { resource } => ("ShadingRateImage", scalars([("resource", *resource)])),
            Self::PipelineState { pipeline } => ("PipelineState", scalars([("pipeline", *pipeline)])),
            Self::ComputeRootSignature { signature } => {
                ("ComputeRootSignature", scalars([("signature", *signature)]))
            }
            Self::RootDescriptorTable { stage, index, base } => (
                "RootDescriptorTable",
                scalars([("stage", *stage as u64), ("index", *index as u64), ("base", *base)]),
            ),
            Self::RootConstants { stage, index, values, dest_offset } => {
                let mut fields = scalars([("stage", *stage as u64), ("index", *index as u64), ("dest_offset", *dest_offset as u64)]);
                fields.extend(elements(values, |value| vec![("value", *value as u64)]));
                ("RootConstants", fields)
            }
            Self::RootView { stage, kind, index, address } => (
                "RootView",
                scalars([("stage", *stage as u64), ("kind", *kind as u64), ("index", *index as u64), ("address", *address)]),
            ),
            Self::PrimitiveTopology { topology } => ("PrimitiveTopology", scalars([("topology", *topology as u64)])),
            Self::StencilRef { .. } | Self::DrawInstanced { .. } | Self::DrawIndexedInstanced { .. } | Self::Dispatch { .. } => {
                match self.verbatim_wire() {
                    Some(wire) => wire.fields(),
                    None => ("", Fields::new()),
                }
            }
        }
    }
}

/// A call the original makes through a list function-table slot when its packet space is exhausted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotCall {
    pub slot: usize,
    pub args: [u64; 6],
}

impl RecordCmd {
    pub fn from_slot_call(call: &SlotCall, mem: &dyn Memory) -> Result<Self, ParityError> {
        let [a, b, c, d, e, f] = call.args;
        let low = |value: u64| value as u32;
        let root = |stage, index| (stage, low(index));
        Ok(match call.slot {
            list_slot::DRAW_INSTANCED => {
                Self::DrawInstanced { vertex_count: low(a), instance_count: low(b), start_vertex: low(c), start_instance: low(d) }
            }
            list_slot::DRAW_INDEXED_INSTANCED => Self::DrawIndexedInstanced {
                index_count: low(a),
                instance_count: low(b),
                start_index: low(c),
                base_vertex: low(d) as i32,
                start_instance: low(e),
            },
            list_slot::DISPATCH => Self::Dispatch { x: low(a), y: low(b), z: low(c) },
            list_slot::DISPATCH_MESH => Self::DispatchMesh { x: low(a), y: low(b), z: low(c) },
            list_slot::PRIMITIVE_TOPOLOGY => Self::PrimitiveTopology { topology: low(a) },
            list_slot::STENCIL_REF => Self::StencilRef { value: low(a) },
            list_slot::INDEX_BUFFER if a == 0 => Self::IndexBuffer { view: None },
            list_slot::INDEX_BUFFER => {
                let at = a as usize;
                Self::IndexBuffer { view: Some(IndexBufferView { location: mem.u64(at), size: mem.u32(at + 8), format: mem.u32(at + 12) }) }
            }
            list_slot::VERTEX_BUFFERS => {
                let view = |index: usize| {
                    let at = c as usize + 16 * index;
                    VertexBufferView { location: mem.u64(at), size: mem.u32(at + 8), stride: mem.u32(at + 12) }
                };
                Self::VertexBuffers { start_slot: low(a), views: (0..low(b) as usize).map(view).collect() }
            }
            list_slot::EXECUTE_INDIRECT => Self::ExecuteIndirect {
                signature: a,
                max_count: low(b),
                arguments: c,
                arguments_offset: d,
                count_buffer: e,
                count_offset: f,
            },
            list_slot::SHADING_RATE_IMAGE => Self::ShadingRateImage { resource: a },
            list_slot::PIPELINE_STATE => Self::PipelineState { pipeline: a },
            list_slot::COMPUTE_ROOT_SIGNATURE => Self::ComputeRootSignature { signature: a },
            list_slot::COMPUTE_ROOT_TABLE | list_slot::GRAPHICS_ROOT_TABLE => {
                let (stage, index) = root(slot_stage(call.slot), a);
                Self::RootDescriptorTable { stage, index, base: b }
            }
            list_slot::COMPUTE_ROOT_CONSTANTS | list_slot::GRAPHICS_ROOT_CONSTANTS => {
                let (stage, index) = root(slot_stage(call.slot), a);
                let values = (0..low(b) as usize).map(|word| mem.u32(c as usize + 4 * word)).collect();
                Self::RootConstants { stage, index, values, dest_offset: low(d) }
            }
            list_slot::COMPUTE_ROOT_SRV | list_slot::GRAPHICS_ROOT_SRV => {
                let (stage, index) = root(slot_stage(call.slot), a);
                Self::RootView { stage, kind: RootViewKind::Srv, index, address: b }
            }
            list_slot::COMPUTE_ROOT_UAV | list_slot::GRAPHICS_ROOT_UAV => {
                let (stage, index) = root(slot_stage(call.slot), a);
                Self::RootView { stage, kind: RootViewKind::Uav, index, address: b }
            }
            slot => return Err(ParityError::UnknownSlot { slot }),
        })
    }
}

const fn slot_stage(slot: usize) -> RootStage {
    match slot {
        list_slot::COMPUTE_ROOT_TABLE | list_slot::COMPUTE_ROOT_CONSTANTS | list_slot::COMPUTE_ROOT_SRV | list_slot::COMPUTE_ROOT_UAV => {
            RootStage::Compute
        }
        _ => RootStage::Graphics,
    }
}

/// One field where the native recording and the original Xbox path disagree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Drift {
    pub command: usize,
    pub field: &'static str,
    pub element: u32,
    pub native: u64,
    pub xbox: u64,
}

fn compare(command: usize, native: Named, xbox: Named, drifts: &mut Vec<Drift>) {
    if native.0 != xbox.0 {
        drifts.push(Drift { command, field: "kind", element: 0, native: 0, xbox: 0 });
        return;
    }
    if native.1.len() != xbox.1.len() {
        drifts.push(Drift { command, field: "field_count", element: 0, native: native.1.len() as u64, xbox: xbox.1.len() as u64 });
        return;
    }
    for ((field, element, ours), (_, _, theirs)) in native.1.into_iter().zip(xbox.1) {
        if ours != theirs {
            drifts.push(Drift { command, field, element, native: ours, xbox: theirs });
        }
    }
}

pub(crate) fn compare_all(native: Vec<Named>, xbox: Vec<Named>) -> Result<(), Vec<Drift>> {
    let mut drifts = Vec::new();
    if native.len() != xbox.len() {
        drifts.push(Drift {
            command: native.len().min(xbox.len()),
            field: "command_count",
            element: 0,
            native: native.len() as u64,
            xbox: xbox.len() as u64,
        });
    }
    for (command, (ours, theirs)) in native.into_iter().zip(xbox).enumerate() {
        compare(command, ours, theirs, &mut drifts);
    }
    if drifts.is_empty() { Ok(()) } else { Err(drifts) }
}

/// Compares the native recording with the original's slot calls, field for field.
pub fn check_slot_parity(native: &[RecordCmd], xbox: &[RecordCmd]) -> Result<(), Vec<Drift>> {
    compare_all(native.iter().map(RecordCmd::fields).collect(), xbox.iter().map(RecordCmd::fields).collect())
}

/// Compares the native recording with the original's inline packets, over every field a packet carries.
pub fn check_packet_parity(native: &[RecordCmd], xbox: &[Wire], mem: &dyn Memory, image: usize) -> Result<(), Vec<Drift>> {
    compare_all(
        native.iter().filter_map(|cmd| cmd.wire(mem, image)).map(|wire| wire.fields()).collect(),
        xbox.iter().map(Wire::fields).collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::collections::{BTreeMap, BTreeSet};

    const CUTLIST: &str = include_str!("../testdata/sga_cutlist_step2.json");
    const MANIFEST: &str = include_str!("../testdata/sga_step1_step2_detours.json");

    fn json_strings<'a>(text: &'a str, key: &str) -> Vec<&'a str> {
        let needle = format!("\"{key}\"");
        let mut found = Vec::new();
        let mut rest = text;
        while let Some(at) = rest.find(&needle) {
            rest = &rest[at + needle.len()..];
            let Some(value) = rest.trim_start().strip_prefix(':').and_then(|value| value.trim_start().strip_prefix('"')) else {
                continue;
            };
            let end = value.find('"').expect("unterminated string");
            found.push(&value[..end]);
            rest = &value[end + 1..];
        }
        found
    }

    fn rva(text: &str) -> usize {
        usize::from_str_radix(text.trim_start_matches("0x"), 16).expect("rva")
    }

    fn unhex(text: &str) -> Vec<u8> {
        (0..text.len()).step_by(2).map(|at| u8::from_str_radix(&text[at..at + 2], 16).expect("hex")).collect()
    }

    fn none() -> Vec<RecordCmd> {
        Vec::new()
    }

    #[derive(Default)]
    struct SparseMemory(BTreeMap<usize, u8>);

    impl SparseMemory {
        fn put(&mut self, address: usize, bytes: &[u8]) {
            for (index, byte) in bytes.iter().enumerate() {
                self.0.insert(address + index, *byte);
            }
        }

        fn put_u8(&mut self, address: usize, value: u8) {
            self.put(address, &[value]);
        }

        fn put_u16(&mut self, address: usize, value: u16) {
            self.put(address, &value.to_le_bytes());
        }

        fn put_u32(&mut self, address: usize, value: u32) {
            self.put(address, &value.to_le_bytes());
        }

        fn put_u64(&mut self, address: usize, value: u64) {
            self.put(address, &value.to_le_bytes());
        }

        fn bytes<const N: usize>(&self, address: usize) -> [u8; N] {
            std::array::from_fn(|index| {
                *self.0.get(&(address + index)).unwrap_or_else(|| panic!("unmapped read at {:#x}", address + index))
            })
        }
    }

    impl Memory for SparseMemory {
        fn u8(&self, address: usize) -> u8 {
            self.bytes::<1>(address)[0]
        }

        fn u16(&self, address: usize) -> u16 {
            u16::from_le_bytes(self.bytes(address))
        }

        fn u32(&self, address: usize) -> u32 {
            u32::from_le_bytes(self.bytes(address))
        }

        fn u64(&self, address: usize) -> u64 {
            u64::from_le_bytes(self.bytes(address))
        }
    }

    #[test]
    fn mode_defaults_off_and_parses_only_check_and_native() {
        assert_eq!(SgaRecordMode::default(), SgaRecordMode::Off);
        assert_eq!(SgaRecordMode::parse(None), SgaRecordMode::Off);
        for (text, mode) in [
            ("off", SgaRecordMode::Off),
            ("check", SgaRecordMode::Check),
            ("native", SgaRecordMode::Native),
            (" Native ", SgaRecordMode::Native),
            ("CHECK", SgaRecordMode::Check),
            ("", SgaRecordMode::Off),
            ("1", SgaRecordMode::Off),
            ("on", SgaRecordMode::Off),
            ("true", SgaRecordMode::Off),
            ("natives", SgaRecordMode::Off),
        ] {
            assert_eq!(SgaRecordMode::parse(Some(text)), mode, "{text:?}");
        }
        assert_eq!(SgaRecordMode::ENV, "LARP_SGA_RECORD");
    }

    #[test]
    fn only_native_mode_installs_detours() {
        assert!(!SgaRecordMode::Off.installs_detours());
        assert!(!SgaRecordMode::Check.installs_detours());
        assert!(SgaRecordMode::Native.installs_detours());
        assert!(SgaRecordMode::Check.installs_checks());
        assert!(!SgaRecordMode::Off.installs_checks());
        assert!(!SgaRecordMode::Native.installs_checks());
        let config = crate::Config::default();
        for mode in [SgaRecordMode::Off, SgaRecordMode::Check] {
            for owner in [Owner::Title, Owner::Tables, Owner::Render, Owner::SgaRecord] {
                assert!(!owner_installs(owner, &config, mode), "{owner:?} {mode:?}");
            }
        }
        assert!(owner_installs(Owner::SgaRecord, &config, SgaRecordMode::Native));
        assert!(!owner_installs(Owner::Title, &config, SgaRecordMode::Native));
    }

    #[test]
    fn context_classes_model_both_layouts() {
        let (gfx, compute) = (ContextClass::Gfx, ContextClass::Compute);
        assert_eq!((gfx.tls_slot(), compute.tls_slot()), (0x12a8, 0x1108));
        assert_eq!((gfx.command_buffer(), compute.command_buffer()), (0x12780, 0x12300));
        assert_eq!((gfx.command_list(), compute.command_list()), (0x127c8, 0x12348));
        assert_eq!((gfx.root_headers(), compute.root_headers()), (0x144, 0x344));
        assert_eq!(COMPUTE_CONTEXT_SHIFT, 0x480);
        for offset in [ctx_field::PENDING_DIRTY, ctx_field::CALLBACK_GUARD_PTR, ctx_field::DIRTY_CALLBACK, 0x122ff] {
            assert_eq!(compute.field(offset), Some(offset));
        }
        for offset in [0x12300, ctx_field::DIRTY_LO, ctx_field::DIRTY_HI, ctx_field::VERTEX_BUFFERS, ctx_field::INDEX_BUFFER, 0x1277f] {
            assert_eq!(compute.field(offset), None);
            assert_eq!(gfx.field(offset), Some(offset));
        }
        assert_eq!(compute.field(0x12780), Some(0x12300));
        assert_eq!(compute.field(gfx.command_list()), Some(compute.command_list()));
        assert_eq!(compute.field(ctx_field::PIPELINE), Some(0x31cc8));
    }

    #[test]
    fn every_baked_prologue_matches_the_cutlist() {
        let rvas: Vec<usize> = json_strings(CUTLIST, "rva").into_iter().map(rva).collect();
        let categories = json_strings(CUTLIST, "category");
        let prologues: Vec<Vec<u8>> = json_strings(CUTLIST, "prologue_hex").into_iter().map(unhex).collect();
        assert_eq!((rvas.len(), categories.len(), prologues.len()), (30, 30, 30));
        let cut: BTreeMap<usize, (&str, &[u8])> =
            rvas.iter().zip(categories.iter().zip(&prologues)).map(|(rva, (category, prologue))| (*rva, (*category, prologue.as_slice()))).collect();
        assert_eq!(cut.len(), 30);

        let mismatches: Vec<usize> =
            baked_targets().filter(|baked| cut.get(&baked.rva).map(|entry| entry.1) != Some(&baked.prologue[..])).map(|baked| baked.rva).collect();
        assert_eq!(mismatches, Vec::<usize>::new());
        assert_eq!(baked_targets().count(), 30);

        let in_category = |category: &str| -> BTreeSet<usize> {
            cut.iter().filter(|(_, entry)| entry.0 == category).map(|(rva, _)| *rva).collect()
        };
        let writers = in_category("inline_packet_writer");
        let entries = in_category("draw_entry");
        assert_eq!((writers.len(), entries.len()), (9, 13));
        let step2: BTreeSet<usize> = STEP2_TARGETS.iter().map(|target| target.baked.rva).collect();
        assert_eq!(step2, writers.union(&entries).copied().collect());
        assert_eq!(STEP2_TARGETS.len(), 22);
        let step1: BTreeSet<usize> = STEP1_TARGETS.iter().map(|target| target.baked.rva).collect();
        assert_eq!(step1.len(), 8);
        assert!(step1.is_disjoint(&step2));
    }

    #[test]
    fn targets_match_the_baked_detour_manifest() {
        let rvas: Vec<usize> = json_strings(MANIFEST, "rva").into_iter().map(rva).collect();
        let prologues: Vec<Vec<u8>> = json_strings(MANIFEST, "expected_prologue_hex").into_iter().map(unhex).collect();
        let exports = json_strings(MANIFEST, "hal_export_name");
        let manifest: Vec<(usize, &[u8], &str)> =
            rvas.iter().zip(&prologues).zip(&exports).map(|((rva, prologue), export)| (*rva, prologue.as_slice(), *export)).collect();
        let ours: Vec<(usize, &[u8], &str)> = baked_targets().map(|baked| (baked.rva, &baked.prologue[..], baked.export)).collect();
        assert_eq!(ours.len(), 30);
        assert_eq!(ours, manifest);
        for baked in baked_targets() {
            assert!(baked.export.starts_with("nvi_sga_") && baked.export.ends_with(&format!("_{:x}", baked.rva)), "{}", baked.export);
        }
    }

    #[test]
    fn every_target_has_exactly_one_owner() {
        use crate::{render, tables};

        let owners: Vec<(usize, Owner)> = STEP1_TARGETS
            .iter()
            .map(|target| (target.baked.rva, target.owner))
            .chain(STEP2_TARGETS.iter().map(|target| (target.baked.rva, target.owner)))
            .collect();
        let unique: BTreeSet<usize> = owners.iter().map(|(rva, _)| *rva).collect();
        assert_eq!(unique.len(), owners.len());
        let owned = |owner: Owner| -> BTreeSet<usize> {
            owners.iter().filter(|(_, theirs)| *theirs == owner).map(|(rva, _)| *rva).collect()
        };
        assert_eq!(
            owned(Owner::Render),
            BTreeSet::from([
                render::BIND_SHADER_PARAMS_RVA,
                render::CLEAR_BOUND_SLOTS_RVA,
                render::BIND_DRAW_VERTEX_STREAMS_RVA,
            ])
        );
        assert_eq!(
            owned(Owner::Tables),
            BTreeSet::from([
                tables::GFX_TABLE_FILL_RVA,
                tables::CMP_TABLE_FILL_RVA,
                tables::COPY_SRV_GATED_RVA,
                tables::COPY_CBV_GATED_RVA,
                tables::COPY_UAV_GATED_RVA,
            ])
        );
        assert_eq!(owned(Owner::Title), BTreeSet::new());
        let native = owned(Owner::SgaRecord);
        assert_eq!(native.len(), 22);
        for rva in [
            render::BIND_GFX_TABLES_RVA,
            render::BIND_CMP_TABLES_RVA,
            render::BIND_GFX_TABLES_ALT_RVA,
            render::INDIRECT_DRAW_DISPATCH_RVA,
            render::INDIRECT_DRAW_OFFSET_RVA,
            title_rva::FLUSH_GFX_STATE,
        ] {
            assert!(native.contains(&rva), "{rva:#x}");
        }
        let entries: BTreeSet<usize> = native.iter().map(|rva| native_entry(*rva).expect("native entry")).collect();
        assert_eq!(entries.len(), 22);
        for (rva, owner) in &owners {
            assert_eq!(native_entry(*rva).is_some(), *owner == Owner::SgaRecord, "{rva:#x}");
            assert_eq!(is_native_rva(*rva), *owner == Owner::SgaRecord, "{rva:#x}");
            if *owner == Owner::SgaRecord {
                assert!(crate::target_tls_ready(*rva, None), "{rva:#x}");
            }
        }
        for target in STEP1_TARGETS.iter() {
            assert!(matches!(target.owner, Owner::Render | Owner::Tables));
        }
        let compute: BTreeSet<usize> =
            STEP2_TARGETS.iter().filter(|target| target.class == ContextClass::Compute).map(|target| target.baked.rva).collect();
        assert_eq!(compute, BTreeSet::from([0x9_4360, 0x13_e340, 0x248_c6b0, 0x248_cd20]));
    }

    const CTX: usize = 0x10_0000;
    const IMAGE: usize = 0x4000_0000;

    fn buffer(mem: &mut SparseMemory, at: usize, elements: u32, element_size: u16, address: u64) {
        mem.put_u32(at + buffer_field::ELEMENT_COUNT, elements);
        mem.put_u16(at + buffer_field::ELEMENT_SIZE, element_size);
        mem.put_u64(at + buffer_field::GPU_ADDRESS, address);
    }

    fn vertex_slot(mem: &mut SparseMemory, slot: usize, buffer: u64, byte_offset: u32, stride: u32) {
        mem.put_u64(CTX + ctx_field::VERTEX_BUFFERS + 8 * slot, buffer);
        mem.put_u64(CTX + ctx_field::VERTEX_PACKED + 8 * slot, (byte_offset as u64) << 32 | stride as u64);
    }

    #[rustfmt::skip]
    const TITLE_TOPOLOGY_TABLE: [u8; 65] = [
        0, 1, 2, 3, 4, 6, 5, 0, 0, 0, 10, 11, 12, 13, 0, 0,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 0, 0, 0,
        0, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
        9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
        9,
    ];

    fn topology_image() -> SparseMemory {
        let mut mem = SparseMemory::default();
        mem.put(IMAGE + title_rva::TOPOLOGY_TABLE, &TITLE_TOPOLOGY_TABLE);
        mem
    }

    fn packet_parity(native: &[RecordCmd], xbox: &[Wire]) -> Result<(), Vec<Drift>> {
        check_packet_parity(native, xbox, &topology_image(), IMAGE)
    }

    fn ia_memory() -> SparseMemory {
        let mut mem = SparseMemory::default();
        mem.put_u8(CTX + ctx_field::TOPOLOGY, 3);
        mem.put_u8(CTX + ctx_field::TOPOLOGY_APPLIED, 3);
        mem.put_u32(CTX + ctx_field::STENCIL_REF, 0x7f);
        mem.put_u64(CTX + ctx_field::INDEX_BUFFER, 0x2000);
        buffer(&mut mem, 0x2000, 0x300, 0xf002, 0x1_2345_6000);
        mem.put_u32(CTX + ctx_field::VERTEX_SLOT_COUNT, 4);
        buffer(&mut mem, 0x3000, 0x60, 0x3018, 0x2_0000_1000);
        buffer(&mut mem, 0x3100, 0x50, 0x000c, 0x2_0000_4000);
        vertex_slot(&mut mem, 0, 0x3000, 0, 24);
        vertex_slot(&mut mem, 1, 0, 0, 0);
        vertex_slot(&mut mem, 2, 0x3100, 0x40, 12);
        vertex_slot(&mut mem, 3, 0x3000, 0x18, 48);
        mem
    }

    #[test]
    fn vertex_buffer_views_skip_empty_slots_and_apply_byte_offsets() {
        let mem = ia_memory();
        let expected = vec![
            VertexBufferView { location: 0x2_0000_1000, size: 0x900, stride: 24 },
            VertexBufferView { location: 0x2_0000_4040, size: 0x380, stride: 12 },
            VertexBufferView { location: 0x2_0000_1018, size: 0x8e8, stride: 48 },
        ];
        assert_eq!(decode_vertex_buffers(&mem, CTX), expected);
        assert_eq!(
            decode_ia_state(&mem, CTX, DIRTY_VERTEX_BUFFERS),
            vec![RecordCmd::VertexBuffers { start_slot: 0, views: expected }]
        );
        assert_eq!(DIRTY_VERTEX_BUFFERS, 0x2000_0000);
        assert_eq!(decode_ia_state(&mem, CTX, !DIRTY_VERTEX_BUFFERS & !DIRTY_INDEX_BUFFER & !DIRTY_STENCIL_REF), none());
    }

    #[test]
    fn vertex_buffer_flush_emits_nothing_without_bound_slots() {
        let mut mem = ia_memory();
        mem.put_u32(CTX + ctx_field::VERTEX_SLOT_COUNT, 0);
        assert_eq!(decode_ia_state(&mem, CTX, DIRTY_VERTEX_BUFFERS), none());
        mem.put_u32(CTX + ctx_field::VERTEX_SLOT_COUNT, 2);
        vertex_slot(&mut mem, 0, 0, 0, 0);
        assert_eq!(decode_ia_state(&mem, CTX, DIRTY_VERTEX_BUFFERS), none());
    }

    #[test]
    fn index_buffer_view_follows_the_element_size() {
        let mut mem = ia_memory();
        let narrow = IndexBufferView { location: 0x1_2345_6000, size: 0x600, format: FORMAT_R16_UINT };
        assert_eq!(decode_ia_state(&mem, CTX, DIRTY_INDEX_BUFFER), vec![RecordCmd::IndexBuffer { view: Some(narrow) }]);
        buffer(&mut mem, 0x2000, 0x300, 0x0004, 0x1_2345_6000);
        let wide = IndexBufferView { location: 0x1_2345_6000, size: 0xc00, format: FORMAT_R32_UINT };
        assert_eq!(decode_ia_state(&mem, CTX, DIRTY_INDEX_BUFFER), vec![RecordCmd::IndexBuffer { view: Some(wide) }]);
        mem.put_u64(CTX + ctx_field::INDEX_BUFFER, 0);
        assert_eq!(decode_ia_state(&mem, CTX, DIRTY_INDEX_BUFFER), vec![RecordCmd::IndexBuffer { view: None }]);
        assert_eq!(DIRTY_INDEX_BUFFER, 0x100_0000);
    }

    #[test]
    fn state_flush_records_topology_index_vertex_stencil_in_order() {
        let mut mem = ia_memory();
        mem.put_u8(CTX + ctx_field::TOPOLOGY, 5);
        let cmds = decode_ia_state(&mem, CTX, DIRTY_INDEX_BUFFER | DIRTY_VERTEX_BUFFERS | DIRTY_STENCIL_REF);
        let kinds: Vec<&str> = cmds.iter().map(|cmd| cmd.fields().0).collect();
        assert_eq!(kinds, ["PrimitiveTopology", "IndexBuffer", "VertexBuffers", "StencilRef"]);
        assert_eq!(cmds[0], RecordCmd::PrimitiveTopology { topology: 5 });
        assert_eq!(cmds[3], RecordCmd::StencilRef { value: 0x7f });
        for quad in [TOPOLOGY_QUAD_LIST, TOPOLOGY_QUAD_STRIP] {
            mem.put_u8(CTX + ctx_field::TOPOLOGY, quad);
            assert_eq!(decode_ia_state(&mem, CTX, 0), vec![RecordCmd::PrimitiveTopology { topology: TOPOLOGY_TRIANGLE_LIST }]);
        }
        mem.put_u8(CTX + ctx_field::TOPOLOGY, 3);
        assert_eq!(decode_ia_state(&mem, CTX, 0), none());
    }

    #[test]
    fn quad_topologies_draw_through_the_shared_index_buffers() {
        let indexed = |index_count| RecordCmd::DrawIndexedInstanced { index_count, instance_count: 2, start_index: 0, base_vertex: 3, start_instance: 0 };
        assert_eq!(plan_draw(TOPOLOGY_QUAD_LIST, 8, 2, 3), DrawPlan { quad_indices: Some(QuadIndices::List), cmd: indexed(18) });
        assert_eq!(plan_draw(TOPOLOGY_QUAD_STRIP, 8, 2, 3), DrawPlan { quad_indices: Some(QuadIndices::Strip), cmd: indexed(12) });
        assert_eq!(
            plan_draw(4, 8, 2, 3),
            DrawPlan { quad_indices: None, cmd: RecordCmd::DrawInstanced { vertex_count: 8, instance_count: 2, start_vertex: 3, start_instance: 0 } }
        );
    }

    #[test]
    fn indirect_item_offset_honours_the_offset_flags() {
        let mut mem = SparseMemory::default();
        mem.put_u64(0x5000 + indirect_item::ARGUMENTS, 0x7000_2000);
        mem.put_u32(0x5000 + indirect_item::OFFSET, 0x100);
        for (flags, expected) in [(0x0040u16, 0x180u64), (0x2000, 0x180), (0x2040, 0x180), (0x0000, 0x80), (0x1fbf, 0x80)] {
            mem.put_u16(0x5000 + indirect_item::FLAGS, flags);
            assert_eq!(decode_indirect_item(&mem, 0x5000, 0x80), (0x7000_2000, expected), "{flags:#x}");
        }
    }

    #[test]
    fn dirty_merge_and_flush_selection() {
        assert_eq!(merge_dirty(u64::MAX, 0, 0), MergedDirty { lo: DIRTY_MASK_LO, hi: DIRTY_MASK_HI });
        assert_eq!(merge_dirty(0, 0x2_0000, 0x8000_0000), MergedDirty { lo: 0x2_0000, hi: 0x8000_0000 });
        assert_eq!(draw_flush(0), DrawFlush::None);
        assert_eq!(draw_flush(DIRTY_TABLE_BITS), DrawFlush::RootArgs);
        assert_eq!(draw_flush(1), DrawFlush::RootArgs);
        assert_eq!(draw_flush(DIRTY_INDEX_BUFFER), DrawFlush::FullState);
        assert_eq!(draw_flush(DIRTY_TABLE_BITS | 0x100), DrawFlush::FullState);
        assert_eq!(!DIRTY_TABLE_BITS, 0xffff_ff8f_ffff_0f00);
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Event {
        EnsureGfxList(usize),
        EnsureComputeList(usize),
        FlushGfxState(u64),
        FlushGfxRootArgs(u64),
        FlushComputeOnGfxList,
        FlushComputeOnComputeList,
        GfxPreBind { buffer: usize, index_buffer: u64 },
        ComputePreDispatch(usize),
        CachedStateTail(usize),
        AllocTable { class: ContextClass, buffer: usize, descriptors: u32 },
        FillTable { class: ContextClass, buffer: usize, layout: usize, space: u64 },
        Callback { bits: u64, user: u64, guard: u32 },
        Record { list: usize, cmd: RecordCmd },
    }

    thread_local! {
        static EVENTS: RefCell<Vec<Event>> = const { RefCell::new(Vec::new()) };
        static CALLBACK_WRITES: RefCell<Vec<(usize, u64)>> = const { RefCell::new(Vec::new()) };
        static CTX_BASE: Cell<usize> = const { Cell::new(0) };
    }

    const GFX_LIST: usize = 0x5151_0000;
    const COMPUTE_LIST: usize = 0x6262_0000;
    const NEW_LIST: usize = 0x7373_0000;
    const PIPELINE: u64 = 0x8484_0000;

    fn push(event: Event) {
        EVENTS.with_borrow_mut(|events| events.push(event));
    }

    fn offset_in_ctx(pointer: *mut u8) -> usize {
        pointer as usize - CTX_BASE.get()
    }

    unsafe extern "win64" fn ensure_gfx_list(buffer: *mut u8) {
        push(Event::EnsureGfxList(offset_in_ctx(buffer)));
        unsafe { store(buffer, COMMAND_LIST_IN_BUFFER, NEW_LIST) }
    }

    unsafe extern "win64" fn ensure_compute_list(buffer: *mut u8) {
        push(Event::EnsureComputeList(offset_in_ctx(buffer)));
        unsafe { store(buffer, COMMAND_LIST_IN_BUFFER, NEW_LIST) }
    }

    unsafe extern "win64" fn flush_gfx_state(_ctx: *mut u8, dirty: u64) {
        push(Event::FlushGfxState(dirty));
    }

    unsafe extern "win64" fn flush_gfx_root_args(_ctx: *mut u8, dirty: u64) {
        push(Event::FlushGfxRootArgs(dirty));
    }

    unsafe extern "win64" fn flush_compute_on_gfx_list(_ctx: *mut u8) {
        push(Event::FlushComputeOnGfxList);
    }

    unsafe extern "win64" fn flush_compute_on_compute_list(_ctx: *mut u8) {
        push(Event::FlushComputeOnComputeList);
    }

    unsafe extern "win64" fn gfx_pre_bind(buffer: *mut u8) {
        let index_buffer = unsafe { load(CTX_BASE.get() as *mut u8, ctx_field::INDEX_BUFFER) };
        push(Event::GfxPreBind { buffer: offset_in_ctx(buffer), index_buffer });
    }

    unsafe extern "win64" fn compute_pre_dispatch(buffer: *mut u8) {
        push(Event::ComputePreDispatch(offset_in_ctx(buffer)));
    }

    unsafe extern "win64" fn cached_state_tail(buffer: *mut u8) {
        push(Event::CachedStateTail(offset_in_ctx(buffer)));
    }

    const TABLE_SPACE: u64 = 0x0a0b_0000;
    const TABLE_GPU_OFFSET: u64 = 0x7_0000_0000;

    unsafe fn alloc_table(class: ContextClass, buffer: *mut u8, out: *mut u64, descriptors: u32) {
        push(Event::AllocTable { class, buffer: offset_in_ctx(buffer), descriptors });
        unsafe { out.write(TABLE_SPACE + u64::from(descriptors)) }
    }

    unsafe extern "win64" fn alloc_gfx_table(buffer: *mut u8, out: *mut u64, descriptors: u32) {
        unsafe { alloc_table(ContextClass::Gfx, buffer, out, descriptors) }
    }

    unsafe extern "win64" fn alloc_compute_table(buffer: *mut u8, out: *mut u64, descriptors: u32) {
        unsafe { alloc_table(ContextClass::Compute, buffer, out, descriptors) }
    }

    unsafe extern "win64" fn fill_gfx_table(buffer: *mut u8, layout: *const u8, space: u64) {
        push(Event::FillTable { class: ContextClass::Gfx, buffer: offset_in_ctx(buffer), layout: layout as usize, space });
    }

    unsafe extern "win64" fn fill_compute_table(buffer: *mut u8, layout: *const u8, space: u64) {
        push(Event::FillTable { class: ContextClass::Compute, buffer: offset_in_ctx(buffer), layout: layout as usize, space });
    }

    unsafe extern "win64" fn dirty_callback(ctx: *mut u8, bits: u64, user: u64) {
        let guard = unsafe { &*load::<*const AtomicU32>(ctx, ctx_field::CALLBACK_GUARD_PTR) }.load(Ordering::Relaxed);
        push(Event::Callback { bits, user, guard });
        for (offset, value) in CALLBACK_WRITES.take() {
            unsafe { store(ctx, offset, value) }
        }
    }

    fn record(list: *mut c_void, cmd: RecordCmd) {
        push(Event::Record { list: list as usize, cmd });
    }

    fn stage(raw: u32) -> RootStage {
        match raw {
            0 => RootStage::Graphics,
            1 => RootStage::Compute,
            other => panic!("stage {other}"),
        }
    }

    unsafe extern "system" fn on_draw_instanced(list: *mut c_void, vertex_count: u32, instance_count: u32, start_vertex: u32, start_instance: u32) {
        record(list, RecordCmd::DrawInstanced { vertex_count, instance_count, start_vertex, start_instance });
    }

    unsafe extern "system" fn on_draw_indexed_instanced(
        list: *mut c_void,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    ) {
        record(list, RecordCmd::DrawIndexedInstanced { index_count, instance_count, start_index, base_vertex, start_instance });
    }

    unsafe extern "system" fn on_dispatch(list: *mut c_void, x: u32, y: u32, z: u32) {
        record(list, RecordCmd::Dispatch { x, y, z });
    }

    unsafe extern "system" fn on_dispatch_mesh(list: *mut c_void, x: u32, y: u32, z: u32) {
        record(list, RecordCmd::DispatchMesh { x, y, z });
    }

    unsafe extern "system" fn on_execute_indirect(
        list: *mut c_void,
        signature: u64,
        max_count: u32,
        arguments: u64,
        arguments_offset: u64,
        count_buffer: u64,
        count_offset: u64,
    ) {
        record(list, RecordCmd::ExecuteIndirect { signature, max_count, arguments, arguments_offset, count_buffer, count_offset });
    }

    unsafe extern "system" fn on_topology(list: *mut c_void, topology: u32) {
        record(list, RecordCmd::PrimitiveTopology { topology });
    }

    unsafe extern "system" fn on_index_buffer(list: *mut c_void, view: *const IndexBufferView) {
        record(list, RecordCmd::IndexBuffer { view: unsafe { view.as_ref() }.copied() });
    }

    unsafe extern "system" fn on_vertex_buffers(list: *mut c_void, start_slot: u32, count: u32, views: *const VertexBufferView) {
        let views = unsafe { std::slice::from_raw_parts(views, count as usize) }.to_vec();
        record(list, RecordCmd::VertexBuffers { start_slot, views });
    }

    unsafe extern "system" fn on_stencil_ref(list: *mut c_void, value: u32) {
        record(list, RecordCmd::StencilRef { value });
    }

    unsafe extern "system" fn on_shading_rate_image(list: *mut c_void, resource: u64) {
        record(list, RecordCmd::ShadingRateImage { resource });
    }

    unsafe extern "system" fn on_pipeline_state(list: *mut c_void, pipeline: u64) {
        record(list, RecordCmd::PipelineState { pipeline });
    }

    unsafe extern "system" fn on_compute_root_signature(list: *mut c_void, signature: u64) {
        record(list, RecordCmd::ComputeRootSignature { signature });
    }

    unsafe extern "system" fn on_root_table(list: *mut c_void, raw_stage: u32, index: u32, base: u64) {
        record(list, RecordCmd::RootDescriptorTable { stage: stage(raw_stage), index, base });
    }

    unsafe extern "system" fn on_root_constants(list: *mut c_void, raw_stage: u32, index: u32, count: u32, values: *const u32, dest_offset: u32) {
        let values = unsafe { std::slice::from_raw_parts(values, count as usize) }.to_vec();
        record(list, RecordCmd::RootConstants { stage: stage(raw_stage), index, values, dest_offset });
    }

    unsafe extern "system" fn on_root_view(list: *mut c_void, raw_stage: u32, kind: u32, index: u32, address: u64) {
        let kind = match kind {
            0 => RootViewKind::Srv,
            1 => RootViewKind::Uav,
            other => panic!("view kind {other}"),
        };
        record(list, RecordCmd::RootView { stage: stage(raw_stage), kind, index, address });
    }

    const RECORDING_BRIDGE: Bridge = Bridge {
        draw_instanced: on_draw_instanced,
        draw_indexed_instanced: on_draw_indexed_instanced,
        dispatch: on_dispatch,
        dispatch_mesh: on_dispatch_mesh,
        execute_indirect: on_execute_indirect,
        ia_set_primitive_topology: on_topology,
        ia_set_index_buffer: on_index_buffer,
        ia_set_vertex_buffers: on_vertex_buffers,
        om_set_stencil_ref: on_stencil_ref,
        rs_set_shading_rate_image: on_shading_rate_image,
        set_pipeline_state: on_pipeline_state,
        set_compute_root_signature: on_compute_root_signature,
        set_root_descriptor_table: on_root_table,
        set_root_constants: on_root_constants,
        set_root_view: on_root_view,
    };

    const SIGNATURE_DRAW: u64 = 0x7575_00d8;
    const SIGNATURE_DRAW_INDEXED: u64 = 0x7575_00e0;
    const SIGNATURE_DISPATCH_COMPUTE_LIST: u64 = 0x7575_00e8;
    const SIGNATURE_DISPATCH_GFX_LIST: u64 = 0x7575_00f0;
    const HEAP_BUFFER: u64 = 0x0df1_0800;
    const HEAP_BASE: u64 = 0x4000_0000;
    const QUAD_LIST_BUFFER: u64 = 0x77d0;
    const QUAD_STRIP_BUFFER: u64 = 0x77c8;
    const SIGNATURE_MESH: u64 = 0x7575_00f8;

    struct Fixture {
        ctx: Vec<u64>,
        guard: Box<AtomicU32>,
        rt: Runtime,
        _globals: Box<[u64; 10]>,
    }

    impl Fixture {
        fn new() -> Self {
            let globals = Box::new([
                SIGNATURE_DRAW,
                SIGNATURE_DRAW_INDEXED,
                SIGNATURE_DISPATCH_COMPUTE_LIST,
                SIGNATURE_DISPATCH_GFX_LIST,
                HEAP_BUFFER,
                HEAP_BASE,
                QUAD_LIST_BUFFER,
                QUAD_STRIP_BUFFER,
                SIGNATURE_MESH,
                TABLE_GPU_OFFSET,
            ]);
            let at = |index: usize| &globals[index] as *const u64 as usize;
            let title = Title {
                ensure_gfx_list,
                ensure_compute_list,
                flush_gfx_state,
                flush_gfx_root_args,
                flush_compute_state_gfx_list: flush_compute_on_gfx_list,
                flush_compute_state_compute_list: flush_compute_on_compute_list,
                gfx_pre_bind,
                compute_pre_dispatch,
                cached_state_tail,
                alloc_gfx_table,
                alloc_compute_table,
                fill_gfx_table,
                fill_compute_table,
                table_gpu_offset: at(9),
                signature_mesh: at(8),
                signature_draw: at(0),
                signature_draw_indexed: at(1),
                signature_dispatch_compute_list: at(2),
                signature_dispatch_gfx_list: at(3),
                indirect_heap_buffer: at(4),
                indirect_heap_base: at(5),
                quad_list_index_buffer: at(6),
                quad_strip_index_buffer: at(7),
            };
            let mut fixture = Self {
                ctx: vec![0; 0x48000 / 8],
                guard: Box::new(AtomicU32::new(0)),
                rt: Runtime { title, bridge: RECORDING_BRIDGE },
                _globals: globals,
            };
            EVENTS.take();
            CALLBACK_WRITES.take();
            CTX_BASE.set(fixture.ctx() as usize);
            let guard = &*fixture.guard as *const AtomicU32;
            fixture.set(ctx_field::CALLBACK_GUARD_PTR, guard);
            fixture
        }

        fn gfx() -> Self {
            let mut fixture = Self::new();
            fixture.set(ContextClass::Gfx.command_list(), GFX_LIST);
            fixture.set(ctx_field::PIPELINE, PIPELINE);
            fixture
        }

        fn compute() -> Self {
            let mut fixture = Self::new();
            fixture.set(ContextClass::Compute.command_list(), COMPUTE_LIST);
            fixture
        }

        fn ctx(&mut self) -> *mut u8 {
            self.ctx.as_mut_ptr().cast()
        }

        fn set<T>(&mut self, offset: usize, value: T) {
            unsafe { store(self.ctx(), offset, value) }
        }

        fn get<T: Copy>(&mut self, offset: usize) -> T {
            unsafe { load(self.ctx(), offset) }
        }

        fn run(&mut self, entry: impl FnOnce(&Runtime, *mut u8)) -> Vec<Event> {
            let ctx = self.ctx();
            entry(&self.rt, ctx);
            EVENTS.take()
        }
    }

    fn recorded(list: usize, cmd: RecordCmd) -> Event {
        Event::Record { list, cmd }
    }

    fn pre_bind(index_buffer: u64) -> Event {
        Event::GfxPreBind { buffer: 0x12780, index_buffer }
    }

    fn indirect_item(flags: u16, offset: u32, arguments: u64) -> [u64; 5] {
        [0, 0, flags as u64 | (offset as u64) << 32, 0, arguments]
    }

    #[test]
    fn gfx_dispatch_flushes_compute_state_then_records() {
        let mut gfx = Fixture::gfx();
        gfx.set(ctx_field::PENDING_DIRTY, 0x10u64);
        let events = gfx.run(|rt, ctx| unsafe { native::dispatch_gfx_list(rt, ctx, 8, 4, 1) });
        assert_eq!(events, [Event::FlushComputeOnGfxList, recorded(GFX_LIST, RecordCmd::Dispatch { x: 8, y: 4, z: 1 })]);
        assert_eq!(gfx.get::<u64>(ctx_field::PENDING_DIRTY), 0);
        assert_eq!(gfx.get::<u64>(ctx_field::DIRTY_HI), 0x10);
        assert_eq!(gfx.get::<u64>(ctx_field::DIRTY_LO), DIRTY_TABLE_BITS);

        let mut clean = Fixture::gfx();
        clean.set(ctx_field::PIPELINE, 0u64);
        let events = clean.run(|rt, ctx| unsafe { native::dispatch_gfx_list(rt, ctx, 1, 2, 3) });
        assert_eq!(events, [recorded(GFX_LIST, RecordCmd::Dispatch { x: 1, y: 2, z: 3 })]);
        assert_eq!(clean.get::<u64>(ctx_field::DIRTY_LO), 0);
    }

    #[test]
    fn gfx_entries_create_a_missing_list_first() {
        let mut gfx = Fixture::gfx();
        gfx.set(ContextClass::Gfx.command_list(), 0usize);
        let events = gfx.run(|rt, ctx| unsafe { native::dispatch_gfx_list(rt, ctx, 8, 4, 1) });
        assert_eq!(events, [Event::EnsureGfxList(0x12780), recorded(NEW_LIST, RecordCmd::Dispatch { x: 8, y: 4, z: 1 })]);
    }

    #[test]
    fn gfx_draw_entries_record_exact_draw_commands() {
        let mut gfx = Fixture::gfx();
        let events = gfx.run(|rt, ctx| unsafe { native::draw_indexed_single(rt, ctx, 96, 12, -4) });
        let single = RecordCmd::DrawIndexedInstanced { index_count: 96, instance_count: 1, start_index: 12, base_vertex: -4, start_instance: 0 };
        assert_eq!(events, [pre_bind(0), recorded(GFX_LIST, single)]);
        assert_eq!(gfx.get::<u8>(ctx_field::RECORDED_FLAG), 1);

        let events = gfx.run(|rt, ctx| unsafe { native::draw_indexed(rt, ctx, 96, 3, 12, 7) });
        let instanced = RecordCmd::DrawIndexedInstanced { index_count: 96, instance_count: 3, start_index: 12, base_vertex: 7, start_instance: 0 };
        assert_eq!(events, [pre_bind(0), recorded(GFX_LIST, instanced)]);

        gfx.set(ctx_field::TOPOLOGY, 4u8);
        let events = gfx.run(|rt, ctx| unsafe { native::draw(rt, ctx, 36, 2, 5) });
        let plain = RecordCmd::DrawInstanced { vertex_count: 36, instance_count: 2, start_vertex: 5, start_instance: 0 };
        assert_eq!(events, [pre_bind(0), recorded(GFX_LIST, plain)]);
    }

    #[test]
    fn gfx_draw_prefix_picks_the_flush_from_the_dirty_bits() {
        let mut full = Fixture::gfx();
        full.set(ctx_field::PENDING_DIRTY, DIRTY_INDEX_BUFFER | 1 << 17);
        full.set(ctx_field::DIRTY_HI, 0x8000u64);
        let events = full.run(|rt, ctx| unsafe { native::draw_indexed_single(rt, ctx, 3, 0, 0) });
        assert_eq!(events[0], Event::FlushGfxState(DIRTY_INDEX_BUFFER));
        assert_eq!(events.len(), 3);
        assert_eq!(full.get::<u64>(ctx_field::PENDING_DIRTY), 0);
        assert_eq!(full.get::<u64>(ctx_field::DIRTY_LO), 0);
        assert_eq!(full.get::<u64>(ctx_field::DIRTY_HI), 0x8000 | 1 << 17);

        let mut root = Fixture::gfx();
        root.set(ctx_field::PENDING_DIRTY, 1u64);
        let events = root.run(|rt, ctx| unsafe { native::draw_indexed_single(rt, ctx, 3, 0, 0) });
        assert_eq!(events[0], Event::FlushGfxRootArgs(1));
        assert_eq!(events.len(), 3);
        assert_eq!(root.get::<u64>(ctx_field::DIRTY_LO), 0);
        assert_eq!(root.get::<u64>(ctx_field::DIRTY_HI), DIRTY_TABLE_BITS);
    }

    #[test]
    fn gfx_draws_without_a_pipeline_record_nothing() {
        let mut gfx = Fixture::gfx();
        gfx.set(ctx_field::PIPELINE, 0u64);
        let item = indirect_item(0, 0, 0x7000_2000);
        let runs: [&dyn Fn(&Runtime, *mut u8); 8] = [
            &|rt, ctx| unsafe { native::draw_indexed_single(rt, ctx, 3, 0, 0) },
            &|rt, ctx| unsafe { native::draw_indexed(rt, ctx, 3, 1, 0, 0) },
            &|rt, ctx| unsafe { native::draw(rt, ctx, 3, 1, 0) },
            &|rt, ctx| unsafe { native::dispatch_mesh(rt, ctx, 3) },
            &|rt, ctx| unsafe { native::indirect_draw_item(rt, ctx, item.as_ptr().cast(), 0) },
            &|rt, ctx| unsafe { native::indirect_draw_heap(rt, ctx, HEAP_BASE) },
            &|rt, ctx| unsafe { native::indirect_draw_indexed_item(rt, ctx, item.as_ptr().cast(), 0) },
            &|rt, ctx| unsafe { native::indirect_draw_indexed_heap(rt, ctx, HEAP_BASE) },
        ];
        for run in runs {
            assert_eq!(gfx.run(|rt, ctx| run(rt, ctx)), [pre_bind(0)]);
        }
    }

    #[test]
    fn dirty_callback_runs_under_the_guard_and_its_changes_are_flushed() {
        let mut gfx = Fixture::gfx();
        gfx.set(ctx_field::PENDING_DIRTY, 1u64 << 40);
        gfx.set(ctx_field::DIRTY_CALLBACK, dirty_callback as *const () as usize);
        gfx.set(ctx_field::DIRTY_CALLBACK_USER, 0xabcu64);
        CALLBACK_WRITES.set(vec![(ctx_field::PENDING_DIRTY, 2), (ctx_field::DIRTY_LO, 1 << 40 | DIRTY_STENCIL_REF)]);
        let events = gfx.run(|rt, ctx| unsafe { native::draw_indexed_single(rt, ctx, 3, 0, 0) });
        let cmd = RecordCmd::DrawIndexedInstanced { index_count: 3, instance_count: 1, start_index: 0, base_vertex: 0, start_instance: 0 };
        assert_eq!(
            events,
            [
                Event::Callback { bits: 1 << 40, user: 0xabc, guard: CALLBACK_GUARD },
                Event::FlushGfxState(1 << 40 | DIRTY_STENCIL_REF | 2),
                pre_bind(0),
                recorded(GFX_LIST, cmd),
            ]
        );
        assert_eq!(gfx.guard.load(Ordering::Relaxed), 0);
        assert_eq!(gfx.get::<u64>(ctx_field::DIRTY_HI), 1 << 40 | 2);

        let mut compute = Fixture::compute();
        compute.set(ctx_field::PENDING_DIRTY, 1u64 << 41);
        compute.set(ctx_field::DIRTY_CALLBACK, dirty_callback as *const () as usize);
        CALLBACK_WRITES.set(vec![(ctx_field::PENDING_DIRTY, 0)]);
        let events = compute.run(|rt, ctx| unsafe { native::dispatch_compute_list(rt, ctx, 1, 1, 1) });
        assert_eq!(
            events,
            [Event::Callback { bits: 1 << 41, user: 0, guard: CALLBACK_GUARD }, recorded(COMPUTE_LIST, RecordCmd::Dispatch { x: 1, y: 1, z: 1 })]
        );
    }

    #[test]
    fn quad_draws_swap_in_the_shared_index_buffer_and_restore_it() {
        for (topology, shared, index_count) in [(TOPOLOGY_QUAD_LIST, QUAD_LIST_BUFFER, 18), (TOPOLOGY_QUAD_STRIP, QUAD_STRIP_BUFFER, 12)] {
            let mut gfx = Fixture::gfx();
            gfx.set(ctx_field::TOPOLOGY, topology);
            gfx.set(ctx_field::INDEX_BUFFER, 0x1111u64);
            let events = gfx.run(|rt, ctx| unsafe { native::draw(rt, ctx, 8, 2, 3) });
            let cmd = RecordCmd::DrawIndexedInstanced { index_count, instance_count: 2, start_index: 0, base_vertex: 3, start_instance: 0 };
            assert_eq!(events, [Event::FlushGfxState(DIRTY_INDEX_BUFFER), pre_bind(shared), recorded(GFX_LIST, cmd.clone())]);
            assert_eq!(gfx.get::<u64>(ctx_field::INDEX_BUFFER), 0x1111);
            assert_eq!(gfx.get::<u64>(ctx_field::DIRTY_LO), DIRTY_INDEX_BUFFER);

            let mut bound = Fixture::gfx();
            bound.set(ctx_field::TOPOLOGY, topology);
            bound.set(ctx_field::INDEX_BUFFER, shared);
            let events = bound.run(|rt, ctx| unsafe { native::draw(rt, ctx, 8, 2, 3) });
            assert_eq!(events, [pre_bind(shared), recorded(GFX_LIST, cmd)]);
            assert_eq!(bound.get::<u64>(ctx_field::DIRTY_LO), 0);
        }
    }

    #[test]
    fn mesh_dispatch_records_one_by_one_groups_on_a_list_made_after_the_flush() {
        let mut gfx = Fixture::gfx();
        gfx.set(ContextClass::Gfx.command_list(), 0usize);
        let events = gfx.run(|rt, ctx| unsafe { native::dispatch_mesh(rt, ctx, 17) });
        assert_eq!(events, [pre_bind(0), Event::EnsureGfxList(0x12780), recorded(NEW_LIST, RecordCmd::DispatchMesh { x: 17, y: 1, z: 1 })]);
    }

    #[test]
    fn gfx_indirect_entries_record_execute_indirect_with_their_signature() {
        let item = indirect_item(0x0040, 0x100, 0x7000_2000);
        let item_ptr = item.as_ptr().cast::<u8>();
        let from_item = |signature| single_indirect(signature, 0x7000_2000, 0x180);
        let from_heap = |signature| single_indirect(signature, HEAP_BUFFER, 0x240);
        let mut gfx = Fixture::gfx();

        let events = gfx.run(|rt, ctx| unsafe { native::indirect_dispatch_item(rt, ctx, item_ptr, 0x80) });
        assert_eq!(events, [recorded(GFX_LIST, from_item(SIGNATURE_DISPATCH_GFX_LIST))]);
        let events = gfx.run(|rt, ctx| unsafe { native::indirect_dispatch_heap(rt, ctx, HEAP_BASE + 0x200, 0x40) });
        assert_eq!(events, [recorded(GFX_LIST, from_heap(SIGNATURE_DISPATCH_GFX_LIST))]);
        let events = gfx.run(|rt, ctx| unsafe { native::indirect_draw_item(rt, ctx, item_ptr, 0x80) });
        assert_eq!(events, [pre_bind(0), recorded(GFX_LIST, from_item(SIGNATURE_DRAW))]);
        let events = gfx.run(|rt, ctx| unsafe { native::indirect_draw_heap(rt, ctx, HEAP_BASE + 0x240) });
        assert_eq!(events, [pre_bind(0), recorded(GFX_LIST, from_heap(SIGNATURE_DRAW))]);
        let events = gfx.run(|rt, ctx| unsafe { native::indirect_draw_indexed_item(rt, ctx, item_ptr, 0x80) });
        assert_eq!(events, [pre_bind(0), recorded(GFX_LIST, from_item(SIGNATURE_DRAW_INDEXED))]);
        let events = gfx.run(|rt, ctx| unsafe { native::indirect_draw_indexed_heap(rt, ctx, HEAP_BASE + 0x240) });
        assert_eq!(events, [pre_bind(0), recorded(GFX_LIST, from_heap(SIGNATURE_DRAW_INDEXED))]);
        assert_eq!(
            from_item(SIGNATURE_DRAW),
            RecordCmd::ExecuteIndirect { signature: SIGNATURE_DRAW, max_count: 1, arguments: 0x7000_2000, arguments_offset: 0x180, count_buffer: 0, count_offset: 0 }
        );
    }

    #[test]
    fn mesh_indirect_entries_record_execute_indirect_with_the_mesh_signature() {
        let item = indirect_item(0x0040, 0x100, 0x7000_2000);
        let item_ptr = item.as_ptr().cast::<u8>();
        let mut gfx = Fixture::gfx();

        let events = gfx.run(|rt, ctx| unsafe { native::indirect_mesh_item(rt, ctx, item_ptr, 0x80) });
        assert_eq!(events, [pre_bind(0), recorded(GFX_LIST, single_indirect(SIGNATURE_MESH, 0x7000_2000, 0x180))]);
        let events = gfx.run(|rt, ctx| unsafe { native::indirect_mesh_heap(rt, ctx, HEAP_BASE + 0x240) });
        assert_eq!(events, [pre_bind(0), recorded(GFX_LIST, single_indirect(SIGNATURE_MESH, HEAP_BUFFER, 0x240))]);

        gfx.set(ctx_field::PIPELINE, 0u64);
        assert_eq!(gfx.run(|rt, ctx| unsafe { native::indirect_mesh_item(rt, ctx, item_ptr, 0x80) }), [pre_bind(0)]);
        assert_eq!(gfx.run(|rt, ctx| unsafe { native::indirect_mesh_heap(rt, ctx, HEAP_BASE + 0x240) }), [pre_bind(0)]);
    }

    #[test]
    fn the_state_flush_records_the_input_assembler_half_and_hands_the_rest_to_the_title() {
        let buffer = [0u64, 0x0002_0000_0300, 0, 0, 0, 0, 0, 0x1_2345_6000];
        let mut gfx = Fixture::gfx();
        gfx.set(ctx_field::TOPOLOGY, TOPOLOGY_QUAD_LIST);
        gfx.set(ctx_field::STENCIL_REF, 0x7fu32);
        gfx.set(ctx_field::INDEX_BUFFER, buffer.as_ptr() as usize);
        gfx.set(ctx_field::VERTEX_SLOT_COUNT, 2u32);
        gfx.set(ctx_field::VERTEX_BUFFERS + 8, buffer.as_ptr() as usize);
        gfx.set(ctx_field::VERTEX_PACKED + 8, 0x40_0000_0018u64);
        let others = 0x4_0001;

        let events = gfx.run(|rt, ctx| unsafe { native::flush_gfx_state(rt, ctx, DIRTY_IA_STATE | others, flush_gfx_state) });
        assert_eq!(
            events,
            [
                recorded(GFX_LIST, RecordCmd::PrimitiveTopology { topology: TOPOLOGY_TRIANGLE_LIST }),
                recorded(GFX_LIST, RecordCmd::IndexBuffer { view: Some(IndexBufferView { location: 0x1_2345_6000, size: 0x600, format: FORMAT_R16_UINT }) }),
                recorded(
                    GFX_LIST,
                    RecordCmd::VertexBuffers { start_slot: 0, views: vec![VertexBufferView { location: 0x1_2345_6040, size: 0x5c0, stride: 0x18 }] }
                ),
                recorded(GFX_LIST, RecordCmd::StencilRef { value: 0x7f }),
                Event::FlushGfxState(others),
            ]
        );
        assert_eq!(gfx.get::<u8>(ctx_field::TOPOLOGY_APPLIED), TOPOLOGY_QUAD_LIST);
        assert_eq!(gfx.get::<u32>(ctx_field::STENCIL_REF_APPLIED), 0x7f);

        let events = gfx.run(|rt, ctx| unsafe { native::flush_gfx_state(rt, ctx, others, flush_gfx_state) });
        assert_eq!(events, [Event::FlushGfxState(others)]);

        gfx.set(ContextClass::Gfx.command_list(), 0usize);
        let events = gfx.run(|rt, ctx| unsafe { native::flush_gfx_state(rt, ctx, DIRTY_STENCIL_REF, flush_gfx_state) });
        assert_eq!(
            events,
            [Event::EnsureGfxList(0x12780), recorded(NEW_LIST, RecordCmd::StencilRef { value: 0x7f }), Event::FlushGfxState(0)]
        );
    }

    struct Layout(Vec<u64>);

    impl Layout {
        fn new() -> Self {
            let mut layout = Self(vec![0; 0x130 / 8]);
            layout.set(layout_field::GFX_TABLE_INDICES, [ROOT_INDEX_UNUSED; ROOT_TABLES]);
            layout.set(layout_field::COMPUTE_TABLE_INDICES, [ROOT_INDEX_UNUSED; ROOT_TABLES]);
            layout
        }

        fn at(&self) -> usize {
            self.0.as_ptr() as usize
        }

        fn set<T>(&mut self, offset: usize, value: T) {
            unsafe { store(self.0.as_mut_ptr().cast(), offset, value) }
        }
    }

    fn table(stage: RootStage, index: u32, base: u64) -> RecordCmd {
        RecordCmd::RootDescriptorTable { stage, index, base }
    }

    #[test]
    fn the_root_args_flush_rebuilds_dirty_tables_then_binds_views_and_constants() {
        use RootStage::Graphics;

        let three_descriptors = [0u64, 3];
        let no_descriptors = [0u64, 0];
        let mut layout = Layout::new();
        layout.set(layout_field::GFX_TABLE_INDICES, [4u8, ROOT_INDEX_UNUSED, 6, 7]);
        layout.set(layout_field::GFX_TABLE_LAYOUTS, [three_descriptors.as_ptr() as usize, 0, no_descriptors.as_ptr() as usize, three_descriptors.as_ptr() as usize]);
        layout.set(layout_field::GFX_CONSTANTS_INDEX, [14u8, 3]);
        layout.set(layout_field::GFX_SRV_INDEX, [9u8, 2]);
        layout.set(layout_field::GFX_UAV_INDEX, [12u8, 1]);
        let mut gfx = Fixture::gfx();
        gfx.set(ctx_field::GFX_PIPELINE_LAYOUT, layout.at());
        gfx.set(ctx_field::GFX_CACHED_TABLES, [0x1111u64, 0x2222, 0, 0x4444]);
        gfx.set(ctx_field::PERSISTENT_TABLES + 8 * 3, 0x5_0000u64);
        gfx.set(ctx_field::GFX_ROOT_SRVS, [0x3_0000_1000u64, 0x3_0000_2000]);
        gfx.set(ctx_field::GFX_ROOT_UAVS, 0x3_0000_3000u64);
        gfx.set(ctx_field::GFX_ROOT_CONSTANTS, [7u32, 8, 9]);
        let fresh = TABLE_SPACE + 3 + TABLE_GPU_OFFSET;

        let events = gfx.run(|rt, ctx| unsafe { native::flush_gfx_root_args(rt, ctx, 0x9 | DIRTY_ROOT_ARGS) });
        assert_eq!(
            events,
            [
                Event::AllocTable { class: ContextClass::Gfx, buffer: 0x12780, descriptors: 3 },
                Event::FillTable { class: ContextClass::Gfx, buffer: 0x12780, layout: three_descriptors.as_ptr() as usize, space: TABLE_SPACE + 3 },
                recorded(GFX_LIST, table(Graphics, 4, fresh)),
                recorded(GFX_LIST, table(Graphics, 7, 0x5_0000)),
                recorded(GFX_LIST, RecordCmd::RootView { stage: Graphics, kind: RootViewKind::Srv, index: 9, address: 0x3_0000_1000 }),
                recorded(GFX_LIST, RecordCmd::RootView { stage: Graphics, kind: RootViewKind::Srv, index: 10, address: 0x3_0000_2000 }),
                recorded(GFX_LIST, RecordCmd::RootView { stage: Graphics, kind: RootViewKind::Uav, index: 12, address: 0x3_0000_3000 }),
                recorded(GFX_LIST, RecordCmd::RootConstants { stage: Graphics, index: 14, values: vec![7, 8, 9], dest_offset: 0 }),
            ]
        );
        assert_eq!(gfx.get::<[u64; 4]>(ctx_field::GFX_CACHED_TABLES), [fresh, 0x2222, 0, 0x5_0000]);

        let events = gfx.run(|rt, ctx| unsafe { native::flush_gfx_root_args(rt, ctx, DIRTY_GFX_TABLES_REBIND) });
        assert_eq!(events, [recorded(GFX_LIST, table(Graphics, 4, fresh)), recorded(GFX_LIST, table(Graphics, 7, 0x5_0000))]);
        assert_eq!(gfx.run(|rt, ctx| unsafe { native::flush_gfx_root_args(rt, ctx, 0) }), Vec::<Event>::new());

        gfx.set(ContextClass::Gfx.command_list(), 0usize);
        let events = gfx.run(|rt, ctx| unsafe { native::flush_gfx_root_args(rt, ctx, DIRTY_ROOT_UAVS) });
        assert_eq!(
            events,
            [
                Event::EnsureGfxList(0x12780),
                recorded(NEW_LIST, RecordCmd::RootView { stage: Graphics, kind: RootViewKind::Uav, index: 12, address: 0x3_0000_3000 })
            ]
        );
    }

    fn compute_layout(pipeline: &[u64; 6], table_layout: &[u64; 2]) -> Layout {
        let mut layout = Layout::new();
        layout.set(layout_field::COMPUTE_PIPELINE, pipeline.as_ptr() as usize);
        layout.set(layout_field::COMPUTE_SIGNATURE, 0xb0b0u64);
        layout.set(layout_field::COMPUTE_TABLE_INDICES, [2u8, ROOT_INDEX_UNUSED, ROOT_INDEX_UNUSED, ROOT_INDEX_UNUSED]);
        layout.set(layout_field::COMPUTE_TABLE_LAYOUTS, table_layout.as_ptr() as usize);
        layout.set(layout_field::COMPUTE_CONSTANTS_INDEX, [8u8, 2]);
        layout.set(layout_field::COMPUTE_SRV_INDEX, [5u8, 1]);
        layout.set(layout_field::COMPUTE_UAV_INDEX, [6u8, 0]);
        layout
    }

    fn pipeline_words(list: &[u64]) -> [u64; 4] {
        unsafe { load(list.as_ptr() as *mut u8, list_field::PIPELINE_WORDS) }
    }

    #[test]
    fn the_compute_state_flush_on_a_gfx_list_binds_pipeline_signature_and_root_arguments() {
        use RootStage::Compute;

        let pipeline = [0u64, 0, 0xa1a1, 0xa2a2, 0xa3a3, 0xa4a4];
        let table_layout = [0u64, 2];
        let mut layout = compute_layout(&pipeline, &table_layout);
        let mut list = vec![0u64; 0x570 / 8];
        let list_at = list.as_mut_ptr() as usize;
        let mut gfx = Fixture::gfx();
        gfx.set(ContextClass::Gfx.command_list(), list_at);
        gfx.set(ctx_field::COMPUTE_LAYOUT, layout.at());
        gfx.set(ctx_field::DIRTY_HI, 1u64);
        gfx.set(ctx_field::STATE_APPLIED_HEAD, u64::MAX);
        gfx.set(ctx_field::COMPUTE_ROOT_SRVS, 0x3_0000_5000u64);
        gfx.set(ctx_field::COMPUTE_ROOT_CONSTANTS, [1u32, 2]);
        let fresh = TABLE_SPACE + 2 + TABLE_GPU_OFFSET;

        let events = gfx.run(|rt, ctx| unsafe { native::flush_compute_state_gfx_list(rt, ctx) });
        assert_eq!(
            events,
            [
                recorded(list_at, RecordCmd::PipelineState { pipeline: pipeline.as_ptr() as u64 }),
                recorded(list_at, RecordCmd::ComputeRootSignature { signature: 0xb0b0 }),
                pre_bind(0),
                Event::AllocTable { class: ContextClass::Gfx, buffer: 0x12780, descriptors: 2 },
                Event::FillTable { class: ContextClass::Gfx, buffer: 0x12780, layout: table_layout.as_ptr() as usize, space: TABLE_SPACE + 2 },
                recorded(list_at, table(Compute, 2, fresh)),
                recorded(list_at, RecordCmd::RootView { stage: Compute, kind: RootViewKind::Srv, index: 5, address: 0x3_0000_5000 }),
                recorded(list_at, RecordCmd::RootConstants { stage: Compute, index: 8, values: vec![1, 2], dest_offset: 0 }),
            ]
        );
        assert_eq!(pipeline_words(&list), [0xa1a1, 0xa2a2, 0xa3a3, 0xa4a4]);
        assert_eq!(gfx.get::<usize>(ctx_field::PIPELINE), pipeline.as_ptr() as usize);
        assert_eq!(gfx.get::<u64>(ctx_field::COMPUTE_SIGNATURE), 0xb0b0);
        assert_eq!(gfx.get::<u64>(ctx_field::STATE_APPLIED_HEAD), 0);
        assert_eq!(gfx.get::<u64>(ctx_field::DIRTY_LO), DIRTY_MASK_LO);
        assert_eq!(gfx.get::<u64>(ctx_field::DIRTY_HI), 0);
        assert_eq!(gfx.get::<u64>(ctx_field::CACHED_STATE), fresh);

        assert_eq!(gfx.run(|rt, ctx| unsafe { native::flush_compute_state_gfx_list(rt, ctx) }), [pre_bind(0)]);

        gfx.set(ctx_field::PIPELINE, PIPELINE);
        gfx.set(ctx_field::DIRTY_HI, DIRTY_COMPUTE_TABLES_REBIND);
        layout.set(layout_field::GFX_CONSTANTS_COUNT, 2u8);
        let events = gfx.run(|rt, ctx| unsafe { native::flush_compute_state_gfx_list(rt, ctx) });
        assert_eq!(events, [pre_bind(0), recorded(list_at, table(Compute, 2, fresh))]);
        assert_eq!(gfx.get::<u64>(ctx_field::PIPELINE), PIPELINE);

        layout.set(layout_field::COMPUTE_TABLE_INDICES, u32::MAX);
        gfx.set(ctx_field::DIRTY_HI, DIRTY_COMPUTE_TABLES_REBIND);
        assert_eq!(gfx.run(|rt, ctx| unsafe { native::flush_compute_state_gfx_list(rt, ctx) }), [pre_bind(0)]);
    }

    #[test]
    fn the_compute_state_flush_on_a_compute_list_uses_the_compute_context_layout() {
        use RootStage::Compute;

        let pipeline = [0u64, 0, 0xc1c1, 0xc2c2, 0xc3c3, 0xc4c4];
        let table_layout = [0u64, 2];
        let mut layout = compute_layout(&pipeline, &table_layout);
        layout.set(layout_field::GFX_CONSTANTS_COUNT, 2u8);
        let mut list = vec![0u64; 0x570 / 8];
        let list_at = list.as_mut_ptr() as usize;
        let shifted = |gfx_offset: usize| gfx_offset - COMPUTE_CONTEXT_SHIFT;
        let mut compute = Fixture::compute();
        compute.set(ContextClass::Compute.command_list(), list_at);
        compute.set(ctx_field::COMPUTE_LAYOUT, layout.at());
        compute.set(shifted(ctx_field::COMPUTE_SIGNATURE), 0xb0b0u64);
        compute.set(shifted(ctx_field::GFX_CACHED_TABLES), 0x6666u64);
        compute.set(ctx_field::PENDING_DIRTY, DIRTY_COMPUTE_TABLES_REBIND | DIRTY_ROOT_CONSTANTS);
        compute.set(shifted(ctx_field::COMPUTE_ROOT_CONSTANTS), [3u32, 4]);

        let events = compute.run(|rt, ctx| unsafe { native::flush_compute_state_compute_list(rt, ctx) });
        assert_eq!(
            events,
            [
                recorded(list_at, RecordCmd::PipelineState { pipeline: pipeline.as_ptr() as u64 }),
                Event::ComputePreDispatch(0x12300),
                recorded(list_at, table(Compute, 2, 0x6666)),
                recorded(list_at, RecordCmd::RootConstants { stage: Compute, index: 8, values: vec![3, 4], dest_offset: 0 }),
            ]
        );
        assert_eq!(pipeline_words(&list), [0xc1c1, 0xc2c2, 0xc3c3, 0xc4c4]);
        assert_eq!(compute.get::<usize>(shifted(ctx_field::PIPELINE)), pipeline.as_ptr() as usize);
        assert_eq!(compute.get::<u64>(ctx_field::PENDING_DIRTY), 0);

        compute.set(shifted(ctx_field::GFX_CACHED_TABLES), 0u64);
        compute.set(shifted(ctx_field::PERSISTENT_TABLES), 0x7777u64);
        let events = compute.run(|rt, ctx| unsafe { native::flush_compute_state_compute_list(rt, ctx) });
        assert_eq!(events, [Event::ComputePreDispatch(0x12300), recorded(list_at, table(Compute, 2, 0x7777))]);
        assert_eq!(compute.get::<u64>(shifted(ctx_field::GFX_CACHED_TABLES)), 0x7777);

        compute.set(shifted(ctx_field::GFX_CACHED_TABLES), 0u64);
        compute.set(shifted(ctx_field::PERSISTENT_TABLES), 0u64);
        let events = compute.run(|rt, ctx| unsafe { native::flush_compute_state_compute_list(rt, ctx) });
        let fresh = TABLE_SPACE + 2 + TABLE_GPU_OFFSET;
        assert_eq!(
            events,
            [
                Event::ComputePreDispatch(0x12300),
                Event::AllocTable { class: ContextClass::Compute, buffer: 0x12300, descriptors: 2 },
                Event::FillTable { class: ContextClass::Compute, buffer: 0x12300, layout: table_layout.as_ptr() as usize, space: TABLE_SPACE + 2 },
                recorded(list_at, table(Compute, 2, fresh)),
            ]
        );
    }

    #[test]
    fn cached_state_entries_rebind_the_cached_resource() {
        let object = [0u64, 0, 0, 0, 0x7000_3000];
        let object_at = object.as_ptr() as usize;
        let mut gfx = Fixture::gfx();
        gfx.set(ctx_field::CACHED_STATE, [u64::MAX; 4]);
        gfx.set(ctx_field::CACHED_RESOURCE, object_at);
        let events = gfx.run(|rt, ctx| unsafe { native::reapply_cached_state(rt, ctx) });
        assert_eq!(events, [recorded(GFX_LIST, RecordCmd::ShadingRateImage { resource: 0x7000_3000 }), Event::CachedStateTail(0x12780)]);
        assert_eq!(gfx.get::<[u64; 4]>(ctx_field::CACHED_STATE), [0; 4]);
        assert_eq!(gfx.get::<u8>(ctx_field::CACHED_SLOT), 0xff);

        gfx.set(ContextClass::Gfx.command_list(), 0usize);
        assert_eq!(gfx.run(|rt, ctx| unsafe { native::reapply_cached_state(rt, ctx) }), [Event::CachedStateTail(0x12780)]);
        assert_eq!(gfx.run(|rt, ctx| unsafe { native::set_cached_resource(rt, ctx, object_at) }), Vec::<Event>::new());

        let other = [0u64, 0, 0, 0, 0x7000_4000];
        let events = gfx.run(|rt, ctx| unsafe { native::set_cached_resource(rt, ctx, other.as_ptr() as usize) });
        assert_eq!(events, [Event::EnsureGfxList(0x12780), recorded(NEW_LIST, RecordCmd::ShadingRateImage { resource: 0x7000_4000 })]);
        assert_eq!(gfx.get::<usize>(ctx_field::CACHED_RESOURCE), other.as_ptr() as usize);
        let events = gfx.run(|rt, ctx| unsafe { native::set_cached_resource(rt, ctx, 0) });
        assert_eq!(events, [recorded(NEW_LIST, RecordCmd::ShadingRateImage { resource: 0 })]);
    }

    #[test]
    fn compute_entries_use_the_compute_layout_only() {
        let item = indirect_item(0x2000, 0x100, 0x7000_2000);
        let item_ptr = item.as_ptr().cast::<u8>();
        let mut compute = Fixture::compute();
        compute.set(ContextClass::Gfx.command_list(), GFX_LIST);
        compute.set(ctx_field::PENDING_DIRTY, 4u64);
        let block = |fixture: &mut Fixture| fixture.get::<[u8; COMPUTE_CONTEXT_SHIFT]>(GFX_ONLY_BLOCK_START);
        let before = block(&mut compute);

        let events = compute.run(|rt, ctx| unsafe { native::dispatch_compute_list(rt, ctx, 8, 4, 1) });
        assert_eq!(events, [Event::FlushComputeOnComputeList, recorded(COMPUTE_LIST, RecordCmd::Dispatch { x: 8, y: 4, z: 1 })]);
        let events = compute.run(|rt, ctx| unsafe { native::indirect_dispatch_compute_heap(rt, ctx, HEAP_BASE + 0x240) });
        let from_heap = single_indirect(SIGNATURE_DISPATCH_COMPUTE_LIST, HEAP_BUFFER, 0x240);
        assert_eq!(events, [Event::FlushComputeOnComputeList, recorded(COMPUTE_LIST, from_heap)]);
        let events = compute.run(|rt, ctx| unsafe { native::indirect_dispatch_compute_item(rt, ctx, item_ptr, 0x80) });
        let from_item = single_indirect(SIGNATURE_DISPATCH_COMPUTE_LIST, 0x7000_2000, 0x180);
        assert_eq!(events, [Event::ComputePreDispatch(0x12300), Event::FlushComputeOnComputeList, recorded(COMPUTE_LIST, from_item)]);
        assert_eq!(block(&mut compute), before);
        assert_eq!(compute.get::<u64>(ctx_field::PENDING_DIRTY), 4);

        compute.set(ctx_field::PENDING_DIRTY, 0u64);
        compute.set(ContextClass::Compute.command_list(), 0usize);
        let events = compute.run(|rt, ctx| unsafe { native::dispatch_compute_list(rt, ctx, 2, 2, 2) });
        assert_eq!(events, [Event::EnsureComputeList(0x12300), recorded(NEW_LIST, RecordCmd::Dispatch { x: 2, y: 2, z: 2 })]);
    }

    fn samples() -> Vec<RecordCmd> {
        vec![
            RecordCmd::PrimitiveTopology { topology: 4 },
            RecordCmd::StencilRef { value: 0x7f },
            RecordCmd::IndexBuffer { view: Some(IndexBufferView { location: 0x1_2345_6000, size: 0x600, format: FORMAT_R16_UINT }) },
            RecordCmd::VertexBuffers {
                start_slot: 0,
                views: vec![
                    VertexBufferView { location: 0x2_0000_1000, size: 0x900, stride: 24 },
                    VertexBufferView { location: 0x2_0000_4040, size: 0x3c0, stride: 12 },
                ],
            },
            RecordCmd::DrawInstanced { vertex_count: 36, instance_count: 2, start_vertex: 5, start_instance: 0 },
            RecordCmd::DrawIndexedInstanced { index_count: 96, instance_count: 3, start_index: 12, base_vertex: -4, start_instance: 0 },
            RecordCmd::Dispatch { x: 8, y: 4, z: 1 },
            RecordCmd::DispatchMesh { x: 17, y: 1, z: 1 },
            RecordCmd::ExecuteIndirect {
                signature: 0x7000_1000,
                max_count: 1,
                arguments: 0x7000_2000,
                arguments_offset: 0x180,
                count_buffer: 0,
                count_offset: 0,
            },
            RecordCmd::ShadingRateImage { resource: 0x7000_3000 },
            RecordCmd::RootDescriptorTable { stage: RootStage::Graphics, index: 2, base: 0x1_8000_0040 },
            RecordCmd::RootConstants { stage: RootStage::Compute, index: 5, values: vec![1, 2, 3], dest_offset: 0 },
            RecordCmd::RootView { stage: RootStage::Graphics, kind: RootViewKind::Srv, index: 1, address: 0x3_0000_2000 },
            RecordCmd::RootView { stage: RootStage::Compute, kind: RootViewKind::Uav, index: 6, address: 0x3_0000_4000 },
            RecordCmd::PipelineState { pipeline: 0x7000_5000 },
            RecordCmd::ComputeRootSignature { signature: 0x7000_6000 },
        ]
    }

    fn xbox_slot_calls() -> (SparseMemory, Vec<SlotCall>) {
        let mut mem = SparseMemory::default();
        mem.put_u64(0x9000, 0x1_2345_6000);
        mem.put_u32(0x9008, 0x600);
        mem.put_u32(0x900c, 0x39);
        mem.put_u64(0x9100, 0x2_0000_1000);
        mem.put_u32(0x9108, 0x900);
        mem.put_u32(0x910c, 24);
        mem.put_u64(0x9110, 0x2_0000_4040);
        mem.put_u32(0x9118, 0x3c0);
        mem.put_u32(0x911c, 12);
        mem.put_u32(0x9200, 1);
        mem.put_u32(0x9204, 2);
        mem.put_u32(0x9208, 3);
        let call = |slot, args: &[u64]| {
            let mut padded = [0u64; 6];
            padded[..args.len()].copy_from_slice(args);
            SlotCall { slot, args: padded }
        };
        let calls = vec![
            call(0xa0, &[4]),
            call(0xc0, &[0x7f]),
            call(0x178, &[0x9000]),
            call(0x180, &[0, 2, 0x9100]),
            call(0x60, &[36, 2, 5, 0]),
            call(0x68, &[96, 3, 12, 0xffff_fffc, 0]),
            call(0x70, &[8, 4, 1]),
            call(0x408, &[17, 1, 1]),
            call(0x1e8, &[0x7000_1000, 1, 0x7000_2000, 0x180, 0, 0]),
            call(0x3f8, &[0x7000_3000]),
            call(0x120, &[2, 0x1_8000_0040]),
            call(0x138, &[5, 3, 0x9200, 0]),
            call(0x160, &[1, 0x3_0000_2000]),
            call(0x168, &[6, 0x3_0000_4000]),
            call(0xc8, &[0x7000_5000]),
            call(0x108, &[0x7000_6000]),
        ];
        (mem, calls)
    }

    fn xbox_slot_cmds() -> Vec<RecordCmd> {
        let (mem, calls) = xbox_slot_calls();
        calls.iter().map(|call| RecordCmd::from_slot_call(call, &mem).expect("slot")).collect()
    }

    #[rustfmt::skip]
    const XBOX_STREAM: [u32; 39] = [
        0xc000_b600, 4,
        0xc000_b800, 0x7f,
        0x4001_b739, 0x2345_6000, 0x1,
        0x4003_c600, 0x0000_1000, 0x0018_0002, 0x0000_4040, 0x000c_0002,
        0x4003_c300, 2, 36, 5, 0,
        0x4004_c200, 3, 12, 96, 0xffff_fffc, 0,
        0x4002_c400, 8, 4, 1,
        0x4000_9200, 0x8000_0040,
        0x4002_a500, 1, 2, 3,
        0x4001_9100, 0x0000_2000, 0x3,
        0x4001_a600, 0x0000_4000, 0x3,
    ];
    const XBOX_HEADER_DWORDS: [usize; 11] = [0, 2, 4, 7, 12, 17, 23, 27, 29, 33, 36];

    fn xbox_stream() -> Vec<u32> {
        XBOX_STREAM.to_vec()
    }

    fn root_headers() -> RootHeaders {
        let table = |base: u32, view: usize| (0..8).map(|index| base + 0x100 * index as u32 + if index == view { 0x1_0000 } else { 0 }).collect();
        RootHeaders { graphics: table(0x4000_9000, 1), compute: table(0x4000_a000, 6) }
    }

    fn wires(stream: &[u32]) -> Result<Vec<Wire>, ParityError> {
        let bytes: Vec<u8> = stream.iter().flat_map(|dword| dword.to_le_bytes()).collect();
        parse_packets(&bytes)?.iter().map(|packet| Wire::from_packet(packet, &root_headers())).collect()
    }

    #[test]
    fn replay_reaches_every_bridge_entry_with_the_command_fields() {
        EVENTS.take();
        let list = GFX_LIST as *mut c_void;
        for cmd in samples() {
            unsafe { cmd.replay(&RECORDING_BRIDGE, list) };
        }
        unsafe { RecordCmd::IndexBuffer { view: None }.replay(&RECORDING_BRIDGE, list) };
        let expected: Vec<Event> =
            samples().into_iter().chain([RecordCmd::IndexBuffer { view: None }]).map(|cmd| recorded(GFX_LIST, cmd)).collect();
        assert_eq!(EVENTS.take(), expected);
    }

    #[test]
    fn native_commands_match_the_original_slot_calls() {
        assert_eq!(xbox_slot_cmds(), samples());
        assert_eq!(check_slot_parity(&samples(), &xbox_slot_cmds()), Ok(()));
        let (mem, _) = xbox_slot_calls();
        let unbound = SlotCall { slot: list_slot::INDEX_BUFFER, args: [0; 6] };
        assert_eq!(RecordCmd::from_slot_call(&unbound, &mem), Ok(RecordCmd::IndexBuffer { view: None }));
        let compute_table = SlotCall { slot: list_slot::COMPUTE_ROOT_TABLE, args: [3, 0x40, 0, 0, 0, 0] };
        assert_eq!(
            RecordCmd::from_slot_call(&compute_table, &mem),
            Ok(RecordCmd::RootDescriptorTable { stage: RootStage::Compute, index: 3, base: 0x40 })
        );
        let unknown = SlotCall { slot: 0x48, args: [0; 6] };
        assert_eq!(RecordCmd::from_slot_call(&unknown, &mem), Err(ParityError::UnknownSlot { slot: 0x48 }));
    }

    #[test]
    fn native_commands_match_the_original_packets() {
        let xbox = wires(&xbox_stream()).expect("stream");
        assert_eq!(xbox.len(), 11);
        assert_eq!(packet_parity(&samples(), &xbox), Ok(()));
        let headers: Vec<usize> = {
            let stream = xbox_stream();
            let mut at = 0;
            let mut found = Vec::new();
            while at < stream.len() {
                found.push(at);
                at += 1 + packet::payload_dwords(stream[at]);
            }
            found
        };
        assert_eq!(headers, XBOX_HEADER_DWORDS);

        let alternates = wires(&[0x4002_e804, 8, 4, 1, 0x4004_e700, 3, 12, 96, 0xffff_fffc, 0, 0x4003_e600, 2, 36, 5, 0]).expect("alternates");
        assert_eq!(
            alternates,
            [
                Wire::Dispatch { x: 8, y: 4, z: 1 },
                Wire::DrawIndexedInstanced { index_count: 96, instance_count: 3, start_index: 12, base_vertex: -4, start_instance: 0 },
                Wire::DrawInstanced { vertex_count: 36, instance_count: 2, start_vertex: 5, start_instance: 0 },
            ]
        );
    }

    fn flushed_topology(wanted: u8) -> RecordCmd {
        let mut mem = ia_memory();
        mem.put_u8(CTX + ctx_field::TOPOLOGY, wanted);
        let mut cmds = decode_ia_state(&mem, CTX, 0);
        assert_eq!(cmds.len(), 1);
        cmds.remove(0)
    }

    fn assert_topology_replays_d3d_and_matches_packet(d3d: u32, vgt: u32) {
        let cmd = flushed_topology(d3d as u8);
        assert_eq!(cmd, RecordCmd::PrimitiveTopology { topology: d3d });

        EVENTS.take();
        unsafe { cmd.replay(&RECORDING_BRIDGE, GFX_LIST as *mut c_void) };
        assert_eq!(EVENTS.take(), [recorded(GFX_LIST, RecordCmd::PrimitiveTopology { topology: d3d })]);

        assert_eq!(cmd.wire(&topology_image(), IMAGE), Some(Wire::PrimitiveTopology { topology: vgt }));
        let native = [cmd];
        assert_eq!(packet_parity(&native, &wires(&[0xc000_b600, vgt]).expect("stream")), Ok(()));
        let drifts = packet_parity(&native, &wires(&[0xc000_b600, d3d]).expect("stream")).expect_err("the packet never carries the d3d value");
        assert_eq!(drifts, [Drift { command: 0, field: "topology", element: 0, native: vgt as u64, xbox: d3d as u64 }]);

        let (mem, _) = xbox_slot_calls();
        let slot_call = SlotCall { slot: list_slot::PRIMITIVE_TOPOLOGY, args: [d3d as u64, 0, 0, 0, 0, 0] };
        let xbox_slot = [RecordCmd::from_slot_call(&slot_call, &mem).expect("slot")];
        assert_eq!(check_slot_parity(&native, &xbox_slot), Ok(()));
    }

    #[test]
    fn triangle_strip_replays_d3d_5_and_matches_packet_topology_6() {
        assert_topology_replays_d3d_and_matches_packet(5, 6);
    }

    #[test]
    fn patch_lists_replay_their_d3d_control_point_count_and_match_packet_topology_9() {
        assert_topology_replays_d3d_and_matches_packet(33, 9);
        for control_points in 2..=32 {
            assert_topology_replays_d3d_and_matches_packet(32 + control_points, 9);
        }
    }

    #[test]
    fn slot_parity_catches_the_control_point_drift_a_packet_cannot_carry() {
        let native = [RecordCmd::PrimitiveTopology { topology: 34 }];
        assert_eq!(packet_parity(&native, &wires(&[0xc000_b600, 9]).expect("stream")), Ok(()));
        let drifts = check_slot_parity(&native, &[RecordCmd::PrimitiveTopology { topology: 33 }]).expect_err("control point drift");
        assert_eq!(drifts, [Drift { command: 0, field: "topology", element: 0, native: 34, xbox: 33 }]);
    }

    fn slot_mutants(cmd: &RecordCmd) -> Vec<(&'static str, u32, RecordCmd)> {
        use RecordCmd::*;
        let other_stage = |stage: &RootStage| if *stage == RootStage::Graphics { RootStage::Compute } else { RootStage::Graphics };
        match cmd.clone() {
            PrimitiveTopology { topology } => vec![("topology", 0, PrimitiveTopology { topology: topology ^ 1 })],
            StencilRef { value } => vec![("value", 0, StencilRef { value: value ^ 1 })],
            IndexBuffer { view: None } => vec![],
            IndexBuffer { view: Some(view) } => vec![
                ("location", 0, IndexBuffer { view: Some(IndexBufferView { location: view.location ^ 1, ..view }) }),
                ("size", 0, IndexBuffer { view: Some(IndexBufferView { size: view.size ^ 1, ..view }) }),
                ("format", 0, IndexBuffer { view: Some(IndexBufferView { format: FORMAT_R32_UINT, ..view }) }),
            ],
            VertexBuffers { start_slot, views } => {
                let with = |element: usize, view: VertexBufferView| {
                    let mut views = views.clone();
                    views[element] = view;
                    VertexBuffers { start_slot, views }
                };
                let mut mutants = vec![("start_slot", 0, VertexBuffers { start_slot: start_slot ^ 1, views: views.clone() })];
                for (element, view) in views.iter().enumerate() {
                    mutants.push(("location", element as u32, with(element, VertexBufferView { location: view.location ^ 1, ..*view })));
                    mutants.push(("size", element as u32, with(element, VertexBufferView { size: view.size ^ 1, ..*view })));
                    mutants.push(("stride", element as u32, with(element, VertexBufferView { stride: view.stride ^ 1, ..*view })));
                }
                mutants
            }
            DrawInstanced { vertex_count, instance_count, start_vertex, start_instance } => vec![
                ("vertex_count", 0, DrawInstanced { vertex_count: vertex_count ^ 1, instance_count, start_vertex, start_instance }),
                ("instance_count", 0, DrawInstanced { vertex_count, instance_count: instance_count ^ 1, start_vertex, start_instance }),
                ("start_vertex", 0, DrawInstanced { vertex_count, instance_count, start_vertex: start_vertex ^ 1, start_instance }),
                ("start_instance", 0, DrawInstanced { vertex_count, instance_count, start_vertex, start_instance: start_instance ^ 1 }),
            ],
            DrawIndexedInstanced { index_count, instance_count, start_index, base_vertex, start_instance } => vec![
                ("index_count", 0, DrawIndexedInstanced { index_count: index_count ^ 1, instance_count, start_index, base_vertex, start_instance }),
                ("instance_count", 0, DrawIndexedInstanced { index_count, instance_count: instance_count ^ 1, start_index, base_vertex, start_instance }),
                ("start_index", 0, DrawIndexedInstanced { index_count, instance_count, start_index: start_index ^ 1, base_vertex, start_instance }),
                ("base_vertex", 0, DrawIndexedInstanced { index_count, instance_count, start_index, base_vertex: base_vertex ^ 1, start_instance }),
                ("start_instance", 0, DrawIndexedInstanced { index_count, instance_count, start_index, base_vertex, start_instance: start_instance ^ 1 }),
            ],
            Dispatch { x, y, z } => {
                vec![("x", 0, Dispatch { x: x ^ 1, y, z }), ("y", 0, Dispatch { x, y: y ^ 1, z }), ("z", 0, Dispatch { x, y, z: z ^ 1 })]
            }
            DispatchMesh { x, y, z } => vec![
                ("x", 0, DispatchMesh { x: x ^ 1, y, z }),
                ("y", 0, DispatchMesh { x, y: y ^ 1, z }),
                ("z", 0, DispatchMesh { x, y, z: z ^ 1 }),
            ],
            ExecuteIndirect { signature, max_count, arguments, arguments_offset, count_buffer, count_offset } => vec![
                ("signature", 0, ExecuteIndirect { signature: signature ^ 1, max_count, arguments, arguments_offset, count_buffer, count_offset }),
                ("max_count", 0, ExecuteIndirect { signature, max_count: max_count ^ 1, arguments, arguments_offset, count_buffer, count_offset }),
                ("arguments", 0, ExecuteIndirect { signature, max_count, arguments: arguments ^ 1, arguments_offset, count_buffer, count_offset }),
                ("arguments_offset", 0, ExecuteIndirect { signature, max_count, arguments, arguments_offset: arguments_offset ^ 1, count_buffer, count_offset }),
                ("count_buffer", 0, ExecuteIndirect { signature, max_count, arguments, arguments_offset, count_buffer: count_buffer ^ 1, count_offset }),
                ("count_offset", 0, ExecuteIndirect { signature, max_count, arguments, arguments_offset, count_buffer, count_offset: count_offset ^ 1 }),
            ],
            ShadingRateImage { resource } => vec![("resource", 0, ShadingRateImage { resource: resource ^ 1 })],
            PipelineState { pipeline } => vec![("pipeline", 0, PipelineState { pipeline: pipeline ^ 1 })],
            ComputeRootSignature { signature } => vec![("signature", 0, ComputeRootSignature { signature: signature ^ 1 })],
            RootDescriptorTable { stage, index, base } => vec![
                ("stage", 0, RootDescriptorTable { stage: other_stage(&stage), index, base }),
                ("index", 0, RootDescriptorTable { stage, index: index ^ 1, base }),
                ("base", 0, RootDescriptorTable { stage, index, base: base ^ 1 << 40 }),
            ],
            RootConstants { stage, index, values, dest_offset } => {
                let mut mutants = vec![
                    ("stage", 0, RootConstants { stage: other_stage(&stage), index, values: values.clone(), dest_offset }),
                    ("index", 0, RootConstants { stage, index: index ^ 1, values: values.clone(), dest_offset }),
                    ("dest_offset", 0, RootConstants { stage, index, values: values.clone(), dest_offset: dest_offset ^ 1 }),
                ];
                for element in 0..values.len() {
                    let mut drifted = values.clone();
                    drifted[element] ^= 1;
                    mutants.push(("value", element as u32, RootConstants { stage, index, values: drifted, dest_offset }));
                }
                mutants
            }
            RootView { stage, kind, index, address } => {
                let other_kind = if kind == RootViewKind::Srv { RootViewKind::Uav } else { RootViewKind::Srv };
                vec![
                    ("stage", 0, RootView { stage: other_stage(&stage), kind, index, address }),
                    ("kind", 0, RootView { stage, kind: other_kind, index, address }),
                    ("index", 0, RootView { stage, kind, index: index ^ 1, address }),
                    ("address", 0, RootView { stage, kind, index, address: address ^ 1 }),
                ]
            }
        }
    }

    #[test]
    fn a_single_field_drift_is_caught_against_the_slot_calls() {
        let xbox = xbox_slot_cmds();
        let native = samples();
        let mut mutated = 0;
        for (command, cmd) in native.iter().enumerate() {
            let mutants = slot_mutants(cmd);
            let bound = usize::from(matches!(cmd, RecordCmd::IndexBuffer { .. }));
            assert_eq!(mutants.len() + bound, cmd.fields().1.len(), "{cmd:?}");
            for (field, element, mutant) in mutants {
                let mut drifted = native.clone();
                drifted[command] = mutant;
                let drifts = check_slot_parity(&drifted, &xbox).expect_err("drift must be caught");
                assert_eq!(drifts.len(), 1, "{field} of {cmd:?}");
                assert_eq!((drifts[0].command, drifts[0].field, drifts[0].element), (command, field, element), "{cmd:?}");
                assert_ne!(drifts[0].native, drifts[0].xbox);
                mutated += 1;
            }
        }
        assert_eq!(mutated, 53);
        let unbound = [RecordCmd::IndexBuffer { view: None }];
        let drifts = check_slot_parity(&unbound, &xbox[2..3]).expect_err("unbinding must be caught");
        assert_eq!((drifts[0].field, drifts[0].native, drifts[0].xbox), ("field_count", 1, 4));
    }

    #[test]
    fn every_drifted_packet_dword_is_caught() {
        let native = samples();
        let stream = xbox_stream();
        let mut flipped = 0;
        for at in (0..stream.len()).filter(|at| !XBOX_HEADER_DWORDS.contains(at)) {
            let mut drifted = stream.clone();
            drifted[at] ^= 1;
            let drifts = packet_parity(&native, &wires(&drifted).expect("stream")).expect_err("drift must be caught");
            assert_eq!(drifts.len(), 1, "dword {at}");
            assert_ne!(drifts[0].native, drifts[0].xbox, "dword {at}");
            flipped += 1;
        }
        assert_eq!(flipped, 28);

        let mut format = stream.clone();
        format[4] = 0x4001_b72a;
        let drifts = packet_parity(&native, &wires(&format).expect("stream")).expect_err("format drift");
        assert_eq!(drifts, [Drift { command: 2, field: "format", element: 0, native: 0x39, xbox: 0x2a }]);

        let mut stride = stream.clone();
        stride[11] ^= 1 << 16;
        let drifts = packet_parity(&native, &wires(&stride).expect("stream")).expect_err("stride drift");
        assert_eq!(drifts, [Drift { command: 3, field: "stride", element: 1, native: 12, xbox: 13 }]);

        let mut root_index = stream.clone();
        root_index[27] = 0x4000_9300;
        let drifts = packet_parity(&native, &wires(&root_index).expect("stream")).expect_err("root index drift");
        assert_eq!(drifts, [Drift { command: 7, field: "index", element: 0, native: 2, xbox: 3 }]);
    }

    #[test]
    fn packets_carry_no_view_sizes_or_high_table_bits_but_slot_calls_do() {
        let xbox_packets = wires(&xbox_stream()).expect("stream");
        let xbox_slots = xbox_slot_cmds();
        let mut native = samples();
        native[2] = RecordCmd::IndexBuffer { view: Some(IndexBufferView { location: 0x1_2345_6000, size: 0x602, format: FORMAT_R16_UINT }) };
        native[10] = RecordCmd::RootDescriptorTable { stage: RootStage::Graphics, index: 2, base: 0x9_8000_0040 };
        assert_eq!(packet_parity(&native, &xbox_packets), Ok(()));
        let drifts = check_slot_parity(&native, &xbox_slots).expect_err("slot calls carry both");
        assert_eq!(
            drifts,
            [
                Drift { command: 2, field: "size", element: 0, native: 0x602, xbox: 0x600 },
                Drift { command: 10, field: "base", element: 0, native: 0x9_8000_0040, xbox: 0x1_8000_0040 },
            ]
        );
    }

    #[test]
    fn missing_extra_and_reordered_commands_are_drift() {
        let xbox = xbox_slot_cmds();
        let mut native = samples();
        native.pop();
        let drifts = check_slot_parity(&native, &xbox).expect_err("missing command");
        assert_eq!(drifts, [Drift { command: 15, field: "command_count", element: 0, native: 15, xbox: 16 }]);

        let mut native = samples();
        native.swap(6, 7);
        let drifts = check_slot_parity(&native, &xbox).expect_err("reordered commands");
        assert_eq!(drifts.iter().map(|drift| (drift.command, drift.field)).collect::<Vec<_>>(), [(6, "kind"), (7, "kind")]);

        let mut native = samples();
        native.push(RecordCmd::Dispatch { x: 1, y: 1, z: 1 });
        assert!(packet_parity(&native, &wires(&xbox_stream()).expect("stream")).is_err());
    }

    #[test]
    fn malformed_streams_are_errors_not_matches() {
        assert_eq!(parse_packets(&[0x00, 0xc4, 0x02, 0x40, 1, 0, 0, 0]), Err(ParityError::TruncatedStream { offset: 0 }));
        assert_eq!(parse_packets(&[0x00, 0xc4]), Err(ParityError::TruncatedStream { offset: 0 }));
        assert_eq!(wires(&[0x4000_7700, 1]), Err(ParityError::UnknownOpcode { header: 0x4000_7700 }));
        assert_eq!(wires(&[0x4000_c400, 8]), Err(ParityError::PayloadLength { header: 0x4000_c400, dwords: 1 }));
        let twins = RootHeaders { graphics: vec![0x4000_9000], compute: vec![0x4000_9000] };
        assert_eq!(twins.resolve(0x4002_9000), Err(ParityError::AmbiguousRootHeader { header: 0x4002_9000 }));
        assert_eq!(root_headers().resolve(0x4002_a500), Ok((RootStage::Compute, 5)));
    }

    #[test]
    fn root_headers_are_read_from_both_list_tables() {
        let mut mem = SparseMemory::default();
        for index in 0..4 {
            mem.put_u32(0x7000 + 0x144 + 4 * index, 0x4000_9000 + index as u32);
            mem.put_u32(0x7000 + 0x344 + 4 * index, 0x4000_a000 + index as u32);
        }
        let headers = RootHeaders::read(&mem, 0x7000, 4);
        assert_eq!(headers.graphics, [0x4000_9000, 0x4000_9001, 0x4000_9002, 0x4000_9003]);
        assert_eq!(headers.compute, [0x4000_a000, 0x4000_a001, 0x4000_a002, 0x4000_a003]);
    }

    #[cfg(windows)]
    fn title_image() -> Vec<u8> {
        let end = baked_targets().map(|baked| baked.rva + PROLOGUE_LEN).max().unwrap();
        let mut image = vec![0_u8; end];
        for baked in baked_targets() {
            image[baked.rva..baked.rva + PROLOGUE_LEN].copy_from_slice(&baked.prologue);
        }
        image
    }

    #[cfg(windows)]
    #[test]
    fn apply_touches_the_image_only_in_native_mode_with_a_bridge_and_matching_entries() {
        use SgaRecordMode::{Check, Native, Off};

        const OWNED_ENTRY: usize = 0x5_6a20;
        const TITLE_ENTRY: usize = 0x3_3cc0;
        const WRAPPED_ENTRY: usize = title_rva::FLUSH_GFX_STATE;
        let pristine = title_image();
        let mut image = pristine.clone();
        let (base, size) = (image.as_mut_ptr() as usize, image.len());
        let run = |mode, bridge| unsafe { apply(mode, base, size, bridge) };
        let bridge = Some(RECORDING_BRIDGE);

        assert_eq!(run(Off, bridge), Report { mode: Off, ..Report::default() });
        assert_eq!(run(Check, bridge), Report { mode: Check, verified: 30, refused: 22, ..Report::default() });
        assert_eq!(run(Native, None), Report { mode: Native, verified: 30, ..Report::default() });
        assert!(image == pristine);

        image[TITLE_ENTRY] ^= 0xff;
        assert_eq!(
            run(Check, None),
            Report { mode: Check, verified: 29, mismatched: 1, refused: 22, ..Report::default() }
        );
        image[TITLE_ENTRY] ^= 0xff;
        image[OWNED_ENTRY] ^= 0xff;
        assert_eq!(
            run(Native, bridge),
            Report { mode: Native, verified: 29, mismatched: 1, ..Report::default() }
        );
        image[OWNED_ENTRY] ^= 0xff;
        assert!(image == pristine);

        assert_eq!(
            run(Native, bridge),
            Report { mode: Native, verified: 30, mismatched: 0, installed: 21, refused: 1 }
        );
        let mut expected = pristine.clone();
        let mut detoured = 0;
        for target in STEP2_TARGETS.iter().filter(|target| target.owner == Owner::SgaRecord && target.baked.rva != WRAPPED_ENTRY) {
            let at = target.baked.rva;
            assert_eq!(image[at], 0xe9);
            let rel = i32::from_le_bytes(image[at + 1..at + 5].try_into().unwrap());
            let stub = (base + at + 5).wrapping_add_signed(rel as isize);
            let live_stub = unsafe { std::slice::from_raw_parts(stub as *const u8, 14) };
            assert_eq!(live_stub, crate::tail_jump_stub(native_entry(at).unwrap()));
            expected[at..at + 5].copy_from_slice(&image[at..at + 5]);
            detoured += 1;
        }
        assert_eq!(detoured, 21);
        assert!(image == expected);

        assert_eq!(
            run(Native, bridge),
            Report { mode: Native, verified: 9, mismatched: 21, ..Report::default() }
        );
        assert!(image == expected);
    }
}
