//! Step 3 native `sga` layer: clean-room replacements for the title's command-list close and
//! reset, its whole-resource copy and its barrier flushes, handing D3D12-shaped calls to a host
//! bridge instead of the list's function table. Opt-in through `LARP_SGA_STEP3=off|check|native`,
//! default `off`; `check` runs every entry as the title wrote it and compares each call live.

use std::ffi::c_void;
use std::sync::OnceLock;

use super::sga_record::{Baked, ContextClass, Memory, Named, PROLOGUE_LEN, ParityError, SlotCall, elements, scalars};

/// How the Step 3 layer is engaged; anything but `check` or `native` means `Off`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SgaStep3Mode {
    #[default]
    Off,
    Check,
    Native,
}

impl SgaStep3Mode {
    pub const ENV: &'static str = "LARP_SGA_STEP3";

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

/// Offsets into a list's function table of the D3D12 methods this layer replaces.
pub mod list_slot {
    pub const CLOSE: usize = 0x48;
    pub const COPY_RESOURCE_X: usize = 0x2b0;
    pub const RESET_X: usize = 0x458;
    pub const BARRIER_GROUPS: usize = 0x490;
}

/// Fields of a context's command buffer, the same in the graphics and the compute layout.
pub mod buffer_field {
    pub const TRANSIENT_PAGE: usize = 0x18;
    pub const COMMAND_LIST: usize = 0x48;
    pub const POOL_TAIL: usize = 0x58;
    pub const POOL_PREVIOUS: usize = 0x60;
    pub const PENDING_HEAD: usize = 0x68;
    pub const PENDING_TAIL: usize = 0x70;
    pub const BARRIER_GROUPS: usize = 0xa0;
    pub const BARRIER_GROUP_COUNT: usize = 0x1b1a0;
    pub const BARRIER_STATE_LEN: usize = 0x18;
    pub const BARRIER_GROUP_CAPACITY: usize = (BARRIER_GROUP_COUNT - BARRIER_GROUPS) / 16;
}

/// Fields of a pooled command-list entry; the pool tail points at an entry's `LINK`.
pub mod pool_entry {
    pub const FAILED: usize = 0x0;
    pub const FENCE: usize = 0x20;
    pub const LINK: usize = 0x70;
}

/// Where the object handed to the whole-resource copy keeps its D3D12 resource.
pub mod copied_object {
    pub const STORAGE: usize = 0x8;
    pub const RESOURCE: usize = 0x20;
}

/// The title entries this layer replaces and the helpers its bodies still call.
pub mod title_rva {
    pub const CLOSE_GFX_LIST: usize = 0x7270;
    pub const CLOSE_COMPUTE_LIST: usize = 0x10_e0b0;
    pub const RESET_LIST: usize = 0x247_4cc0;
    pub const COPY_WHOLE_RESOURCE: usize = 0x248_c230;
    pub const FLUSH_GFX_BARRIERS: usize = 0x3_20e0;
    pub const FLUSH_COMPUTE_BARRIERS: usize = 0x4da_61b0;
    pub const ENSURE_GFX_LIST: usize = 0x18_8430;
    pub const ENSURE_COMPUTE_LIST: usize = 0x247_4a90;
    pub const CHECK_HRESULT: usize = 0x4e9_b660;
    pub const RELEASE_TRANSIENT_PAGE: usize = 0x4da_9f50;
}

pub const E_OUTOFMEMORY: i32 = 0x8007_000e_u32 as i32;
pub const COPY_WHOLE_RESOURCE_FLAGS: u32 = 0x10;
pub const FENCE_NEVER: u64 = u64::MAX;

/// `D3D12_BARRIER_GROUP`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BarrierGroup {
    pub kind: u32,
    pub count: u32,
    pub barriers: u64,
}

/// One Step 3 command, shaped like the D3D12 call the host recorder makes for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Step3Cmd {
    Close,
    ResetX { allocator: u64, pipeline: u64, flags: u32 },
    CopyResourceX { dst: u64, src: u64, flags: u32 },
    BarrierGroups { groups: Vec<BarrierGroup> },
}

impl Step3Cmd {
    pub fn from_slot_call(call: &SlotCall, mem: &dyn Memory) -> Result<Self, ParityError> {
        let [a, b, c, ..] = call.args;
        Ok(match call.slot {
            list_slot::CLOSE => Self::Close,
            list_slot::RESET_X => Self::ResetX { allocator: a, pipeline: b, flags: c as u32 },
            list_slot::COPY_RESOURCE_X => Self::CopyResourceX { dst: a, src: b, flags: c as u32 },
            list_slot::BARRIER_GROUPS => Self::BarrierGroups { groups: read_barrier_groups(mem, b as usize, a as u32) },
            slot => return Err(ParityError::UnknownSlot { slot }),
        })
    }

    pub(crate) fn fields(&self) -> Named {
        match self {
            Self::Close => ("Close", scalars([])),
            Self::ResetX { allocator, pipeline, flags } => {
                ("ResetX", scalars([("allocator", *allocator), ("pipeline", *pipeline), ("flags", *flags as u64)]))
            }
            Self::CopyResourceX { dst, src, flags } => {
                ("CopyResourceX", scalars([("dst", *dst), ("src", *src), ("flags", *flags as u64)]))
            }
            Self::BarrierGroups { groups } => {
                let mut fields = scalars([("count", groups.len() as u64)]);
                fields.extend(elements(groups, |group| {
                    vec![("kind", group.kind as u64), ("barrier_count", group.count as u64), ("barriers", group.barriers)]
                }));
                ("BarrierGroups", fields)
            }
        }
    }
}

fn read_barrier_groups(mem: &dyn Memory, groups: usize, count: u32) -> Vec<BarrierGroup> {
    (0..(count as usize).min(buffer_field::BARRIER_GROUP_CAPACITY))
        .map(|index| {
            let at = groups + 16 * index;
            BarrierGroup { kind: mem.u32(at), count: mem.u32(at + 4), barriers: mem.u64(at + 8) }
        })
        .collect()
}

/// The barrier groups a command buffer has queued, as its flush hands them to the list.
pub fn decode_barrier_groups(mem: &dyn Memory, buffer: usize) -> Step3Cmd {
    let count = mem.u32(buffer + buffer_field::BARRIER_GROUP_COUNT);
    Step3Cmd::BarrierGroups { groups: read_barrier_groups(mem, buffer + buffer_field::BARRIER_GROUPS, count) }
}

/// The whole-resource copy the title records for `object`: the resource onto itself.
pub fn decode_whole_resource_copy(mem: &dyn Memory, object: usize) -> Step3Cmd {
    let storage = mem.u64(object + copied_object::STORAGE) as usize;
    let resource = mem.u64(storage + copied_object::RESOURCE);
    Step3Cmd::CopyResourceX { dst: resource, src: resource, flags: COPY_WHOLE_RESOURCE_FLAGS }
}

/// The host recorder's Step 3 entry points; `apps/larp` fills it from `larp_gpu::sga_bridge`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Step3Bridge {
    pub close: unsafe extern "system" fn(*mut c_void) -> i32,
    pub reset_x: unsafe extern "system" fn(*mut c_void, u64, u64, u32) -> i32,
    pub copy_resource_x: unsafe extern "system" fn(*mut c_void, u64, u64, u32),
    pub barrier_groups: unsafe extern "system" fn(*mut c_void, u32, *const BarrierGroup),
}

pub type BufferFn = unsafe extern "win64" fn(*mut u8);
pub type HresultFn = unsafe extern "win64" fn(i32);
pub type ReleasePageFn = unsafe extern "win64" fn(*mut u8, u64);

/// The title functions the native bodies still call, and the breakpoint the title raises.
#[derive(Clone, Copy)]
pub struct Step3Title {
    pub ensure_gfx_list: BufferFn,
    pub ensure_compute_list: BufferFn,
    pub check_hresult: HresultFn,
    pub release_transient_page: ReleasePageFn,
    pub trap: fn(),
}

impl Step3Title {
    /// # Safety
    /// `base` must be the mapped image of the title build the Step 3 targets were cut from.
    pub unsafe fn from_image(base: usize) -> Self {
        let buffer_fn = |rva: usize| unsafe { std::mem::transmute::<usize, BufferFn>(base + rva) };
        Self {
            ensure_gfx_list: buffer_fn(title_rva::ENSURE_GFX_LIST),
            ensure_compute_list: buffer_fn(title_rva::ENSURE_COMPUTE_LIST),
            check_hresult: unsafe { std::mem::transmute::<usize, HresultFn>(base + title_rva::CHECK_HRESULT) },
            release_transient_page: unsafe {
                std::mem::transmute::<usize, ReleasePageFn>(base + title_rva::RELEASE_TRANSIENT_PAGE)
            },
            trap: breakpoint,
        }
    }
}

pub(crate) fn breakpoint() {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::asm!("int3")
    }
}

#[derive(Clone, Copy)]
pub struct Step3Runtime {
    pub title: Step3Title,
    pub bridge: Step3Bridge,
}

static RUNTIME: OnceLock<Step3Runtime> = OnceLock::new();

pub(crate) unsafe fn load<T: Copy>(base: *mut u8, offset: usize) -> T {
    unsafe { base.add(offset).cast::<T>().read_unaligned() }
}

pub(crate) unsafe fn store<T>(base: *mut u8, offset: usize, value: T) {
    unsafe { base.add(offset).cast::<T>().write_unaligned(value) }
}

unsafe fn command_list(rt: &Step3Runtime, buffer: *mut u8, class: ContextClass) -> *mut u8 {
    unsafe {
        let list: *mut u8 = load(buffer, buffer_field::COMMAND_LIST);
        if !list.is_null() {
            return list;
        }
        match class {
            ContextClass::Gfx => (rt.title.ensure_gfx_list)(buffer),
            ContextClass::Compute => (rt.title.ensure_compute_list)(buffer),
        }
        load(buffer, buffer_field::COMMAND_LIST)
    }
}

/// The native bodies, one per replaced title entry, on the command buffer or context it is handed.
pub mod native {
    use super::*;

    pub unsafe fn flush_barriers(rt: &Step3Runtime, buffer: *mut u8, class: ContextClass) {
        unsafe {
            let list = command_list(rt, buffer, class);
            let count: u32 = load(buffer, buffer_field::BARRIER_GROUP_COUNT);
            (rt.bridge.barrier_groups)(list.cast(), count, buffer.add(buffer_field::BARRIER_GROUPS).cast());
            buffer.add(buffer_field::BARRIER_GROUP_COUNT).write_bytes(0, buffer_field::BARRIER_STATE_LEN);
        }
    }

    unsafe fn flush_queued_barriers(rt: &Step3Runtime, buffer: *mut u8, class: ContextClass) {
        unsafe {
            if load::<u32>(buffer, buffer_field::BARRIER_GROUP_COUNT) != 0 {
                flush_barriers(rt, buffer, class);
            }
        }
    }

    unsafe fn splice_pending_entries(buffer: *mut u8) {
        unsafe {
            let mut node: *mut u8 = load(buffer, buffer_field::PENDING_HEAD);
            while !node.is_null() {
                let tail: *mut u8 = load(buffer, buffer_field::POOL_TAIL);
                store(buffer, buffer_field::POOL_PREVIOUS, tail);
                store(tail, 0, node);
                store(buffer, buffer_field::POOL_TAIL, node.add(pool_entry::LINK));
                node = load(node, pool_entry::LINK);
            }
            store(buffer, buffer_field::PENDING_HEAD, 0usize);
            store(buffer, buffer_field::PENDING_TAIL, buffer.add(buffer_field::PENDING_HEAD));
        }
    }

    pub unsafe fn close(rt: &Step3Runtime, buffer: *mut u8, class: ContextClass) {
        unsafe {
            flush_queued_barriers(rt, buffer, class);
            let list: *mut u8 = load(buffer, buffer_field::COMMAND_LIST);
            if list.is_null() {
                return;
            }
            let entry = load::<*mut u8>(buffer, buffer_field::POOL_TAIL).sub(pool_entry::LINK);
            let hr = (rt.bridge.close)(list.cast());
            if hr < 0 {
                if hr == E_OUTOFMEMORY {
                    (rt.title.trap)();
                } else {
                    (rt.title.check_hresult)(hr);
                }
                store(entry, pool_entry::FAILED, 1u8);
                store(entry, pool_entry::FENCE, FENCE_NEVER);
            }
            store(buffer, buffer_field::COMMAND_LIST, 0usize);
            splice_pending_entries(buffer);
            let page: u64 = load(buffer, buffer_field::TRANSIENT_PAGE);
            if page != 0 {
                (rt.title.release_transient_page)(buffer.sub(class.command_buffer()), page);
                store(buffer, buffer_field::TRANSIENT_PAGE, 0u64);
            }
        }
    }

    pub unsafe fn reset_list(rt: &Step3Runtime, list: *mut u8, allocator: u64) {
        unsafe {
            let hr = (rt.bridge.reset_x)(list.cast(), allocator, 0, 0);
            (rt.title.check_hresult)(hr);
            if hr < 0 {
                (rt.title.trap)();
            }
        }
    }

    pub unsafe fn copy_whole_resource(rt: &Step3Runtime, ctx: *mut u8, object: *const u8) {
        unsafe {
            let buffer = ctx.add(ContextClass::Gfx.command_buffer());
            let list = command_list(rt, buffer, ContextClass::Gfx);
            let storage: *mut u8 = load(object.cast_mut(), copied_object::STORAGE);
            let resource: u64 = load(storage, copied_object::RESOURCE);
            flush_queued_barriers(rt, buffer, ContextClass::Gfx);
            (rt.bridge.copy_resource_x)(list.cast(), resource, resource, COPY_WHOLE_RESOURCE_FLAGS);
        }
    }
}

/// The `extern "win64"` entries the detours jump to, named after the native body each runs.
pub mod entry {
    use super::{ContextClass, RUNTIME, native};

    pub extern "win64" fn close_gfx_list(buffer: *mut u8) {
        if let Some(rt) = RUNTIME.get() {
            unsafe { native::close(rt, buffer, ContextClass::Gfx) }
        }
    }

    pub extern "win64" fn close_compute_list(buffer: *mut u8) {
        if let Some(rt) = RUNTIME.get() {
            unsafe { native::close(rt, buffer, ContextClass::Compute) }
        }
    }

    pub extern "win64" fn reset_list(list: *mut u8, allocator: u64) {
        if let Some(rt) = RUNTIME.get() {
            unsafe { native::reset_list(rt, list, allocator) }
        }
    }

    pub extern "win64" fn copy_whole_resource(ctx: *mut u8, object: *const u8) {
        if let Some(rt) = RUNTIME.get() {
            unsafe { native::copy_whole_resource(rt, ctx, object) }
        }
    }

    pub extern "win64" fn flush_gfx_barriers(buffer: *mut u8) {
        if let Some(rt) = RUNTIME.get() {
            unsafe { native::flush_barriers(rt, buffer, ContextClass::Gfx) }
        }
    }

    pub extern "win64" fn flush_compute_barriers(buffer: *mut u8) {
        if let Some(rt) = RUNTIME.get() {
            unsafe { native::flush_barriers(rt, buffer, ContextClass::Compute) }
        }
    }
}

const fn nibble(digit: u8) -> u8 {
    match digit {
        b'0'..=b'9' => digit - b'0',
        b'a'..=b'f' => digit - b'a' + 10,
        _ => panic!("prologue hex"),
    }
}

pub(crate) const fn prologue(hex: &str) -> [u8; PROLOGUE_LEN] {
    let text = hex.as_bytes();
    assert!(text.len() == 2 * PROLOGUE_LEN);
    let mut bytes = [0u8; PROLOGUE_LEN];
    let mut at = 0;
    while at < PROLOGUE_LEN {
        bytes[at] = nibble(text[2 * at]) << 4 | nibble(text[2 * at + 1]);
        at += 1;
    }
    bytes
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step3Kind {
    Close,
    Reset,
    Copy,
    BarrierFlush,
}

/// One Step 3 entry this layer replaces: its baked detour, the context layout it runs on and what it records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step3Target {
    pub baked: Baked,
    pub class: ContextClass,
    pub kind: Step3Kind,
    pub slot: usize,
}

pub static NATIVE_TARGETS: [Step3Target; 6] = [
    Step3Target {
        baked: Baked {
            rva: title_rva::CLOSE_GFX_LIST,
            export: "nvi_sga_close_gfx_list_7270",
            prologue: prologue("5657534883ec204889cee891cde204488b5e484885db0f84"),
        },
        class: ContextClass::Gfx,
        kind: Step3Kind::Close,
        slot: list_slot::CLOSE,
    },
    Step3Target {
        baked: Baked {
            rva: title_rva::CLOSE_COMPUTE_LIST,
            export: "nvi_sga_close_cmp_list_10e0b0",
            prologue: prologue("5657534883ec204889cee8d180c904488b5e484885db0f84"),
        },
        class: ContextClass::Compute,
        kind: Step3Kind::Close,
        slot: list_slot::CLOSE,
    },
    Step3Target {
        baked: Baked {
            rva: title_rva::RESET_LIST,
            export: "nvi_sga_reset_list_2474cc0",
            prologue: prologue("564883ec20488b014531c04531c9ff905804000089c189c6"),
        },
        class: ContextClass::Gfx,
        kind: Step3Kind::Reset,
        slot: list_slot::RESET_X,
    },
    Step3Target {
        baked: Baked {
            rva: title_rva::COPY_WHOLE_RESOURCE,
            export: "nvi_sga_copy_whole_resource_248c230",
            prologue: prologue("41565657534883ec28488b99c82701004889d7488db18027"),
        },
        class: ContextClass::Gfx,
        kind: Step3Kind::Copy,
        slot: list_slot::COPY_RESOURCE_X,
    },
    Step3Target {
        baked: Baked {
            rva: title_rva::FLUSH_GFX_BARRIERS,
            export: "nvi_sga_flush_gfx_barriers_320e0",
            prologue: prologue("564883ec204889ce488b49484885c9750c4889f1e8376315"),
        },
        class: ContextClass::Gfx,
        kind: Step3Kind::BarrierFlush,
        slot: list_slot::BARRIER_GROUPS,
    },
    Step3Target {
        baked: Baked {
            rva: title_rva::FLUSH_COMPUTE_BARRIERS,
            export: "nvi_sga_flush_cmp_barriers_4da61b0",
            prologue: prologue("564883ec204889ce488b49484885c974338b96a0b1010048"),
        },
        class: ContextClass::Compute,
        kind: Step3Kind::BarrierFlush,
        slot: list_slot::BARRIER_GROUPS,
    },
];

/// A cluster entry that is specified from the retail image but left to the title, and why.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Deferred {
    pub rva: usize,
    pub name: &'static str,
    pub size: usize,
    pub prologue: [u8; PROLOGUE_LEN],
    pub d3d12: &'static str,
    pub why: &'static str,
}

pub static DEFERRED: [Deferred; 14] = [
    Deferred {
        rva: 0x4f_4210,
        name: "copy_texture_regions",
        size: 2372,
        prologue: prologue("4157415641554154565755534881ec88010000c5f97fbc24"),
        d3d12: "CopyTextureRegionX (0x2a8), CopyBufferRegion (0x78), CopyResourceX (0x2b0)",
        why: "walks the title's texture layout to build each region; the region decode is not specified yet",
    },
    Deferred {
        rva: 0x247_8440,
        name: "kick_command_lists",
        size: 4674,
        prologue: prologue("4157415641554154565755534881ec28020000c5f97fbc24"),
        d3d12: "Close (0x48), ResourceBarrier (0xd0), the pipeline syncs (0x418, 0x420) and a wait (0x248)",
        why: "mixes list, queue and device objects in one body; the object behind each indirect call is not resolved yet",
    },
    Deferred {
        rva: 0x4e3_4020,
        name: "gfx_barrier_guard",
        size: 14,
        prologue: prologue("83b9a0b10100000f85b3e01ffbc3cccc4883ec28488d5424"),
        d3d12: "none, tail-jumps to the graphics barrier flush when groups are queued",
        why: "fourteen bytes ending in a tail jump; the native bodies inline it and the flush it reaches is native",
    },
    Deferred {
        rva: 0x4da_61a0,
        name: "compute_barrier_guard",
        size: 14,
        prologue: prologue("83b9a0b10100000f8503000000c3cccc564883ec204889ce"),
        d3d12: "none, falls into the compute barrier flush when groups are queued",
        why: "fourteen bytes ending in a tail jump; the native bodies inline it and the flush it reaches is native",
    },
    Deferred {
        rva: 0x247_4c50,
        name: "reuse_ring_list",
        size: 75,
        prologue: prologue("41565657534883ec28448b7120488b41084889cf4883c118"),
        d3d12: "ResetX, through the list reset entry",
        why: "ring bookkeeping around a reset that is already native",
    },
    Deferred {
        rva: 0x247_4ca0,
        name: "list_pool_guard",
        size: 18,
        prologue: prologue("80ba95220100000f8573010000e93e000000cccccccccccc"),
        d3d12: "none, branches between two pool paths",
        why: "eighteen bytes of two tail jumps, nothing to record",
    },
    Deferred {
        rva: 0x247_4be0,
        name: "pop_free_list",
        size: 112,
        prologue: prologue("5657534883ec204c8b49104531c049ba00000000ffffffff"),
        d3d12: "ResetX, through the list reset entry",
        why: "lock-free pool pop around a reset that is already native",
    },
    Deferred {
        rva: 0x18_8430,
        name: "ensure_gfx_list",
        size: 333,
        prologue: prologue("41565657534883ec284c8b71084889cf488db180d8feff4d"),
        d3d12: "ResetX through the two pool entries, then the cached-state reapply of Step 2",
        why: "called by the native bodies; what is left in it is the title's pool bookkeeping",
    },
    Deferred {
        rva: 0x247_4a90,
        name: "ensure_compute_list",
        size: 333,
        prologue: prologue("41565657534883ec284c8b71084889cf488db100ddfeff4d"),
        d3d12: "ResetX through the two pool entries, then the compute state tail",
        why: "called by the native bodies; what is left in it is the title's pool bookkeeping",
    },
    Deferred {
        rva: 0x4e4_ca80,
        name: "cached_state_tail",
        size: 122,
        prologue: prologue("564883ec30488b41484885c0743e80b915fbffff03743548"),
        d3d12: "SetDescriptorHeaps (0x100) with the two global heaps",
        why: "ends in a call to 0x4e4cb00, which is outside the cut and not specified yet",
    },
    Deferred {
        rva: 0x4e8_9d80,
        name: "compute_state_tail",
        size: 118,
        prologue: prologue("564883ec30488b41484885c0752ec5f857c0c5fc118100fa"),
        d3d12: "SetDescriptorHeaps (0x100) with the two global heaps",
        why: "ends in a call to 0x4e4cc00, which is outside the cut and not specified yet",
    },
    Deferred {
        rva: 0x248_c1b0,
        name: "set_cached_slot",
        size: 120,
        prologue: prologue("56574883ec383991307a0400746389d04889cf89d189d681"),
        d3d12: "list slot 0x400, the shading-rate group setter by position, with a two-dword block",
        why: "the method behind slot 0x400 is named by position only and its block is not specified yet",
    },
    Deferred {
        rva: 0x248_4aa0,
        name: "alloc_gfx_table",
        size: 45,
        prologue: prologue("564883ec204489c0448b05512516054889d64881c180d8fe"),
        d3d12: "none, reserves descriptors in the graphics table ring",
        why: "called by the Step 2 root flush; the ring belongs to the descriptor heap owner",
    },
    Deferred {
        rva: 0x248_ca60,
        name: "alloc_compute_table",
        size: 45,
        prologue: prologue("564883ec204489c0448b0591a515054889d64881c100ddfe"),
        d3d12: "none, reserves descriptors in the compute table ring",
        why: "called by the Step 2 root flush; the ring belongs to the descriptor heap owner",
    },
];

pub fn native_target(rva: usize) -> Option<&'static Step3Target> {
    NATIVE_TARGETS.iter().find(|target| target.baked.rva == rva)
}

pub fn is_native_rva(rva: usize) -> bool {
    native_target(rva).is_some()
}

pub fn native_entry(rva: usize) -> Option<usize> {
    let entry = match rva {
        title_rva::CLOSE_GFX_LIST => entry::close_gfx_list as *const (),
        title_rva::CLOSE_COMPUTE_LIST => entry::close_compute_list as *const (),
        title_rva::RESET_LIST => entry::reset_list as *const (),
        title_rva::COPY_WHOLE_RESOURCE => entry::copy_whole_resource as *const (),
        title_rva::FLUSH_GFX_BARRIERS => entry::flush_gfx_barriers as *const (),
        title_rva::FLUSH_COMPUTE_BARRIERS => entry::flush_compute_barriers as *const (),
        _ => return None,
    };
    Some(entry as usize)
}

/// What the title entry at `rva` records when called with `args`, read without changing anything.
pub(crate) fn forecast(mem: &dyn Memory, target: &Step3Target, args: [u64; 2]) -> Vec<Step3Cmd> {
    let [first, second] = args;
    match target.kind {
        Step3Kind::Close
            if mem.u64(first as usize + buffer_field::COMMAND_LIST) == 0
                && mem.u32(first as usize + buffer_field::BARRIER_GROUP_COUNT) == 0 =>
        {
            Vec::new()
        }
        Step3Kind::Close => vec![Step3Cmd::Close],
        Step3Kind::Reset => vec![Step3Cmd::ResetX { allocator: second, pipeline: 0, flags: 0 }],
        Step3Kind::Copy => vec![decode_whole_resource_copy(mem, second as usize)],
        Step3Kind::BarrierFlush => vec![decode_barrier_groups(mem, first as usize)],
    }
}

/// What `apply` did: prologues that matched or differed in the live image, and detours installed or refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Report {
    pub mode: SgaStep3Mode,
    pub verified: usize,
    pub mismatched: usize,
    pub deferred_verified: usize,
    pub deferred_mismatched: usize,
    pub installed: usize,
    pub refused: usize,
}

/// Applies the mode read from `LARP_SGA_STEP3`.
///
/// # Safety
/// The title image of `size` bytes must be mapped at `base` with no title thread running yet.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize, bridge: Option<Step3Bridge>) -> Report {
    unsafe { apply(SgaStep3Mode::from_env(), base, size, bridge) }
}

#[cfg(windows)]
pub(crate) unsafe fn init_baked_state(base: usize, bridge: Step3Bridge) -> Result<(), &'static str> {
    RUNTIME.set(Step3Runtime { title: unsafe { Step3Title::from_image(base) }, bridge })
        .map_err(|_| "step3 runtime already initialized")
}

/// `Off` touches nothing. `Check` verifies every prologue and wraps each of the six entries in the
/// live per-call comparison of `sga_live`, which always runs the title's own body. `Native` detours
/// the six entries onto the bridge, and refuses all of them when one is not the code it was cut from.
///
/// # Safety
/// The title image of `size` bytes must be mapped at `base` with no title thread running yet.
#[cfg(windows)]
pub unsafe fn apply(mode: SgaStep3Mode, base: usize, size: usize, bridge: Option<Step3Bridge>) -> Report {
    use super::{FunctionTarget, RecompStatus};

    let mut report = Report { mode, ..Report::default() };
    if mode == SgaStep3Mode::Off {
        return report;
    }
    let function = |name, offset, prologue: &'static [u8; PROLOGUE_LEN], replacement| FunctionTarget {
        name,
        offset,
        prologue: prologue.as_slice(),
        replacement,
    };
    for target in &NATIVE_TARGETS {
        let baked = &target.baked;
        match unsafe { super::verify_target(base, size, &function(baked.export, baked.rva, &baked.prologue, 0)) } {
            RecompStatus::Done => report.verified += 1,
            status => {
                report.mismatched += 1;
                tracing::warn!(rva = baked.rva, name = baked.export, ?status, "sga step 3: prologue differs");
            }
        }
    }
    for deferred in &DEFERRED {
        match unsafe { super::verify_target(base, size, &function(deferred.name, deferred.rva, &deferred.prologue, 0)) } {
            RecompStatus::Done => report.deferred_verified += 1,
            status => {
                report.deferred_mismatched += 1;
                tracing::warn!(rva = deferred.rva, name = deferred.name, ?status, "sga step 3: deferred prologue differs");
            }
        }
    }
    tracing::info!(
        ?mode,
        verified = report.verified,
        mismatched = report.mismatched,
        deferred_verified = report.deferred_verified,
        deferred_mismatched = report.deferred_mismatched,
        "sga step 3: prologues checked"
    );
    if mode.installs_checks() {
        let sites = super::sga_live::STEP3_SITES;
        report.installed = unsafe { super::sga_live::install(base, size, sites.clone()) };
        report.refused = sites.len() - report.installed;
        tracing::info!(installed = report.installed, refused = report.refused, "sga step 3: live per-call checks installed");
        return report;
    }
    if report.mismatched != 0 {
        tracing::warn!(mismatched = report.mismatched, "sga step 3: native refused, an entry is not the code the targets were cut from");
        return report;
    }
    let Some(bridge) = bridge else {
        tracing::warn!("sga step 3: native refused, no host bridge");
        return report;
    };
    let Some(mut pool) = super::DetourPool::new(base) else {
        tracing::warn!("sga step 3: native refused, no stub memory near the image");
        return report;
    };
    if unsafe { init_baked_state(base, bridge) }.is_err() {
        tracing::warn!("sga step 3: native refused, already applied");
        return report;
    }
    for target in &NATIVE_TARGETS {
        let baked = &target.baked;
        let Some(replacement) = native_entry(baked.rva) else {
            report.refused += 1;
            continue;
        };
        let function = function(baked.export, baked.rva, &baked.prologue, replacement);
        match unsafe { super::install_detour(base, size, &mut pool, &function) } {
            RecompStatus::Done => report.installed += 1,
            status => {
                report.refused += 1;
                tracing::warn!(rva = baked.rva, name = baked.export, ?status, "sga step 3: detour refused");
            }
        }
    }
    tracing::info!(installed = report.installed, refused = report.refused, "sga step 3: native entries installed");
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sga_record::{ProcessMemory, baked_targets};
    use std::cell::RefCell;
    use std::collections::BTreeSet;

    const MANIFEST: &str = include_str!("../testdata/sga_step1_step2_step3_detours.json");
    const LIST: usize = 0x5151_0000;
    const ENSURED_LIST: usize = 0x6161_0000;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Event {
        EnsureList { class: ContextClass, buffer: usize },
        CheckHresult(i32),
        ReleasePage { ctx: usize, page: u64 },
        Trap,
        Close { list: usize },
        ResetX { list: usize, allocator: u64, pipeline: u64, flags: u32 },
        CopyResourceX { list: usize, dst: u64, src: u64, flags: u32 },
        BarrierGroups { list: usize, groups_at: usize, groups: Vec<BarrierGroup> },
    }

    thread_local! {
        static EVENTS: RefCell<Vec<Event>> = const { RefCell::new(Vec::new()) };
        static BUFFER: RefCell<usize> = const { RefCell::new(0) };
        static CLOSE_RESULT: RefCell<i32> = const { RefCell::new(0) };
        static RESET_RESULT: RefCell<i32> = const { RefCell::new(0) };
    }

    fn push(event: Event) {
        EVENTS.with(|events| events.borrow_mut().push(event));
    }

    fn events() -> Vec<Event> {
        EVENTS.with(|events| std::mem::take(&mut *events.borrow_mut()))
    }

    fn in_buffer(address: usize) -> usize {
        address.wrapping_sub(BUFFER.with(|buffer| *buffer.borrow()))
    }

    unsafe fn ensure(class: ContextClass, buffer: *mut u8) {
        push(Event::EnsureList { class, buffer: in_buffer(buffer as usize) });
        unsafe { store(buffer, buffer_field::COMMAND_LIST, ENSURED_LIST) }
    }

    unsafe extern "win64" fn ensure_gfx_list(buffer: *mut u8) {
        unsafe { ensure(ContextClass::Gfx, buffer) }
    }

    unsafe extern "win64" fn ensure_compute_list(buffer: *mut u8) {
        unsafe { ensure(ContextClass::Compute, buffer) }
    }

    unsafe extern "win64" fn check_hresult(hr: i32) {
        push(Event::CheckHresult(hr));
    }

    unsafe extern "win64" fn release_transient_page(ctx: *mut u8, page: u64) {
        push(Event::ReleasePage { ctx: in_buffer(ctx as usize), page });
    }

    fn trap() {
        push(Event::Trap);
    }

    unsafe extern "system" fn on_close(list: *mut c_void) -> i32 {
        push(Event::Close { list: list as usize });
        CLOSE_RESULT.with(|result| *result.borrow())
    }

    unsafe extern "system" fn on_reset_x(list: *mut c_void, allocator: u64, pipeline: u64, flags: u32) -> i32 {
        push(Event::ResetX { list: list as usize, allocator, pipeline, flags });
        RESET_RESULT.with(|result| *result.borrow())
    }

    unsafe extern "system" fn on_copy_resource_x(list: *mut c_void, dst: u64, src: u64, flags: u32) {
        push(Event::CopyResourceX { list: list as usize, dst, src, flags });
    }

    unsafe extern "system" fn on_barrier_groups(list: *mut c_void, count: u32, groups: *const BarrierGroup) {
        let seen = unsafe { std::slice::from_raw_parts(groups, count as usize) }.to_vec();
        push(Event::BarrierGroups { list: list as usize, groups_at: in_buffer(groups as usize), groups: seen });
    }

    const RECORDING: Step3Runtime = Step3Runtime {
        title: Step3Title { ensure_gfx_list, ensure_compute_list, check_hresult, release_transient_page, trap },
        bridge: Step3Bridge {
            close: on_close,
            reset_x: on_reset_x,
            copy_resource_x: on_copy_resource_x,
            barrier_groups: on_barrier_groups,
        },
    };

    const BUFFER_LEN: usize = buffer_field::BARRIER_GROUP_COUNT + buffer_field::BARRIER_STATE_LEN + 8;
    const BEFORE_BUFFER: usize = 0x12780;

    struct Fixture {
        memory: Vec<u8>,
        class: ContextClass,
    }

    impl Fixture {
        fn new(class: ContextClass) -> Self {
            let mut fixture = Self { memory: vec![0u8; BEFORE_BUFFER + BUFFER_LEN], class };
            let buffer = fixture.buffer() as usize;
            BUFFER.with(|slot| *slot.borrow_mut() = buffer);
            CLOSE_RESULT.with(|result| *result.borrow_mut() = 0);
            RESET_RESULT.with(|result| *result.borrow_mut() = 0);
            events();
            fixture.set(buffer_field::COMMAND_LIST, LIST);
            fixture
        }

        fn ctx(&mut self) -> *mut u8 {
            unsafe { self.buffer().sub(self.class.command_buffer()) }
        }

        fn buffer(&mut self) -> *mut u8 {
            unsafe { self.memory.as_mut_ptr().add(BEFORE_BUFFER) }
        }

        fn set<T>(&mut self, offset: usize, value: T) {
            unsafe { store(self.buffer(), offset, value) }
        }

        fn get<T: Copy>(&mut self, offset: usize) -> T {
            unsafe { load(self.buffer(), offset) }
        }

        fn queue_barriers(&mut self, groups: &[BarrierGroup]) {
            for (index, group) in groups.iter().enumerate() {
                self.set(buffer_field::BARRIER_GROUPS + 16 * index, *group);
            }
            self.set(buffer_field::BARRIER_GROUP_COUNT, groups.len() as u32);
            self.set(buffer_field::BARRIER_GROUP_COUNT + 4, 0x7777_7777u32);
            self.set(buffer_field::BARRIER_GROUP_COUNT + 8, 0x8888_8888_8888_8888u64);
            self.set(buffer_field::BARRIER_GROUP_COUNT + 16, 0x9999_9999_9999_9999u64);
        }

        fn barrier_state(&mut self) -> [u64; 3] {
            [0, 8, 16].map(|offset| self.get(buffer_field::BARRIER_GROUP_COUNT + offset))
        }
    }

    const GROUPS: [BarrierGroup; 3] = [
        BarrierGroup { kind: 0, count: 2, barriers: 0x1_0000_1000 },
        BarrierGroup { kind: 1, count: 5, barriers: 0x1_0000_2000 },
        BarrierGroup { kind: 2, count: 1, barriers: 0x1_0000_3000 },
    ];

    fn queued(list: usize) -> Event {
        Event::BarrierGroups { list, groups_at: buffer_field::BARRIER_GROUPS, groups: GROUPS.to_vec() }
    }

    #[test]
    fn the_mode_defaults_to_off_and_only_native_installs_detours() {
        use SgaStep3Mode::{Check, Native, Off};

        assert_eq!(SgaStep3Mode::ENV, "LARP_SGA_STEP3");
        assert_eq!(SgaStep3Mode::default(), Off);
        for (text, mode) in [
            (None, Off),
            (Some(""), Off),
            (Some("off"), Off),
            (Some("1"), Off),
            (Some("on"), Off),
            (Some("check"), Check),
            (Some(" CHECK "), Check),
            (Some("native"), Native),
            (Some("Native"), Native),
            (Some("natively"), Off),
        ] {
            assert_eq!(SgaStep3Mode::parse(text), mode, "{text:?}");
        }
        assert_eq!([Off, Check, Native].map(SgaStep3Mode::installs_detours), [false, false, true]);
        assert_eq!([Off, Check, Native].map(SgaStep3Mode::installs_checks), [false, true, false]);
    }

    #[test]
    fn the_manifest_lists_every_step_1_2_and_3_detour_with_its_prologue_and_export() {
        let strings = |key: &str| -> Vec<&str> {
            let needle = format!("\"{key}\": \"");
            MANIFEST.match_indices(&needle).map(|(at, _)| MANIFEST[at + needle.len()..].split('"').next().unwrap()).collect()
        };
        let unhex = |text: &str| -> Vec<u8> {
            (0..text.len()).step_by(2).map(|at| u8::from_str_radix(&text[at..at + 2], 16).unwrap()).collect()
        };
        let rvas: Vec<usize> =
            strings("rva").into_iter().map(|text| usize::from_str_radix(text.trim_start_matches("0x"), 16).unwrap()).collect();
        let prologues: Vec<Vec<u8>> = strings("expected_prologue_hex").into_iter().map(unhex).collect();
        let exports = strings("hal_export_name");
        let manifest: Vec<(usize, &[u8], &str)> =
            rvas.iter().zip(&prologues).zip(&exports).map(|((rva, prologue), export)| (*rva, prologue.as_slice(), *export)).collect();
        let ours: Vec<(usize, &[u8], &str)> = baked_targets()
            .chain(NATIVE_TARGETS.iter().map(|target| &target.baked))
            .map(|baked| (baked.rva, &baked.prologue[..], baked.export))
            .collect();
        assert_eq!(ours.len(), 36);
        assert_eq!(ours, manifest);
        assert_eq!(MANIFEST.matches('{').count(), 36);
        for target in &NATIVE_TARGETS {
            let baked = &target.baked;
            assert!(baked.export.starts_with("nvi_sga_") && baked.export.ends_with(&format!("_{:x}", baked.rva)), "{}", baked.export);
        }
    }

    #[test]
    fn every_cluster_entry_is_native_or_deferred_exactly_once() {
        let native: BTreeSet<usize> = NATIVE_TARGETS.iter().map(|target| target.baked.rva).collect();
        let deferred: BTreeSet<usize> = DEFERRED.iter().map(|entry| entry.rva).collect();
        let earlier: BTreeSet<usize> = baked_targets().map(|baked| baked.rva).collect();
        assert_eq!(native.len(), 6);
        assert_eq!(deferred.len(), 14);
        assert!(native.is_disjoint(&deferred));
        assert!(native.is_disjoint(&earlier));
        assert!(deferred.is_disjoint(&earlier));
        assert_eq!(
            native,
            BTreeSet::from([0x7270, 0x10_e0b0, 0x247_4cc0, 0x248_c230, 0x3_20e0, 0x4da_61b0])
        );
        for target in &NATIVE_TARGETS {
            assert!(is_native_rva(target.baked.rva));
            assert!(native_entry(target.baked.rva).is_some());
            assert_eq!(native_target(target.baked.rva), Some(target));
        }
        for entry in &DEFERRED {
            assert!(!is_native_rva(entry.rva));
            assert_eq!(native_entry(entry.rva), None);
            assert!(!entry.why.is_empty() && !entry.d3d12.is_empty() && entry.size != 0, "{:#x}", entry.rva);
        }
        let entries: BTreeSet<usize> = native.iter().map(|rva| native_entry(*rva).unwrap()).collect();
        assert_eq!(entries.len(), 6);
    }

    #[test]
    fn slot_calls_decode_to_the_command_the_slot_records() {
        let groups = GROUPS;
        let mem = unsafe { ProcessMemory::new() };
        let call = |slot, args: [u64; 3]| SlotCall { slot, args: [args[0], args[1], args[2], 0, 0, 0] };
        assert_eq!(Step3Cmd::from_slot_call(&call(0x48, [0; 3]), &mem), Ok(Step3Cmd::Close));
        assert_eq!(
            Step3Cmd::from_slot_call(&call(0x458, [0x7000_1000, 0x7000_2000, 3]), &mem),
            Ok(Step3Cmd::ResetX { allocator: 0x7000_1000, pipeline: 0x7000_2000, flags: 3 })
        );
        assert_eq!(
            Step3Cmd::from_slot_call(&call(0x2b0, [0x7000_3000, 0x7000_4000, 0x10]), &mem),
            Ok(Step3Cmd::CopyResourceX { dst: 0x7000_3000, src: 0x7000_4000, flags: 0x10 })
        );
        assert_eq!(
            Step3Cmd::from_slot_call(&call(0x490, [3, groups.as_ptr() as u64, 0]), &mem),
            Ok(Step3Cmd::BarrierGroups { groups: groups.to_vec() })
        );
        assert_eq!(Step3Cmd::from_slot_call(&call(0x60, [0; 3]), &mem), Err(ParityError::UnknownSlot { slot: 0x60 }));
    }

    #[test]
    fn every_field_of_a_command_is_named_for_the_live_comparison() {
        assert_eq!(Step3Cmd::Close.fields(), ("Close", vec![]));
        assert_eq!(
            Step3Cmd::ResetX { allocator: 1, pipeline: 2, flags: 3 }.fields(),
            ("ResetX", vec![("allocator", 0, 1), ("pipeline", 0, 2), ("flags", 0, 3)])
        );
        assert_eq!(
            Step3Cmd::CopyResourceX { dst: 4, src: 5, flags: 6 }.fields(),
            ("CopyResourceX", vec![("dst", 0, 4), ("src", 0, 5), ("flags", 0, 6)])
        );
        assert_eq!(
            Step3Cmd::BarrierGroups { groups: GROUPS[..2].to_vec() }.fields(),
            (
                "BarrierGroups",
                vec![
                    ("count", 0, 2),
                    ("kind", 0, 0),
                    ("barrier_count", 0, 2),
                    ("barriers", 0, 0x1_0000_1000),
                    ("kind", 1, 1),
                    ("barrier_count", 1, 5),
                    ("barriers", 1, 0x1_0000_2000),
                ]
            )
        );
    }

    #[test]
    fn a_barrier_flush_hands_the_queued_groups_to_the_bridge_and_clears_the_queue() {
        for class in [ContextClass::Gfx, ContextClass::Compute] {
            let mut fixture = Fixture::new(class);
            fixture.queue_barriers(&GROUPS);
            unsafe { native::flush_barriers(&RECORDING, fixture.buffer(), class) };
            assert_eq!(events(), [queued(LIST)]);
            assert_eq!(fixture.barrier_state(), [0, 0, 0]);
            assert_eq!(fixture.get::<u64>(buffer_field::BARRIER_GROUP_COUNT + buffer_field::BARRIER_STATE_LEN), 0);
            assert_eq!(fixture.get::<BarrierGroup>(buffer_field::BARRIER_GROUPS), GROUPS[0]);
        }
    }

    #[test]
    fn a_barrier_flush_without_a_list_asks_the_title_for_one_first() {
        for class in [ContextClass::Gfx, ContextClass::Compute] {
            let mut fixture = Fixture::new(class);
            fixture.set(buffer_field::COMMAND_LIST, 0usize);
            fixture.queue_barriers(&GROUPS);
            unsafe { native::flush_barriers(&RECORDING, fixture.buffer(), class) };
            assert_eq!(events(), [Event::EnsureList { class, buffer: 0 }, queued(ENSURED_LIST)]);
        }
    }

    #[test]
    fn a_barrier_flush_with_an_empty_queue_still_records_the_call() {
        let mut fixture = Fixture::new(ContextClass::Gfx);
        unsafe { native::flush_barriers(&RECORDING, fixture.buffer(), ContextClass::Gfx) };
        assert_eq!(events(), [Event::BarrierGroups { list: LIST, groups_at: buffer_field::BARRIER_GROUPS, groups: vec![] }]);
    }

    #[test]
    fn a_close_records_close_then_drops_the_list_and_releases_the_transient_page() {
        for class in [ContextClass::Gfx, ContextClass::Compute] {
            let mut fixture = Fixture::new(class);
            let mut entry = [0u8; 0x78];
            let tail = unsafe { entry.as_mut_ptr().add(pool_entry::LINK) };
            fixture.set(buffer_field::POOL_TAIL, tail);
            fixture.set(buffer_field::TRANSIENT_PAGE, 0x4_0000_5000u64);
            let ctx = in_buffer(fixture.ctx() as usize);
            unsafe { native::close(&RECORDING, fixture.buffer(), class) };
            assert_eq!(events(), [Event::Close { list: LIST }, Event::ReleasePage { ctx, page: 0x4_0000_5000 }]);
            assert_eq!(ctx, 0usize.wrapping_sub(class.command_buffer()));
            assert_eq!(fixture.get::<usize>(buffer_field::COMMAND_LIST), 0);
            assert_eq!(fixture.get::<u64>(buffer_field::TRANSIENT_PAGE), 0);
            assert_eq!(fixture.get::<usize>(buffer_field::PENDING_HEAD), 0);
            let pending_head = fixture.buffer() as usize + buffer_field::PENDING_HEAD;
            assert_eq!(fixture.get::<usize>(buffer_field::PENDING_TAIL), pending_head);
            assert_eq!(fixture.get::<*mut u8>(buffer_field::POOL_TAIL), tail);
            assert!(entry.iter().all(|byte| *byte == 0));
        }
    }

    #[test]
    fn a_close_without_a_transient_page_releases_nothing() {
        let mut fixture = Fixture::new(ContextClass::Gfx);
        let mut entry = [0u8; 0x78];
        fixture.set(buffer_field::POOL_TAIL, unsafe { entry.as_mut_ptr().add(pool_entry::LINK) });
        unsafe { native::close(&RECORDING, fixture.buffer(), ContextClass::Gfx) };
        assert_eq!(events(), [Event::Close { list: LIST }]);
    }

    #[test]
    fn a_close_without_a_list_only_flushes_queued_barriers() {
        let mut fixture = Fixture::new(ContextClass::Gfx);
        fixture.set(buffer_field::COMMAND_LIST, 0usize);
        fixture.set(buffer_field::TRANSIENT_PAGE, 0x4_0000_5000u64);
        fixture.set(buffer_field::PENDING_HEAD, 0x1234usize);
        unsafe { native::close(&RECORDING, fixture.buffer(), ContextClass::Gfx) };
        assert_eq!(events(), []);
        assert_eq!(fixture.get::<u64>(buffer_field::TRANSIENT_PAGE), 0x4_0000_5000);
        assert_eq!(fixture.get::<usize>(buffer_field::PENDING_HEAD), 0x1234);
    }

    #[test]
    fn a_close_flushes_queued_barriers_before_it_closes() {
        for class in [ContextClass::Gfx, ContextClass::Compute] {
            let mut fixture = Fixture::new(class);
            let mut entry = [0u8; 0x78];
            fixture.set(buffer_field::POOL_TAIL, unsafe { entry.as_mut_ptr().add(pool_entry::LINK) });
            fixture.queue_barriers(&GROUPS);
            unsafe { native::close(&RECORDING, fixture.buffer(), class) };
            assert_eq!(events(), [queued(LIST), Event::Close { list: LIST }]);
            assert_eq!(fixture.barrier_state(), [0, 0, 0]);
        }
    }

    #[test]
    fn a_failed_close_reports_the_result_and_marks_the_pool_entry_dead() {
        const E_FAIL: i32 = 0x8000_4005_u32 as i32;
        for (result, reported) in [(E_FAIL, Event::CheckHresult(E_FAIL)), (E_OUTOFMEMORY, Event::Trap)] {
            let mut fixture = Fixture::new(ContextClass::Gfx);
            let mut entry = [0u8; 0x78];
            fixture.set(buffer_field::POOL_TAIL, unsafe { entry.as_mut_ptr().add(pool_entry::LINK) });
            CLOSE_RESULT.with(|slot| *slot.borrow_mut() = result);
            unsafe { native::close(&RECORDING, fixture.buffer(), ContextClass::Gfx) };
            assert_eq!(events(), [Event::Close { list: LIST }, reported]);
            let mut dead = [0u8; 0x78];
            dead[pool_entry::FAILED] = 1;
            dead[pool_entry::FENCE..pool_entry::FENCE + 8].fill(0xff);
            assert!(entry == dead);
            assert_eq!(fixture.get::<usize>(buffer_field::COMMAND_LIST), 0);
        }
    }

    #[test]
    fn a_close_splices_every_pending_entry_onto_the_pool_in_order() {
        let mut fixture = Fixture::new(ContextClass::Compute);
        let mut nodes = [[0u8; 0x78]; 4];
        let at = |nodes: &mut [[u8; 0x78]; 4], index: usize| nodes[index].as_mut_ptr();
        let link = |nodes: &mut [[u8; 0x78]; 4], index: usize| unsafe { nodes[index].as_mut_ptr().add(pool_entry::LINK) };
        let (first, second, third) = (at(&mut nodes, 1), at(&mut nodes, 2), at(&mut nodes, 3));
        unsafe {
            store(first, pool_entry::LINK, second);
            store(second, pool_entry::LINK, third);
        }
        let tail = link(&mut nodes, 0);
        fixture.set(buffer_field::POOL_TAIL, tail);
        fixture.set(buffer_field::PENDING_HEAD, first);
        fixture.set(buffer_field::PENDING_TAIL, link(&mut nodes, 3));
        unsafe { native::close(&RECORDING, fixture.buffer(), ContextClass::Compute) };
        assert_eq!(events(), [Event::Close { list: LIST }]);
        unsafe {
            assert_eq!(load::<*mut u8>(tail, 0), first);
            assert_eq!(load::<*mut u8>(first, pool_entry::LINK), second);
            assert_eq!(load::<*mut u8>(second, pool_entry::LINK), third);
            assert_eq!(load::<usize>(third, pool_entry::LINK), 0);
        }
        assert_eq!(fixture.get::<*mut u8>(buffer_field::POOL_TAIL), link(&mut nodes, 3));
        assert_eq!(fixture.get::<*mut u8>(buffer_field::POOL_PREVIOUS), link(&mut nodes, 2));
        assert_eq!(fixture.get::<usize>(buffer_field::PENDING_HEAD), 0);
        let pending_head = fixture.buffer() as usize + buffer_field::PENDING_HEAD;
        assert_eq!(fixture.get::<usize>(buffer_field::PENDING_TAIL), pending_head);
    }

    #[test]
    fn a_reset_records_reset_with_no_pipeline_and_always_reports_the_result() {
        const E_FAIL: i32 = 0x8000_4005_u32 as i32;
        let reset = Event::ResetX { list: LIST, allocator: 0x7000_1000, pipeline: 0, flags: 0 };
        for (result, after) in [(0, vec![Event::CheckHresult(0)]), (1, vec![Event::CheckHresult(1)]), (E_FAIL, vec![Event::CheckHresult(E_FAIL), Event::Trap])]
        {
            let _fixture = Fixture::new(ContextClass::Gfx);
            RESET_RESULT.with(|slot| *slot.borrow_mut() = result);
            unsafe { native::reset_list(&RECORDING, LIST as *mut u8, 0x7000_1000) };
            assert_eq!(events(), [vec![reset.clone()], after].concat());
        }
    }

    #[test]
    fn a_whole_resource_copy_records_the_resource_onto_itself_after_queued_barriers() {
        let mut storage = [0u64; 5];
        storage[4] = 0x7000_9000;
        let object = [0u64, storage.as_ptr() as u64];
        let copy = Event::CopyResourceX { list: LIST, dst: 0x7000_9000, src: 0x7000_9000, flags: 0x10 };

        let mut fixture = Fixture::new(ContextClass::Gfx);
        unsafe { native::copy_whole_resource(&RECORDING, fixture.ctx(), object.as_ptr().cast()) };
        assert_eq!(events(), [copy.clone()]);

        fixture.queue_barriers(&GROUPS);
        unsafe { native::copy_whole_resource(&RECORDING, fixture.ctx(), object.as_ptr().cast()) };
        assert_eq!(events(), [queued(LIST), copy]);

        fixture.set(buffer_field::COMMAND_LIST, 0usize);
        unsafe { native::copy_whole_resource(&RECORDING, fixture.ctx(), object.as_ptr().cast()) };
        assert_eq!(
            events(),
            [
                Event::EnsureList { class: ContextClass::Gfx, buffer: 0 },
                Event::CopyResourceX { list: ENSURED_LIST, dst: 0x7000_9000, src: 0x7000_9000, flags: 0x10 },
            ]
        );
    }

    #[test]
    fn the_forecast_of_each_entry_is_what_its_native_body_records() {
        let mem = unsafe { ProcessMemory::new() };
        let target = |rva| native_target(rva).unwrap();
        let mut fixture = Fixture::new(ContextClass::Gfx);
        let buffer = fixture.buffer() as u64;
        assert_eq!(forecast(&mem, target(title_rva::CLOSE_GFX_LIST), [buffer, 0]), [Step3Cmd::Close]);
        assert_eq!(forecast(&mem, target(title_rva::FLUSH_GFX_BARRIERS), [buffer, 0]), [Step3Cmd::BarrierGroups { groups: vec![] }]);
        fixture.queue_barriers(&GROUPS);
        for rva in [title_rva::FLUSH_GFX_BARRIERS, title_rva::FLUSH_COMPUTE_BARRIERS] {
            assert_eq!(forecast(&mem, target(rva), [buffer, 0]), [Step3Cmd::BarrierGroups { groups: GROUPS.to_vec() }]);
        }
        fixture.set(buffer_field::COMMAND_LIST, 0usize);
        for rva in [title_rva::CLOSE_GFX_LIST, title_rva::CLOSE_COMPUTE_LIST] {
            assert_eq!(forecast(&mem, target(rva), [buffer, 0]), [Step3Cmd::Close]);
        }
        let mut entry = [0u8; 0x78];
        fixture.set(buffer_field::POOL_TAIL, unsafe { entry.as_mut_ptr().add(pool_entry::LINK) });
        unsafe { native::close(&RECORDING, fixture.buffer(), ContextClass::Gfx) };
        let opened = Event::EnsureList { class: ContextClass::Gfx, buffer: 0 };
        assert_eq!(events(), [opened, queued(ENSURED_LIST), Event::Close { list: ENSURED_LIST }]);
        for rva in [title_rva::CLOSE_GFX_LIST, title_rva::CLOSE_COMPUTE_LIST] {
            assert_eq!(forecast(&mem, target(rva), [buffer, 0]), []);
        }
        assert_eq!(
            forecast(&mem, target(title_rva::RESET_LIST), [LIST as u64, 0x7000_1000]),
            [Step3Cmd::ResetX { allocator: 0x7000_1000, pipeline: 0, flags: 0 }]
        );
        let mut storage = [0u64; 5];
        storage[4] = 0x7000_9000;
        let object = [0u64, storage.as_ptr() as u64];
        assert_eq!(
            forecast(&mem, target(title_rva::COPY_WHOLE_RESOURCE), [fixture.ctx() as u64, object.as_ptr() as u64]),
            [Step3Cmd::CopyResourceX { dst: 0x7000_9000, src: 0x7000_9000, flags: 0x10 }]
        );
    }

    #[cfg(windows)]
    #[test]
    fn apply_detours_the_six_entries_only_in_native_mode_with_a_bridge_and_matching_prologues() {
        use SgaStep3Mode::{Check, Native, Off};

        let end = NATIVE_TARGETS.iter().map(|target| target.baked.rva).chain(DEFERRED.iter().map(|entry| entry.rva)).max().unwrap();
        let mut pristine = vec![0u8; end + PROLOGUE_LEN];
        for (rva, prologue) in NATIVE_TARGETS
            .iter()
            .map(|target| (target.baked.rva, target.baked.prologue))
            .chain(DEFERRED.iter().map(|entry| (entry.rva, entry.prologue)))
        {
            pristine[rva..rva + PROLOGUE_LEN].copy_from_slice(&prologue);
        }
        let mut image = pristine.clone();
        let (base, size) = (image.as_mut_ptr() as usize, image.len());
        let run = |mode, bridge| unsafe { apply(mode, base, size, bridge) };
        let bridge = Some(RECORDING.bridge);
        let checked = Report { verified: 6, deferred_verified: 14, ..Report::default() };

        assert_eq!(run(Off, bridge), Report { mode: Off, ..Report::default() });
        assert_eq!(run(Check, bridge), Report { mode: Check, refused: 6, ..checked });
        assert_eq!(run(Native, None), Report { mode: Native, ..checked });
        assert!(image == pristine);

        image[title_rva::ENSURE_GFX_LIST] ^= 0xff;
        assert_eq!(run(Native, None), Report { mode: Native, deferred_verified: 13, deferred_mismatched: 1, ..checked });
        image[title_rva::ENSURE_GFX_LIST] ^= 0xff;
        image[title_rva::RESET_LIST + 7] ^= 0xff;
        assert_eq!(run(Native, bridge), Report { mode: Native, verified: 5, mismatched: 1, ..checked });
        image[title_rva::RESET_LIST + 7] ^= 0xff;
        assert!(image == pristine);

        assert_eq!(run(Native, bridge), Report { mode: Native, installed: 6, ..checked });
        let mut expected = pristine.clone();
        for target in &NATIVE_TARGETS {
            let at = target.baked.rva;
            assert_eq!(image[at], 0xe9);
            let rel = i32::from_le_bytes(image[at + 1..at + 5].try_into().unwrap());
            let stub = (base + at + 5).wrapping_add_signed(rel as isize);
            let live_stub = unsafe { std::slice::from_raw_parts(stub as *const u8, 14) };
            assert_eq!(live_stub, crate::tail_jump_stub(native_entry(at).unwrap()));
            expected[at..at + 5].copy_from_slice(&image[at..at + 5]);
        }
        assert!(image == expected);

        let after_install = Report { verified: 0, mismatched: 6, deferred_verified: 13, deferred_mismatched: 1, ..checked };
        assert_eq!(run(Native, bridge), Report { mode: Native, ..after_install });
        assert!(image == expected);
    }
}
