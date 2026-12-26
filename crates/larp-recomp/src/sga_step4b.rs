//! Step 4B of the native `sga` layer: descriptor views and constant-buffer slot records.
//!
//! What an entry does itself (its device calls, its stores and the value it returns) is worked out
//! once by `effects`. The native entry performs that through the bridge; the live check compares it
//! with what the title's own body did, hearing the device calls through `sga_device_tap`.

use std::ffi::c_void;
use std::sync::OnceLock;

use super::dynslots::{self, DynSlot};
use super::frame_lists;
use super::frame_tails::{self, FrameUse};
use super::ring;
use super::sga_device_tap::{Decode, DeviceCall, DeviceTap, device_slot};
use super::sga_record::{Baked, ContextClass, Drift, Fields, Memory, Named, ProcessMemory, compare_all, scalars};
use super::sga_step3::{load, prologue, store};
use super::sga_step4::{Report, SgaStep4Mode, cbv_record};
use super::tally::Tally;

/// The variable that engages this batch: `check` or `native`, anything else leaves it off.
pub const ENV: &str = "LARP_SGA_STEP4B";

/// The mode `LARP_SGA_STEP4B` asks for.
pub fn mode_from_env() -> SgaStep4Mode {
    SgaStep4Mode::parse(std::env::var(ENV).ok().as_deref())
}

/// Image-relative addresses of the entries, the title functions they call and the globals they read.
pub mod title_rva {
    pub const SRV_CREATE: usize = 0x16_4ee0;
    pub const UAV_CREATE: usize = 0x164_75f0;
    pub const SAMPLER_CREATE: usize = 0x12b_9800;
    pub const PUBLISH_RECORD: usize = 0x4ec_c830;
    pub const RTV_CREATE: usize = 0xcc_2960;
    pub const DSV_CREATE: usize = 0x14a_6940;
    pub const GFX_CBV_SLOT_AT: usize = 0x4da_8e70;
    pub const COMPUTE_CBV_SLOT_AT: usize = 0x4e6_d0a0;
    pub const GFX_CBV_SLOT_AT_RING_ADDRESS: usize = 0x4da_8e40;
    pub const COMPUTE_CBV_SLOT_AT_RING_ADDRESS: usize = 0x4e6_cdf0;
    pub const GFX_CBV_SLOT_FROM_DATA: usize = 0x4d9_f510;
    pub const COMPUTE_CBV_SLOT_FROM_DATA: usize = 0x4ee_ccb0;
    pub const TEXTURE_DEFAULT_VIEW: usize = 0x555_eb70;
    pub const PLACED_SRV_CREATE: usize = 0x4ec_c800;
    pub const GFX_SRV_CALLBACK: usize = 0x4e5_1a90;
    pub const GFX_SRV_SLOT_BUFFER_AT: usize = 0x4d9_dce0;
    pub const COMPUTE_SRV_SLOT_BUFFER_AT: usize = 0x4e3_2500;
    pub const GFX_UAV_SLOT_BUFFER_AT: usize = 0xa7_1de0;
    pub const COMPUTE_UAV_SLOT_BUFFER_AT: usize = 0x511_f160;
    pub const GFX_SRV_SLOT_FROM_DATA: usize = 0x4d9_f200;
    pub const COMPUTE_SRV_SLOT_FROM_DATA: usize = 0x4ee_cb40;
    pub const BUFFER_CREATE: usize = 0x6_dc20;

    pub const RTV_HANDLE: usize = 0xcc_2a60;
    pub const DSV_HANDLE: usize = 0x14a_6a30;
    pub const GFX_RING_TAKE: usize = 0x4d9_f3e0;
    pub const COMPUTE_RING_TAKE: usize = 0x4e3_2420;
    pub const GFX_KEEP_CBV: usize = 0x6b10;
    pub const COMPUTE_KEEP_CBV: usize = 0x4_c8a0;
    pub const VIEW_FROM_INFO: usize = 0x4ec_c510;
    pub const GFX_KEEP_SRV: usize = 0x4430;
    pub const COMPUTE_KEEP_SRV: usize = 0x3_1190;
    pub const BUFFER_TAKE: usize = 0x247_4690;
    pub const BUFFER_GIVE_BACK: usize = 0x10_86b0;
    pub const CHECK_RESULT: usize = 0x4e9_b660;
    pub const VIEW_HANDLE: usize = 0x6_de60;

    pub const DEVICE: usize = 0x875_9d00;
    pub const SAMPLER_DISTANCE: usize = 0x75e_7010;
    pub const RING_GPU_BASE: usize = 0x75d_f138;
    pub const RING_ADDRESS_BASE: usize = 0x75d_f140;
    pub const RING_BASE: usize = 0x75d_f1b8;
    pub const DEFAULT_VIEWS: usize = 0x75e_7540;
    pub const PLACING_DEVICE: usize = 0x75d_f048;
    pub const REMAP_BASE: usize = 0x9e1_dac0;
    pub const REMAP_LEN: usize = 0x9e1_dac8;
    pub const REMAP_TO: usize = 0x9e1_dad0;
    pub const BUFFER_SAMPLES: usize = 0x615_c080;
    pub const FORMAT_BITS: usize = 0x61e_d5b8;
    pub const FORMAT_LAYOUTS: usize = 0x61e_db9c;
    pub const RESOURCE_IID: usize = 0x63f_a690;
    pub const POOL_COUNT: usize = 0xa94_3ab8;
}

/// Fields of a context that the graphics and the compute layout keep at the same offset.
pub mod ctx_field {
    pub const DIRTY: usize = 0x20;
    pub const CBV_TABLE: usize = 0x5540;
    pub const CBV_RECORDS: usize = 0x7440;
    pub const KEPT_CBV: usize = 0xdb40;
    pub const CBV_DIRTY: u64 = 0x1000;
    pub const SRV_TABLE: usize = 0x40;
    pub const UAV_TABLE: usize = 0x39c0;
    pub const KEPT_SRV: usize = 0xe800;
    pub const SRV_DIRTY: u64 = 1;
    pub const UAV_DIRTY: u64 = 0x10;
}

/// The view slot records of a command buffer, at the same offset in both context layouts.
pub mod view_slot {
    pub const SRV_RECORDS: usize = 0x1_fa20;
    pub const UAV_RECORDS: usize = 0x2_e020;
    pub const SIZE: usize = 0x20;
    pub const HANDLE: usize = 0x18;
}

/// Fields of a buffer object and of the parameters it is created from.
pub mod buffer_field {
    pub const ELEMENTS: usize = 0x8;
    pub const STRIDE: usize = 0xc;
    pub const STRIDE_BITS: u16 = 0xfff;
    pub const USAGE: usize = 0xe;
    pub const USAGE_PADDED: u16 = 7;
    pub const USAGE_VIEWED: u16 = 4;
    pub const USAGE_PLACED_ALONE: u16 = 0x100;
    pub const USAGE_PLACED: u16 = 0x200;
    pub const POOL: usize = 0x10;
    pub const POOL_OWNS_BYTES: u8 = 4;
    pub const POOL_INDEX: usize = 0x12;
    pub const ADDRESS: usize = 0x18;
    pub const RESOURCE: usize = 0x20;
    pub const VIEW: usize = 0x38;
    pub const INIT_DATA: usize = 0;
    pub const INIT_DATA_LEN: usize = 8;
    pub const INIT_ADDRESS: usize = 0x10;
    pub const ALIGNMENT: u32 = 0x10;
}

/// Fields of a constant-buffer slot record this batch rewrites besides those `sga_step4` names.
pub mod cbv_slot {
    pub const COUNT: usize = 0x8;
    pub const OFFSET: usize = 0x14;
}

/// Fields of the device object.
pub mod device_field {
    pub const WRITES_VIEWS_ITSELF: usize = 0x18;
}

/// Fields of a texture object.
pub mod texture_field {
    pub const PLACED_SIZE: usize = 0x8;
    pub const RESOURCE: usize = 0x20;
    pub const VIEW_RECORD: usize = 0x28;
    pub const ARRAY_SIZE: usize = 0x3c;
    pub const KIND: usize = 0x3e;
    pub const FORMAT: usize = 0x3f;
    pub const MULTISAMPLED: usize = 0x41;
    pub const KIND_3D: u8 = 3;
}

/// Fields of a render-target or depth view object and of the parameters it is created from.
pub mod target_view {
    pub const TEXTURE: usize = 0x8;
    pub const HANDLE: usize = 0x20;
    pub const PARAM_FORMAT: usize = 0xc;
    pub const PARAM_DEPTH_FLAGS: usize = 0x10;
    pub const PARAM_STENCIL_FLAG: usize = 0x11;
}

/// Fields of a texture's view record.
pub mod view_record {
    pub const HANDLE: usize = 0x18;
    pub const WORDS: usize = 4;
}

const INLINE_VIEW_TAG: u64 = 0x10_0000_0000_0000;
const INLINE_VIEW_SIZE_TAG: u64 = 0x2_403c_0000_0000;
const FORMAT_D32_FLOAT_S8X24: u8 = 0x14;
const FORMAT_D24_UNORM_S8: u8 = 0x76;
const FORMAT_RAW: u8 = 0x27;
const BUFFER_DIMENSION: u64 = 1;
const BUFFER_SHAPE: u64 = 0x1_0001_0000_0001;
const BUFFER_SAMPLES: u64 = 1 << 32;
const BUFFER_UNORDERED: u32 = 0x2_0004;
const SHADER_MAPPING: u64 = 0x1688;
const STATE_UNSET: u32 = 0xffff_ffff;

/// Where the globals this batch reads live in the mapped image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Addresses {
    pub device: usize,
    pub sampler_distance: usize,
    pub ring_gpu_base: usize,
    pub ring_address_base: usize,
    pub ring_base: usize,
    pub default_views: usize,
    pub placing_device: usize,
    pub remap_base: usize,
    pub remap_len: usize,
    pub remap_to: usize,
    pub buffer_samples: usize,
    pub format_bits: usize,
    pub format_layouts: usize,
    pub resource_iid: usize,
    pub pool_count: usize,
}

impl Addresses {
    pub const fn from_image(base: usize) -> Self {
        Self {
            device: base + title_rva::DEVICE,
            sampler_distance: base + title_rva::SAMPLER_DISTANCE,
            ring_gpu_base: base + title_rva::RING_GPU_BASE,
            ring_address_base: base + title_rva::RING_ADDRESS_BASE,
            ring_base: base + title_rva::RING_BASE,
            default_views: base + title_rva::DEFAULT_VIEWS,
            placing_device: base + title_rva::PLACING_DEVICE,
            remap_base: base + title_rva::REMAP_BASE,
            remap_len: base + title_rva::REMAP_LEN,
            remap_to: base + title_rva::REMAP_TO,
            buffer_samples: base + title_rva::BUFFER_SAMPLES,
            format_bits: base + title_rva::FORMAT_BITS,
            format_layouts: base + title_rva::FORMAT_LAYOUTS,
            resource_iid: base + title_rva::RESOURCE_IID,
            pool_count: base + title_rva::POOL_COUNT,
        }
    }
}

/// One device call an entry makes, with the descriptions the title builds on its stack held by value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceCmd {
    ConstantBufferView { location: u64, size: u32, handle: u64 },
    ShaderResourceView { resource: u64, desc: u64, handle: u64 },
    UnorderedAccessView { resource: u64, counter: u64, desc: u64, handle: u64 },
    RenderTargetView { resource: u64, desc: [u64; 3], handle: u64 },
    DepthStencilView { resource: u64, desc: [u64; 3], handle: u64 },
    CopyDescriptors { count: u32, to: u64, from: u64, kind: u32 },
    Sampler { desc: u64, handle: u64 },
    PlacedView { unordered: bool, resource: [u64; 7], view: [u64; 8], handle: u64 },
    PlacedViewAt { resource: u64, view: u64, handle: u64 },
    PlacedResource { address: u64, desc: [u64; 8], state: u32, clear: u64, iid: u64, out: u64 },
}

#[repr(C)]
struct ConstantBufferViewDesc {
    location: u64,
    size: u32,
    unused: u32,
}

struct CbvView {
    location: u64,
    size: u32,
    handle: u64,
}

impl CbvView {
    fn command(self) -> DeviceCmd {
        DeviceCmd::ConstantBufferView { location: self.location, size: self.size, handle: self.handle }
    }

    #[inline]
    unsafe fn send(self, bridge: &Step4bBridge, device: *mut c_void) {
        let desc = ConstantBufferViewDesc { location: self.location, size: self.size, unused: 0 };
        unsafe { (bridge.constant_buffer_view)(device, (&raw const desc).cast(), self.handle) };
    }
}

fn words<const N: usize>(mem: &dyn Memory, at: u64) -> [u64; N] {
    let mut read = [0; N];
    if at != 0 {
        for (index, word) in read.iter_mut().enumerate() {
            *word = mem.u64(at as usize + 8 * index);
        }
    }
    read
}

fn low_halves<const N: usize>(mut words: [u64; N], padded: &[usize]) -> [u64; N] {
    for word in padded {
        words[*word] &= u32::MAX as u64;
    }
    words
}

fn list(fields: &mut Fields, name: &'static str, words: &[u64]) {
    fields.extend(words.iter().enumerate().map(|(element, word)| (name, element as u32, *word)));
}

impl DeviceCmd {
    /// The command a call through a tapped device slot makes.
    pub fn from_call(call: &DeviceCall, mem: &dyn Memory) -> Option<Self> {
        let [a, b, c, d, e, f, _] = call.args;
        let placed = |unordered, padded: &[usize]| Self::PlacedView {
            unordered,
            resource: low_halves(words(mem, a), &[0, 6]),
            view: low_halves(words(mem, b), padded),
            handle: c,
        };
        Some(match call.slot {
            device_slot::CONSTANT_BUFFER_VIEW => {
                let [location, size] = words(mem, a);
                Self::ConstantBufferView { location, size: size as u32, handle: b }
            }
            device_slot::SHADER_RESOURCE_VIEW => Self::ShaderResourceView { resource: a, desc: b, handle: c },
            device_slot::UNORDERED_ACCESS_VIEW => Self::UnorderedAccessView { resource: a, counter: b, desc: c, handle: d },
            device_slot::RENDER_TARGET_VIEW => Self::RenderTargetView { resource: a, desc: words(mem, b), handle: c },
            device_slot::DEPTH_STENCIL_VIEW => Self::DepthStencilView { resource: a, desc: words(mem, b), handle: c },
            device_slot::COPY_DESCRIPTORS => Self::CopyDescriptors { count: a as u32, to: b, from: c, kind: d as u32 },
            device_slot::SAMPLER => Self::Sampler { desc: a, handle: b },
            device_slot::PLACED_SHADER_RESOURCE_VIEW => placed(false, &[1, 4]),
            device_slot::PLACED_UNORDERED_ACCESS_VIEW => placed(true, &[4, 7]),
            device_slot::PLACED_RESOURCE => {
                Self::PlacedResource { address: a, desc: low_halves(words(mem, b), &[0]), state: c as u32, clear: d, iid: e, out: f }
            }
            _ => return None,
        })
    }

    /// The command of a call, with a placed view's descriptions left where its caller keeps them.
    pub fn passed(call: &DeviceCall, mem: &dyn Memory) -> Option<Self> {
        let [resource, view, handle, ..] = call.args;
        match call.slot {
            device_slot::PLACED_SHADER_RESOURCE_VIEW => Some(Self::PlacedViewAt { resource, view, handle }),
            _ => Self::from_call(call, mem),
        }
    }

    /// The device slot the command goes through.
    pub const fn slot(&self) -> usize {
        match self {
            Self::ConstantBufferView { .. } => device_slot::CONSTANT_BUFFER_VIEW,
            Self::ShaderResourceView { .. } => device_slot::SHADER_RESOURCE_VIEW,
            Self::UnorderedAccessView { .. } => device_slot::UNORDERED_ACCESS_VIEW,
            Self::RenderTargetView { .. } => device_slot::RENDER_TARGET_VIEW,
            Self::DepthStencilView { .. } => device_slot::DEPTH_STENCIL_VIEW,
            Self::CopyDescriptors { .. } => device_slot::COPY_DESCRIPTORS,
            Self::Sampler { .. } => device_slot::SAMPLER,
            Self::PlacedView { unordered: false, .. } | Self::PlacedViewAt { .. } => device_slot::PLACED_SHADER_RESOURCE_VIEW,
            Self::PlacedView { unordered: true, .. } => device_slot::PLACED_UNORDERED_ACCESS_VIEW,
            Self::PlacedResource { .. } => device_slot::PLACED_RESOURCE,
        }
    }

    pub(crate) fn fields(&self) -> Named {
        let described = |name, resource: u64, desc: &[u64; 3], handle: u64| {
            let mut fields = scalars([("resource", resource), ("handle", handle)]);
            list(&mut fields, "desc", desc);
            (name, fields)
        };
        match self {
            Self::ConstantBufferView { location, size, handle } => {
                ("ConstantBufferView", scalars([("location", *location), ("size", *size as u64), ("handle", *handle)]))
            }
            Self::ShaderResourceView { resource, desc, handle } => {
                ("ShaderResourceView", scalars([("resource", *resource), ("desc", *desc), ("handle", *handle)]))
            }
            Self::UnorderedAccessView { resource, counter, desc, handle } => {
                ("UnorderedAccessView", scalars([("resource", *resource), ("counter", *counter), ("desc", *desc), ("handle", *handle)]))
            }
            Self::RenderTargetView { resource, desc, handle } => described("RenderTargetView", *resource, desc, *handle),
            Self::DepthStencilView { resource, desc, handle } => described("DepthStencilView", *resource, desc, *handle),
            Self::CopyDescriptors { count, to, from, kind } => {
                ("CopyDescriptors", scalars([("count", *count as u64), ("to", *to), ("from", *from), ("kind", *kind as u64)]))
            }
            Self::Sampler { desc, handle } => ("Sampler", scalars([("desc", *desc), ("handle", *handle)])),
            Self::PlacedView { unordered, resource, view, handle } => {
                let mut fields = scalars([("handle", *handle)]);
                list(&mut fields, "resource", resource);
                list(&mut fields, "view", view);
                (if *unordered { "PlacedUnorderedAccessView" } else { "PlacedShaderResourceView" }, fields)
            }
            Self::PlacedViewAt { resource, view, handle } => {
                ("PlacedShaderResourceView", scalars([("resource", *resource), ("view", *view), ("handle", *handle)]))
            }
            Self::PlacedResource { address, desc, state, clear, iid, out } => {
                let mut fields =
                    scalars([("address", *address), ("state", *state as u64), ("clear", *clear), ("iid", *iid), ("out", *out)]);
                list(&mut fields, "desc", desc);
                ("PlacedResource", fields)
            }
        }
    }

    unsafe fn send(&self, bridge: &Step4bBridge, device: *mut c_void) -> i32 {
        let object = |address: u64| address as *mut c_void;
        let described = |desc: &[u64; 3]| desc.as_ptr().cast::<c_void>();
        unsafe {
            match self {
                Self::ConstantBufferView { location, size, handle } => {
                    CbvView { location: *location, size: *size, handle: *handle }.send(bridge, device);
                }
                Self::ShaderResourceView { resource, desc, handle } => {
                    (bridge.shader_resource_view)(device, object(*resource), object(*desc), *handle);
                }
                Self::UnorderedAccessView { resource, counter, desc, handle } => {
                    (bridge.unordered_access_view)(device, object(*resource), object(*counter), object(*desc), *handle);
                }
                Self::RenderTargetView { resource, desc, handle } => {
                    (bridge.render_target_view)(device, object(*resource), described(desc), *handle);
                }
                Self::DepthStencilView { resource, desc, handle } => {
                    (bridge.depth_stencil_view)(device, object(*resource), described(desc), *handle);
                }
                Self::CopyDescriptors { count, to, from, kind } => (bridge.copy_descriptors)(device, *count, *to, *from, *kind),
                Self::Sampler { desc, handle } => (bridge.sampler)(device, object(*desc), *handle),
                Self::PlacedView { unordered: false, resource, view, handle } => {
                    (bridge.placed_shader_resource_view)(device, resource.as_ptr().cast(), view.as_ptr().cast(), *handle);
                }
                Self::PlacedView { unordered: true, resource, view, handle } => {
                    (bridge.placed_unordered_access_view)(device, resource.as_ptr().cast(), view.as_ptr().cast(), *handle);
                }
                Self::PlacedViewAt { resource, view, handle } => {
                    (bridge.placed_shader_resource_view)(device, object(*resource), object(*view), *handle);
                }
                Self::PlacedResource { address, desc, state, clear, iid, out } => {
                    let out = *out as *mut *mut c_void;
                    return (bridge.placed_resource)(device, *address, desc.as_ptr().cast(), *state, object(*clear), object(*iid), out);
                }
            }
        }
        0
    }
}

/// Decodes a tapped device call into the named fields the live comparison lines up.
pub(crate) fn decode(call: &DeviceCall, mem: &dyn Memory) -> Named {
    DeviceCmd::from_call(call, mem).map_or(("Unknown", scalars([("slot", call.slot as u64)])), |cmd| cmd.fields())
}

fn decode_passed(call: &DeviceCall, mem: &dyn Memory) -> Named {
    DeviceCmd::passed(call, mem).map_or(("Unknown", scalars([("slot", call.slot as u64)])), |cmd| cmd.fields())
}

/// The host's device entry points for this batch; `apps/larp` fills it from `larp_gpu::sga_bridge`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Step4bBridge {
    pub constant_buffer_view: unsafe extern "system" fn(*mut c_void, *const c_void, u64),
    pub shader_resource_view: unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, u64),
    pub unordered_access_view: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, *const c_void, u64),
    pub render_target_view: unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, u64),
    pub depth_stencil_view: unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, u64),
    pub copy_descriptors: unsafe extern "system" fn(*mut c_void, u32, u64, u64, u32),
    pub sampler: unsafe extern "system" fn(*mut c_void, *const c_void, u64),
    pub placed_shader_resource_view: unsafe extern "system" fn(*mut c_void, *const c_void, *const c_void, u64),
    pub placed_unordered_access_view: unsafe extern "system" fn(*mut c_void, *const c_void, *const c_void, u64),
    pub placed_resource:
        unsafe extern "system" fn(*mut c_void, u64, *const c_void, u32, *const c_void, *const c_void, *mut *mut c_void) -> i32,
}

pub type HandleFn = unsafe extern "win64" fn(*mut u64);
pub type RingTakeFn = unsafe extern "win64" fn(*mut u8, u32, u32) -> *mut u8;
pub type KeepSlotFn = unsafe extern "win64" fn(*mut u8, u64, *mut u8, u32);
pub type ViewFromInfoFn = unsafe extern "win64" fn(*mut u8, u32, u32) -> u64;
pub type BufferTakeFn = unsafe extern "win64" fn(u32, u32, u32, u32) -> *mut u8;
pub type BufferGiveBackFn = unsafe extern "win64" fn(u32, *mut u8);
pub type CheckResultFn = unsafe extern "win64" fn(i32);

/// The title functions the native bodies still call.
#[derive(Clone, Copy)]
pub struct Step4bTitle {
    pub rtv_handle: HandleFn,
    pub dsv_handle: HandleFn,
    pub gfx_ring_take: RingTakeFn,
    pub compute_ring_take: RingTakeFn,
    pub gfx_keep_cbv: KeepSlotFn,
    pub compute_keep_cbv: KeepSlotFn,
    pub view_from_info: ViewFromInfoFn,
    pub gfx_keep_srv: KeepSlotFn,
    pub compute_keep_srv: KeepSlotFn,
    pub buffer_take: BufferTakeFn,
    pub buffer_give_back: BufferGiveBackFn,
    pub check_result: CheckResultFn,
    pub view_handle: HandleFn,
}

impl Step4bTitle {
    /// # Safety
    /// `base` must be the mapped image of the title build the Step 4B targets were cut from.
    pub unsafe fn from_image(base: usize) -> Self {
        unsafe fn at<F: Copy>(address: usize) -> F {
            const { assert!(size_of::<F>() == size_of::<usize>()) };
            unsafe { std::mem::transmute_copy::<usize, F>(&address) }
        }
        unsafe {
            Self {
                rtv_handle: at(base + title_rva::RTV_HANDLE),
                dsv_handle: at(base + title_rva::DSV_HANDLE),
                gfx_ring_take: at(base + title_rva::GFX_RING_TAKE),
                compute_ring_take: at(base + title_rva::COMPUTE_RING_TAKE),
                gfx_keep_cbv: at(base + title_rva::GFX_KEEP_CBV),
                compute_keep_cbv: at(base + title_rva::COMPUTE_KEEP_CBV),
                view_from_info: at(base + title_rva::VIEW_FROM_INFO),
                gfx_keep_srv: at(base + title_rva::GFX_KEEP_SRV),
                compute_keep_srv: at(base + title_rva::COMPUTE_KEEP_SRV),
                buffer_take: at(base + title_rva::BUFFER_TAKE),
                buffer_give_back: at(base + title_rva::BUFFER_GIVE_BACK),
                check_result: at(base + title_rva::CHECK_RESULT),
                view_handle: at(base + title_rva::VIEW_HANDLE),
            }
        }
    }
}

/// What a title entry of this batch is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step4bKind {
    ShaderResourceView,
    UnorderedAccessView,
    Sampler,
    Publish,
    RenderTargetView,
    DepthStencilView,
    CbvAt(ContextClass),
    CbvAtRingAddress(ContextClass),
    CbvFromData(ContextClass),
    TextureDefaultView,
    PlacedSrv,
    SrvBufferAt(ContextClass),
    UavBufferAt(ContextClass),
    SrvFromData(ContextClass),
    GraphicsSrvCallback,
    BufferCreate,
}

impl Step4bKind {
    /// Whether this entry is unconditionally replaced by a host hook (`apps/larp/src/pieces.rs`)
    /// before `sga_step4b::apply` runs. `0x6dc20` (`gbuf_create_resource`) maps streaming-arena
    /// buffers to host pieces and emits `larp_hle::wcheap` lifecycle events, so Step 4b skips it
    /// instead of failing its prologue check or overwriting `pieces::create`.
    pub const fn host_owned(self) -> bool {
        matches!(self, Self::BufferCreate)
    }

    /// The device slots the entry calls itself; those its callees call belong to their own entries.
    pub const fn slots(self) -> &'static [usize] {
        match self {
            Self::ShaderResourceView => &[device_slot::SHADER_RESOURCE_VIEW],
            Self::UnorderedAccessView => &[device_slot::UNORDERED_ACCESS_VIEW],
            Self::Sampler => &[device_slot::SAMPLER],
            Self::Publish | Self::TextureDefaultView => &[device_slot::COPY_DESCRIPTORS],
            Self::RenderTargetView => &[device_slot::RENDER_TARGET_VIEW],
            Self::DepthStencilView => &[device_slot::DEPTH_STENCIL_VIEW],
            Self::CbvAt(_) | Self::CbvFromData(_) => &[device_slot::CONSTANT_BUFFER_VIEW],
            Self::CbvAtRingAddress(_) => &[],
            Self::GraphicsSrvCallback => &[],
            Self::PlacedSrv | Self::SrvBufferAt(_) | Self::SrvFromData(_) => &[device_slot::PLACED_SHADER_RESOURCE_VIEW],
            Self::UavBufferAt(_) => &[device_slot::PLACED_UNORDERED_ACCESS_VIEW],
            Self::BufferCreate => &[device_slot::PLACED_RESOURCE, device_slot::CONSTANT_BUFFER_VIEW],
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::ShaderResourceView => "ShaderResourceViewCreate",
            Self::UnorderedAccessView => "UnorderedAccessViewCreate",
            Self::Sampler => "SamplerCreate",
            Self::Publish => "PublishRecord",
            Self::RenderTargetView => "RenderTargetViewCreate",
            Self::DepthStencilView => "DepthStencilViewCreate",
            Self::CbvAt(_) => "CbvSlotAt",
            Self::CbvAtRingAddress(_) => "CbvSlotAtRingAddress",
            Self::CbvFromData(_) => "CbvSlotFromData",
            Self::TextureDefaultView => "TextureDefaultView",
            Self::PlacedSrv => "PlacedSrvCreate",
            Self::SrvBufferAt(_) => "SrvSlotBufferAt",
            Self::UavBufferAt(_) => "UavSlotBufferAt",
            Self::SrvFromData(_) => "SrvSlotFromData",
            Self::GraphicsSrvCallback => "GraphicsSrvCallback",
            Self::BufferCreate => "BufferCreate",
        }
    }

    pub(crate) fn decoder(self) -> Decode {
        match self {
            Self::PlacedSrv => decode_passed,
            _ => decode,
        }
    }

    /// The part of the returned register the entry sets.
    pub const fn returned(self, raw: u64) -> u64 {
        match self {
            Self::BufferCreate => raw & 0xff,
            _ => raw,
        }
    }
}

/// One store an entry makes: `bytes` bytes of `value` at `at`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Write {
    pub name: &'static str,
    pub element: u32,
    pub at: usize,
    pub bytes: u8,
    pub value: u64,
}

impl Write {
    fn read(&self, mem: &dyn Memory) -> u64 {
        match self.bytes {
            1 => mem.u8(self.at) as u64,
            2 => mem.u16(self.at) as u64,
            4 => mem.u32(self.at) as u64,
            _ => mem.u64(self.at),
        }
    }

    #[inline(always)]
    unsafe fn apply(&self) {
        let at = self.at as *mut u8;
        unsafe {
            match self.bytes {
                1 => store(at, 0, self.value as u8),
                2 => store(at, 0, self.value as u16),
                4 => store(at, 0, self.value as u32),
                _ => store(at, 0, self.value),
            }
        }
    }
}

const MAX_WRITES: usize = 8;

/// What one entry does itself: its device calls in order, its stores and the value it returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Effects {
    pub calls: [Option<DeviceCmd>; 2],
    pub writes: [Option<Write>; MAX_WRITES],
    pub result: Option<u64>,
}

impl Effects {
    fn write_element(&mut self, name: &'static str, element: u32, at: usize, bytes: u8, value: u64) {
        if let Some(free) = self.writes.iter_mut().find(|write| write.is_none()) {
            *free = Some(Write { name, element, at, bytes, value });
        }
    }

    fn write(&mut self, name: &'static str, at: usize, bytes: u8, value: u64) {
        self.write_element(name, 0, at, bytes, value);
    }

    fn call(&mut self, cmd: DeviceCmd) {
        if let Some(free) = self.calls.iter_mut().find(|call| call.is_none()) {
            *free = Some(cmd);
        }
    }

    /// The device calls of the entry that go through one of `slots`, as the live comparison names them.
    pub(crate) fn calls_through(&self, slots: &[usize]) -> Vec<Named> {
        self.calls.iter().flatten().filter(|cmd| slots.contains(&cmd.slot())).map(DeviceCmd::fields).collect()
    }

    /// The stores and the result the title body left differently.
    pub(crate) fn drift(&self, mem: &dyn Memory, name: &'static str, result: u64) -> Vec<Drift> {
        let mut native = Fields::new();
        let mut xbox = Fields::new();
        for write in self.writes.iter().flatten() {
            native.push((write.name, write.element, write.value));
            xbox.push((write.name, write.element, write.read(mem)));
        }
        if let Some(value) = self.result {
            native.push(("result", 0, value));
            xbox.push(("result", 0, result));
        }
        compare_all(vec![(name, native)], vec![(name, xbox)]).err().unwrap_or_default()
    }
}

/// The words an entry both reads and rewrites, as they were when it was entered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Before {
    pub header: u32,
    pub dirty: u64,
    pub pool: u8,
}

fn context_at(class: ContextClass, buffer: u64) -> usize {
    (buffer as usize).wrapping_sub(class.command_buffer())
}

const fn coded_index(code: u64) -> usize {
    (code as u16 >> 2) as usize
}

fn context_of(kind: Step4bKind, args: [u64; 6]) -> Option<usize> {
    match kind {
        Step4bKind::CbvAt(class)
        | Step4bKind::CbvAtRingAddress(class)
        | Step4bKind::CbvFromData(class)
        | Step4bKind::SrvBufferAt(class)
        | Step4bKind::UavBufferAt(class)
        | Step4bKind::SrvFromData(class) => Some(context_at(class, args[0])),
        _ => None,
    }
}

struct CbvSlot {
    context: usize,
    index: usize,
}

impl CbvSlot {
    fn coded(class: ContextClass, buffer: u64, code: u64) -> Self {
        Self { context: context_at(class, buffer), index: coded_index(code) }
    }

    fn of(kind: Step4bKind, args: [u64; 6]) -> Option<Self> {
        match kind {
            Step4bKind::CbvAt(class) | Step4bKind::CbvAtRingAddress(class) => Some(Self::coded(class, args[0], args[1])),
            Step4bKind::CbvFromData(class) => Some(Self { context: context_at(class, args[0]), index: args[1] as usize }),
            _ => None,
        }
    }

    fn record(&self) -> usize {
        self.context.wrapping_add(ctx_field::CBV_RECORDS).wrapping_add(self.index.wrapping_mul(cbv_record::SIZE))
    }

    fn kept(&self) -> usize {
        self.context.wrapping_add(ctx_field::KEPT_CBV).wrapping_add(self.index.wrapping_mul(8))
    }

    fn table_entry(&self) -> usize {
        self.context.wrapping_add(ctx_field::CBV_TABLE).wrapping_add(self.index.wrapping_mul(8))
    }
}

struct SrvSlot {
    context: usize,
    record: usize,
    index: usize,
}

impl SrvSlot {
    fn new(class: ContextClass, buffer: u64, index: usize) -> Self {
        let record = (buffer as usize).wrapping_add(view_slot::SRV_RECORDS).wrapping_add(index.wrapping_mul(view_slot::SIZE));
        Self { context: context_at(class, buffer), record, index }
    }

    fn handle<M: Memory + ?Sized>(&self, mem: &M) -> u64 {
        mem.u64(self.record.wrapping_add(view_slot::HANDLE))
    }

    fn table_entry(&self) -> usize {
        self.context.wrapping_add(ctx_field::SRV_TABLE).wrapping_add(self.index.wrapping_mul(8))
    }

    fn kept(&self) -> usize {
        self.context.wrapping_add(ctx_field::KEPT_SRV).wrapping_add(self.index.wrapping_mul(8))
    }

    fn dirty(&self) -> usize {
        self.context.wrapping_add(ctx_field::DIRTY)
    }
}

/// Reads what `effects` needs of the state the entry is about to rewrite.
#[inline(always)]
pub(crate) fn snapshot<M: Memory + ?Sized>(mem: &M, kind: Step4bKind, args: [u64; 6]) -> Before {
    let header = CbvSlot::of(kind, args).map_or(0, |slot| mem.u32(slot.record() + cbv_record::HEADER));
    let dirty = context_of(kind, args).map_or(0, |context| mem.u64(context + ctx_field::DIRTY));
    let pool = if kind == Step4bKind::BufferCreate { mem.u8(args[0] as usize + buffer_field::POOL) } else { 0 };
    Before { header, dirty, pool }
}

fn device_writes_views_itself<M: Memory + ?Sized>(mem: &M, at: &Addresses) -> bool {
    mem.u8(mem.u64(at.device) as usize + device_field::WRITES_VIEWS_ITSELF) != 0
}

#[derive(Default)]
struct ViewDesc([u8; 24]);

impl ViewDesc {
    fn u32(&mut self, at: usize, value: u32) {
        self.0[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn u64(&mut self, at: usize, value: u64) {
        self.0[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }

    fn words(&self) -> [u64; 3] {
        std::array::from_fn(|word| u64::from_le_bytes(std::array::from_fn(|byte| self.0[8 * word + byte])))
    }
}

fn render_target_desc<M: Memory + ?Sized>(mem: &M, texture: usize, params: usize) -> [u64; 3] {
    const DIMENSION: usize = 4;
    const FIRST: usize = 8;
    const LAST: usize = 0x10;
    let mut desc = ViewDesc::default();
    let asked = mem.u8(params + target_view::PARAM_FORMAT);
    let format = if asked == 0 { mem.u8(texture + texture_field::FORMAT) } else { asked };
    desc.u32(0, format as u32);
    let multisampled = mem.u8(texture + texture_field::MULTISAMPLED) != 0;
    let layered = mem.u16(texture + texture_field::ARRAY_SIZE) >= 2;
    let sliced = |desc: &mut ViewDesc, dimension| {
        desc.u32(DIMENSION, dimension);
        desc.u64(FIRST, mem.u64(params));
        desc.u32(LAST, mem.u32(params + 8));
    };
    match (mem.u8(texture + texture_field::KIND), multisampled, layered) {
        (1 | 2, false, false) => {
            desc.u32(DIMENSION, 4);
            desc.u32(FIRST, mem.u32(params));
        }
        (1 | 2, false, true) => sliced(&mut desc, 5),
        (1 | 2, true, false) => desc.u32(DIMENSION, 6),
        (1 | 2, true, true) => {
            desc.u32(DIMENSION, 7);
            desc.u64(FIRST, mem.u64(params + 4));
        }
        (texture_field::KIND_3D, ..) => sliced(&mut desc, 8),
        (0, ..) => desc.u32(DIMENSION, 2),
        _ => {}
    }
    desc.words()
}

fn depth_stencil_desc<M: Memory + ?Sized>(mem: &M, texture: usize, params: usize) -> [u64; 3] {
    const DIMENSION: usize = 4;
    const FLAGS: usize = 8;
    const FIRST: usize = 0xc;
    const LAST: usize = 0x14;
    let mut desc = ViewDesc::default();
    let format = mem.u8(texture + texture_field::FORMAT);
    let has_stencil = matches!(format, FORMAT_D24_UNORM_S8 | FORMAT_D32_FLOAT_S8X24) as u8;
    let stencil_flag = has_stencil & mem.u8(params + target_view::PARAM_STENCIL_FLAG);
    desc.u32(0, format as u32);
    desc.u32(FLAGS, mem.u8(params + target_view::PARAM_DEPTH_FLAGS) as u32 + 2 * stencil_flag as u32);
    let multisampled = mem.u8(texture + texture_field::MULTISAMPLED) != 0;
    let layered = mem.u8(texture + texture_field::KIND) != texture_field::KIND_3D && mem.u16(texture + texture_field::ARRAY_SIZE) >= 2;
    match (multisampled, layered) {
        (false, false) => {
            desc.u32(DIMENSION, 3);
            desc.u32(FIRST, mem.u32(params));
        }
        (false, true) => {
            desc.u32(DIMENSION, 4);
            desc.u64(FIRST, mem.u64(params));
            desc.u32(LAST, mem.u32(params + 8));
        }
        (true, false) => desc.u32(DIMENSION, 5),
        (true, true) => {
            desc.u32(DIMENSION, 6);
            desc.u64(FIRST, mem.u64(params + 4));
        }
    }
    desc.words()
}

struct Rewrite {
    base: u64,
    offset: u64,
    size: u64,
}

impl Rewrite {
    fn at(base: u64, offset: u64, size: u64) -> Self {
        Self { base, offset: offset as u32 as u64, size }
    }

    fn at_ring_address<M: Memory + ?Sized>(mem: &M, at: &Addresses, address: u64, size: u64) -> Self {
        let base = mem.u64(at.ring_address_base);
        Self::at(base, address.wrapping_sub(base), size)
    }
}

#[inline(always)]
fn write_cbv<M: Memory + ?Sized>(
    mem: &M,
    at: &Addresses,
    before: &Before,
    slot: &CbvSlot,
    to: Rewrite,
    mut write: impl FnMut(&'static str, usize, u8, u64),
) -> (usize, Option<CbvView>) {
    let record = slot.record();
    let header = (before.header & cbv_record::HEADER_KEPT) | cbv_record::HEADER_RING;
    let location = to.base.wrapping_add(to.offset);
    let rounded = (to.size as u32).wrapping_add(0xf);
    let handle = mem.u64(record + cbv_record::HANDLE);
    let device_writes = device_writes_views_itself(mem, at);
    write("count", record + cbv_slot::COUNT, 4, (to.size >> 4) as u32 as u64);
    write("header", record + cbv_record::HEADER, 2, header as u16 as u64);
    write("offset", record + cbv_slot::OFFSET, 4, to.offset as u32 as u64);
    write("resource", record + cbv_record::RESOURCE, 8, 0);
    let view = if device_writes {
        Some(CbvView { location, size: rounded & !0xf, handle })
    } else {
        write("view", handle as usize, 8, location.wrapping_add(INLINE_VIEW_TAG));
        write("view_size", handle as usize + 8, 8, INLINE_VIEW_SIZE_TAG | (rounded >> 4) as u64);
        None
    };
    (record, view)
}

fn rewrite_cbv<M: Memory + ?Sized>(mem: &M, at: &Addresses, effects: &mut Effects, before: &Before, slot: &CbvSlot, to: Rewrite) -> usize {
    let (record, view) = write_cbv(mem, at, before, slot, to, |name, at, bytes, value| effects.write(name, at, bytes, value));
    if let Some(view) = view {
        effects.call(view.command());
    }
    record
}

#[inline(always)]
fn emit_cbv_at<M: Memory + ?Sized>(
    mem: &M,
    at: &Addresses,
    slot: &CbvSlot,
    code: u64,
    to: Rewrite,
    before: &Before,
    mut write: impl FnMut(&'static str, usize, u8, u64),
) -> Option<CbvView> {
    let (record, view) = write_cbv(mem, at, before, slot, to, &mut write);
    write("dirty", slot.context + ctx_field::DIRTY, 8, before.dirty | (ctx_field::CBV_DIRTY << (code & 3)));
    write("slot", slot.table_entry(), 8, record as u64);
    view
}

fn translated<M: Memory + ?Sized>(mem: &M, at: &Addresses, address: u64) -> u64 {
    let base = mem.u64(at.remap_base);
    if base <= address && address < base.wrapping_add(mem.u64(at.remap_len)) {
        address.wrapping_sub(base).wrapping_add(mem.u64(at.remap_to))
    } else {
        address
    }
}

fn format_entry<M: Memory + ?Sized>(mem: &M, table: usize, format: u8) -> u32 {
    if format as i8 <= 0 { 0 } else { mem.u32(table + 4 * (format as usize - 1)) }
}

fn buffer_resource<M: Memory + ?Sized>(mem: &M, at: &Addresses, width: u64, flags: u32) -> [u64; 7] {
    let samples = mem.u64(at.buffer_samples);
    [1, 0, width, BUFFER_SHAPE, samples, samples, flags as u64]
}

struct BufferView {
    format: u8,
    address: u64,
    size: u64,
    stride: u64,
}

impl BufferView {
    const fn raw_words(address: u64, size: u64) -> Self {
        Self { format: FORMAT_RAW, address, size, stride: 0 }
    }

    fn head(&self) -> u64 {
        self.format as u64 | BUFFER_DIMENSION << 32
    }

    fn counted(&self, each: u64) -> u64 {
        let elements = if each == 0 { 1 } else { (self.size / each) as u32 };
        elements as u64 | (self.stride as u32 as u64) << 32
    }

    fn raw(&self) -> u64 {
        (self.format == FORMAT_RAW && self.stride == 0) as u64
    }

    fn format_bytes<M: Memory + ?Sized>(&self, mem: &M, at: &Addresses) -> u32 {
        format_entry(mem, at.format_bits, self.format) >> 3
    }

    fn shader<M: Memory + ?Sized>(&self, mem: &M, at: &Addresses) -> [u64; 8] {
        let each = if self.stride != 0 { self.stride } else { self.format_bytes(mem, at) as u64 };
        let layout = format_entry(mem, at.format_layouts, self.format) as u64;
        [self.head(), SHADER_MAPPING, 0, self.counted(each), self.raw(), translated(mem, at, self.address), layout, 0]
    }

    fn placed_shader<M: Memory + ?Sized>(&self, mem: &M, at: &Addresses, handle: u64) -> DeviceCmd {
        DeviceCmd::PlacedView { unordered: false, resource: buffer_resource(mem, at, self.size, 0), view: self.shader(mem, at), handle }
    }

    #[inline(always)]
    fn named<M: Memory + ?Sized>(&self, mem: &M, at: &Addresses) -> Option<DynSlot> {
        if mem.u64(at.buffer_samples) != BUFFER_SAMPLES {
            return None;
        }
        let address = translated(mem, at, self.address);
        DynSlot::buffer(address, self.size, self.stride as u32, self.format, self.format_bytes(mem, at), self.raw() != 0)
    }

    fn unordered<M: Memory + ?Sized>(&self, mem: &M, at: &Addresses) -> [u64; 8] {
        let each = if self.stride != 0 { self.stride as u32 } else { self.format_bytes(mem, at) };
        [self.head(), 0, self.counted(each as u64), 0, self.raw(), self.address, 0, 0]
    }
}

struct BufferShape {
    bytes: u32,
    padded: u32,
    usage: u16,
}

fn buffer_shape<M: Memory + ?Sized>(mem: &M, buffer: usize) -> BufferShape {
    let stride = mem.u16(buffer + buffer_field::STRIDE) & buffer_field::STRIDE_BITS;
    let bytes = (stride as u32).wrapping_mul(mem.u32(buffer + buffer_field::ELEMENTS));
    let usage = mem.u16(buffer + buffer_field::USAGE);
    let padded = if usage & buffer_field::USAGE_PADDED != 0 { bytes.wrapping_add(0xf) & !0xf } else { bytes };
    BufferShape { bytes, padded, usage }
}

fn buffer_is_placed<M: Memory + ?Sized>(mem: &M, at: &Addresses, buffer: usize) -> bool {
    if mem.u16(buffer + buffer_field::POOL_INDEX).wrapping_sub(1) < mem.u16(at.pool_count) {
        return true;
    }
    let usage = mem.u16(buffer + buffer_field::USAGE);
    let pool = (mem.u8(buffer + buffer_field::POOL) >> 3) & 3;
    (usage == buffer_field::USAGE_PLACED_ALONE || usage & buffer_field::USAGE_PLACED != 0) && pool.wrapping_sub(1) < 2
}

fn buffer_given<M: Memory + ?Sized>(mem: &M, init: usize) -> u64 {
    if init == 0 { 0 } else { mem.u64(init + buffer_field::INIT_ADDRESS) }
}

fn buffer_placement<M: Memory + ?Sized>(mem: &M, at: &Addresses, buffer: usize, address: u64) -> Option<DeviceCmd> {
    let shape = buffer_shape(mem, buffer);
    let usage = shape.usage as u32;
    let mut desc = [0; 8];
    desc[..7].copy_from_slice(&buffer_resource(mem, at, shape.padded as u64, (usage << 13 | usage >> 5) & BUFFER_UNORDERED));
    buffer_is_placed(mem, at, buffer).then_some(DeviceCmd::PlacedResource {
        address: translated(mem, at, address),
        desc,
        state: STATE_UNSET,
        clear: 0,
        iid: at.resource_iid as u64,
        out: (buffer + buffer_field::RESOURCE) as u64,
    })
}

fn buffer_kept<M: Memory + ?Sized>(mem: &M, at: &Addresses, effects: &mut Effects, args: [u64; 6], before: &Before, address: u64) {
    let buffer = args[0] as usize;
    let shape = buffer_shape(mem, buffer);
    let owned = if buffer_given(mem, args[1] as usize) != 0 { 0 } else { buffer_field::POOL_OWNS_BYTES };
    effects.write("pool", buffer + buffer_field::POOL, 1, (before.pool | owned) as u64);
    if !buffer_is_placed(mem, at, buffer) {
        effects.write("resource", buffer + buffer_field::RESOURCE, 8, 0);
    }
    effects.write("address", buffer + buffer_field::ADDRESS, 8, address);
    let location = translated(mem, at, address);
    if shape.usage & buffer_field::USAGE_VIEWED == 0 {
        effects.write("view", buffer + buffer_field::VIEW, 8, location);
        return;
    }
    let handle = mem.u64(buffer + buffer_field::VIEW);
    if device_writes_views_itself(mem, at) {
        effects.call(DeviceCmd::ConstantBufferView { location, size: shape.padded, handle });
    } else {
        effects.write("view_location", handle as usize, 8, location.wrapping_add(INLINE_VIEW_TAG));
        effects.write("view_size", handle as usize + 8, 8, INLINE_VIEW_SIZE_TAG | (shape.padded as u64 + 0xf) >> 4);
    }
}

/// What the entry of `kind` called with `args` does itself, written into `effects`, or `false` on the one path left to the
/// title: a texture placed from its info. `bound` is the value the entry gets from a title
/// allocator: the view handle of a target view, the ring bytes of a slot filled from data, the
/// bytes of a buffer.
#[inline(always)]
pub(crate) fn effects<M: Memory + ?Sized>(
    mem: &M,
    at: &Addresses,
    kind: Step4bKind,
    args: [u64; 6],
    before: &Before,
    bound: u64,
    effects: &mut Effects,
) -> bool {
    let [a, b, c, d, e, f] = args;
    match kind {
        Step4bKind::ShaderResourceView => effects.call(DeviceCmd::ShaderResourceView { resource: a, desc: b, handle: c }),
        Step4bKind::UnorderedAccessView => {
            effects.call(DeviceCmd::UnorderedAccessView { resource: a, counter: 0, desc: b, handle: c });
        }
        Step4bKind::Sampler => effects.call(DeviceCmd::Sampler { desc: a, handle: b }),
        Step4bKind::Publish if b as u32 == 0 => {}
        Step4bKind::Publish => effects.call(published(mem, at, a)),
        Step4bKind::RenderTargetView | Step4bKind::DepthStencilView => {
            let view = a as usize;
            let texture = mem.u64(view + target_view::TEXTURE) as usize;
            let resource = mem.u64(texture + texture_field::RESOURCE);
            effects.write("handle", view + target_view::HANDLE, 8, bound);
            effects.call(if kind == Step4bKind::RenderTargetView {
                DeviceCmd::RenderTargetView { resource, desc: render_target_desc(mem, texture, b as usize), handle: bound }
            } else {
                DeviceCmd::DepthStencilView { resource, desc: depth_stencil_desc(mem, texture, b as usize), handle: bound }
            });
        }
        Step4bKind::CbvFromData(_) => {
            let Some(slot) = CbvSlot::of(kind, args) else { return false };
            let to = Rewrite { base: mem.u64(at.ring_gpu_base), offset: bound.wrapping_sub(mem.u64(at.ring_base)), size: d };
            let record = rewrite_cbv(mem, at, effects, before, &slot, to);
            effects.result = Some(record as u64);
        }
        Step4bKind::TextureDefaultView => {
            let texture = a as usize;
            if mem.u32(texture + texture_field::PLACED_SIZE) != 0 {
                return false;
            }
            let record = mem.u64(texture + texture_field::VIEW_RECORD) as usize;
            let from = mem.u64(at.default_views + 8 * mem.u8(texture + texture_field::KIND) as usize);
            let to = mem.u64(record + view_record::HANDLE);
            if device_writes_views_itself(mem, at) {
                effects.call(DeviceCmd::CopyDescriptors { count: 1, to, from, kind: 0 });
            } else {
                for word in 0..view_record::WORDS {
                    effects.write_element("view", word as u32, to as usize + 8 * word, 8, mem.u64(from as usize + 8 * word));
                }
            }
        }
        Step4bKind::PlacedSrv => effects.call(DeviceCmd::PlacedViewAt { resource: a, view: b, handle: c }),
        Step4bKind::UavBufferAt(class) => {
            let context = context_at(class, a);
            let index = coded_index(b);
            let record = (a as usize).wrapping_add(view_slot::UAV_RECORDS).wrapping_add(index * view_slot::SIZE);
            let view = BufferView { format: f as u8, address: c, size: d, stride: e }.unordered(mem, at);
            let resource = buffer_resource(mem, at, d, BUFFER_UNORDERED);
            effects.call(DeviceCmd::PlacedView { unordered: true, resource, view, handle: mem.u64(record + view_slot::HANDLE) });
            effects.write("slot", context + ctx_field::UAV_TABLE + 8 * index, 8, record as u64);
            effects.write("dirty", context + ctx_field::DIRTY, 8, before.dirty | (ctx_field::UAV_DIRTY << (b & 3)));
        }
        Step4bKind::GraphicsSrvCallback => return false,
        Step4bKind::BufferCreate => {
            let given = buffer_given(mem, b as usize);
            let address = if given != 0 { given } else { bound };
            if let Some(place) = buffer_placement(mem, at, a as usize, address) {
                effects.call(place);
            }
            buffer_kept(mem, at, effects, args, before, address);
            effects.result = Some(1);
        }
        Step4bKind::CbvAt(_) | Step4bKind::CbvAtRingAddress(_) | Step4bKind::SrvBufferAt(_) | Step4bKind::SrvFromData(_) => {
            unreachable!("a directly written slot has no planned effects")
        }
    }
    true
}

#[inline(always)]
fn published<M: Memory + ?Sized>(mem: &M, at: &Addresses, handle: u64) -> DeviceCmd {
    DeviceCmd::CopyDescriptors { count: 1, to: handle.wrapping_add(mem.u64(at.sampler_distance)), from: handle, kind: 1 }
}

/// The value the title's allocator handed the entry, read back from where the entry kept it.
fn bound_after(mem: &dyn Memory, kind: Step4bKind, args: [u64; 6]) -> u64 {
    match kind {
        Step4bKind::RenderTargetView | Step4bKind::DepthStencilView => mem.u64(args[0] as usize + target_view::HANDLE),
        Step4bKind::CbvFromData(_) => CbvSlot::of(kind, args).map_or(0, |slot| mem.u64(slot.kept())),
        Step4bKind::BufferCreate => mem.u64(args[0] as usize + buffer_field::ADDRESS),
        _ => 0,
    }
}

/// What the native body would have done on the call the title body just finished with `result`, or
/// `None` where the title left the entry on a path the native body leaves to it or could not finish.
pub(crate) fn expected(
    mem: &dyn Memory,
    at: &Addresses,
    kind: Step4bKind,
    args: [u64; 6],
    before: &Before,
    result: u64,
) -> Option<Effects> {
    if kind == Step4bKind::BufferCreate && kind.returned(result) == 0 {
        return None;
    }
    let [a, b, c, d, e, f] = args;
    match kind {
        Step4bKind::CbvAt(class) => Some(expected_cbv_at(mem, at, class, a, b, Rewrite::at(c, d, e), before)),
        Step4bKind::CbvAtRingAddress(class) => {
            Some(expected_cbv_at(mem, at, class, a, b, Rewrite::at_ring_address(mem, at, c, d), before))
        }
        Step4bKind::SrvBufferAt(class) => {
            let slot = SrvSlot::new(class, a, coded_index(b));
            let view = BufferView { format: f as u8, address: c, size: d, stride: e };
            let mut planned = Effects::default();
            planned.call(view.placed_shader(mem, at, slot.handle(mem)));
            planned.write("slot", slot.table_entry(), 8, slot.record as u64);
            planned.write("dirty", slot.dirty(), 8, before.dirty | (ctx_field::SRV_DIRTY << (b & 3)));
            Some(planned)
        }
        Step4bKind::SrvFromData(class) => {
            let slot = SrvSlot::new(class, a, b as usize);
            let view = BufferView::raw_words(mem.u64(slot.kept()), d);
            let mut planned = Effects { result: Some(slot.record as u64), ..Effects::default() };
            planned.call(view.placed_shader(mem, at, slot.handle(mem)));
            Some(planned)
        }
        _ => {
            let mut planned = Effects::default();
            effects(mem, at, kind, args, before, bound_after(mem, kind, args), &mut planned).then_some(planned)
        }
    }
}

fn expected_cbv_at(
    mem: &dyn Memory,
    at: &Addresses,
    class: ContextClass,
    buffer: u64,
    code: u64,
    to: Rewrite,
    before: &Before,
) -> Effects {
    let mut planned = Effects::default();
    let slot = CbvSlot::coded(class, buffer, code);
    if let Some(view) = emit_cbv_at(mem, at, &slot, code, to, before, |name, at, bytes, value| {
        planned.write(name, at, bytes, value);
    }) {
        planned.call(view.command());
    }
    planned
}

/// Taps the function table of each device the entry of `kind` calls, and tells whether its calls are heard.
///
/// # Safety
/// The device globals of `at` must each be null or point at a live title device.
pub(crate) unsafe fn tap_device(mem: &dyn Memory, at: &Addresses, kind: Step4bKind) -> bool {
    let tapped = |global: usize| {
        let device = mem.u64(global) as usize;
        let table = if device == 0 { 0 } else { mem.u64(device) as usize };
        table != 0 && unsafe { DeviceTap::install(table) }
    };
    tapped(at.device) && (kind != Step4bKind::BufferCreate || tapped(at.placing_device))
}

const RETAIL_RING_ALIGNMENT: u32 = 0x10;

/// Everything a native entry needs at run time.
#[derive(Clone, Copy)]
pub struct Step4bRuntime {
    pub title: Step4bTitle,
    pub at: Addresses,
    pub bridge: Step4bBridge,
}

static RUNTIME: OnceLock<Step4bRuntime> = OnceLock::new();

pub fn on_ring_descriptor_retirement(retire: fn(u64)) {
    ring::on_descriptor_retirement(retire);
}

#[inline]
fn ring_cpu_addresses<M: Memory + ?Sized>(
    mem: &M, at: &Addresses, address: u64, bytes: u64, constant: bool,
) -> [Option<u64>; 2] {
    if constant {
        let cpu = mem.u64(at.ring_base);
        return [mem.u64(at.ring_gpu_base), mem.u64(at.ring_address_base)].map(|base| {
            (base != 0).then_some(())?;
            cpu.checked_add(address.checked_sub(base)?)
        });
    }
    let (base, to, len) = (mem.u64(at.remap_base), mem.u64(at.remap_to), mem.u64(at.remap_len));
    let remapped = address.checked_sub(to)
        .filter(|past| past.checked_add(bytes).is_some_and(|end| end <= len))
        .and_then(|past| base.checked_add(past));
    let direct = address < base || address >= base.wrapping_add(len) || base == to;
    [remapped, direct.then_some(address)]
}

pub fn with_ring_descriptor_chain(
    address: u64, bytes: u64, constant: bool, publish: &mut dyn FnMut(&std::sync::atomic::AtomicU64, &std::sync::atomic::AtomicU64),
) -> bool {
    let Some(rt) = RUNTIME.get() else { return false };
    let mem = unsafe { ProcessMemory::new() };
    ring_cpu_addresses(&mem, &rt.at, address, bytes, constant).into_iter().flatten()
        .any(|cpu| ring::with_descriptor_chain(cpu, bytes, publish) || frame_lists::with_views(cpu, bytes, publish))
}

pub fn ring_tail_live(address: u64, bytes: u32, constant: bool, generation: u64) -> bool {
    let Some(rt) = RUNTIME.get() else { return false };
    let mem = unsafe { ProcessMemory::new() };
    let addresses = ring_cpu_addresses(&mem, &rt.at, address, u64::from(bytes), constant);
    if ring::certifies(generation) {
        ring::stands(addresses, generation)
    } else {
        frame_tails::stands(addresses, generation)
    }
}

/// Whether an allocation of `generation` ends in a certified tail right past the `bytes` at `address`.
pub fn ring_tail_proven(address: u64, bytes: u32, constant: bool, generation: u64) -> bool {
    let Some(rt) = RUNTIME.get() else { return false };
    let mem = unsafe { ProcessMemory::new() };
    ring_cpu_addresses(&mem, &rt.at, address, u64::from(bytes), constant).into_iter().flatten()
        .any(|cpu| ring::tail_generation(cpu, bytes).or_else(|| frame_tails::tail_generation(cpu, bytes)) == Some(generation))
}

#[inline]
fn tail_of(start: u64, len: u32, slot: DynSlot) -> Result<(u64, dynslots::TailOwner), Tally> {
    if let Some(generation) = ring::tail_generation(start, len) {
        return Ok((generation, dynslots::TailOwner::Ring));
    }
    frame_tail_of(start, len, slot)
}

#[inline(never)]
fn frame_tail_of(start: u64, len: u32, slot: DynSlot) -> Result<(u64, dynslots::TailOwner), Tally> {
    if slot.stride == 0 && slot.kind & dynslots::KIND_RAW == 0 {
        return Err(Tally::Typed);
    }
    let tail = frame_tails::certified(start, len).ok_or(Tally::Uncertified)?;
    if !tail.used.holds_lists() {
        return Ok((tail.generation, dynslots::TailOwner::FrameHeap));
    }
    if !tail.is_cleared() {
        if !frame_lists::clear_card_tail(slot.address + u64::from(len)) {
            return Err(Tally::ClearRefused);
        }
        tail.note_cleared();
    }
    Ok((tail.generation, dynslots::TailOwner::List))
}

/// Why a range the title bound has no certified tail and is not on one page of the upload ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeSource {
    OutsideRing,
    AliasMiss,
    PageCross,
    InteriorSlice,
    InstanceList,
}

/// Where the `bytes` at `address` lie among the title's transient allocators.
pub fn range_source(address: u64, bytes: u64) -> RangeSource {
    let Some(rt) = RUNTIME.get() else { return RangeSource::OutsideRing };
    let mem = unsafe { ProcessMemory::new() };
    let places = |constant| ring_cpu_addresses(&mem, &rt.at, address, bytes, constant).into_iter().flatten();
    source_among(places(false), places(true), bytes)
}

fn source_among(views: impl Iterator<Item = u64>, constants: impl Iterator<Item = u64>, bytes: u64) -> RangeSource {
    for cpu in views {
        match frame_tails::used_at(cpu) {
            Some(FrameUse::Certified) => return RangeSource::InteriorSlice,
            Some(FrameUse::Lists | FrameUse::CardLists) => return RangeSource::InstanceList,
            None if ring::holds_page(cpu, bytes) => return RangeSource::InteriorSlice,
            None if ring::holds_start(cpu) => return RangeSource::PageCross,
            None => {}
        }
    }
    if constants.into_iter().any(ring::holds_start) { RangeSource::AliasMiss } else { RangeSource::OutsideRing }
}

impl Step4bRuntime {
    #[inline(always)]
    unsafe fn bind(&self, kind: Step4bKind, args: [u64; 6]) -> u64 {
        let handle = |take: HandleFn| {
            let mut handle = 0;
            unsafe { take(&raw mut handle) };
            handle
        };
        match kind {
            Step4bKind::RenderTargetView => handle(self.title.rtv_handle),
            Step4bKind::DepthStencilView => handle(self.title.dsv_handle),
            Step4bKind::CbvFromData(class) => {
                let (take, keep) = match class {
                    ContextClass::Gfx => (self.title.gfx_ring_take, self.title.gfx_keep_cbv),
                    ContextClass::Compute => (self.title.compute_ring_take, self.title.compute_keep_cbv),
                };
                let context = context_at(class, args[0]) as *mut u8;
                let (data, bytes) = (args[2] as *const u8, args[3] as usize);
                unsafe {
                    let taken = ring::upload_constants(take, context, data, bytes);
                    if taken.is_null() {
                        return 0;
                    }
                    keep(context, args[1], taken, 0);
                    taken as u64
                }
            }
            _ => 0,
        }
    }

    #[inline(always)]
    unsafe fn perform(&self, effects: &Effects) {
        for write in effects.writes.iter().flatten() {
            unsafe { write.apply() };
        }
        for cmd in effects.calls.iter().flatten() {
            unsafe { cmd.send(&self.bridge, self.device(cmd)) };
        }
    }

    #[inline(always)]
    unsafe fn fill_constants(&self, effects: &Effects, bound: u64) {
        for write in effects.writes.iter().flatten() {
            unsafe { write.apply() };
        }
        for cmd in effects.calls.iter().flatten() {
            let named = match *cmd {
                DeviceCmd::ConstantBufferView { location, size, handle } => unsafe {
                    self.show_slot(handle, DynSlot::constant(location, size), Some(bound), true)
                },
                _ => false,
            };
            if !named {
                unsafe { cmd.send(&self.bridge, self.device(cmd)) };
            }
        }
    }

    #[inline(always)]
    unsafe fn show_slot(&self, handle: u64, slot: Option<DynSlot>, start: Option<u64>, ring: bool) -> bool {
        let Some(slot) = slot.filter(|_| dynslots::on()) else { return false };
        let element = if slot.stride != 0 { slot.stride } else { (slot.kind >> dynslots::KIND_TEXEL_SHIFT & 0xff).max(1) };
        let len = slot.bytes / element * element;
        let aligned = slot.address.is_multiple_of(4) && len != 0 && len.is_multiple_of(4);
        if let Some(start) = start {
            let tail = if aligned { tail_of(start, len, slot) } else { Err(Tally::Unaligned) };
            let refusal = match tail {
                Ok((generation, owner)) if unsafe { dynslots::publish_tail(handle, slot, generation, owner) } => return true,
                Ok(_) => Tally::Unpublished,
                Err(why) => why,
            };
            frame_lists::refused(start, refusal);
        }
        (ring || dynslots::checked_reads()) && unsafe { dynslots::write(handle, Some(slot)) }
    }

    #[inline(always)]
    unsafe fn emit_cbv(&self, class: ContextClass, buffer: u64, code: u64, to: Rewrite, by_address: bool) {
        let mem = unsafe { ProcessMemory::new() };
        let slot = CbvSlot::coded(class, buffer, code);
        let before = Before {
            header: mem.u32(slot.record() + cbv_record::HEADER),
            dirty: mem.u64(slot.context + ctx_field::DIRTY),
            pool: 0,
        };
        let base = to.base;
        let view = emit_cbv_at(&mem, &self.at, &slot, code, to, &before, |name, at, bytes, value| {
            unsafe { Write { name, element: 0, at, bytes, value }.apply() };
        });
        if let Some(view) = view {
            let gpu = if by_address { base } else { mem.u64(self.at.ring_gpu_base) };
            let ring = by_address || base != 0 && (base == gpu || base == mem.u64(self.at.ring_address_base));
            let start = view.location.checked_sub(gpu).and_then(|past| mem.u64(self.at.ring_base).checked_add(past));
            if !unsafe { self.show_slot(view.handle, DynSlot::constant(view.location, view.size), start, ring) } {
                let device = mem.u64(self.at.device) as *mut c_void;
                unsafe { view.send(&self.bridge, device) };
            }
        }
    }

    #[inline(always)]
    unsafe fn cbv_at(&self, class: ContextClass, buffer: u64, code: u64, to: Rewrite) {
        unsafe { self.emit_cbv(class, buffer, code, to, false) };
    }

    #[inline(always)]
    unsafe fn cbv_at_ring_address(&self, class: ContextClass, buffer: u64, code: u64, address: u64, size: u64) {
        let mem = unsafe { ProcessMemory::new() };
        unsafe { self.emit_cbv(class, buffer, code, Rewrite::at_ring_address(&mem, &self.at, address, size), true) };
    }

    #[inline(always)]
    unsafe fn srv_buffer_at(&self, class: ContextClass, buffer: u64, code: u64, view: BufferView) {
        let slot = SrvSlot::new(class, buffer, coded_index(code));
        unsafe {
            store(slot.table_entry() as *mut u8, 0, slot.record as u64);
            self.show_buffer(&slot, view);
            let dirty = slot.dirty() as *mut u8;
            store(dirty, 0, load::<u64>(dirty, 0) | (ctx_field::SRV_DIRTY << (code & 3)));
        }
    }

    #[inline(always)]
    unsafe fn srv_from_data(&self, class: ContextClass, buffer: u64, index: u64, data: u64, size: u64) -> u64 {
        let (take, keep) = match class {
            ContextClass::Gfx => (self.title.gfx_ring_take, self.title.gfx_keep_srv),
            ContextClass::Compute => (self.title.compute_ring_take, self.title.compute_keep_srv),
        };
        let Ok(bytes) = u32::try_from(size) else { return 0 };
        let slot = SrvSlot::new(class, buffer, index as usize);
        let context = slot.context as *mut u8;
        unsafe {
            let taken = ring::take_upload(take, context, bytes, RETAIL_RING_ALIGNMENT);
            if taken.is_null() {
                return 0;
            }
            if bytes != 0 {
                std::ptr::copy(data as *const u8, taken, bytes as usize);
            }
            keep(context, index, taken, 0);
            self.show_buffer(&slot, BufferView::raw_words(taken as u64, size));
        }
        slot.record as u64
    }

    #[inline(always)]
    unsafe fn show_buffer(&self, slot: &SrvSlot, view: BufferView) {
        let mem = unsafe { ProcessMemory::new() };
        let handle = slot.handle(&mem);
        if !unsafe { self.show_slot(handle, view.named(&mem, &self.at), Some(view.address), false) } {
            unsafe { self.place_buffer(handle, view.address, view.size, view.stride, view.format) };
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn place_buffer(&self, handle: u64, address: u64, size: u64, stride: u64, format: u8) {
        let mem = unsafe { ProcessMemory::new() };
        let cmd = BufferView { format, address, size, stride }.placed_shader(&mem, &self.at, handle);
        unsafe { cmd.send(&self.bridge, self.device(&cmd)) };
    }

    unsafe fn device(&self, cmd: &DeviceCmd) -> *mut c_void {
        let global = if matches!(cmd, DeviceCmd::PlacedResource { .. }) { self.at.placing_device } else { self.at.device };
        unsafe { load::<*mut c_void>(global as *mut u8, 0) }
    }

    unsafe fn buffer_bytes(&self, buffer: *mut u8, init: *mut u8, shape: &BufferShape) -> *mut u8 {
        let asked = |field| if init.is_null() { std::ptr::null_mut() } else { unsafe { load::<*mut u8>(init, field) } };
        let given = asked(buffer_field::INIT_ADDRESS);
        if !given.is_null() {
            return given;
        }
        unsafe {
            let pool = load::<u8>(buffer, buffer_field::POOL);
            let Some(room) = shape.padded.max(shape.bytes).checked_add(ring::UPLOAD_TAIL_BYTES) else {
                return std::ptr::null_mut();
            };
            let taken = (self.title.buffer_take)(((pool >> 3) & 3) as u32, (pool & 3) as u32, room, buffer_field::ALIGNMENT);
            if taken.is_null() {
                return taken;
            }
            store(buffer, buffer_field::POOL, load::<u8>(buffer, buffer_field::POOL) | buffer_field::POOL_OWNS_BYTES);
            let data = asked(buffer_field::INIT_DATA);
            if !data.is_null() {
                std::ptr::copy(data, taken, (load::<u64>(init, buffer_field::INIT_DATA_LEN) as usize).min(shape.bytes as usize));
            }
            std::ptr::write_bytes(taken.add(shape.bytes as usize), 0, (room - shape.bytes) as usize);
            taken
        }
    }

    unsafe fn create_buffer<M: Memory + ?Sized>(&self, mem: &M, args: [u64; 6]) -> u64 {
        let (buffer, init) = (args[0] as *mut u8, args[1] as *mut u8);
        let before = snapshot(mem, Step4bKind::BufferCreate, args);
        let shape = buffer_shape(mem, buffer as usize);
        let address = unsafe { self.buffer_bytes(buffer, init, &shape) };
        if address.is_null() {
            return 0;
        }
        if let Some(place) = buffer_placement(mem, &self.at, buffer as usize, address as u64) {
            let result = unsafe { place.send(&self.bridge, self.device(&place)) };
            unsafe { (self.title.check_result)(result) };
            if result < 0 {
                let pool = unsafe { load::<u16>(buffer, buffer_field::POOL) };
                if pool as u8 & buffer_field::POOL_OWNS_BYTES != 0 {
                    unsafe { (self.title.buffer_give_back)((pool & 0xff03) as u32, address) };
                }
                return 0;
            }
        }
        if shape.usage & buffer_field::USAGE_VIEWED != 0 {
            let mut handle = 0u64;
            unsafe {
                (self.title.view_handle)(&raw mut handle);
                store(buffer, buffer_field::VIEW, handle);
            }
        }
        let mut effects = Effects::default();
        buffer_kept(mem, &self.at, &mut effects, args, &before, address as u64);
        unsafe { self.perform(&effects) };
        1
    }

    /// Runs the native body of `kind` on the title's arguments and gives the value the entry returns.
    ///
    /// # Safety
    /// `args` must be the arguments of a live call of that title entry, on a title thread.
    #[inline(always)]
    unsafe fn run(&self, kind: Step4bKind, args: [u64; 6]) -> u64 {
        let mem = unsafe { ProcessMemory::new() };
        if kind == Step4bKind::BufferCreate {
            return unsafe { self.create_buffer(&mem, args) };
        }
        if kind == Step4bKind::GraphicsSrvCallback {
            return unsafe { self.graphics_srv_callback(args) };
        }
        let bound = unsafe { self.bind(kind, args) };
        if bound == 0 && matches!(kind, Step4bKind::CbvFromData(_)) {
            return 0;
        }
        let before = snapshot(&mem, kind, args);
        let mut planned = Effects::default();
        if !effects(&mem, &self.at, kind, args, &before, bound, &mut planned) {
            let record = mem.u64(args[0] as usize + texture_field::VIEW_RECORD) as *mut u8;
            return unsafe { (self.title.view_from_info)(record, args[2] as u32, args[1] as u32) };
        }
        if matches!(kind, Step4bKind::CbvFromData(_)) {
            unsafe { self.fill_constants(&planned, bound) };
        } else {
            unsafe { self.perform(&planned) };
        }
        if kind == Step4bKind::Sampler {
            unsafe { self.publish(&mem, args[1]) };
        }
        planned.result.unwrap_or(0)
    }

    unsafe fn graphics_srv_callback(&self, [buffer, code, callback, bytes, stride, format]: [u64; 6]) -> u64 {
        let context = (buffer as usize - ContextClass::Gfx.command_buffer()) as *mut u8;
        let index = (code as u16 >> 2) as usize;
        unsafe {
            if bytes == 0 {
                let table = context.add(ctx_field::SRV_TABLE).cast::<u64>().add(index);
                if table.read() != 0 {
                    table.write(0);
                    let dirty = context.add(ctx_field::DIRTY).cast::<u64>();
                    dirty.write(dirty.read() | (ctx_field::SRV_DIRTY << (code & 3)));
                    (self.title.gfx_keep_srv)(context, index as u64, std::ptr::null_mut(), 1);
                    context.add(0x6200).cast::<u16>().add(index).write(0);
                }
                return 0;
            }

            let Ok(size) = u32::try_from(bytes) else { return 0 };
            let taken = ring::take_upload(self.title.gfx_ring_take, context, size, RETAIL_RING_ALIGNMENT);
            if taken.is_null() {
                return 0;
            }
            let [state, function] = (callback as *const [usize; 2]).read_unaligned();
            if state == 0 {
                let write: unsafe extern "win64" fn(*mut u8, u64) = std::mem::transmute(function);
                write(taken, bytes);
            } else {
                let write: unsafe extern "win64" fn(usize, *mut u8, u64) = std::mem::transmute(function);
                write(state, taken, bytes);
            }
            ring::clear_tail(taken, size);
            let address = taken as u64;
            self.srv_buffer_at(ContextClass::Gfx, buffer, code, BufferView { format: format as u8, address, size: bytes, stride });
            address
        }
    }

    #[inline(always)]
    unsafe fn publish<M: Memory + ?Sized>(&self, mem: &M, handle: u64) {
        let cmd = published(mem, &self.at, handle);
        unsafe { cmd.send(&self.bridge, self.device(&cmd)) };
    }
}

/// The `extern "win64"` entries the detours jump to; each does nothing until the runtime is set.
pub mod entry {
    use super::{BufferView, ContextClass, RUNTIME, Rewrite, Step4bKind};

    #[inline(always)]
    fn run(kind: Step4bKind, args: [u64; 6]) -> u64 {
        RUNTIME.get().map_or(0, |rt| unsafe { rt.run(kind, args) })
    }

    #[inline(always)]
    fn cbv_at(class: ContextClass, buffer: u64, code: u64, base: u64, offset: u64, size: u64) {
        if let Some(rt) = RUNTIME.get() {
            unsafe { rt.cbv_at(class, buffer, code, Rewrite::at(base, offset, size)) };
        }
    }

    #[inline(always)]
    fn cbv_at_ring_address(class: ContextClass, buffer: u64, code: u64, address: u64, size: u64) {
        if let Some(rt) = RUNTIME.get() {
            unsafe { rt.cbv_at_ring_address(class, buffer, code, address, size) };
        }
    }

    #[inline(always)]
    fn srv_buffer_at(class: ContextClass, buffer: u64, code: u64, address: u64, size: u64, stride: u64, format: u64) {
        if let Some(rt) = RUNTIME.get() {
            unsafe { rt.srv_buffer_at(class, buffer, code, BufferView { format: format as u8, address, size, stride }) };
        }
    }

    #[inline(always)]
    fn srv_from_data(class: ContextClass, buffer: u64, slot: u64, data: u64, size: u64) -> u64 {
        let Some(rt) = RUNTIME.get() else { return 0 };
        unsafe { rt.srv_from_data(class, buffer, slot, data, size) }
    }

    pub extern "win64" fn srv_create(resource: u64, desc: u64, handle: u64) {
        run(Step4bKind::ShaderResourceView, [resource, desc, handle, 0, 0, 0]);
    }

    pub extern "win64" fn uav_create(resource: u64, desc: u64, handle: u64) {
        run(Step4bKind::UnorderedAccessView, [resource, desc, handle, 0, 0, 0]);
    }

    pub extern "win64" fn sampler_create(desc: u64, handle: u64) {
        run(Step4bKind::Sampler, [desc, handle, 0, 0, 0, 0]);
    }

    pub extern "win64" fn publish_record(handle: u64, kind: u64) {
        run(Step4bKind::Publish, [handle, kind, 0, 0, 0, 0]);
    }

    pub extern "win64" fn rtv_create(view: u64, params: u64) {
        run(Step4bKind::RenderTargetView, [view, params, 0, 0, 0, 0]);
    }

    pub extern "win64" fn dsv_create(view: u64, params: u64) {
        run(Step4bKind::DepthStencilView, [view, params, 0, 0, 0, 0]);
    }

    pub extern "win64" fn gfx_cbv_slot_at(buffer: u64, code: u64, base: u64, offset: u64, size: u64) {
        cbv_at(ContextClass::Gfx, buffer, code, base, offset, size);
    }

    pub extern "win64" fn compute_cbv_slot_at(buffer: u64, code: u64, base: u64, offset: u64, size: u64) {
        cbv_at(ContextClass::Compute, buffer, code, base, offset, size);
    }

    pub extern "win64" fn gfx_cbv_slot_at_ring_address(buffer: u64, code: u64, address: u64, size: u64) {
        cbv_at_ring_address(ContextClass::Gfx, buffer, code, address, size);
    }

    pub extern "win64" fn compute_cbv_slot_at_ring_address(buffer: u64, code: u64, address: u64, size: u64) {
        cbv_at_ring_address(ContextClass::Compute, buffer, code, address, size);
    }

    pub extern "win64" fn gfx_cbv_slot_from_data(buffer: u64, slot: u64, data: u64, size: u64) -> u64 {
        run(Step4bKind::CbvFromData(ContextClass::Gfx), [buffer, slot, data, size, 0, 0])
    }

    pub extern "win64" fn compute_cbv_slot_from_data(buffer: u64, slot: u64, data: u64, size: u64) -> u64 {
        run(Step4bKind::CbvFromData(ContextClass::Compute), [buffer, slot, data, size, 0, 0])
    }

    pub extern "win64" fn texture_default_view(texture: u64, first: u64, second: u64) -> u64 {
        run(Step4bKind::TextureDefaultView, [texture, first, second, 0, 0, 0])
    }

    pub extern "win64" fn placed_srv_create(resource: u64, view: u64, handle: u64) {
        run(Step4bKind::PlacedSrv, [resource, view, handle, 0, 0, 0]);
    }

    pub extern "win64" fn gfx_srv_callback(buffer: u64, code: u32, callback: u64, bytes: u64, stride: u64, format: u8) -> u64 {
        run(Step4bKind::GraphicsSrvCallback, [buffer, u64::from(code), callback, bytes, stride, u64::from(format)])
    }

    pub extern "win64" fn gfx_srv_slot_buffer_at(buffer: u64, code: u64, address: u64, size: u64, stride: u64, format: u64) {
        srv_buffer_at(ContextClass::Gfx, buffer, code, address, size, stride, format);
    }

    pub extern "win64" fn compute_srv_slot_buffer_at(buffer: u64, code: u64, address: u64, size: u64, stride: u64, format: u64) {
        srv_buffer_at(ContextClass::Compute, buffer, code, address, size, stride, format);
    }

    pub extern "win64" fn gfx_uav_slot_buffer_at(buffer: u64, code: u64, address: u64, size: u64, stride: u64, format: u64) {
        run(Step4bKind::UavBufferAt(ContextClass::Gfx), [buffer, code, address, size, stride, format]);
    }

    pub extern "win64" fn compute_uav_slot_buffer_at(buffer: u64, code: u64, address: u64, size: u64, stride: u64, format: u64) {
        run(Step4bKind::UavBufferAt(ContextClass::Compute), [buffer, code, address, size, stride, format]);
    }

    pub extern "win64" fn gfx_srv_slot_from_data(buffer: u64, slot: u64, data: u64, size: u64) -> u64 {
        srv_from_data(ContextClass::Gfx, buffer, slot, data, size)
    }

    pub extern "win64" fn compute_srv_slot_from_data(buffer: u64, slot: u64, data: u64, size: u64) -> u64 {
        srv_from_data(ContextClass::Compute, buffer, slot, data, size)
    }

    pub extern "win64" fn buffer_create(buffer: u64, init: u64) -> u64 {
        run(Step4bKind::BufferCreate, [buffer, init, 0, 0, 0, 0])
    }
}

/// One title entry of this batch: its address, its export name, its first bytes and what it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step4bTarget {
    pub baked: Baked,
    pub kind: Step4bKind,
}

const fn target(rva: usize, export: &'static str, hex: &str, kind: Step4bKind) -> Step4bTarget {
    Step4bTarget { baked: Baked { rva, export, prologue: prologue(hex) }, kind }
}

pub static NATIVE_TARGETS: [Step4bTarget; 21] = [
    target(
        title_rva::SRV_CREATE,
        "nvi_sga_desc_create_srv_164ee0",
        "564883ec204c89c64989d04889ca488b0d0b4e5f084989f1",
        Step4bKind::ShaderResourceView,
    ),
    target(
        title_rva::UAV_CREATE,
        "nvi_sga_desc_create_uav_16475f0",
        "564883ec304989d14889ca488b0dfe2611074c89c6488b01",
        Step4bKind::UnorderedAccessView,
    ),
    target(
        title_rva::SAMPLER_CREATE,
        "nvi_sga_desc_create_sampler_12b9800",
        "564883ec204889d64889ca488b0dee044a074989f0488b01",
        Step4bKind::Sampler,
    ),
    target(
        title_rva::PUBLISH_RECORD,
        "nvi_sga_desc_publish_record_4ecc830",
        "4883ec284989c985d275228b05bfa77102498d4401ff4983",
        Step4bKind::Publish,
    ),
    target(
        title_rva::RTV_CREATE,
        "nvi_sga_rtv_create_cc2960",
        "5657534883ec40488d5c24204889cf4889d64889d9e8e600",
        Step4bKind::RenderTargetView,
    ),
    target(
        title_rva::DSV_CREATE,
        "nvi_sga_dsv_create_14a6940",
        "5657534883ec40488d5c24284889cf4889d64889d9e8d600",
        Step4bKind::DepthStencilView,
    ),
    target(
        title_rva::GFX_CBV_SLOT_AT,
        "nvi_sga_gfx_cbv_slot_from_address_4da8e70",
        "41565657534883ec380fb7fa89d6488b942480000000c1ef",
        Step4bKind::CbvAt(ContextClass::Gfx),
    ),
    target(
        title_rva::COMPUTE_CBV_SLOT_AT,
        "nvi_sga_cmp_cbv_slot_from_address_4e6d0a0",
        "41565657534883ec380fb7fa89d6488b942480000000c1ef",
        Step4bKind::CbvAt(ContextClass::Compute),
    ),
    target(
        title_rva::GFX_CBV_SLOT_AT_RING_ADDRESS,
        "nvi_sga_gfx_cbv_slot_from_ring_address_4da8e40",
        "4883ec284c89c04c8b05f26283024c894c24204429c04189",
        Step4bKind::CbvAtRingAddress(ContextClass::Gfx),
    ),
    target(
        title_rva::COMPUTE_CBV_SLOT_AT_RING_ADDRESS,
        "nvi_sga_cmp_cbv_slot_from_ring_address_4e6cdf0",
        "4883ec284c89c04c8b05422377024c894c24204429c04189",
        Step4bKind::CbvAtRingAddress(ContextClass::Compute),
    ),
    target(
        title_rva::GFX_CBV_SLOT_FROM_DATA,
        "nvi_sga_gfx_cbv_slot_from_data_4d9f510",
        "4157415641545657534883ec384c89cb4c8da180d8feff4d",
        Step4bKind::CbvFromData(ContextClass::Gfx),
    ),
    target(
        title_rva::COMPUTE_CBV_SLOT_FROM_DATA,
        "nvi_sga_cmp_cbv_slot_from_data_4eeccb0",
        "4157415641545657534883ec384c89ce4c8da100ddfeff4c",
        Step4bKind::CbvFromData(ContextClass::Compute),
    ),
    target(
        title_rva::TEXTURE_DEFAULT_VIEW,
        "nvi_sga_desc_texture_srv_set_min_mip_555eb70",
        "564883ec3089d04889ca488b4928837a080074104489c241",
        Step4bKind::TextureDefaultView,
    ),
    target(
        title_rva::PLACED_SRV_CREATE,
        "nvi_sga_desc_create_placed_srv_4ecc800",
        "564883ec204c89c64989d04889ca488b0debd488034989f1",
        Step4bKind::PlacedSrv,
    ),
    target(
        title_rva::GFX_SRV_SLOT_BUFFER_AT,
        "nvi_sga_gfx_srv_slot_buffer_at_address_4d9dce0",
        "41574156415541545657534881eca0000000c5fb120586e3",
        Step4bKind::SrvBufferAt(ContextClass::Gfx),
    ),
    target(
        title_rva::COMPUTE_SRV_SLOT_BUFFER_AT,
        "nvi_sga_cmp_srv_slot_buffer_at_address_4e32500",
        "41574156415541545657534881eca0000000c5fb1205669b",
        Step4bKind::SrvBufferAt(ContextClass::Compute),
    ),
    target(
        title_rva::GFX_UAV_SLOT_BUFFER_AT,
        "nvi_sga_gfx_uav_slot_buffer_at_address_a71de0",
        "41574156565755534881ec98000000408aac24f80000004c",
        Step4bKind::UavBufferAt(ContextClass::Gfx),
    ),
    target(
        title_rva::COMPUTE_UAV_SLOT_BUFFER_AT,
        "nvi_sga_cmp_uav_slot_buffer_at_address_511f160",
        "415741564154565755534881eca0000000448ab424080100",
        Step4bKind::UavBufferAt(ContextClass::Compute),
    ),
    target(
        title_rva::GFX_SRV_SLOT_FROM_DATA,
        "nvi_sga_gfx_srv_slot_from_data_4d9f200",
        "4157415641545657534881ec980000004d89ce4c8db980d8",
        Step4bKind::SrvFromData(ContextClass::Gfx),
    ),
    target(
        title_rva::COMPUTE_SRV_SLOT_FROM_DATA,
        "nvi_sga_cmp_srv_slot_from_data_4eecb40",
        "4157415641545657534881ec980000004d89ce4c8da100dd",
        Step4bKind::SrvFromData(ContextClass::Compute),
    ),
    target(
        title_rva::BUFFER_CREATE,
        "nvi_sga_gbuf_create_resource_6dc20",
        "41574156565755534881ec980000000fb7410c0fb7690e48",
        Step4bKind::BufferCreate,
    ),
];

/// The native target at `rva`.
pub fn native_target(rva: usize) -> Option<&'static Step4bTarget> {
    NATIVE_TARGETS.iter().find(|target| target.baked.rva == rva)
}

pub(crate) fn is_native_rva(rva: usize) -> bool {
    native_target(rva).is_some()
}

/// The address of the native entry that replaces the title entry at `rva`.
pub fn native_entry(rva: usize) -> Option<usize> {
    let entry = match rva {
        title_rva::SRV_CREATE => entry::srv_create as *const (),
        title_rva::UAV_CREATE => entry::uav_create as *const (),
        title_rva::SAMPLER_CREATE => entry::sampler_create as *const (),
        title_rva::PUBLISH_RECORD => entry::publish_record as *const (),
        title_rva::RTV_CREATE => entry::rtv_create as *const (),
        title_rva::DSV_CREATE => entry::dsv_create as *const (),
        title_rva::GFX_CBV_SLOT_AT => entry::gfx_cbv_slot_at as *const (),
        title_rva::COMPUTE_CBV_SLOT_AT => entry::compute_cbv_slot_at as *const (),
        title_rva::GFX_CBV_SLOT_AT_RING_ADDRESS => entry::gfx_cbv_slot_at_ring_address as *const (),
        title_rva::COMPUTE_CBV_SLOT_AT_RING_ADDRESS => entry::compute_cbv_slot_at_ring_address as *const (),
        title_rva::GFX_CBV_SLOT_FROM_DATA => entry::gfx_cbv_slot_from_data as *const (),
        title_rva::COMPUTE_CBV_SLOT_FROM_DATA => entry::compute_cbv_slot_from_data as *const (),
        title_rva::TEXTURE_DEFAULT_VIEW => entry::texture_default_view as *const (),
        title_rva::PLACED_SRV_CREATE => entry::placed_srv_create as *const (),
        title_rva::GFX_SRV_SLOT_BUFFER_AT => entry::gfx_srv_slot_buffer_at as *const (),
        title_rva::COMPUTE_SRV_SLOT_BUFFER_AT => entry::compute_srv_slot_buffer_at as *const (),
        title_rva::GFX_UAV_SLOT_BUFFER_AT => entry::gfx_uav_slot_buffer_at as *const (),
        title_rva::COMPUTE_UAV_SLOT_BUFFER_AT => entry::compute_uav_slot_buffer_at as *const (),
        title_rva::GFX_SRV_SLOT_FROM_DATA => entry::gfx_srv_slot_from_data as *const (),
        title_rva::COMPUTE_SRV_SLOT_FROM_DATA => entry::compute_srv_slot_from_data as *const (),
        title_rva::BUFFER_CREATE => entry::buffer_create as *const (),
        _ => return None,
    };
    Some(entry as usize)
}

#[cfg(windows)]
pub(crate) unsafe fn install_graphics_upload(base: usize, size: usize, pool: &mut super::DetourPool) -> Result<(), &'static str> {
    const PROLOGUE: [u8; super::sga_record::PROLOGUE_LEN] = prologue("415741564154565755534883ec304889ce89d74881c180d8");
    let target = super::FunctionTarget {
        name: "nvi_sga_gfx_srv_upload_callback_4e51a90",
        offset: title_rva::GFX_SRV_CALLBACK,
        prologue: &PROLOGUE,
        replacement: entry::gfx_srv_callback as *const () as usize,
    };
    if unsafe { super::install_detour(base, size, pool, &target) } != super::RecompStatus::Done {
        return Err("SRV callback entry did not match the supported image");
    }
    Ok(())
}

/// Applies the mode read from `LARP_SGA_STEP4B`.
///
/// # Safety
/// The title image of `size` bytes must be mapped at `base` with no title thread running yet.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize, bridge: Option<Step4bBridge>) -> Report {
    unsafe { apply(mode_from_env(), base, size, bridge) }
}

#[cfg(windows)]
pub(crate) unsafe fn init_state(base: usize, bridge: Step4bBridge) -> Result<(), &'static str> {
    RUNTIME.set(Step4bRuntime {
        title: unsafe { Step4bTitle::from_image(base) },
        at: Addresses::from_image(base),
        bridge,
    }).map_err(|_| "step4b runtime already initialized")
}

/// `Off` touches nothing. `Check` verifies every prologue and wraps each entry in the live per-call
/// comparison of `sga_live`, which always runs the title's own body. `Native` detours the entries
/// onto the bridge, and refuses all of them when one is not the code it was cut from.
///
/// # Safety
/// The title image of `size` bytes must be mapped at `base` with no title thread running yet.
#[cfg(windows)]
pub unsafe fn apply(mode: SgaStep4Mode, base: usize, size: usize, bridge: Option<Step4bBridge>) -> Report {
    use super::{FunctionTarget, RecompStatus};

    let mut report = Report { mode, ..Report::default() };
    if mode == SgaStep4Mode::Off {
        return report;
    }
    let function = |baked: &'static Baked, replacement| FunctionTarget {
        name: baked.export,
        offset: baked.rva,
        prologue: baked.prologue.as_slice(),
        replacement,
    };
    let mut active = 0usize;
    for target in &NATIVE_TARGETS {
        let baked = &target.baked;
        if target.kind.host_owned() {
            tracing::info!(
                rva = format_args!("{:#x}", baked.rva),
                name = baked.export,
                "sga step 4b: skipped host-owned entry (replaced by larp::pieces)"
            );
            continue;
        }
        active += 1;
        match unsafe { super::verify_target(base, size, &function(baked, 0)) } {
            RecompStatus::Done => report.verified += 1,
            status => {
                report.mismatched += 1;
                tracing::warn!(rva = baked.rva, name = baked.export, ?status, "sga step 4b: prologue differs");
            }
        }
    }
    tracing::info!(?mode, verified = report.verified, mismatched = report.mismatched, "sga step 4b: prologues checked");
    if mode.installs_checks() {
        let sites = super::sga_live::STEP4B_SITES;
        report.installed = unsafe { super::sga_live::install(base, size, sites) };
        report.refused = active.saturating_sub(report.installed);
        tracing::info!(installed = report.installed, refused = report.refused, "sga step 4b: live per-call checks installed");
        return report;
    }
    if report.mismatched != 0 {
        tracing::warn!(mismatched = report.mismatched, "sga step 4b: native refused, an entry is not the code the targets were cut from");
        return report;
    }
    let Some(bridge) = bridge else {
        tracing::warn!("sga step 4b: native refused, no host bridge");
        return report;
    };
    let Some(mut pool) = super::DetourPool::new(base) else {
        tracing::warn!("sga step 4b: native refused, no stub memory near the image");
        return report;
    };
    if unsafe { init_state(base, bridge) }.is_err() {
        tracing::warn!("sga step 4b: native refused, already applied");
        return report;
    }
    for target in &NATIVE_TARGETS {
        if target.kind.host_owned() {
            continue;
        }
        let baked = &target.baked;
        let Some(replacement) = native_entry(baked.rva) else {
            report.refused += 1;
            continue;
        };
        match unsafe { super::install_detour(base, size, &mut pool, &function(baked, replacement)) } {
            RecompStatus::Done => report.installed += 1,
            status => {
                report.refused += 1;
                tracing::warn!(rva = baked.rva, name = baked.export, ?status, "sga step 4b: detour refused");
            }
        }
    }
    tracing::info!(installed = report.installed, refused = report.refused, "sga step 4b: native entries installed");
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sga_record::{PROLOGUE_LEN, baked_targets};
    use crate::{sga_step3, sga_step4};
    use std::cell::RefCell;
    use std::collections::BTreeSet;

    const MANIFEST: &str = include_str!("../testdata/sga_step1_to_step4b_detours.json");
    const SAMPLER_DISTANCE: u64 = 0x40_0000;
    const RING_GPU_BASE: u64 = 0x9_0000_0000;
    const RING_ADDRESS_BASE: u64 = 0x7_0000_0100;
    const RING_BASE: u64 = 0x5_0000_0000;
    const RESOURCE: u64 = 0x4e50_0000;
    const DESC: u64 = 0xde5c_0000;
    const HANDLE: u64 = 0x4a4d_1e00;
    const CONTEXT_BYTES: usize = 0x1_3000;
    const VIEW_SLOT_BYTES: usize = 0x4_2000;
    const VIEW_FROM_INFO_RESULT: u64 = 0x77;
    const REMAP_BASE: u64 = 0x6_0000_0000;
    const REMAP_LEN: u64 = 0x1000_0000;
    const REMAP_TO: u64 = 0xa_0000_0000;
    const SAMPLES: u64 = 0x5_0000_0001;
    const SHAPE: u64 = 0x1_0001_0000_0001;
    const PLACED: u64 = 0x91ac_ed00;

    fn block(bytes: usize) -> usize {
        Box::leak(vec![0u64; bytes.div_ceil(8)].into_boxed_slice()).as_mut_ptr() as usize
    }

    fn poke<T>(at: usize, value: T) {
        unsafe { (at as *mut T).write_unaligned(value) }
    }

    fn peek<T: Copy>(at: usize) -> T {
        unsafe { (at as *const T).read_unaligned() }
    }

    fn peek_words<const N: usize>(at: usize) -> [u64; N] {
        std::array::from_fn(|word| peek(at + 8 * word))
    }

    struct World {
        at: Addresses,
        device: usize,
        placer: usize,
    }

    fn world(device_writes_views: bool) -> World {
        let cells = block(0x100);
        let device = block(0x40);
        let placer = block(0x40);
        let at = Addresses {
            device: cells,
            sampler_distance: cells + 8,
            ring_gpu_base: cells + 0x10,
            ring_address_base: cells + 0x18,
            ring_base: cells + 0x20,
            default_views: cells + 0x28,
            placing_device: cells + 0x80,
            remap_base: cells + 0x88,
            remap_len: cells + 0x90,
            remap_to: cells + 0x98,
            buffer_samples: cells + 0xa0,
            pool_count: cells + 0xa8,
            resource_iid: cells + 0xb0,
            format_bits: block(0x200),
            format_layouts: block(0x200),
        };
        poke(device + device_field::WRITES_VIEWS_ITSELF, device_writes_views as u8);
        poke(at.device, device as u64);
        poke(at.placing_device, placer as u64);
        poke(at.sampler_distance, SAMPLER_DISTANCE);
        poke(at.ring_gpu_base, RING_GPU_BASE);
        poke(at.ring_address_base, RING_ADDRESS_BASE);
        poke(at.ring_base, RING_BASE);
        poke(at.remap_base, REMAP_BASE);
        poke(at.remap_len, REMAP_LEN);
        poke(at.remap_to, REMAP_TO);
        poke(at.buffer_samples, SAMPLES);
        for (format, bits, layout) in [(0x27, 32u32, 22u32), (0x1c, 64, 56), (2, 4, 9)] {
            poke(at.format_bits + 4 * (format - 1), bits);
            poke(at.format_layouts + 4 * (format - 1), layout);
        }
        World { at, device, placer }
    }

    fn planned(world: &World, kind: Step4bKind, args: [u64; 6], bound: u64) -> Option<Effects> {
        let mem = unsafe { ProcessMemory::new() };
        let mut planned = Effects::default();
        effects(&mem, &world.at, kind, args, &snapshot(&mem, kind, args), bound, &mut planned).then_some(planned)
    }

    fn forecast(world: &World, kind: Step4bKind, args: [u64; 6]) -> Option<Effects> {
        let mem = unsafe { ProcessMemory::new() };
        expected(&mem, &world.at, kind, args, &snapshot(&mem, kind, args), 1)
    }

    const fn wrote(name: &'static str, at: usize, bytes: u8, value: u64) -> Write {
        Write { name, element: 0, at, bytes, value }
    }

    fn made(call: Option<DeviceCmd>, stores: &[Write], result: Option<u64>) -> Option<Effects> {
        let mut writes = [None; MAX_WRITES];
        for (slot, write) in writes.iter_mut().zip(stores) {
            *slot = Some(*write);
        }
        assert!(stores.len() <= MAX_WRITES);
        Some(Effects { calls: [call, None], writes, result })
    }

    fn only(call: DeviceCmd) -> Option<Effects> {
        made(Some(call), &[], None)
    }

    #[test]
    fn the_batch_is_off_unless_its_own_variable_asks_for_it() {
        assert_eq!(ENV, "LARP_SGA_STEP4B");
        assert_ne!(ENV, SgaStep4Mode::ENV);
        assert_eq!(mode_from_env(), SgaStep4Mode::Off);
    }

    #[test]
    fn only_host_owned_buffer_create_is_skipped_by_the_native_prologue_gate() {
        let host_owned: Vec<usize> =
            NATIVE_TARGETS.iter().filter(|target| target.kind.host_owned()).map(|target| target.baked.rva).collect();
        assert_eq!(host_owned, vec![title_rva::BUFFER_CREATE]);
        let active: Vec<usize> =
            NATIVE_TARGETS.iter().filter(|target| !target.kind.host_owned()).map(|target| target.baked.rva).collect();
        assert_eq!(active.len(), 20);
    }

    #[test]
    fn the_manifest_lists_every_step_1_to_4b_detour_by_address_with_its_prologue_and_export() {
        let strings = |key: &str| -> Vec<&'static str> {
            let needle = format!("\"{key}\": \"");
            MANIFEST.match_indices(&needle).map(|(at, _)| MANIFEST[at + needle.len()..].split('"').next().unwrap()).collect()
        };
        let unhex =
            |text: &str| -> Vec<u8> { (0..text.len()).step_by(2).map(|at| u8::from_str_radix(&text[at..at + 2], 16).unwrap()).collect() };
        let rvas: Vec<usize> =
            strings("rva").into_iter().map(|text| usize::from_str_radix(text.trim_start_matches("0x"), 16).unwrap()).collect();
        let prologues: Vec<Vec<u8>> = strings("expected_prologue_hex").into_iter().map(unhex).collect();
        let exports = strings("hal_export_name");
        let manifest: Vec<(usize, &[u8], &str)> =
            rvas.iter().zip(&prologues).zip(&exports).map(|((rva, prologue), export)| (*rva, prologue.as_slice(), *export)).collect();
        let ours: Vec<(usize, &[u8], &str)> = baked_targets()
            .chain(sga_step3::NATIVE_TARGETS.iter().map(|target| &target.baked))
            .chain(sga_step4::NATIVE_TARGETS.iter().map(|target| &target.baked))
            .chain(NATIVE_TARGETS.iter().map(|target| &target.baked))
            .map(|baked| (baked.rva, &baked.prologue[..], baked.export))
            .collect();
        assert_eq!(ours.len(), 53 + NATIVE_TARGETS.len());
        assert_eq!(ours, manifest);
        assert_eq!(MANIFEST.matches('{').count(), ours.len());
        let distinct: BTreeSet<usize> = rvas.iter().copied().collect();
        assert_eq!(distinct.len(), rvas.len());
        for target in &NATIVE_TARGETS {
            let baked = &target.baked;
            assert!(baked.export.starts_with("nvi_sga_") && baked.export.ends_with(&format!("_{:x}", baked.rva)), "{}", baked.export);
            assert_eq!(native_target(baked.rva), Some(target));
            assert!(native_entry(baked.rva).is_some(), "{}", baked.export);
            assert!(is_native_rva(baked.rva));
        }
        let twins = [title_rva::GFX_CBV_SLOT_AT, title_rva::COMPUTE_CBV_SLOT_AT].map(|rva| native_target(rva).unwrap());
        assert_eq!(twins[0].baked.prologue, twins[1].baked.prologue);
        assert_ne!(native_entry(twins[0].baked.rva), native_entry(twins[1].baked.rva));
        assert_eq!(native_entry(0x4e3_1bb0), None);
        assert!(!sga_step4::deferred().any(|entry| is_native_rva(entry.rva)));
    }

    #[test]
    fn every_tapped_device_call_decodes_to_the_command_it_makes() {
        let mem = unsafe { ProcessMemory::new() };
        let described = block(0x20);
        poke(described, [0x11u64, 0x1_0000_0022, 0x33]);
        let at = described as u64;
        let decoded = |slot, args: [u64; 4]| {
            let [a, b, c, d] = args;
            DeviceCmd::from_call(&DeviceCall { slot, args: [a, b, c, d, 0, 0, 0] }, &mem)
        };
        let cases = [
            (0x88, [at, HANDLE, 0, 0], DeviceCmd::ConstantBufferView { location: 0x11, size: 0x22, handle: HANDLE }),
            (0x90, [RESOURCE, DESC, HANDLE, 0], DeviceCmd::ShaderResourceView { resource: RESOURCE, desc: DESC, handle: HANDLE }),
            (
                0x98,
                [RESOURCE, 5, DESC, HANDLE],
                DeviceCmd::UnorderedAccessView { resource: RESOURCE, counter: 5, desc: DESC, handle: HANDLE },
            ),
            (
                0xa0,
                [RESOURCE, at, HANDLE, 0],
                DeviceCmd::RenderTargetView { resource: RESOURCE, desc: [0x11, 0x1_0000_0022, 0x33], handle: HANDLE },
            ),
            (
                0xa8,
                [RESOURCE, at, HANDLE, 0],
                DeviceCmd::DepthStencilView { resource: RESOURCE, desc: [0x11, 0x1_0000_0022, 0x33], handle: HANDLE },
            ),
            (0xc0, [0x9_0000_0001, 7, 8, 0x9_0000_0002], DeviceCmd::CopyDescriptors { count: 1, to: 7, from: 8, kind: 2 }),
            (0x1e8, [DESC, HANDLE, 0, 0], DeviceCmd::Sampler { desc: DESC, handle: HANDLE }),
        ];
        for (slot, args, cmd) in cases {
            assert_eq!(decoded(slot, args), Some(cmd), "{slot:#x}");
            assert_eq!(cmd.slot(), slot);
            assert_eq!(decode(&DeviceCall { slot, args: [args[0], args[1], args[2], args[3], 0, 0, 0] }, &mem), cmd.fields());
        }
        assert_eq!(
            decoded(0xa0, [RESOURCE, 0, HANDLE, 0]),
            Some(DeviceCmd::RenderTargetView { resource: RESOURCE, desc: [0; 3], handle: HANDLE })
        );
        assert_eq!(decoded(0x80, [0; 4]), None);
        let names: BTreeSet<&str> = cases.iter().map(|(_, _, cmd)| cmd.fields().0).collect();
        assert_eq!(names.len(), cases.len());
        assert!(cases.iter().all(|(slot, args, cmd)| DeviceCmd::passed(
            &DeviceCall { slot: *slot, args: [args[0], args[1], args[2], args[3], 0, 0, 0] },
            &mem
        ) == Some(*cmd)));
        assert_eq!(
            cases[3].2.fields().1,
            vec![("resource", 0, RESOURCE), ("handle", 0, HANDLE), ("desc", 0, 0x11), ("desc", 1, 0x1_0000_0022), ("desc", 2, 0x33)]
        );
    }

    #[test]
    fn a_placed_call_decodes_to_its_descriptions_without_their_padding_or_to_where_its_caller_keeps_them() {
        let mem = unsafe { ProcessMemory::new() };
        let resource = block(0x40);
        let view = block(0x40);
        poke(resource, [0xffff_ffff_0000_0001u64, 2, 3, 4, 5, 6, 0xeeee_eeee_0002_0004, 0x77]);
        poke(view, [0x1_0000_0027u64, 0xdddd_dddd_0000_1688, 0, 0x40, 0xcccc_cccc_0000_0001, 0x99, 0x16, 0xbbbb_bbbb_0000_0000]);
        let placed = |slot| DeviceCall { slot, args: [resource as u64, view as u64, HANDLE, 0, 0, 0, 0] };
        let described = [1, 2, 3, 4, 5, 6, 0x2_0004];
        let shader = DeviceCmd::PlacedView {
            unordered: false,
            resource: described,
            view: [0x1_0000_0027, 0x1688, 0, 0x40, 1, 0x99, 0x16, 0xbbbb_bbbb_0000_0000],
            handle: HANDLE,
        };
        let unordered = DeviceCmd::PlacedView {
            unordered: true,
            resource: described,
            view: [0x1_0000_0027, 0xdddd_dddd_0000_1688, 0, 0x40, 1, 0x99, 0x16, 0],
            handle: HANDLE,
        };
        let kept = DeviceCmd::PlacedViewAt { resource: resource as u64, view: view as u64, handle: HANDLE };
        assert_eq!(DeviceCmd::from_call(&placed(0x230), &mem), Some(shader));
        assert_eq!(DeviceCmd::from_call(&placed(0x238), &mem), Some(unordered));
        assert_eq!(DeviceCmd::passed(&placed(0x230), &mem), Some(kept));
        assert_eq!(DeviceCmd::passed(&placed(0x238), &mem), Some(unordered));
        assert_eq!(decode(&placed(0x230), &mem), shader.fields());
        assert_eq!(Step4bKind::PlacedSrv.decoder()(&placed(0x230), &mem), kept.fields());
        assert_eq!(Step4bKind::SrvFromData(ContextClass::Gfx).decoder()(&placed(0x230), &mem), shader.fields());
        assert_eq!([shader.slot(), unordered.slot(), kept.slot()], [0x230, 0x238, 0x230]);
        assert_ne!(shader.fields().0, unordered.fields().0);
        assert_eq!(shader.fields().1.len(), 16);
        assert_eq!(shader.fields().1[..2], [("handle", 0, HANDLE), ("resource", 0, 1)]);
        assert_eq!(shader.fields().1[15], ("view", 7, 0xbbbb_bbbb_0000_0000));
        assert_eq!(kept.fields().1, vec![("resource", 0, resource as u64), ("view", 0, view as u64), ("handle", 0, HANDLE)]);

        let call = DeviceCall { slot: 0x428, args: [0xadd0, resource as u64, 0x5_ffff_fffe, 0xc1ea, 0x11d, 0x0a7, 0] };
        let made = DeviceCmd::PlacedResource {
            address: 0xadd0,
            desc: [1, 2, 3, 4, 5, 6, 0xeeee_eeee_0002_0004, 0x77],
            state: 0xffff_fffe,
            clear: 0xc1ea,
            iid: 0x11d,
            out: 0x0a7,
        };
        assert_eq!(DeviceCmd::from_call(&call, &mem), Some(made));
        assert_eq!(made.slot(), 0x428);
        assert_eq!(made.fields().1.len(), 13);
        assert_eq!(made.fields().1[4..6], [("out", 0, 0x0a7), ("desc", 0, 1)]);
    }

    #[test]
    fn a_view_a_sampler_and_a_publish_make_the_one_device_call_of_their_arguments() {
        let world = world(true);
        assert_eq!(
            planned(&world, Step4bKind::ShaderResourceView, [RESOURCE, DESC, HANDLE, 0, 0, 0], 0),
            only(DeviceCmd::ShaderResourceView { resource: RESOURCE, desc: DESC, handle: HANDLE })
        );
        assert_eq!(
            planned(&world, Step4bKind::UnorderedAccessView, [RESOURCE, DESC, HANDLE, 0, 0, 0], 0),
            only(DeviceCmd::UnorderedAccessView { resource: RESOURCE, counter: 0, desc: DESC, handle: HANDLE })
        );
        assert_eq!(
            planned(&world, Step4bKind::Sampler, [DESC, HANDLE, 0, 0, 0, 0], 0),
            only(DeviceCmd::Sampler { desc: DESC, handle: HANDLE })
        );
        assert_eq!(
            planned(&world, Step4bKind::Publish, [HANDLE, 1, 0, 0, 0, 0], 0),
            only(DeviceCmd::CopyDescriptors { count: 1, to: HANDLE + SAMPLER_DISTANCE, from: HANDLE, kind: 1 })
        );
        assert_eq!(planned(&world, Step4bKind::Publish, [HANDLE, 0, 0, 0, 0, 0], 0), Some(Effects::default()));
        assert_eq!(planned(&world, Step4bKind::Publish, [HANDLE, 1 << 32, 0, 0, 0, 0], 0), Some(Effects::default()));
        assert_eq!(
            planned(&world, Step4bKind::PlacedSrv, [RESOURCE, DESC, HANDLE, 0, 0, 0], 0),
            only(DeviceCmd::PlacedViewAt { resource: RESOURCE, view: DESC, handle: HANDLE })
        );
    }

    struct Viewed {
        view: usize,
        texture: usize,
        params: usize,
    }

    fn viewed() -> Viewed {
        let viewed = Viewed { view: block(0x40), texture: block(0x60), params: block(0x20) };
        poke(viewed.view + target_view::TEXTURE, viewed.texture as u64);
        poke(viewed.texture + texture_field::RESOURCE, RESOURCE);
        poke(viewed.params, [2u32, 3, 0x55]);
        viewed
    }

    impl Viewed {
        fn shaped(&self, kind: u8, multisampled: bool, layers: u16, format: u8) -> [u64; 6] {
            poke(self.texture + texture_field::KIND, kind);
            poke(self.texture + texture_field::MULTISAMPLED, if multisampled { 4u8 } else { 0 });
            poke(self.texture + texture_field::ARRAY_SIZE, layers);
            poke(self.texture + texture_field::FORMAT, format);
            [self.view as u64, self.params as u64, 0, 0, 0, 0]
        }

        fn kept(&self) -> Write {
            wrote("handle", self.view + target_view::HANDLE, 8, HANDLE)
        }
    }

    #[test]
    fn a_render_target_view_is_described_by_the_kind_layers_and_samples_of_its_texture() {
        let world = world(true);
        let viewed = viewed();
        let whole = 0x3_0000_0002;
        let tail = 0x55_0000_0003;
        let cases: [(u8, bool, u16, u8, [u64; 3]); 8] = [
            (1, false, 1, 0, [0x4_0000_001c, 2, 0]),
            (2, false, 6, 0x29, [0x5_0000_0029, whole, 0x55]),
            (1, true, 1, 0, [0x6_0000_001c, 0, 0]),
            (2, true, 2, 0, [0x7_0000_001c, tail, 0]),
            (3, true, 9, 0, [0x8_0000_001c, whole, 0x55]),
            (3, false, 1, 0, [0x8_0000_001c, whole, 0x55]),
            (0, false, 1, 0, [0x2_0000_001c, 0, 0]),
            (4, true, 9, 0, [0x1c, 0, 0]),
        ];
        for (kind, multisampled, layers, asked, desc) in cases {
            poke(viewed.params + target_view::PARAM_FORMAT, asked);
            let args = viewed.shaped(kind, multisampled, layers, 0x1c);
            let call = DeviceCmd::RenderTargetView { resource: RESOURCE, desc, handle: HANDLE };
            assert_eq!(
                planned(&world, Step4bKind::RenderTargetView, args, HANDLE),
                made(Some(call), &[viewed.kept()], None),
                "{kind} {multisampled} {layers}"
            );
        }
    }

    #[test]
    fn a_depth_view_is_described_by_its_layers_and_samples_and_flags_stencil_only_on_a_stencil_format() {
        let world = world(true);
        let viewed = viewed();
        let cases: [(u8, u8, bool, u16, u8, u8, [u64; 3]); 6] = [
            (0x28, 1, false, 1, 1, 1, [0x3_0000_0028, 0x2_0000_0001, 0]),
            (0x76, 1, false, 4, 1, 1, [0x4_0000_0076, 0x2_0000_0003, 0x55_0000_0003]),
            (0x14, 3, true, 4, 0, 1, [0x5_0000_0014, 2, 0]),
            (0x14, 2, true, 2, 0, 0, [0x6_0000_0014, 0x3_0000_0000, 0x55]),
            (0x76, 1, false, 1, 1, 0xfe, [0x3_0000_0076, 0x2_0000_0001, 0]),
            (0x76, 3, false, 4, 0, 0xff, [0x3_0000_0076, 0x2_0000_0002, 0]),
        ];
        for (format, kind, multisampled, layers, depth_flags, stencil_flag, desc) in cases {
            poke(viewed.params + target_view::PARAM_DEPTH_FLAGS, depth_flags);
            poke(viewed.params + target_view::PARAM_STENCIL_FLAG, stencil_flag);
            let args = viewed.shaped(kind, multisampled, layers, format);
            let call = DeviceCmd::DepthStencilView { resource: RESOURCE, desc, handle: HANDLE };
            assert_eq!(
                planned(&world, Step4bKind::DepthStencilView, args, HANDLE),
                made(Some(call), &[viewed.kept()], None),
                "{format:#x} {kind} {multisampled} {layers}"
            );
        }
    }

    struct Slotted {
        context: usize,
        buffer: u64,
        record: usize,
        views: usize,
    }

    fn slotted(class: ContextClass, index: usize) -> Slotted {
        let context = block(CONTEXT_BYTES);
        let record = context + ctx_field::CBV_RECORDS + index * cbv_record::SIZE;
        let views = block(0x20);
        poke(record + cbv_record::HEADER, 0xdead_5fffu32);
        poke(record + cbv_record::RESOURCE, RESOURCE);
        poke(record + cbv_record::HANDLE, views as u64);
        poke(context + ctx_field::DIRTY, 0x8000_0000_0000_0001u64);
        Slotted { context, buffer: (context + class.command_buffer()) as u64, record, views }
    }

    impl Slotted {
        fn rewritten(&self, count: u64, offset: u64) -> [Write; 4] {
            [
                wrote("count", self.record + cbv_slot::COUNT, 4, count),
                wrote("header", self.record + cbv_record::HEADER, 2, 0x5010),
                wrote("offset", self.record + cbv_slot::OFFSET, 4, offset),
                wrote("resource", self.record + cbv_record::RESOURCE, 8, 0),
            ]
        }

        fn inline_view(&self, location: u64, sixteenths: u64) -> [Write; 2] {
            [
                wrote("view", self.views, 8, location + 0x10_0000_0000_0000),
                wrote("view_size", self.views + 8, 8, 0x2_403c_0000_0000 | sixteenths),
            ]
        }

        fn marked(&self, index: usize, dirty: u64) -> [Write; 2] {
            [
                wrote("dirty", self.context + ctx_field::DIRTY, 8, 0x8000_0000_0000_0001 | dirty),
                wrote("slot", self.context + ctx_field::CBV_TABLE + 8 * index, 8, self.record as u64),
            ]
        }
    }

    fn check_stores(world: &World, kind: Step4bKind, args: [u64; 6], call: Option<DeviceCmd>, stores: &[Write]) {
        let expected = call.into_iter().map(|cmd| Event::Device(world.device, cmd)).collect();
        assert_eq!(ran(world, kind, args), (0, expected));
        let mem = unsafe { ProcessMemory::new() };
        for store in stores {
            assert_eq!(store.read(&mem), store.value, "{}", store.name);
        }
    }

    #[test]
    fn a_cbv_slot_at_an_address_rewrites_its_record_marks_its_stage_and_views_the_rounded_bytes() {
        const BASE: u64 = 0x9_0000_0000;
        for class in [ContextClass::Gfx, ContextClass::Compute] {
            for device_writes in [true, false] {
                let slotted = slotted(class, 5);
                let args = [slotted.buffer, 0xabcd_0016, BASE, 0x1_0000_0120, 0x1_0000_0235, 0];
                let mut stores = slotted.rewritten(0x1000_0023, 0x120).to_vec();
                let call = if device_writes {
                    Some(DeviceCmd::ConstantBufferView { location: BASE + 0x120, size: 0x240, handle: slotted.views as u64 })
                } else {
                    stores.extend(slotted.inline_view(BASE + 0x120, 0x24));
                    None
                };
                stores.extend(slotted.marked(5, 0x4000));
                check_stores(&world(device_writes), Step4bKind::CbvAt(class), args, call, &stores);
            }
        }
    }

    #[test]
    fn a_cbv_slot_at_a_ring_address_is_the_slot_at_its_wrapped_offset_from_the_ring_base() {
        for class in [ContextClass::Gfx, ContextClass::Compute] {
            let slotted = slotted(class, 9);
            let world = world(true);
            let call =
                DeviceCmd::ConstantBufferView { location: RING_ADDRESS_BASE + 0xffff_ff40, size: 0x80, handle: slotted.views as u64 };
            let mut stores = slotted.rewritten(8, 0xffff_ff40).to_vec();
            stores.extend(slotted.marked(9, 0x2000));
            let ring = [slotted.buffer, 0x25, 0x7_0000_0040, 0x80, 0, 0];
            check_stores(&world, Step4bKind::CbvAtRingAddress(class), ring, Some(call), &stores);
            let direct = [slotted.buffer, 0x25, RING_ADDRESS_BASE, 0xffff_ff40, 0x80, 0];
            check_stores(&world, Step4bKind::CbvAt(class), direct, Some(call), &stores);
        }
    }

    #[test]
    fn a_cbv_slot_from_data_views_the_ring_bytes_it_was_given_and_returns_its_record() {
        for class in [ContextClass::Gfx, ContextClass::Compute] {
            let slotted = slotted(class, 7);
            let taken = RING_BASE + 0x1_0000_0480;
            let args = [slotted.buffer, 7, 0xda7a, 0x31, 0, 0];
            let record = slotted.rewritten(3, 0x480);
            let location = RING_GPU_BASE + 0x1_0000_0480;
            let call = DeviceCmd::ConstantBufferView { location, size: 0x40, handle: slotted.views as u64 };
            assert_eq!(
                planned(&world(true), Step4bKind::CbvFromData(class), args, taken),
                made(Some(call), &record, Some(slotted.record as u64))
            );
            let view = slotted.inline_view(location, 4);
            assert_eq!(
                planned(&world(false), Step4bKind::CbvFromData(class), args, taken),
                made(None, &[record[0], record[1], record[2], record[3], view[0], view[1]], Some(slotted.record as u64))
            );
        }
    }

    struct Textured {
        texture: usize,
        record: usize,
        default_view: usize,
        views: usize,
    }

    fn textured(world: &World, kind: u8) -> Textured {
        let textured = Textured { texture: block(0x60), record: block(0x20), default_view: block(0x20), views: block(0x20) };
        poke(textured.texture + texture_field::KIND, kind);
        poke(textured.texture + texture_field::VIEW_RECORD, textured.record as u64);
        poke(textured.record + view_record::HANDLE, textured.views as u64);
        poke(textured.default_view, [0xa1u64, 0xa2, 0xa3, 0xa4]);
        poke(world.at.default_views + 8 * kind as usize, textured.default_view as u64);
        textured
    }

    #[test]
    fn an_unplaced_texture_takes_the_default_view_of_its_kind_and_a_placed_one_is_left_to_the_title() {
        let copies = world(true);
        let textured = textured(&copies, 2);
        let args = [textured.texture as u64, 3, 4, 0, 0, 0];
        let call = DeviceCmd::CopyDescriptors { count: 1, to: textured.views as u64, from: textured.default_view as u64, kind: 0 };
        assert_eq!(planned(&copies, Step4bKind::TextureDefaultView, args, 0), only(call));

        let writes = world(false);
        let textured = self::textured(&writes, 3);
        let args = [textured.texture as u64, 3, 4, 0, 0, 0];
        let copied: Vec<Write> = (0..4)
            .map(|word| Write { name: "view", element: word, at: textured.views + 8 * word as usize, bytes: 8, value: 0xa1 + word as u64 })
            .collect();
        assert_eq!(planned(&writes, Step4bKind::TextureDefaultView, args, 0), made(None, &copied, None));

        poke(textured.texture + texture_field::PLACED_SIZE, 1u32);
        assert_eq!(planned(&writes, Step4bKind::TextureDefaultView, args, 0), None);
    }

    struct Bound {
        context: usize,
        buffer: u64,
        record: usize,
    }

    fn bound(class: ContextClass, records: usize, index: usize) -> Bound {
        let context = block(VIEW_SLOT_BYTES);
        let buffer = context + class.command_buffer();
        let record = buffer + records + index * view_slot::SIZE;
        poke(record + view_slot::HANDLE, HANDLE);
        poke(context + ctx_field::DIRTY, 0x8000_0000_0000_0100u64);
        Bound { context, buffer: buffer as u64, record }
    }

    fn placed_view(unordered: bool, size: u64, view: [u64; 8]) -> DeviceCmd {
        let flags = if unordered { 0x2_0004 } else { 0 };
        DeviceCmd::PlacedView { unordered, resource: [1, 0, size, SHAPE, SAMPLES, SAMPLES, flags], view, handle: HANDLE }
    }

    #[test]
    fn a_buffer_slot_views_the_bytes_at_its_address_counted_in_its_stride_or_its_format() {
        let world = world(true);
        let inside = REMAP_BASE + 0x40;
        let cases: [(u64, u64, u64, u8, [u64; 8], [u64; 8]); 5] = [
            (
                inside,
                0x100,
                0x10,
                0x1c,
                [0x1_0000_001c, 0x1688, 0, 0x10_0000_0010, 0, REMAP_TO + 0x40, 56, 0],
                [0x1_0000_001c, 0, 0x10_0000_0010, 0, 0, inside, 0, 0],
            ),
            (0x1234, 0x100, 0, 0x27, [0x1_0000_0027, 0x1688, 0, 0x40, 1, 0x1234, 22, 0], [0x1_0000_0027, 0, 0x40, 0, 1, 0x1234, 0, 0]),
            (0x1234, 0x100, 0, 2, [0x1_0000_0002, 0x1688, 0, 1, 0, 0x1234, 9, 0], [0x1_0000_0002, 0, 1, 0, 0, 0x1234, 0, 0]),
            (0x1234, 0x100, 0, 0x80, [0x1_0000_0080, 0x1688, 0, 1, 0, 0x1234, 0, 0], [0x1_0000_0080, 0, 1, 0, 0, 0x1234, 0, 0]),
            (
                0x1234,
                0x3_0000_0000,
                0x1_0000_0000,
                0x27,
                [0x1_0000_0027, 0x1688, 0, 3, 0, 0x1234, 22, 0],
                [0x1_0000_0027, 0, 1, 0, 0, 0x1234, 0, 0],
            ),
        ];
        for class in [ContextClass::Gfx, ContextClass::Compute] {
            for (address, size, stride, format, shader, unordered) in cases {
                let args = |buffer| [buffer, 0xabcd_0016, address, size, stride, format as u64 | 0xff00];
                let srv = bound(class, view_slot::SRV_RECORDS, 5);
                assert_eq!(srv.record - srv.context, class.command_buffer() + 0x1_fac0);
                let stores = [
                    wrote("slot", srv.context + 0x40 + 8 * 5, 8, srv.record as u64),
                    wrote("dirty", srv.context + 0x20, 8, 0x8000_0000_0000_0104),
                ];
                let kind = Step4bKind::SrvBufferAt(class);
                let call = placed_view(false, size, shader);
                assert_eq!(forecast(&world, kind, args(srv.buffer)), made(Some(call), &stores, None), "{format:#x} {stride:#x}");
                check_stores(&world, kind, args(srv.buffer), Some(call), &stores);
                let uav = bound(class, view_slot::UAV_RECORDS, 5);
                assert_eq!(uav.record - uav.context, class.command_buffer() + 0x2_e0c0);
                let stores = [
                    wrote("slot", uav.context + 0x39c0 + 8 * 5, 8, uav.record as u64),
                    wrote("dirty", uav.context + 0x20, 8, 0x8000_0000_0000_0140),
                ];
                assert_eq!(
                    planned(&world, Step4bKind::UavBufferAt(class), args(uav.buffer), 0),
                    made(Some(placed_view(true, size, unordered)), &stores, None),
                    "{format:#x} {stride:#x}"
                );
            }
        }
    }

    #[test]
    fn only_an_address_inside_the_remapped_range_is_viewed_at_its_remapped_place() {
        let world = world(true);
        let srv = bound(ContextClass::Gfx, view_slot::SRV_RECORDS, 0);
        let last = REMAP_LEN - 1;
        let places = [
            (REMAP_BASE, REMAP_TO),
            (REMAP_BASE - 1, REMAP_BASE - 1),
            (REMAP_BASE + last, REMAP_TO + last),
            (REMAP_BASE + REMAP_LEN, REMAP_BASE + REMAP_LEN),
        ];
        for (address, seen) in places {
            let args = [srv.buffer, 0, address, 0x40, 4, 0x27];
            let view = [0x1_0000_0027, 0x1688, 0, 0x4_0000_0010, 0, seen, 22, 0];
            let call = placed_view(false, 0x40, view);
            assert_eq!(forecast(&world, Step4bKind::SrvBufferAt(ContextClass::Gfx), args).unwrap().calls, [Some(call), None], "{address:#x}");
            assert_eq!(ran(&world, Step4bKind::SrvBufferAt(ContextClass::Gfx), args), (0, vec![Event::Device(world.device, call)]), "{address:#x}");
        }
    }

    #[test]
    fn a_view_slot_from_data_views_the_ring_bytes_as_raw_words_and_returns_its_record() {
        let world = world(true);
        for class in [ContextClass::Gfx, ContextClass::Compute] {
            let slot = bound(class, view_slot::SRV_RECORDS, 7);
            let view = [0x1_0000_0027, 0x1688, 0, 0x40, 1, REMAP_TO + 0x480, 22, 0];
            poke(slot.context + ctx_field::KEPT_SRV + 8 * 7, REMAP_BASE + 0x480);
            assert_eq!(
                forecast(&world, Step4bKind::SrvFromData(class), [slot.buffer, 7, 0xda7a, 0x102, 0, 0]),
                made(Some(placed_view(false, 0x102, view)), &[], Some(slot.record as u64))
            );
        }
    }

    struct Buffered {
        buffer: usize,
        init: usize,
    }

    fn buffered(elements: u32, stride: u16, usage: u16, pool: u8, pool_index: u16) -> Buffered {
        let buffered = Buffered { buffer: block(0x40), init: block(0x20) };
        poke(buffered.buffer + buffer_field::ELEMENTS, elements);
        poke(buffered.buffer + buffer_field::STRIDE, stride);
        poke(buffered.buffer + buffer_field::USAGE, usage);
        poke(buffered.buffer + buffer_field::POOL, pool);
        poke(buffered.buffer + buffer_field::POOL_INDEX, pool_index);
        buffered
    }

    impl Buffered {
        fn args(&self, with_init: bool) -> [u64; 6] {
            [self.buffer as u64, if with_init { self.init as u64 } else { 0 }, 0, 0, 0, 0]
        }

        fn placed(&self, world: &World, address: u64, width: u64, flags: u64) -> DeviceCmd {
            DeviceCmd::PlacedResource {
                address,
                desc: [1, 0, width, SHAPE, SAMPLES, SAMPLES, flags, 0],
                state: 0xffff_ffff,
                clear: 0,
                iid: world.at.resource_iid as u64,
                out: (self.buffer + 0x20) as u64,
            }
        }
    }

    #[test]
    fn a_created_buffer_is_placed_at_its_remapped_bytes_and_viewed_when_it_holds_constants() {
        let address = REMAP_BASE + 0x1000;
        let viewed = world(true);
        poke(viewed.at.pool_count, 2u16);
        let constants = buffered(7, 0xf003, 0x94, 0x0a, 1);
        poke(constants.buffer + buffer_field::VIEW, HANDLE);
        let place = constants.placed(&viewed, REMAP_TO + 0x1000, 0x20, 0x2_0004);
        let view = DeviceCmd::ConstantBufferView { location: REMAP_TO + 0x1000, size: 0x20, handle: HANDLE };
        let kept = [wrote("pool", constants.buffer + 0x10, 1, 0x0e), wrote("address", constants.buffer + 0x18, 8, address)];
        assert_eq!(
            planned(&viewed, Step4bKind::BufferCreate, constants.args(false), address),
            Some(Effects { calls: [Some(place), Some(view)], ..made(None, &kept, Some(1)).unwrap() })
        );

        let written = world(false);
        poke(written.at.pool_count, 2u16);
        let inline = [
            kept[0],
            kept[1],
            wrote("view_location", HANDLE as usize, 8, REMAP_TO + 0x1000 + 0x10_0000_0000_0000),
            wrote("view_size", HANDLE as usize + 8, 8, 0x2_403c_0000_0002),
        ];
        assert_eq!(
            planned(&written, Step4bKind::BufferCreate, constants.args(false), address),
            made(Some(constants.placed(&written, REMAP_TO + 0x1000, 0x20, 0x2_0004)), &inline, Some(1))
        );

        let exact = buffered(7, 3, 0x208, 0x08, 0);
        let kept = [
            wrote("pool", exact.buffer + 0x10, 1, 0x0c),
            wrote("address", exact.buffer + 0x18, 8, 0x1234),
            wrote("view", exact.buffer + 0x38, 8, 0x1234),
        ];
        assert_eq!(
            planned(&viewed, Step4bKind::BufferCreate, exact.args(true), 0x1234),
            made(Some(exact.placed(&viewed, 0x1234, 21, 0)), &kept, Some(1))
        );
    }

    #[test]
    fn a_buffer_given_its_bytes_keeps_them_unowned_and_an_unplaced_one_has_no_resource() {
        let world = world(true);
        let given = REMAP_BASE + 0x2000;
        let vertices = buffered(0x10, 4, 1, 0x18, 0);
        poke(vertices.init + buffer_field::INIT_ADDRESS, given);
        let kept = [
            wrote("pool", vertices.buffer + 0x10, 1, 0x18),
            wrote("resource", vertices.buffer + 0x20, 8, 0),
            wrote("address", vertices.buffer + 0x18, 8, given),
            wrote("view", vertices.buffer + 0x38, 8, REMAP_TO + 0x2000),
        ];
        assert_eq!(planned(&world, Step4bKind::BufferCreate, vertices.args(true), 0xbad), made(None, &kept, Some(1)));
    }

    #[test]
    fn a_buffer_is_placed_when_its_pool_index_is_live_or_its_usage_and_pool_kind_ask_for_it() {
        let world = world(true);
        poke(world.at.pool_count, 2u16);
        let cases: [(u16, u8, u16, bool); 12] = [
            (0, 0, 1, true),
            (0, 0, 2, true),
            (0, 0, 3, false),
            (0, 0, 0, false),
            (0x100, 0x08, 0, true),
            (0x100, 0x10, 0, true),
            (0x100, 0x18, 0, false),
            (0x100, 0x07, 0, false),
            (0x300, 0x08, 0, true),
            (0x201, 0x10, 0, true),
            (0x101, 0x08, 0, false),
            (0x400, 0x08, 0, false),
        ];
        for (usage, pool, pool_index, placed) in cases {
            let made = buffered(4, 4, usage, pool, pool_index);
            let planned = planned(&world, Step4bKind::BufferCreate, made.args(false), 0x1234).unwrap();
            assert_eq!(planned.calls[0].is_some(), placed, "{usage:#x} {pool:#x} {pool_index}");
            assert_eq!(planned.writes.iter().flatten().any(|write| write.name == "resource"), !placed);
        }
    }

    #[test]
    fn the_drift_of_an_entry_names_each_store_and_the_result_the_title_left_differently() {
        let mem = unsafe { ProcessMemory::new() };
        let cells = block(0x20);
        poke(cells, [0x1111_2222_3333_4444u64, 0x5555_6666_7777_8888, 9]);
        let stores = [
            wrote("word", cells, 2, 0x4444),
            wrote("dword", cells + 8, 4, 0x7777_8888),
            Write { name: "qword", element: 3, at: cells + 16, bytes: 8, value: 9 },
            wrote("byte", cells + 1, 1, 0x44),
        ];
        let effects = made(None, &stores, Some(7)).unwrap();
        assert_eq!(effects.drift(&mem, "Entry", 7), Vec::new());
        poke(cells, 0x1111_2222_3333_4545u64);
        poke(cells + 16, 8u64);
        let drifted = |field, element, native, xbox| Drift { command: 0, field, element, native, xbox };
        assert_eq!(
            effects.drift(&mem, "Entry", 6),
            vec![drifted("word", 0, 0x4444, 0x4545), drifted("qword", 3, 9, 8), drifted("byte", 0, 0x44, 0x45), drifted("result", 0, 7, 6)]
        );
        assert_eq!(Step4bKind::BufferCreate.returned(0xffff_ff01), 1);
        assert_eq!(Step4bKind::SrvFromData(ContextClass::Gfx).returned(0xffff_ff01), 0xffff_ff01);
        let call = DeviceCmd::Sampler { desc: DESC, handle: HANDLE };
        let effects = only(call).unwrap();
        assert_eq!(effects.calls_through(&[device_slot::SAMPLER]), vec![call.fields()]);
        assert_eq!(effects.calls_through(&[device_slot::COPY_DESCRIPTORS]), Vec::new());
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Event {
        Device(usize, DeviceCmd),
        Handle(&'static str),
        RingTake { class: ContextClass, context: usize, bytes: u32, alignment: u32 },
        Keep { class: ContextClass, context: usize, slot: u64, taken: usize, flag: u32 },
        KeepView { class: ContextClass, context: usize, slot: u64, taken: usize, flag: u32 },
        BufferTake { pool: u32, kind: u32, bytes: u32, alignment: u32 },
        GiveBack { pool: u32, bytes: usize },
        Checked(i32),
        ViewFromInfo { record: usize, first: u32, second: u32 },
    }

    thread_local! {
        static EVENTS: RefCell<Vec<Event>> = const { RefCell::new(Vec::new()) };
        static RING: RefCell<usize> = const { RefCell::new(0) };
        static BYTES: RefCell<usize> = const { RefCell::new(0) };
        static VIEWS: RefCell<usize> = const { RefCell::new(0) };
        static PLACING: RefCell<i32> = const { RefCell::new(0) };
    }

    fn push(event: Event) {
        EVENTS.with(|events| events.borrow_mut().push(event));
    }

    fn events() -> Vec<Event> {
        EVENTS.with(|events| std::mem::take(&mut *events.borrow_mut()))
    }

    fn sent(device: *mut c_void, slot: usize, args: [u64; 4]) {
        let [a, b, c, d] = args;
        let mem = unsafe { ProcessMemory::new() };
        push(Event::Device(device as usize, DeviceCmd::from_call(&DeviceCall { slot, args: [a, b, c, d, 0, 0, 0] }, &mem).unwrap()));
    }

    unsafe extern "system" fn constant_buffer_view(device: *mut c_void, desc: *const c_void, handle: u64) {
        sent(device, device_slot::CONSTANT_BUFFER_VIEW, [desc as u64, handle, 0, 0]);
    }

    unsafe extern "system" fn shader_resource_view(device: *mut c_void, resource: *mut c_void, desc: *const c_void, handle: u64) {
        sent(device, device_slot::SHADER_RESOURCE_VIEW, [resource as u64, desc as u64, handle, 0]);
    }

    unsafe extern "system" fn unordered_access_view(
        device: *mut c_void,
        resource: *mut c_void,
        counter: *mut c_void,
        desc: *const c_void,
        handle: u64,
    ) {
        sent(device, device_slot::UNORDERED_ACCESS_VIEW, [resource as u64, counter as u64, desc as u64, handle]);
    }

    unsafe extern "system" fn render_target_view(device: *mut c_void, resource: *mut c_void, desc: *const c_void, handle: u64) {
        sent(device, device_slot::RENDER_TARGET_VIEW, [resource as u64, desc as u64, handle, 0]);
    }

    unsafe extern "system" fn depth_stencil_view(device: *mut c_void, resource: *mut c_void, desc: *const c_void, handle: u64) {
        sent(device, device_slot::DEPTH_STENCIL_VIEW, [resource as u64, desc as u64, handle, 0]);
    }

    unsafe extern "system" fn copy_descriptors(device: *mut c_void, count: u32, to: u64, from: u64, kind: u32) {
        sent(device, device_slot::COPY_DESCRIPTORS, [count as u64, to, from, kind as u64]);
    }

    unsafe extern "system" fn sampler(device: *mut c_void, desc: *const c_void, handle: u64) {
        sent(device, device_slot::SAMPLER, [desc as u64, handle, 0, 0]);
    }

    unsafe extern "system" fn placed_shader_resource_view(device: *mut c_void, resource: *const c_void, view: *const c_void, handle: u64) {
        sent(device, device_slot::PLACED_SHADER_RESOURCE_VIEW, [resource as u64, view as u64, handle, 0]);
    }

    unsafe extern "system" fn placed_unordered_access_view(device: *mut c_void, resource: *const c_void, view: *const c_void, handle: u64) {
        sent(device, device_slot::PLACED_UNORDERED_ACCESS_VIEW, [resource as u64, view as u64, handle, 0]);
    }

    unsafe extern "system" fn placed_resource(
        device: *mut c_void,
        address: u64,
        desc: *const c_void,
        state: u32,
        clear: *const c_void,
        iid: *const c_void,
        out: *mut *mut c_void,
    ) -> i32 {
        let args = [address, desc as u64, state as u64, clear as u64, iid as u64, out as u64, 0];
        let mem = unsafe { ProcessMemory::new() };
        push(Event::Device(device as usize, DeviceCmd::from_call(&DeviceCall { slot: device_slot::PLACED_RESOURCE, args }, &mem).unwrap()));
        let result = PLACING.with(|placing| *placing.borrow());
        if result >= 0 {
            unsafe { out.write(PLACED as *mut c_void) };
        }
        result
    }

    const BRIDGE: Step4bBridge = Step4bBridge {
        constant_buffer_view,
        shader_resource_view,
        unordered_access_view,
        render_target_view,
        depth_stencil_view,
        copy_descriptors,
        sampler,
        placed_shader_resource_view,
        placed_unordered_access_view,
        placed_resource,
    };

    unsafe extern "win64" fn rtv_handle(out: *mut u64) {
        push(Event::Handle("rtv"));
        unsafe { out.write(HANDLE) };
    }

    unsafe extern "win64" fn dsv_handle(out: *mut u64) {
        push(Event::Handle("dsv"));
        unsafe { out.write(HANDLE + 0x20) };
    }

    fn ring_take(class: ContextClass, context: *mut u8, bytes: u32, alignment: u32) -> *mut u8 {
        push(Event::RingTake { class, context: context as usize, bytes, alignment });
        RING.with(|ring| *ring.borrow()) as *mut u8
    }

    unsafe extern "win64" fn gfx_ring_take(context: *mut u8, bytes: u32, alignment: u32) -> *mut u8 {
        ring_take(ContextClass::Gfx, context, bytes, alignment)
    }

    unsafe extern "win64" fn compute_ring_take(context: *mut u8, bytes: u32, alignment: u32) -> *mut u8 {
        ring_take(ContextClass::Compute, context, bytes, alignment)
    }

    unsafe extern "win64" fn gfx_keep_cbv(context: *mut u8, slot: u64, taken: *mut u8, flag: u32) {
        push(Event::Keep { class: ContextClass::Gfx, context: context as usize, slot, taken: taken as usize, flag });
    }

    unsafe extern "win64" fn compute_keep_cbv(context: *mut u8, slot: u64, taken: *mut u8, flag: u32) {
        push(Event::Keep { class: ContextClass::Compute, context: context as usize, slot, taken: taken as usize, flag });
    }

    unsafe extern "win64" fn view_from_info(record: *mut u8, first: u32, second: u32) -> u64 {
        push(Event::ViewFromInfo { record: record as usize, first, second });
        VIEW_FROM_INFO_RESULT
    }

    unsafe extern "win64" fn gfx_keep_srv(context: *mut u8, slot: u64, taken: *mut u8, flag: u32) {
        push(Event::KeepView { class: ContextClass::Gfx, context: context as usize, slot, taken: taken as usize, flag });
    }

    unsafe extern "win64" fn compute_keep_srv(context: *mut u8, slot: u64, taken: *mut u8, flag: u32) {
        push(Event::KeepView { class: ContextClass::Compute, context: context as usize, slot, taken: taken as usize, flag });
    }

    unsafe extern "win64" fn buffer_take(pool: u32, kind: u32, bytes: u32, alignment: u32) -> *mut u8 {
        push(Event::BufferTake { pool, kind, bytes, alignment });
        BYTES.with(|taken| *taken.borrow()) as *mut u8
    }

    unsafe extern "win64" fn buffer_give_back(pool: u32, bytes: *mut u8) {
        push(Event::GiveBack { pool, bytes: bytes as usize });
    }

    unsafe extern "win64" fn check_result(result: i32) {
        push(Event::Checked(result));
    }

    unsafe extern "win64" fn view_handle(out: *mut u64) {
        push(Event::Handle("view"));
        unsafe { out.write(VIEWS.with(|views| *views.borrow()) as u64) };
    }

    const TITLE: Step4bTitle = Step4bTitle {
        rtv_handle,
        dsv_handle,
        gfx_ring_take,
        compute_ring_take,
        gfx_keep_cbv,
        compute_keep_cbv,
        view_from_info,
        gfx_keep_srv,
        compute_keep_srv,
        buffer_take,
        buffer_give_back,
        check_result,
        view_handle,
    };

    unsafe fn called(rt: &Step4bRuntime, kind: Step4bKind, args: [u64; 6]) -> u64 {
        let [a, b, c, d, e, f] = args;
        unsafe {
            match kind {
                Step4bKind::CbvAt(class) => rt.cbv_at(class, a, b, Rewrite::at(c, d, e)),
                Step4bKind::CbvAtRingAddress(class) => rt.cbv_at_ring_address(class, a, b, c, d),
                Step4bKind::SrvBufferAt(class) => {
                    rt.srv_buffer_at(class, a, b, BufferView { format: f as u8, address: c, size: d, stride: e });
                }
                Step4bKind::SrvFromData(class) => return rt.srv_from_data(class, a, b, c, d),
                _ => return rt.run(kind, args),
            }
        }
        0
    }

    fn ran(world: &World, kind: Step4bKind, args: [u64; 6]) -> (u64, Vec<Event>) {
        let rt = Step4bRuntime { title: TITLE, at: world.at, bridge: BRIDGE };
        events();
        let result = unsafe { called(&rt, kind, args) };
        (result, events())
    }

    #[test]
    fn the_native_views_send_their_one_call_to_the_device_and_a_sampler_is_then_published() {
        let world = world(true);
        let device = |cmd| Event::Device(world.device, cmd);
        let srv = DeviceCmd::ShaderResourceView { resource: RESOURCE, desc: DESC, handle: HANDLE };
        assert_eq!(ran(&world, Step4bKind::ShaderResourceView, [RESOURCE, DESC, HANDLE, 0, 0, 0]), (0, vec![device(srv)]));
        let uav = DeviceCmd::UnorderedAccessView { resource: RESOURCE, counter: 0, desc: DESC, handle: HANDLE };
        assert_eq!(ran(&world, Step4bKind::UnorderedAccessView, [RESOURCE, DESC, HANDLE, 0, 0, 0]), (0, vec![device(uav)]));
        let published = DeviceCmd::CopyDescriptors { count: 1, to: HANDLE + SAMPLER_DISTANCE, from: HANDLE, kind: 1 };
        assert_eq!(
            ran(&world, Step4bKind::Sampler, [DESC, HANDLE, 0, 0, 0, 0]),
            (0, vec![device(DeviceCmd::Sampler { desc: DESC, handle: HANDLE }), device(published)])
        );
        assert_eq!(ran(&world, Step4bKind::Publish, [HANDLE, 1, 0, 0, 0, 0]), (0, vec![device(published)]));
        assert_eq!(ran(&world, Step4bKind::Publish, [HANDLE, 0, 0, 0, 0, 0]), (0, Vec::new()));
    }

    #[test]
    fn a_native_target_view_takes_its_handle_from_the_title_keeps_it_and_views_the_texture_resource() {
        let world = world(true);
        let viewed = viewed();
        let args = viewed.shaped(1, false, 1, 0x1c);
        let rtv = DeviceCmd::RenderTargetView { resource: RESOURCE, desc: [0x4_0000_001c, 2, 0], handle: HANDLE };
        assert_eq!(ran(&world, Step4bKind::RenderTargetView, args), (0, vec![Event::Handle("rtv"), Event::Device(world.device, rtv)]));
        assert_eq!(peek::<u64>(viewed.view + target_view::HANDLE), HANDLE);
        let dsv = DeviceCmd::DepthStencilView { resource: RESOURCE, desc: [0x3_0000_001c, 0x2_0000_0000, 0], handle: HANDLE + 0x20 };
        assert_eq!(ran(&world, Step4bKind::DepthStencilView, args), (0, vec![Event::Handle("dsv"), Event::Device(world.device, dsv)]));
        assert_eq!(peek::<u64>(viewed.view + target_view::HANDLE), HANDLE + 0x20);
    }

    #[test]
    fn a_native_cbv_slot_at_an_address_leaves_exactly_the_record_the_title_would() {
        for class in [ContextClass::Gfx, ContextClass::Compute] {
            let slotted = slotted(class, 5);
            let args = [slotted.buffer, 0x16, 0x9_0000_0000, 0x120, 0x235, 0];
            let world = world(false);
            assert_eq!(ran(&world, Step4bKind::CbvAt(class), args), (0, Vec::new()));
            let record = [0, 0xdead_5010_0000_0023, 0x120 << 32, 0, 0, 0, 0, slotted.views as u64];
            assert_eq!(peek_words::<8>(slotted.record), record);
            assert_eq!(peek_words::<2>(slotted.views), [0x10_0009_0000_0120, 0x2_403c_0000_0024]);
            assert_eq!(peek::<u64>(slotted.context + ctx_field::DIRTY), 0x8000_0000_0000_4001);
            assert_eq!(peek::<u64>(slotted.context + ctx_field::CBV_TABLE + 8 * 5), slotted.record as u64);
            assert_eq!(peek_words::<2>(slotted.context + ctx_field::CBV_TABLE + 8 * 4), [0, slotted.record as u64]);

            let ring = [slotted.buffer, 0x15, RING_ADDRESS_BASE + 0x40, 0x100, 0, 0];
            let world = self::world(true);
            let viewed = DeviceCmd::ConstantBufferView { location: RING_ADDRESS_BASE + 0x40, size: 0x100, handle: slotted.views as u64 };
            assert_eq!(ran(&world, Step4bKind::CbvAtRingAddress(class), ring), (0, vec![Event::Device(world.device, viewed)]));
            assert_eq!(peek_words::<8>(slotted.record), [0, 0xdead_5010_0000_0010, 0x40 << 32, 0, 0, 0, 0, slotted.views as u64]);
            assert_eq!(peek::<u64>(slotted.context + ctx_field::DIRTY), 0x8000_0000_0000_6001);
            assert_eq!(peek_words::<2>(slotted.views), [0x10_0009_0000_0120, 0x2_403c_0000_0024]);
        }
    }

    #[test]
    fn native_cbv_at_rounding_preserves_zero_truncation_and_wrapping_sizes() {
        for class in [ContextClass::Gfx, ContextClass::Compute] {
            for (stage, (size, count, rounded)) in [
                (0, 0, 0),
                (1, 0, 0x10),
                (15, 0, 0x10),
                (0x235, 0x23, 0x240),
                (0xffff_ffff, 0x0fff_ffff, 0),
                (0x1_0000_0011, 0x1000_0001, 0x20),
            ].into_iter().enumerate() {
                let code = 0x14 | (stage as u64 & 3);
                for (kind, address, offset, args_size) in [
                    (Step4bKind::CbvAt(class), RING_ADDRESS_BASE, 0x120, [0x1_0000_0120, size]),
                    (Step4bKind::CbvAtRingAddress(class), RING_ADDRESS_BASE - 0x10, 0xffff_fff0, [size, 0]),
                ] {
                    for device_writes in [true, false] {
                        let slot = slotted(class, 5);
                        let args = [slot.buffer, code, address, args_size[0], args_size[1], 0];
                        let location = RING_ADDRESS_BASE + offset;
                        let mut stores = slot.rewritten(count, offset).to_vec();
                        let call = if device_writes {
                            Some(DeviceCmd::ConstantBufferView { location, size: rounded, handle: slot.views as u64 })
                        } else {
                            stores.extend(slot.inline_view(location, (rounded >> 4) as u64));
                            None
                        };
                        stores.extend(slot.marked(5, ctx_field::CBV_DIRTY << (code & 3)));
                        check_stores(&world(device_writes), kind, args, call, &stores);
                    }
                }
            }
        }
    }

    #[test]
    fn a_native_cbv_slot_at_keeps_the_device_view_off_the_ring_while_checked_reads_are_off() {
        use crate::dynslots::{DYN_SLOT_TAG, KIND_ZERO_TAIL, tests::{HEAP, turned_on}};

        let _on = turned_on();
        dynslots::allow_checked_reads(false);
        let world = world(true);
        poke(world.at.ring_address_base, HEAP);
        for class in BOTH_CLASSES {
            let slot = slotted(class, 5);
            let elsewhere = [slot.buffer, 0x14, HEAP + 0x1000, 0x120, 0x235, 0];
            let call = DeviceCmd::ConstantBufferView { location: HEAP + 0x1120, size: 0x240, handle: slot.views as u64 };
            assert_eq!(ran(&world, Step4bKind::CbvAt(class), elsewhere), (0, vec![Event::Device(world.device, call)]));
            assert_eq!(peek_words::<4>(slot.views), [0; 4]);

            let address = [slot.buffer, 0x14, HEAP, 0x120, 0x235, 0];
            let ring = [slot.buffer, 0x14, HEAP + 0x120, 0x235, 0, 0];
            for (kind, args) in [(Step4bKind::CbvAt(class), address), (Step4bKind::CbvAtRingAddress(class), ring)] {
                poke(slot.views, [0u32; 8]);
                assert_eq!(ran(&world, kind, args), (0, Vec::new()));
                let [tag, flags, _, _, bytes, ..] = peek::<[u32; 8]>(slot.views);
                assert_eq!((tag, flags & KIND_ZERO_TAIL, bytes), (DYN_SLOT_TAG, 0, 0x240));
            }
        }
    }

    #[test]
    fn a_native_cbv_slot_from_data_copies_into_the_ring_keeps_the_slot_and_then_rewrites_its_record() {
        for class in [ContextClass::Gfx, ContextClass::Compute] {
            let slotted = slotted(class, 7);
            let world = world(true);
            let ring = block(0x100);
            poke(world.at.ring_base, ring as u64 - 0x480);
            RING.with(|taken| *taken.borrow_mut() = ring);
            let data = block(0x40);
            poke(data, [0x0102_0304_0506_0708u64, 0x1112_1314_1516_1718, 0x2122_2324_2526_2728, 0x3132_3334_3536_3738]);
            let (result, events) = ran(&world, Step4bKind::CbvFromData(class), [slotted.buffer, 7, data as u64, 0x19, 0, 0]);
            let viewed = DeviceCmd::ConstantBufferView { location: RING_GPU_BASE + 0x480, size: 0x20, handle: slotted.views as u64 };
            assert_eq!(result, slotted.record as u64);
            assert_eq!(
                events,
                [
                    Event::RingTake { class, context: slotted.context, bytes: 0x30, alignment: 0x100 },
                    Event::Keep { class, context: slotted.context, slot: 7, taken: ring, flag: 0 },
                    Event::Device(world.device, viewed),
                ]
            );
            assert_eq!(peek_words::<5>(ring), [0x0102_0304_0506_0708, 0x1112_1314_1516_1718, 0x2122_2324_2526_2728, 0x38, 0]);
            assert_eq!(peek_words::<8>(slotted.record), [0, 0xdead_5010_0000_0001, 0x480 << 32, 0, 0, 0, 0, slotted.views as u64]);
            assert_eq!(peek::<u64>(slotted.context + ctx_field::DIRTY), 0x8000_0000_0000_0001);
        }
    }

    #[test]
    fn constants_from_data_clear_alignment_slack_and_a_16_byte_tail() {
        for class in [ContextClass::Gfx, ContextClass::Compute] {
            for (bytes, owned) in [(0x19usize, 0x30u32), (0x100, 0x110), (0x101, 0x120), (0, 16)] {
                let slotted = slotted(class, 7);
                let world = world(true);
                let ring = block(0x300);
                unsafe { std::ptr::write_bytes(ring as *mut u8, 0xcd, 0x300) };
                poke(world.at.ring_base, ring as u64 - 0x500);
                RING.with(|taken| *taken.borrow_mut() = ring);
                let data: Vec<u8> = (0..bytes).map(|at| at as u8 | 1).collect();
                let args = [slotted.buffer, 7, data.as_ptr() as u64, bytes as u64, 0, 0];
                let (_, events) = ran(&world, Step4bKind::CbvFromData(class), args);
                assert_eq!(events[0], Event::RingTake { class, context: slotted.context, bytes: owned, alignment: 0x100 });
                let left = unsafe { std::slice::from_raw_parts(ring as *const u8, 0x300) };
                assert_eq!(left[..bytes], data[..]);
                assert!(left[bytes..owned as usize].iter().all(|&byte| byte == 0));
                assert!(left[owned as usize..].iter().all(|&byte| byte == 0xcd));
            }
        }
    }

    #[test]
    fn a_native_default_view_copies_or_writes_the_record_and_hands_a_placed_texture_to_the_title() {
        let copies = world(true);
        let textured = textured(&copies, 1);
        let args = [textured.texture as u64, 3, 4, 0, 0, 0];
        let call = DeviceCmd::CopyDescriptors { count: 1, to: textured.views as u64, from: textured.default_view as u64, kind: 0 };
        assert_eq!(ran(&copies, Step4bKind::TextureDefaultView, args), (0, vec![Event::Device(copies.device, call)]));
        assert_eq!(peek_words::<4>(textured.views), [0; 4]);

        let writes = world(false);
        let textured = self::textured(&writes, 1);
        let args = [textured.texture as u64, 3, 4, 0, 0, 0];
        assert_eq!(ran(&writes, Step4bKind::TextureDefaultView, args), (0, Vec::new()));
        assert_eq!(peek_words::<4>(textured.views), [0xa1, 0xa2, 0xa3, 0xa4]);

        poke(textured.texture + texture_field::PLACED_SIZE, 0x40u32);
        poke(textured.views, [0u64; 4]);
        let left = Event::ViewFromInfo { record: textured.record, first: 4, second: 3 };
        assert_eq!(ran(&writes, Step4bKind::TextureDefaultView, args), (VIEW_FROM_INFO_RESULT, vec![left]));
        assert_eq!(peek_words::<4>(textured.views), [0; 4]);
    }

    #[test]
    fn a_native_buffer_slot_sends_its_placed_view_binds_its_record_and_marks_its_stage() {
        for class in [ContextClass::Gfx, ContextClass::Compute] {
            let world = world(true);
            let args = |buffer| [buffer, 0x16, 0x1234, 0x100, 0, 0x27];
            let srv = bound(class, view_slot::SRV_RECORDS, 5);
            let call = placed_view(false, 0x100, [0x1_0000_0027, 0x1688, 0, 0x40, 1, 0x1234, 22, 0]);
            assert_eq!(ran(&world, Step4bKind::SrvBufferAt(class), args(srv.buffer)), (0, vec![Event::Device(world.device, call)]));
            assert_eq!(peek_words::<2>(srv.context + ctx_field::SRV_TABLE + 8 * 4), [0, srv.record as u64]);
            assert_eq!(peek::<u64>(srv.context + ctx_field::DIRTY), 0x8000_0000_0000_0104);
            assert_eq!(peek::<u64>(srv.context + ctx_field::UAV_TABLE + 8 * 5), 0);

            let uav = bound(class, view_slot::UAV_RECORDS, 5);
            let call = placed_view(true, 0x100, [0x1_0000_0027, 0, 0x40, 0, 1, 0x1234, 0, 0]);
            assert_eq!(ran(&world, Step4bKind::UavBufferAt(class), args(uav.buffer)), (0, vec![Event::Device(world.device, call)]));
            assert_eq!(peek_words::<2>(uav.context + ctx_field::UAV_TABLE + 8 * 4), [0, uav.record as u64]);
            assert_eq!(peek::<u64>(uav.context + ctx_field::DIRTY), 0x8000_0000_0000_0140);
            assert_eq!(peek::<u64>(uav.context + ctx_field::SRV_TABLE + 8 * 5), 0);
        }
    }

    #[test]
    fn a_native_view_slot_from_data_copies_into_the_ring_keeps_the_slot_and_views_the_copy() {
        for class in [ContextClass::Gfx, ContextClass::Compute] {
            let slot = bound(class, view_slot::SRV_RECORDS, 7);
            let world = world(true);
            poke(world.at.remap_len, 0u64);
            let ring = block(0x40);
            RING.with(|taken| *taken.borrow_mut() = ring);
            let data = block(0x40);
            poke(data, [0x0102_0304_0506_0708u64, 0x1112_1314_1516_1718, 0x2122_2324_2526_2728, 0x3132_3334_3536_3738]);
            let (result, events) = ran(&world, Step4bKind::SrvFromData(class), [slot.buffer, 7, data as u64, 0x19, 0, 0]);
            let call = placed_view(false, 0x19, [0x1_0000_0027, 0x1688, 0, 6, 1, ring as u64, 22, 0]);
            assert_eq!(result, slot.record as u64);
            assert_eq!(
                events,
                [
                    Event::RingTake { class, context: slot.context, bytes: 0x29, alignment: 0x10 },
                    Event::KeepView { class, context: slot.context, slot: 7, taken: ring, flag: 0 },
                    Event::Device(world.device, call),
                ]
            );
            assert_eq!(peek_words::<5>(ring), [0x0102_0304_0506_0708, 0x1112_1314_1516_1718, 0x2122_2324_2526_2728, 0x38, 0]);
            assert_eq!(peek::<u64>(slot.context + ctx_field::DIRTY), 0x8000_0000_0000_0100);
        }
    }

    #[test]
    fn interleaved_ring_allocations_publish_only_exact_logical_ends() {
        use crate::dynslots::{DYN_SLOT_TAG, KIND_ZERO_TAIL, tests::{HEAP, turned_on}};
        let _on = turned_on();
        dynslots::allow_checked_reads(false);
        let world = world(true);
        let page = block(256);
        poke(page, [0xabab_abab_abab_ababu64; 32]);
        poke(world.at.buffer_samples, BUFFER_SAMPLES);
        poke(world.at.ring_base, page as u64);
        poke(world.at.ring_gpu_base, HEAP);
        poke(world.at.ring_address_base, HEAP);
        poke(world.at.remap_base, page as u64);
        poke(world.at.remap_len, 256u64);
        poke(world.at.remap_to, HEAP);
        ring::test_tail_arena(page as u64, 1, 256);
        let mut ctx = [0u64; 20];
        ctx[18] = page as u64 + 256;
        ctx[19] = 256;
        let bump = |ctx: &mut [u64; 20], size| unsafe {
            crate::sga_step5_b3::ring_try_bump(ctx.as_mut_ptr() as u64, size, 16, world.at.ring_base)
        };
        let first = bump(&mut ctx, 48);
        let second = bump(&mut ctx, 48);
        assert_eq!((first, second), (page as u64 + 192, page as u64 + 128));
        let srv = bound(ContextClass::Gfx, view_slot::SRV_RECORDS, 5);
        let view = block(32);
        poke(srv.record + view_slot::HANDLE, view as u64);
        let show = |address, bytes| ran(&world, Step4bKind::SrvBufferAt(ContextClass::Gfx), [srv.buffer, 0x14, address, bytes, 0, 0x27]);
        assert_eq!(show(first, 32).1.len(), 1);
        assert_eq!(peek::<u64>(first as usize + 32), 0xabab_abab_abab_abab);
        assert_eq!(peek_words::<2>(first as usize + 48), [0; 2]);
        assert!(show(first, 48).1.is_empty());
        let [tag, kind, low, high, ..] = peek::<[u32; 8]>(view);
        assert_eq!((tag, kind & KIND_ZERO_TAIL), (DYN_SLOT_TAG, KIND_ZERO_TAIL));
        assert_ne!(u64::from(low) | u64::from(high) << 32, 0);
        assert!(show(second + 16, 32).1.is_empty());

        ring::forget_page(page as u64);
        assert_eq!(show(first, 48).1.len(), 1);
    }

    #[test]
    fn frame_heap_ranges_need_no_view_when_they_reach_their_own_zero_tail() {
        use crate::dynslots::{DYN_SLOT_TAG, KIND_ZERO_TAIL, TailOwner, tests::{HEAP, turned_on}};
        use crate::frame_tails::{FrameSpan, buffer_at, moved_on};
        let _on = turned_on();
        dynslots::allow_checked_reads(false);
        let world = world(true);
        let heap = block(512 + 64).next_multiple_of(64);
        poke(heap, [0xabab_abab_abab_ababu64; 64]);
        poke(world.at.buffer_samples, BUFFER_SAMPLES);
        poke(world.at.remap_base, heap as u64);
        poke(world.at.remap_len, 512u64);
        poke(world.at.remap_to, HEAP);
        let base = heap as u64;
        let spans = [
            FrameSpan { base, bytes: 256, used: FrameUse::Certified },
            FrameSpan { base: base + 256, bytes: 256, used: FrameUse::Lists },
        ];
        moved_on(&spans, &[base]);
        unsafe { buffer_at(base).unwrap().publish(base, 48) };
        let srv = bound(ContextClass::Gfx, view_slot::SRV_RECORDS, 5);
        let view = block(32);
        poke(srv.record + view_slot::HANDLE, view as u64);
        let show = |address, bytes, stride, format| {
            ran(&world, Step4bKind::SrvBufferAt(ContextClass::Gfx), [srv.buffer, 0x14, address, bytes, stride, format]).1.len()
        };
        for (address, bytes) in [(base, 48), (base + 24, 24), (base + 44, 4)] {
            assert_eq!(show(address, bytes, 4, 0), 0);
            let [tag, kind, low, high, len, stride, ..] = peek::<[u32; 8]>(view);
            assert_eq!((tag, kind & KIND_ZERO_TAIL, len, stride), (DYN_SLOT_TAG, KIND_ZERO_TAIL, bytes as u32, 4));
            let generation = u64::from(low) | u64::from(high) << 32;
            assert_eq!(frame_tails::tail_generation(address, len), Some(generation));
        }
        assert_eq!(peek::<[u8; 16]>(heap + 48), [0; 16]);
        assert_eq!(peek::<[u8; 8]>(heap + 64), [0xab; 8]);
        let rt = Step4bRuntime { title: TITLE, at: world.at, bridge: BRIDGE };
        let bind = |bytes| unsafe { called(&rt, Step4bKind::SrvBufferAt(ContextClass::Gfx), [srv.buffer, 0x14, base, bytes, 4, 0]) };
        events();
        let steady = crate::mesh_producer::tests::allocations(|| (0..64).for_each(|_| {
            unsafe { buffer_at(base).unwrap().publish(base, 48) };
            bind(48);
        }));
        assert_eq!((steady, events().len()), (0, 0));
        assert_ne!(crate::mesh_producer::tests::allocations(|| { bind(44); }), 0);
        assert_eq!(events().len(), 1);
        let written = dynslots::tail_windows()[TailOwner::FrameHeap as usize];
        assert_eq!(written, 67);
        for (address, bytes) in [(base, 44), (base + 8, 16), (base, 52), (base, 64), (base + 48, 16), (base + 64, 48), (base + 256, 48)] {
            assert_eq!(show(address, bytes, 4, 0), 1, "{bytes} at {}", address - base);
        }
        assert_eq!(show(base, 48, 0, 2), 1);
        let source = |address, bytes| source_among(std::iter::once(address), std::iter::empty(), bytes);
        assert_eq!(source(base, 44), RangeSource::InteriorSlice);
        assert_eq!(source(base + 256, 48), RangeSource::InstanceList);
        assert_eq!(source(base + 512, 48), RangeSource::OutsideRing);

        let page = block(512) as u64;
        ring::test_tail_arena(page, 2, 256);
        assert_eq!(source(page + 240, 16), RangeSource::InteriorSlice);
        assert_eq!(source(page + 240, 32), RangeSource::PageCross);
        assert_eq!(source_among(std::iter::once(8), std::iter::once(page), 16), RangeSource::AliasMiss);

        moved_on(&spans, &[base]);
        assert_eq!(show(base, 48, 4, 0), 1);
        assert_eq!(dynslots::tail_windows()[TailOwner::FrameHeap as usize], written);
    }

    #[test]
    fn instance_lists_bind_their_own_zero_tail_and_inner_slices_chain_for_two_frames() {
        use crate::dynslots::{DYN_SLOT_TAG, KIND_ZERO_TAIL, TailOwner, tests::{HEAP, turned_on}};
        use crate::frame_tails::{FrameSpan, moved_on, publish_list, spoil};
        use std::sync::{Mutex, atomic::{AtomicBool, AtomicU64, Ordering::Relaxed}};
        static CARD: AtomicU64 = AtomicU64::new(0);
        static MAPPED: AtomicBool = AtomicBool::new(true);
        static RETIRED: Mutex<Vec<u64>> = Mutex::new(Vec::new());
        thread_local! {
            static TURNED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
            static CLEARS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        }
        let _on = turned_on();
        dynslots::allow_checked_reads(false);
        let world = world(true);
        let title = block(1024 + 64).next_multiple_of(64);
        let card = block(1024 + 64).next_multiple_of(64);
        for at in [title, card] {
            poke(at, [0xabab_abab_abab_ababu64; 128]);
        }
        CARD.store(card as u64, Relaxed);
        frame_lists::on_card_tail(|address| {
            let mapped = MAPPED.load(Relaxed);
            if mapped {
                CLEARS.set(CLEARS.get() + 1);
                poke((CARD.load(Relaxed) + address - HEAP) as usize, [0u8; 16]);
            }
            mapped
        });
        ring::on_descriptor_retirement(|head| {
            if head >= 1 << 40 {
                RETIRED.lock().unwrap().push(head);
            }
            TURNED.set(TURNED.get() + 1);
        });
        poke(world.at.buffer_samples, BUFFER_SAMPLES);
        poke(world.at.remap_base, title as u64);
        poke(world.at.remap_len, 1024u64);
        poke(world.at.remap_to, HEAP);
        let base = title as u64;
        let spans = [
            FrameSpan { base, bytes: 512, used: FrameUse::CardLists },
            FrameSpan { base: base + 512, bytes: 512, used: FrameUse::Lists },
        ];
        let srv = bound(ContextClass::Gfx, view_slot::SRV_RECORDS, 5);
        let view = block(32);
        poke(srv.record + view_slot::HANDLE, view as u64);
        let rt = Step4bRuntime { title: TITLE, at: world.at, bridge: BRIDGE };
        let bind = |address, bytes, stride, format| {
            unsafe { called(&rt, Step4bKind::SrvBufferAt(ContextClass::Gfx), [srv.buffer, 0x14, address, bytes, stride, format]) };
            events().len()
        };
        let chain = || {
            let mut seen = None;
            assert!(frame_lists::with_views(base + 64, 48, &mut |head, generation| {
                seen = Some((head as *const AtomicU64, generation.load(Relaxed)));
            }));
            let (head, generation) = seen.unwrap();
            (unsafe { &*head }, generation)
        };

        const SLICE: u64 = 48;
        const LIST: u32 = 4 * SLICE as u32;
        moved_on(&spans, &[base, base + 512]);
        let lists = [base + 128, base + 640];
        for list in lists {
            unsafe { publish_list(list, LIST) };
        }
        let untouched = peek::<[u8; 1024]>(card);
        let mut expected = untouched;
        for list in lists {
            for slice in 0..4 {
                let address = list + slice * SLICE;
                assert_eq!(bind(address, SLICE, 4, 0), usize::from(slice != 3), "slice {slice}");
                let end = (address + SLICE - base) as usize;
                if slice == 3 {
                    expected[end..end + 16].fill(0);
                    let [tag, kind, low, high, len, ..] = peek::<[u32; 8]>(view);
                    assert_eq!((tag, kind & KIND_ZERO_TAIL, len), (DYN_SLOT_TAG, KIND_ZERO_TAIL, SLICE as u32));
                    let generation = u64::from(low) | u64::from(high) << 32;
                    assert_eq!(frame_tails::tail_generation(address, len), Some(generation));
                }
                assert_eq!(peek::<[u8; 1024]>(card), expected, "slice {slice}");
            }
            assert_eq!(bind(list, u64::from(LIST) + 4, 4, 0), 1);
            assert_eq!(bind(list + 3 * SLICE, SLICE, 0, 2), 1, "a typed view keeps its own");
        }
        assert_eq!(peek::<[u8; 16]>((lists[0] - base) as usize + title + LIST as usize), [0xab; 16]);
        assert_eq!(peek::<[u8; 16]>((lists[1] - base) as usize + title + LIST as usize), [0; 16]);

        let windows = || dynslots::tail_windows()[TailOwner::List as usize];
        let last = lists[0] + 3 * SLICE;
        let before = windows();
        let steady = crate::mesh_producer::tests::allocations(|| (0..64).for_each(|_| { bind(last, SLICE, 4, 0); }));
        assert_eq!((steady, windows()), (0, before + 64));
        MAPPED.store(false, Relaxed);
        assert_eq!((bind(last, SLICE, 4, 0), windows()), (0, before + 65), "a tail cleared once stays clear");
        unsafe { publish_list(lists[0], LIST) };
        assert_eq!((bind(last, SLICE, 4, 0), windows()), (1, before + 65));
        MAPPED.store(true, Relaxed);
        let cleared = CLEARS.get();
        for (at, bytes) in [(last, SLICE), (last, SLICE), (last + 16, SLICE - 16)] {
            assert_eq!(bind(at, bytes, 4, 0), 0);
        }
        assert_eq!(CLEARS.get(), cleared + 1, "every publication has its tail cleared once");

        let shown = |address, bytes, stride, format| {
            let reasons = [
                Tally::InnerSlice, Tally::Uncertified, Tally::Unaligned, Tally::Typed, Tally::ClearRefused, Tally::Unpublished,
                Tally::Unfilled,
            ];
            let before = reasons.map(crate::tally::mine);
            assert_eq!(bind(address, bytes, stride, format), 1);
            assert!(frame_lists::with_views(address, bytes, &mut |_, _| {}));
            let mut grown = reasons.into_iter().zip(before).filter(|&(reason, before)| crate::tally::mine(reason) != before);
            let (reason, before) = grown.next().unwrap();
            assert_eq!((crate::tally::mine(reason), grown.next()), (before + 1, None));
            reason
        };
        assert_eq!([0, 1, 2].map(|slice| shown(lists[0] + slice * SLICE, SLICE, 4, 0)), [Tally::InnerSlice; 3]);
        assert_eq!(shown(lists[0], u64::from(LIST) + 4, 4, 0), Tally::Uncertified);
        assert_eq!(shown(last, SLICE + 2, 2, 0), Tally::Unaligned);
        assert_eq!([shown(last, SLICE, 0, 0x1c), shown(last, SLICE, 0, 2)], [Tally::Typed, Tally::Unfilled]);
        unsafe { publish_list(lists[0], LIST) };
        MAPPED.store(false, Relaxed);
        assert_eq!(shown(last, SLICE, 4, 0), Tally::ClearRefused);
        MAPPED.store(true, Relaxed);
        let unfilled = crate::tally::mine(Tally::Unfilled);
        assert!(frame_lists::with_views(last, SLICE, &mut |_, _| {}));
        assert_eq!(crate::tally::mine(Tally::Unfilled), unfilled + 1);

        const SPACED: u32 = SLICE as u32 + 16;
        for heap in [base, base + 512] {
            moved_on(&spans, &[base, base + 512]);
            for at in [title, card] {
                poke(at, [0xabab_abab_abab_ababu64; 128]);
            }
            let mut item = [0, heap + 64, 0, 0, 0];
            let mut places = [u32::MAX, (heap - base) as u32 + 64, u32::MAX, u32::MAX, u32::MAX];
            let mut entries = LIST / 4;
            let taken = frame_lists::Taken { address: heap + 64, size: LIST, slices: 4 };
            assert!(unsafe { frame_lists::separate(&mut item, &mut places, &mut entries, taken) });
            assert_eq!((item[1], entries), (heap + 64, SPACED));
            let views = || [
                Tally::InnerSlice, Tally::Uncertified, Tally::Unaligned, Tally::Typed, Tally::ClearRefused, Tally::Unpublished,
                Tally::Unfilled,
            ].map(crate::tally::mine);
            let shown = views();
            let mut expected = peek::<[u8; 1024]>(card);
            for slice in 0..4 {
                let address = item[1] + slice * u64::from(entries);
                assert_eq!(bind(address, SLICE, 4, 0), 0, "slice {slice}");
                let [_, kind, low, high, len, ..] = peek::<[u32; 8]>(view);
                assert_eq!((kind & KIND_ZERO_TAIL, len), (KIND_ZERO_TAIL, SLICE as u32), "slice {slice}");
                let generation = u64::from(low) | u64::from(high) << 32;
                assert_eq!(frame_tails::tail_generation(address, len), Some(generation));
                let end = (address + SLICE - base) as usize;
                expected[end..end + 16].fill(0);
                assert_eq!(peek::<[u8; 1024]>(card), expected, "slice {slice}");
            }
            assert_eq!(views(), shown);
        }
        moved_on(&spans, &[base, base + 512]);
        for list in lists {
            unsafe { publish_list(list, LIST) };
        }

        let (first, one) = chain();
        first.store(1 << 40 | 7, Relaxed);
        moved_on(&spans, &[base + 512]);
        let (second, two) = chain();
        assert!(!std::ptr::eq(first, second) && one != two && one != 0);
        assert_eq!(second.load(Relaxed), 0);
        second.store(1 << 40 | 8, Relaxed);
        assert!(RETIRED.lock().unwrap().is_empty());
        assert_eq!(bind(last, SLICE, 4, 0), 0, "the last frame's list may still be bound");
        assert_eq!(bind(lists[1] + 3 * SLICE, SLICE, 4, 0), 1);
        moved_on(&spans, &[base]);
        assert_eq!(*RETIRED.lock().unwrap(), [1 << 40 | 7]);
        assert_eq!(chain().0.load(Relaxed), 0);
        assert_eq!(bind(last, SLICE, 4, 0), 1);
        unsafe { publish_list(lists[0], LIST) };
        assert_eq!(bind(last, SLICE, 4, 0), 0);
        let turned = TURNED.get();
        spoil(base);
        assert_eq!(TURNED.get(), turned + 1, "packets look at their lists again");
        assert_eq!(bind(last, SLICE, 4, 0), 1);
        assert!(!frame_lists::with_views(base + 1024, 48, &mut |_, _| unreachable!()));
    }

    #[test]
    fn graphics_callback_upload_publishes_before_the_caller_retains_the_pointer() {
        use crate::dynslots::{DYN_SLOT_TAG, KIND_ZERO_TAIL, tests::{HEAP, turned_on}};
        unsafe extern "win64" fn write_plain(address: *mut u8, bytes: u64) {
            unsafe { address.write_bytes(0xba, bytes as usize) };
        }
        unsafe extern "win64" fn write_captured(state: usize, address: *mut u8, bytes: u64) {
            unsafe { address.write_bytes(state as u8, bytes as usize) };
        }
        let _on = turned_on();
        dynslots::allow_checked_reads(false);
        let world = world(true);
        poke(world.at.buffer_samples, BUFFER_SAMPLES);
        let page = block(128);
        ring::test_tail_arena(page as u64, 1, 128);
        poke(world.at.remap_base, page as u64);
        poke(world.at.remap_len, 128u64);
        poke(world.at.remap_to, HEAP);
        RING.with(|taken| *taken.borrow_mut() = page);
        let slot = bound(ContextClass::Gfx, view_slot::SRV_RECORDS, 5);
        let views = block(32);
        poke(slot.record + view_slot::HANDLE, views as u64);
        let callback = |state, entry| {
            let capture = [state, entry];
            let args = [slot.buffer, 0x14, capture.as_ptr() as u64, 48, 0, 0x27];
            ran(&world, Step4bKind::GraphicsSrvCallback, args)
        };
        for (state, entry, fill) in [
            (0usize, write_plain as *const () as usize, 0xba),
            (0x17, write_captured as *const () as usize, 0x17),
        ] {
            let (ret, events) = callback(state, entry);
            assert_eq!(ret, page as u64);
            assert_eq!(events, [Event::RingTake { class: ContextClass::Gfx, context: slot.context, bytes: 64, alignment: 16 }]);
            assert_eq!(peek::<[u8; 64]>(page)[..48], [fill; 48]);
            assert_eq!(peek::<[u8; 64]>(page)[48..], [0; 16]);
            let [tag, kind, ..] = peek::<[u32; 8]>(views);
            assert_eq!(tag, DYN_SLOT_TAG);
            assert_ne!(kind & KIND_ZERO_TAIL, 0);
        }

        let table = slot.context + ctx_field::SRV_TABLE + 5 * 8;
        assert_eq!(peek::<u64>(table), slot.record as u64);
        let (ret, events) = ran(&world, Step4bKind::GraphicsSrvCallback, [slot.buffer, 0x14, 0, 0, 0, 0]);
        assert_eq!(ret, 0);
        assert_eq!(peek::<u64>(table), 0);
        assert_eq!(events, [Event::KeepView { class: ContextClass::Gfx, context: slot.context, slot: 5, taken: 0, flag: 1 }]);
    }

    #[test]
    fn the_slot_writers_leave_a_slot_record_for_a_device_call_and_nothing_else_differs() {
        use crate::dynslots::{DYN_SLOT_TAG, KIND_CONSTANT, KIND_PRESENT, KIND_RAW, NO_WINDOW, WINDOW_STEP, tests::{HEAP, turned_on}};
        let world = world(true);
        poke(world.at.buffer_samples, BUFFER_SAMPLES);
        poke(world.at.remap_len, 0u64);
        poke(world.at.ring_gpu_base, HEAP);
        poke(world.at.ring_address_base, HEAP);
        let ring = block(0x100);
        poke(world.at.ring_base, ring as u64 - 0x480);
        let data = block(0x40);
        poke(data, [0x0102_0304_0506_0708u64; 8]);
        let constants = KIND_PRESENT | KIND_CONSTANT;
        let moved = HEAP + WINDOW_STEP + 0x140;
        let halves = |at: u64| [at as u32, (at >> 32) as u32];
        for class in [ContextClass::Gfx, ContextClass::Compute] {
            let cases = [
                (Step4bKind::CbvAt(class), [0x16, HEAP, 0x1_0000_0120, 0x1_0000_0235, 0], [constants, 0, 0x120, 0x240, 0], HEAP + 0x120),
                (Step4bKind::CbvAtRingAddress(class), [0x15, HEAP + 0x40, 0x100, 0, 0], [constants, 0, 0x40, 0x100, 0], HEAP + 0x40),
                (Step4bKind::CbvFromData(class), [5, data as u64, 0x19, 0, 0], [constants, 0, 0x480, 0x20, 0], HEAP + 0x480),
                (Step4bKind::SrvBufferAt(class), [0x16, moved, 0x300, 0x30, 0x1c], [KIND_PRESENT | 0x1c, 1, 0x140, 0x300, 0x30], moved),
                (Step4bKind::SrvBufferAt(class), [0x16, moved, 0x100, 0, 0x27], [KIND_PRESENT | KIND_RAW | 4 << 16 | 0x27, 1, 0x140, 0x100, 0], moved),
                (Step4bKind::SrvFromData(class), [5, data as u64, 0x19, 0, 0], [KIND_PRESENT | KIND_RAW | 4 << 16 | 0x27, NO_WINDOW, 0, 0x19, 0], ring as u64),
            ];
            for (kind, [code, from, size, bytes, format], [flags, window, offset, described, stride], at) in cases {
                let shader = matches!(kind, Step4bKind::SrvBufferAt(_) | Step4bKind::SrvFromData(_));
                let (context, buffer, views) = if shader {
                    let slot = bound(class, view_slot::SRV_RECORDS, 5);
                    let views = block(0x20);
                    poke(slot.record + view_slot::HANDLE, views as u64);
                    (slot.context, slot.buffer, views)
                } else {
                    let slot = slotted(class, 5);
                    (slot.context, slot.buffer, slot.views)
                };
                let words = if shader { VIEW_SLOT_BYTES } else { CONTEXT_BYTES } / 8;
                let state = || unsafe { std::slice::from_raw_parts(context as *const u64, words) }.to_vec();
                let before = state();
                let args = [buffer, code, from, size, bytes, format];
                RING.with(|taken| *taken.borrow_mut() = ring);
                poke(ring, [0u64; 8]);
                let (result, mut sent) = ran(&world, kind, args);
                let (after, copied) = (state(), peek_words::<8>(ring));
                assert_eq!(peek_words::<4>(views), [0; 4]);

                before.iter().enumerate().for_each(|(at, word)| poke(context + 8 * at, *word));
                poke(ring, [0u64; 8]);
                let on = turned_on();
                let native = ran(&world, kind, args);
                drop(on);
                assert!(matches!(sent.pop(), Some(Event::Device(device, _)) if device == world.device), "{}", kind.name());
                assert_eq!(native, (result, sent), "{}", kind.name());
                assert!(state() == after, "{}", kind.name());
                assert_eq!(peek_words::<8>(ring), copied);
                let [low, high] = halves(at);
                assert_eq!(peek::<[u32; 8]>(views), [DYN_SLOT_TAG, flags, window, offset, described, stride, low, high], "{}", kind.name());
            }
        }
    }

    struct Shown {
        context: usize,
        buffer: u64,
        record: usize,
        views: usize,
    }

    fn shown(class: ContextClass, index: usize) -> Shown {
        let slot = bound(class, view_slot::SRV_RECORDS, index);
        let views = block(0x20);
        poke(slot.record + view_slot::HANDLE, views as u64);
        Shown { context: slot.context, buffer: slot.buffer, record: slot.record, views }
    }

    fn fed_world() -> World {
        let world = world(true);
        poke(world.at.buffer_samples, BUFFER_SAMPLES);
        poke(world.at.remap_len, 0u64);
        world
    }

    fn filled_ring(bytes: usize) -> usize {
        let ring = block(bytes);
        unsafe { std::ptr::write_bytes(ring as *mut u8, 0xcd, bytes) };
        RING.with(|taken| *taken.borrow_mut() = ring);
        ring
    }

    fn bytes_at(at: usize, bytes: usize) -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(at as *const u8, bytes) }.to_vec()
    }

    const BOTH_CLASSES: [ContextClass; 2] = [ContextClass::Gfx, ContextClass::Compute];
    const RAW_WORDS: u32 = crate::dynslots::KIND_PRESENT | crate::dynslots::KIND_RAW | 4 << 16 | 0x27;

    #[test]
    fn a_view_slot_from_data_copies_every_byte_it_was_given_clears_its_tail_and_touches_no_other() {
        use crate::dynslots::{DYN_SLOT_TAG, KIND_ZERO_TAIL, NO_WINDOW, tests::{HEAP, turned_on}};

        const ROOM: usize = 0x2000;
        let _on = turned_on();
        let world = fed_world();
        for class in BOTH_CLASSES {
            for tail in [false, true] {
                for size in [4usize, 0x7c, 0x80, 0x84, 0x100, 0x1004] {
                    let slot = shown(class, 7);
                    let ring = filled_ring(ROOM);
                    let seen = if tail { HEAP } else { ring as u64 };
                    poke(world.at.remap_base, ring as u64);
                    poke(world.at.remap_to, seen);
                    poke(world.at.remap_len, ROOM as u64);
                    if tail {
                        ring::test_tail_arena(ring as u64, 1, ROOM as u32);
                    }
                    let data: Vec<u8> = (0..size).map(|at| (at * 7) as u8 | 1).collect();
                    let args = [slot.buffer, 7, data.as_ptr() as u64, size as u64, 0, 0];
                    let owned = size + 16;
                    let (result, events) = ran(&world, Step4bKind::SrvFromData(class), args);
                    assert_eq!(result, slot.record as u64);
                    assert_eq!(
                        events,
                        [
                            Event::RingTake { class, context: slot.context, bytes: owned as u32, alignment: 0x10 },
                            Event::KeepView { class, context: slot.context, slot: 7, taken: ring, flag: 0 },
                        ],
                        "{size:#x} {tail}"
                    );
                    let mut left = vec![0xcd; ROOM];
                    left[..size].copy_from_slice(&data);
                    left[size..owned].fill(0);
                    assert!(bytes_at(ring, ROOM) == left, "{size:#x} {tail}");
                    let generation = ring::tail_generation(ring as u64, size as u32);
                    assert_eq!(generation.is_some(), tail);
                    let kind = RAW_WORDS | if tail { KIND_ZERO_TAIL } else { 0 };
                    let [low, high] = generation.map_or([NO_WINDOW, 0], |generation| [generation as u32, (generation >> 32) as u32]);
                    let record = [DYN_SLOT_TAG, kind, low, high, size as u32, 0, seen as u32, (seen >> 32) as u32];
                    assert_eq!(peek::<[u32; 8]>(slot.views), record, "{size:#x} {tail}");
                    assert_eq!(peek::<u64>(slot.context + ctx_field::DIRTY), 0x8000_0000_0000_0100);
                    assert_eq!(peek::<u64>(slot.context + ctx_field::SRV_TABLE + 8 * 7), 0);
                }
            }
        }
    }

    #[test]
    fn a_shader_slot_without_its_own_zero_tail_takes_the_exact_view_while_checked_reads_are_off() {
        use crate::dynslots::tests::{HEAP, turned_on};

        let _on = turned_on();
        dynslots::allow_checked_reads(false);
        let world = fed_world();
        let data = block(0x80);
        for owns_tail in [false, true] {
            for class in BOTH_CLASSES {
                let slot = shown(class, 5);
                let call = |view| DeviceCmd::PlacedView {
                    unordered: false,
                    resource: [1, 0, 0x40, SHAPE, BUFFER_SAMPLES, BUFFER_SAMPLES, 0],
                    view,
                    handle: slot.views as u64,
                };
                let at = [slot.buffer, 0x16, HEAP + 0x120, 0x40, 0x10, 0x1c];
                let placed = call([0x1_0000_001c, 0x1688, 0, 0x10_0000_0004, 0, HEAP + 0x120, 56, 0]);
                assert_eq!(ran(&world, Step4bKind::SrvBufferAt(class), at), (0, vec![Event::Device(world.device, placed)]));
                assert_eq!(peek::<u64>(slot.context + ctx_field::DIRTY), 0x8000_0000_0000_0104);
                assert_eq!(peek::<u64>(slot.context + ctx_field::SRV_TABLE + 8 * 5), slot.record as u64);

                for size in if owns_tail { vec![0x41, 0x42, 0x43] } else { vec![0x40, 0x41] } {
                    let ring = filled_ring(0x100);
                    if owns_tail {
                        ring::test_tail_arena(ring as u64, 1, 0x100);
                    }
                    let (result, events) = ran(&world, Step4bKind::SrvFromData(class), [slot.buffer, 5, data as u64, size, 0, 0]);
                    let mut placed = call([0x1_0000_0027, 0x1688, 0, 0x10, 1, ring as u64, 22, 0]);
                    if let DeviceCmd::PlacedView { resource, .. } = &mut placed {
                        resource[2] = size;
                    }
                    assert_eq!(result, slot.record as u64);
                    assert_eq!(
                        events,
                        [
                            Event::RingTake { class, context: slot.context, bytes: size as u32 + 16, alignment: 0x10 },
                            Event::KeepView { class, context: slot.context, slot: 5, taken: ring, flag: 0 },
                            Event::Device(world.device, placed),
                        ]
                    );
                    let end = size as usize;
                    assert_eq!(bytes_at(ring + end, 16), [0; 16]);
                    assert!(bytes_at(ring + end + 16, 0x100 - end - 16).iter().all(|&byte| byte == 0xcd));
                }
                assert_eq!(peek_words::<4>(slot.views), [0; 4]);
            }
        }
    }

    #[test]
    fn a_ring_that_wraps_between_two_fills_is_viewed_where_each_fill_landed_at_its_remapped_place() {
        use crate::dynslots::{DYN_SLOT_TAG, WINDOW_STEP, tests::{HEAP, turned_on}};

        const PAGE: usize = 0x1000;
        const LAST: usize = PAGE - 0x40;
        let _on = turned_on();
        let world = fed_world();
        for class in BOTH_CLASSES {
            let page = filled_ring(PAGE + 0x10);
            let fed = HEAP + WINDOW_STEP - LAST as u64;
            poke(world.at.remap_base, page as u64);
            poke(world.at.remap_len, PAGE as u64);
            poke(world.at.remap_to, fed);
            let slots = [shown(class, 3), shown(class, 4)];
            let datas = [[0x11u8; 0x40], [0x22; 0x40]];
            for ((slot, data), (index, past)) in slots.iter().zip(&datas).zip([(3, LAST), (4, 0)]) {
                RING.with(|taken| *taken.borrow_mut() = page + past);
                let (_, events) = ran(&world, Step4bKind::SrvFromData(class), [slot.buffer, index, data.as_ptr() as u64, 0x40, 0, 0]);
                let kept = Event::KeepView { class, context: slot.context, slot: index, taken: page + past, flag: 0 };
                assert_eq!(events[1..], [kept]);
            }
            let mut left = vec![0xcd; PAGE + 0x10];
            left[..0x40].fill(0x22);
            left[0x40..0x50].fill(0);
            left[LAST..PAGE].fill(0x11);
            left[PAGE..].fill(0);
            assert!(bytes_at(page, PAGE + 0x10) == left);
            let record = |window: u32, offset: u64, at: u64| {
                [DYN_SLOT_TAG, RAW_WORDS, window, offset as u32, 0x40, 0, at as u32, (at >> 32) as u32]
            };
            assert_eq!(peek::<[u32; 8]>(slots[0].views), record(1, 0, HEAP + WINDOW_STEP));
            assert_eq!(peek::<[u32; 8]>(slots[1].views), record(0, WINDOW_STEP - LAST as u64, fed));

            let slot = shown(class, 5);
            for (address, seen) in [(page as u64 + 0x30, fed + 0x30), (page as u64 + PAGE as u64, page as u64 + PAGE as u64)] {
                assert_eq!(ran(&world, Step4bKind::SrvBufferAt(class), [slot.buffer, 0x16, address, 0x40, 0x10, 0x1c]), (0, Vec::new()));
                assert_eq!(peek::<[u32; 8]>(slot.views)[6..], [seen as u32, (seen >> 32) as u32], "{address:#x}");
            }
        }
    }

    #[test]
    fn a_shader_slot_no_record_can_name_goes_to_the_device_as_the_title_describes_it() {
        use crate::dynslots::tests::{HEAP, VIEWS, turned_on};

        let _on = turned_on();
        let world = fed_world();
        let unknown_samples = fed_world();
        poke(unknown_samples.at.buffer_samples, SAMPLES);
        for class in BOTH_CLASSES {
            let cases: [(&World, Option<u64>, [u64; 4], [u64; 3]); 8] = [
                (&world, Some(VIEWS.start + 0x40), [HEAP, 0x100, 0x10, 0x1c], [0x10_0000_0010, 0, 56]),
                (&world, Some(0), [HEAP, 0x100, 0x10, 0x1c], [0x10_0000_0010, 0, 56]),
                (&unknown_samples, None, [HEAP, 0x100, 0x10, 0x1c], [0x10_0000_0010, 0, 56]),
                (&world, None, [0, 0x100, 0x10, 0x1c], [0x10_0000_0010, 0, 56]),
                (&world, None, [HEAP, 0xf, 0x10, 0x1c], [0x10_0000_0000, 0, 56]),
                (&world, None, [HEAP, 0, 0, 0x27], [0, 1, 22]),
                (&world, None, [HEAP, 0x1_0000_0100, 0x10, 0x1c], [0x10_1000_0010, 0, 56]),
                (&world, None, [HEAP, 0x100, 0, 0x80], [1, 0, 0]),
            ];
            for (world, handle, [address, size, stride, format], [counted, raw, layout]) in cases {
                let slot = shown(class, 5);
                let handle = handle.unwrap_or(slot.views as u64);
                poke(slot.record + view_slot::HANDLE, handle);
                let samples = peek::<u64>(world.at.buffer_samples);
                let call = DeviceCmd::PlacedView {
                    unordered: false,
                    resource: [1, 0, size, SHAPE, samples, samples, 0],
                    view: [0x1_0000_0000 | format, 0x1688, 0, counted, raw, address, layout, 0],
                    handle,
                };
                let sent = ran(world, Step4bKind::SrvBufferAt(class), [slot.buffer, 0x16, address, size, stride, format]);
                assert_eq!(sent, (0, vec![Event::Device(world.device, call)]), "{size:#x} {stride:#x} {format:#x}");
                assert_eq!(peek_words::<4>(slot.views), [0; 4]);
                assert_eq!(peek::<u64>(slot.context + ctx_field::DIRTY), 0x8000_0000_0000_0104);
                assert_eq!(peek::<u64>(slot.context + ctx_field::SRV_TABLE + 8 * 5), slot.record as u64);
            }

            let slot = shown(class, 5);
            poke(slot.record + view_slot::HANDLE, VIEWS.start);
            let ring = filled_ring(0x20);
            let (result, events) = ran(&world, Step4bKind::SrvFromData(class), [slot.buffer, 5, 0xda7a, 0, 0, 0]);
            let call = DeviceCmd::PlacedView {
                unordered: false,
                resource: [1, 0, 0, SHAPE, BUFFER_SAMPLES, BUFFER_SAMPLES, 0],
                view: [0x1_0000_0027, 0x1688, 0, 0, 1, ring as u64, 22, 0],
                handle: VIEWS.start,
            };
            assert_eq!((result, events.last()), (slot.record as u64, Some(&Event::Device(world.device, call))));
            assert_eq!(bytes_at(ring, 0x20), [[0; 16], [0xcd; 16]].concat());
        }
    }

    #[test]
    fn an_unordered_buffer_slot_and_a_slot_without_a_device_keep_the_title_view() {
        let _on = crate::dynslots::tests::turned_on();
        let world = world(true);
        poke(world.at.buffer_samples, BUFFER_SAMPLES);
        for class in [ContextClass::Gfx, ContextClass::Compute] {
            let uav = bound(class, view_slot::UAV_RECORDS, 5);
            let (_, sent) = ran(&world, Step4bKind::UavBufferAt(class), [uav.buffer, 0x16, 0x1234, 0x100, 0, 0x27]);
            assert!(matches!(sent[..], [Event::Device(_, DeviceCmd::PlacedView { unordered: true, .. })]));
            let slotted = slotted(class, 5);
            ran(&self::world(false), Step4bKind::CbvAt(class), [slotted.buffer, 0x16, 0x9_0000_0000, 0x120, 0x235, 0]);
            assert_eq!(peek_words::<2>(slotted.views), [0x10_0009_0000_0120, 0x2_403c_0000_0024]);
        }
    }

    #[test]
    fn a_native_placed_view_hands_the_device_the_descriptions_where_the_caller_keeps_them() {
        let world = world(true);
        let resource = block(0x40);
        let view = block(0x40);
        poke(resource, [1u64, 0, 0x80, SHAPE, SAMPLES, SAMPLES, 0]);
        poke(view, [0x1_0000_0027u64, 0x1688, 0, 0x20, 1, 0x1234, 22, 0]);
        let call = placed_view(false, 0x80, [0x1_0000_0027, 0x1688, 0, 0x20, 1, 0x1234, 22, 0]);
        assert_eq!(
            ran(&world, Step4bKind::PlacedSrv, [resource as u64, view as u64, HANDLE, 0, 0, 0]),
            (0, vec![Event::Device(world.device, call)])
        );
    }

    fn lent(bytes: usize, views: usize, placing: i32) {
        BYTES.with(|taken| *taken.borrow_mut() = bytes);
        VIEWS.with(|handle| *handle.borrow_mut() = views);
        PLACING.with(|result| *result.borrow_mut() = placing);
    }

    #[test]
    fn a_native_buffer_takes_its_bytes_fills_them_places_itself_and_then_views_its_constants() {
        let world = world(true);
        poke(world.at.pool_count, 2u16);
        poke(world.at.remap_len, 0u64);
        let constants = buffered(7, 0xf003, 0x94, 0x0a, 1);
        let bytes = block(0x40);
        let views = block(0x10);
        let data = block(0x20);
        lent(bytes, views, 5);
        poke(data, [0x0102_0304_0506_0708u64, 0x1112_1314_1516_1718, 0x2122_2324_2526_2728]);
        poke(constants.init, [data as u64, 0x11, 0]);
        let (result, events) = ran(&world, Step4bKind::BufferCreate, constants.args(true));
        let place = constants.placed(&world, bytes as u64, 0x20, 0x2_0004);
        let view = DeviceCmd::ConstantBufferView { location: bytes as u64, size: 0x20, handle: views as u64 };
        assert_eq!(result, 1);
        assert_eq!(
            events,
            [
                Event::BufferTake { pool: 1, kind: 2, bytes: 48, alignment: 0x10 },
                Event::Device(world.placer, place),
                Event::Checked(5),
                Event::Handle("view"),
                Event::Device(world.device, view),
            ]
        );
        assert_eq!(peek::<u8>(constants.buffer + buffer_field::POOL), 0x0e);
        assert_eq!(peek_words::<5>(constants.buffer + buffer_field::ADDRESS), [bytes as u64, PLACED, 0, 0, views as u64]);
        assert_eq!(peek_words::<3>(bytes), [0x0102_0304_0506_0708, 0x1112_1314_1516_1718, 0x28]);
        assert_eq!(peek_words::<2>(views), [0, 0]);

        let mem = unsafe { ProcessMemory::new() };
        let before = Before { pool: 0x0a, ..Before::default() };
        let forecast = |result| expected(&mem, &world.at, Step4bKind::BufferCreate, constants.args(true), &before, result);
        assert_eq!(forecast(0xffff_ff01).unwrap().calls, [Some(place), Some(view)]);
        assert_eq!(forecast(0xffff_ff01).unwrap().drift(&mem, "BufferCreate", 1), Vec::new());
        assert_eq!(forecast(0xffff_ff00), None);
    }

    #[test]
    fn owned_buffer_upload_clamps_initial_data_and_zeros_only_through_the_tail() {
        let world = world(true);
        poke(world.at.remap_len, 0u64);
        let bytes = block(64);
        let data = block(64);
        poke(bytes, [0xabu8; 64]);
        poke(data, [0x42u8; 64]);
        lent(bytes, block(16), 0);
        let constants = buffered(7, 3, 0x94, 0x0a, 1);
        poke(constants.init, [data as u64, 64, 0]);
        assert_eq!(ran(&world, Step4bKind::BufferCreate, constants.args(true)).0, 1);
        assert_eq!(peek::<[u8; 21]>(bytes), [0x42; 21]);
        assert_eq!(peek::<[u8; 27]>(bytes + 21), [0; 27]);
        assert_eq!(peek::<[u8; 16]>(bytes + 48), [0xab; 16]);
    }

    #[test]
    fn a_native_buffer_given_its_bytes_takes_none_and_writes_the_view_the_device_leaves_to_it() {
        let world = world(false);
        let given = block(0x40);
        let views = block(0x10);
        lent(0, views, 0);
        let constants = buffered(0x10, 4, 4, 0x18, 0);
        poke(constants.init + buffer_field::INIT_ADDRESS, given as u64);
        poke(constants.init, 0xda7au64);
        poke(constants.buffer + buffer_field::RESOURCE, RESOURCE);
        poke(world.at.remap_base, given as u64);
        assert_eq!(ran(&world, Step4bKind::BufferCreate, constants.args(true)), (1, vec![Event::Handle("view")]));
        assert_eq!(peek::<u8>(constants.buffer + buffer_field::POOL), 0x18);
        assert_eq!(peek_words::<5>(constants.buffer + buffer_field::ADDRESS), [given as u64, 0, 0, 0, views as u64]);
        assert_eq!(peek_words::<2>(views), [REMAP_TO + 0x10_0000_0000_0000, 0x2_403c_0000_0004]);

        let vertices = buffered(0x10, 4, 1, 0x18, 0);
        poke(vertices.init + buffer_field::INIT_ADDRESS, given as u64);
        assert_eq!(ran(&world, Step4bKind::BufferCreate, vertices.args(true)), (1, Vec::new()));
        assert_eq!(peek_words::<5>(vertices.buffer + buffer_field::ADDRESS), [given as u64, 0, 0, 0, REMAP_TO]);
    }

    #[test]
    fn a_native_buffer_that_gets_no_bytes_or_no_place_fails_and_gives_back_only_bytes_it_took() {
        let world = world(true);
        poke(world.at.pool_count, 2u16);
        poke(world.at.remap_len, 0u64);
        let took = Event::BufferTake { pool: 1, kind: 2, bytes: 48, alignment: 0x10 };
        let starved = buffered(7, 3, 0x94, 0x0a, 1);
        lent(0, 0, 0);
        assert_eq!(ran(&world, Step4bKind::BufferCreate, starved.args(false)), (0, vec![took]));
        assert_eq!(peek::<u8>(starved.buffer + buffer_field::POOL), 0x0a);

        let refused = buffered(7, 3, 0x94, 0x0a, 1);
        let bytes = block(0x40);
        lent(bytes, 0, -5);
        poke(refused.buffer + buffer_field::POOL + 1, 0xabu8);
        let place = refused.placed(&world, bytes as u64, 0x20, 0x2_0004);
        assert_eq!(
            ran(&world, Step4bKind::BufferCreate, refused.args(false)),
            (0, vec![took, Event::Device(world.placer, place), Event::Checked(-5), Event::GiveBack { pool: 0xab02, bytes }])
        );
        assert_eq!(peek_words::<5>(refused.buffer + buffer_field::ADDRESS), [0; 5]);

        let lent_bytes = buffered(7, 3, 0x94, 0x0a, 1);
        poke(lent_bytes.init + buffer_field::INIT_ADDRESS, bytes as u64);
        let place = lent_bytes.placed(&world, bytes as u64, 0x20, 0x2_0004);
        assert_eq!(
            ran(&world, Step4bKind::BufferCreate, lent_bytes.args(true)),
            (0, vec![Event::Device(world.placer, place), Event::Checked(-5)])
        );
    }

    #[test]
    fn the_title_addresses_are_the_image_base_plus_each_rva() {
        let base = 0x1_4000_0000;
        let at = Addresses::from_image(base);
        assert_eq!(
            [at.device, at.sampler_distance, at.ring_gpu_base, at.ring_address_base, at.ring_base, at.default_views],
            [0x1_4875_9d00, 0x1_475e_7010, 0x1_475d_f138, 0x1_475d_f140, 0x1_475d_f1b8, 0x1_475e_7540]
        );
        assert_eq!(
            [at.placing_device, at.remap_base, at.remap_len, at.remap_to, at.buffer_samples, at.format_bits, at.format_layouts],
            [0x1_475d_f048, 0x1_49e1_dac0, 0x1_49e1_dac8, 0x1_49e1_dad0, 0x1_4615_c080, 0x1_461e_d5b8, 0x1_461e_db9c]
        );
        assert_eq!([at.resource_iid, at.pool_count], [0x1_463f_a690, 0x1_4a94_3ab8]);
        let title = unsafe { Step4bTitle::from_image(base) };
        assert_eq!(
            [
                title.rtv_handle as usize,
                title.dsv_handle as usize,
                title.gfx_ring_take as usize,
                title.compute_ring_take as usize,
                title.gfx_keep_cbv as usize,
                title.compute_keep_cbv as usize,
                title.view_from_info as usize,
            ],
            [0x1_40cc_2a60, 0x1_414a_6a30, 0x1_44d9_f3e0, 0x1_44e3_2420, 0x1_4000_6b10, 0x1_4004_c8a0, 0x1_44ec_c510]
        );
        assert_eq!(
            [
                title.gfx_keep_srv as usize,
                title.compute_keep_srv as usize,
                title.buffer_take as usize,
                title.buffer_give_back as usize,
                title.check_result as usize,
                title.view_handle as usize,
            ],
            [0x1_4000_4430, 0x1_4003_1190, 0x1_4247_4690, 0x1_4010_86b0, 0x1_44e9_b660, 0x1_4006_de60]
        );
    }

    const LONGEST_DISPLACED: usize = 10;

    fn with_function_table(image: &[u8]) -> Vec<u8> {
        const PE_AT: usize = 0x80;
        const PE64_AT: usize = PE_AT + 24;
        const EXCEPTION_DIRECTORY_AT: usize = PE64_AT + 112 + 8 * 3;
        const TABLE_AT: usize = 0x1000;
        const ROW: usize = 12;

        let mut image = image.to_vec();
        let mut put = |at: usize, bytes: &[u8]| image[at..at + bytes.len()].copy_from_slice(bytes);
        put(0, b"MZ");
        put(0x3c, &(PE_AT as u32).to_le_bytes());
        put(PE_AT, b"PE\0\0");
        put(PE64_AT, &0x20bu16.to_le_bytes());
        put(EXCEPTION_DIRECTORY_AT, &(TABLE_AT as u32).to_le_bytes());
        put(EXCEPTION_DIRECTORY_AT + 4, &((ROW * NATIVE_TARGETS.len()) as u32).to_le_bytes());
        for (index, target) in NATIVE_TARGETS.iter().enumerate() {
            let begin = target.baked.rva as u32;
            put(TABLE_AT + ROW * index, &begin.to_le_bytes());
            put(TABLE_AT + ROW * index + 4, &(begin + PROLOGUE_LEN as u32).to_le_bytes());
        }
        image
    }

    #[cfg(windows)]
    #[test]
    fn apply_wraps_the_entries_in_check_mode_and_detours_them_only_in_native_mode_with_a_bridge() {
        use SgaStep4Mode::{Check, Native, Off};

        let count = NATIVE_TARGETS.iter().filter(|target| !target.kind.host_owned()).count();
        assert_eq!(count, 20);
        let end = NATIVE_TARGETS.iter().map(|target| target.baked.rva).max().unwrap();
        let mut pristine = vec![0u8; end + PROLOGUE_LEN];
        for target in &NATIVE_TARGETS {
            pristine[target.baked.rva..target.baked.rva + PROLOGUE_LEN].copy_from_slice(&target.baked.prologue);
        }
        // Simulate larp::pieces::install patching 0x6dc20 before sga_step4b::apply runs.
        pristine[title_rva::BUFFER_CREATE] = 0xe9;
        pristine[title_rva::BUFFER_CREATE + 1] = 0x55;
        let mut image = pristine.clone();
        let (base, size) = (image.as_mut_ptr() as usize, image.len());
        let run = |mode, bridge| unsafe { apply(mode, base, size, bridge) };
        let bridge = Some(BRIDGE);
        let checked = Report { verified: count, ..Report::default() };

        assert_eq!(run(Off, bridge), Report { mode: Off, ..Report::default() });
        assert_eq!(run(Check, bridge), Report { mode: Check, refused: count, ..checked });
        assert_eq!(run(Native, None), Report { mode: Native, ..checked });
        assert!(image == pristine);

        let mut tabled = with_function_table(&pristine);
        let wrapped = unsafe { apply(Check, tabled.as_mut_ptr() as usize, tabled.len(), bridge) };
        assert_eq!(wrapped, Report { mode: Check, installed: count, ..checked });
        for target in &NATIVE_TARGETS {
            let at = target.baked.rva;
            if target.kind.host_owned() {
                assert_eq!(tabled[at..at + PROLOGUE_LEN], pristine[at..at + PROLOGUE_LEN]);
                continue;
            }
            assert_eq!(tabled[at], 0xe9);
            assert_eq!(tabled[at + LONGEST_DISPLACED..at + PROLOGUE_LEN], pristine[at + LONGEST_DISPLACED..at + PROLOGUE_LEN]);
        }

        image[title_rva::DSV_CREATE + 7] ^= 0xff;
        assert_eq!(run(Native, bridge), Report { mode: Native, verified: count - 1, mismatched: 1, ..Report::default() });
        image[title_rva::DSV_CREATE + 7] ^= 0xff;
        assert!(image == pristine);

        assert_eq!(run(Native, bridge), Report { mode: Native, installed: count, ..checked });
        let mut expected = pristine.clone();
        for target in &NATIVE_TARGETS {
            let at = target.baked.rva;
            if target.kind.host_owned() {
                assert_eq!(image[at..at + PROLOGUE_LEN], pristine[at..at + PROLOGUE_LEN]);
                continue;
            }
            assert_eq!(image[at], 0xe9);
            let rel = i32::from_le_bytes(image[at + 1..at + 5].try_into().unwrap());
            let stub = (base + at + 5).wrapping_add_signed(rel as isize);
            let live_stub = unsafe { std::slice::from_raw_parts(stub as *const u8, 14) };
            assert_eq!(live_stub, crate::tail_jump_stub(native_entry(at).unwrap()));
            expected[at..at + 5].copy_from_slice(&image[at..at + 5]);
        }
        assert!(image == expected);
        assert_eq!(run(Native, bridge), Report { mode: Native, verified: 0, mismatched: count, ..Report::default() });
        assert!(image == expected);
    }
}
