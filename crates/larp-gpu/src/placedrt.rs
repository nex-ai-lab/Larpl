//! Render targets placed alone at offset 0 of a dedicated heap instead of committed (`LARP_PLACED_RT`).
//! Each is zero-filled on a private direct queue before it is handed out, as committed memory would be.

use std::ffi::OsStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows::Win32::Foundation::{CloseHandle, E_POINTER, HANDLE};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
    DXGI_FORMAT_R10G10B10A2_UNORM,
};
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{GUID, Interface};

const FORMATS: [DXGI_FORMAT; 4] = [
    DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
    DXGI_FORMAT_B8G8R8A8_UNORM,
    DXGI_FORMAT_R10G10B10A2_UNORM,
];

const DIRECT_LAYOUTS: [D3D12_BARRIER_LAYOUT; 15] = [
    D3D12_BARRIER_LAYOUT_COMMON,
    D3D12_BARRIER_LAYOUT_GENERIC_READ,
    D3D12_BARRIER_LAYOUT_RENDER_TARGET,
    D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
    D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_COPY_SOURCE,
    D3D12_BARRIER_LAYOUT_COPY_DEST,
    D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE,
    D3D12_BARRIER_LAYOUT_RESOLVE_DEST,
    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON,
    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ,
    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS,
    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE,
    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST,
];

const PAGE: u64 = 64 << 10;
const MSAA_PAGE: u64 = 4 << 20;
const WAIT_MS: u32 = 5_000;
const KEY: GUID = GUID::from_u128(0x5c3a_9e17_b84d_4f02_a6e1_0d7f_29c4_b853);

static PLACED: AtomicU64 = AtomicU64::new(0);
static ALIAS_MEMBERS: AtomicU64 = AtomicU64::new(0);
static HEAP_BYTES: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static PARKED: AtomicU64 = AtomicU64::new(0);
static OFF: AtomicBool = AtomicBool::new(false);
static LAST_LINE: AtomicU64 = AtomicU64::new(0);
static INIT: Mutex<Option<Init>> = Mutex::new(None);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Auto,
    On,
    Off,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Adapter {
    discrete_nvidia: bool,
    uma: bool,
    wine: bool,
}

/// What has been placed since start: textures, those at alias-pool addresses, heap bytes, and fallbacks to committed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    pub(crate) placed: u64,
    pub(crate) alias_members: u64,
    pub(crate) heap_bytes: u64,
    pub(crate) fallbacks: u64,
    pub(crate) parked: u64,
}

/// Reads the counters without a lock.
pub(crate) fn counts() -> Counts {
    Counts {
        placed: PLACED.load(Ordering::Relaxed),
        alias_members: ALIAS_MEMBERS.load(Ordering::Relaxed),
        heap_bytes: HEAP_BYTES.load(Ordering::Relaxed),
        fallbacks: FALLBACKS.load(Ordering::Relaxed),
        parked: PARKED.load(Ordering::Relaxed),
    }
}

fn mode(value: Option<&OsStr>) -> Mode {
    const WORDS: [&str; 9] = ["auto", "1", "on", "true", "yes", "0", "off", "false", "no"];
    match larp_core::switch::word_in("LARP_PLACED_RT", value, &WORDS) {
        Some("1" | "on" | "true" | "yes") => Mode::On,
        Some("0" | "off" | "false" | "no") => Mode::Off,
        _ => Mode::Auto,
    }
}

fn decide(mode: Mode, adapter: Adapter) -> bool {
    match mode {
        Mode::On => true,
        Mode::Off => false,
        Mode::Auto => adapter.discrete_nvidia && !adapter.uma && !adapter.wine,
    }
}

/// Resolves `LARP_PLACED_RT` for this adapter and logs the mode, once per run.
pub(crate) fn announce(host: &crate::host::Host) {
    active(host);
}

fn active(host: &crate::host::Host) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let mode = mode(std::env::var_os("LARP_PLACED_RT").as_deref());
        let adapter =
            Adapter { discrete_nvidia: host.is_discrete_nvidia(), uma: host.is_uma(), wine: crate::host::on_wine() };
        let on = decide(mode, adapter);
        tracing::info!(
            ?mode,
            on,
            discrete_nvidia = adapter.discrete_nvidia,
            uma = adapter.uma,
            wine = adapter.wine,
            "placed render targets (LARP_PLACED_RT): {}",
            if on { "on" } else { "off" }
        );
        on
    }) && !OFF.load(Ordering::Relaxed)
}

fn direct_layout(layout: u32) -> bool {
    DIRECT_LAYOUTS.iter().any(|l| l.0 as u32 == layout)
}

fn eligible(desc: &D3D12_RESOURCE_DESC1, layout: u32) -> bool {
    let allowed = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
    desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.SampleDesc.Count == 1
        && desc.SampleDesc.Quality == 0
        && desc.Layout == D3D12_TEXTURE_LAYOUT_UNKNOWN
        && desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 != 0
        && desc.Flags.0 & !allowed == 0
        && desc.SamplerFeedbackMipRegion == D3D12_MIP_REGION::default()
        && FORMATS.contains(&desc.Format)
        && direct_layout(layout)
}

fn heap_size(plain: (u64, u64), castable: Option<(u64, u64)>) -> Option<(u64, u64)> {
    let valid = |(size, align): (u64, u64)| size != 0 && size != u64::MAX && align.is_power_of_two();
    if !valid(plain) || castable.is_some_and(|c| !valid(c)) {
        return None;
    }
    let (cast_size, cast_align) = castable.unwrap_or_default();
    let align = plain.1.max(cast_align).max(PAGE);
    if align != PAGE && align != MSAA_PAGE {
        return None;
    }
    let size = plain.0.max(cast_size).checked_next_multiple_of(align)?;
    Some((size, align))
}

fn mip_count(width: u64, height: u32, mip_levels: u16) -> u32 {
    if mip_levels != 0 {
        return u32::from(mip_levels);
    }
    u64::BITS - width.max(u64::from(height)).max(1).leading_zeros()
}

fn target_view(format: DXGI_FORMAT, mip: u32, slices: u32) -> D3D12_RENDER_TARGET_VIEW_DESC {
    if slices > 1 {
        D3D12_RENDER_TARGET_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2DARRAY,
            Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_RTV { MipSlice: mip, FirstArraySlice: 0, ArraySize: slices, PlaneSlice: 0 },
            },
        }
    } else {
        D3D12_RENDER_TARGET_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_RTV { MipSlice: mip, PlaneSlice: 0 } },
        }
    }
}

fn plain_desc(desc: &D3D12_RESOURCE_DESC1) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: desc.Dimension,
        Alignment: desc.Alignment,
        Width: desc.Width,
        Height: desc.Height,
        DepthOrArraySize: desc.DepthOrArraySize,
        MipLevels: desc.MipLevels,
        Format: desc.Format,
        SampleDesc: desc.SampleDesc,
        Layout: desc.Layout,
        Flags: desc.Flags,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Heap,
    Placed,
    Hold,
    Tag,
    Record,
}

#[cfg(test)]
thread_local! {
    static FAIL: std::cell::Cell<Option<Stage>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn injected(stage: Stage) -> windows::core::Result<()> {
    if FAIL.get() == Some(stage) { Err(windows::Win32::Foundation::E_FAIL.into()) } else { Ok(()) }
}

#[cfg(not(test))]
fn injected(_: Stage) -> windows::core::Result<()> {
    Ok(())
}

enum Fallback {
    Size,
    Heap(windows::core::Error),
    Placed(windows::core::Error),
    Hold(windows::core::Error),
    Tag,
    Init(windows::core::Error),
    Off,
    Parked,
}

impl Fallback {
    fn step(&self) -> &'static str {
        match self {
            Fallback::Size => "size",
            Fallback::Heap(_) => "heap",
            Fallback::Placed(_) => "placement",
            Fallback::Hold(_) => "heap hold",
            Fallback::Tag => "heap count",
            Fallback::Init(_) => "zero fill",
            Fallback::Off => "placing stopped",
            Fallback::Parked => "zero fill timeout",
        }
    }

    fn error(&self) -> Option<&windows::core::Error> {
        match self {
            Fallback::Heap(e) | Fallback::Placed(e) | Fallback::Hold(e) | Fallback::Init(e) => Some(e),
            Fallback::Size | Fallback::Tag | Fallback::Off | Fallback::Parked => None,
        }
    }
}

enum InitError {
    Failed(windows::core::Error),
    Off,
    Parked,
}

/// A placed, zero-filled texture for an eligible committed render target, or `None` to make it committed.
/// Its heap is counted in `crate::hostmem` and given residency priority; the texture itself is not.
pub(crate) fn texture(
    host: &crate::host::Host,
    device: &ID3D12Device10,
    desc: &D3D12_RESOURCE_DESC1,
    layout: u32,
    clear: Option<&[u32; 5]>,
    casts: &[DXGI_FORMAT],
    alias_member: bool,
) -> Option<ID3D12Resource> {
    if !active(host) || !eligible(desc, layout) {
        return None;
    }
    attempt(host, device, desc, layout, clear, casts, alias_member)
}

fn attempt(
    host: &crate::host::Host,
    device: &ID3D12Device10,
    desc: &D3D12_RESOURCE_DESC1,
    layout: u32,
    clear: Option<&[u32; 5]>,
    casts: &[DXGI_FORMAT],
    alias_member: bool,
) -> Option<ID3D12Resource> {
    let made = place(host, device, desc, layout, clear, casts);
    match &made {
        Ok((_, bytes)) => {
            PLACED.fetch_add(1, Ordering::Relaxed);
            HEAP_BYTES.fetch_add(*bytes, Ordering::Relaxed);
            if alias_member {
                ALIAS_MEMBERS.fetch_add(1, Ordering::Relaxed);
            }
        }
        Err(why) => {
            FALLBACKS.fetch_add(1, Ordering::Relaxed);
            if matches!(why, Fallback::Parked) {
                PARKED.fetch_add(1, Ordering::Relaxed);
                tracing::warn!("placed render targets: the zero fill did not finish in time; placing stopped for the run");
            }
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(step = why.step(), error = ?why.error(), ?desc, layout, "placed render targets: made committed instead (said once; counted)");
            });
        }
    }
    minute_line();
    made.ok().map(|(texture, _)| texture)
}

fn minute_line() {
    static START: OnceLock<Instant> = OnceLock::new();
    let now = START.get_or_init(Instant::now).elapsed().as_millis() as u64 + 60_000;
    if crate::hostmem::claim_minute(&LAST_LINE, now) {
        let c = counts();
        tracing::info!(
            placed = c.placed,
            alias_members = c.alias_members,
            heap_mib = crate::hostmem::mib(c.heap_bytes),
            fallbacks = c.fallbacks,
            parked = c.parked,
            "placed render targets"
        );
    }
}

fn place(
    host: &crate::host::Host,
    device: &ID3D12Device10,
    desc: &D3D12_RESOURCE_DESC1,
    layout: u32,
    clear: Option<&[u32; 5]>,
    casts: &[DXGI_FORMAT],
) -> Result<(ID3D12Resource, u64), Fallback> {
    let plain = unsafe { host.device.GetResourceAllocationInfo(0, &[plain_desc(desc)]) };
    let castable = castable_info(host, desc, casts)?;
    let (size, align) = heap_size((plain.SizeInBytes, plain.Alignment), castable).ok_or(Fallback::Size)?;
    let heap = create_heap(host, size, align).map_err(Fallback::Heap)?;
    #[cfg(test)]
    tests::watch(&heap, "heap");
    let texture = create_placed(device, &heap, desc, layout, clear, casts).map_err(Fallback::Placed)?;
    #[cfg(test)]
    tests::watch(&texture, "texture");
    if let Err(e) = hold(&texture, &heap) {
        drop(texture);
        drop(heap);
        return Err(Fallback::Hold(e));
    }
    if !(injected(Stage::Tag).is_ok() && crate::hostmem::try_heap(crate::hostmem::Pool::Textures, &heap)) {
        drop(texture);
        drop(heap);
        return Err(Fallback::Tag);
    }
    let why = match zero_fill(host, &texture, layout) {
        Ok(()) => {
            crate::residency::set_heap(&host.device, &heap, crate::residency::Priority::Critical);
            return Ok((texture, size));
        }
        Err(InitError::Parked) => {
            std::mem::forget(texture);
            std::mem::forget(heap);
            return Err(Fallback::Parked);
        }
        Err(InitError::Failed(e)) => Fallback::Init(e),
        Err(InitError::Off) => Fallback::Off,
    };
    drop(texture);
    drop(heap);
    Err(why)
}

fn castable_info(
    host: &crate::host::Host,
    desc: &D3D12_RESOURCE_DESC1,
    casts: &[DXGI_FORMAT],
) -> Result<Option<(u64, u64)>, Fallback> {
    if casts.is_empty() {
        return Ok(None);
    }
    let device: ID3D12Device12 = host.device.cast().map_err(|_| Fallback::Size)?;
    let (count, list) = (casts.len() as u32, casts.as_ptr());
    let info = unsafe { device.GetResourceAllocationInfo3(0, 1, desc, Some(&count), Some(&list), None) };
    Ok(Some((info.SizeInBytes, info.Alignment)))
}

fn create_heap(host: &crate::host::Host, size: u64, align: u64) -> windows::core::Result<ID3D12Heap> {
    injected(Stage::Heap)?;
    let make = |flags: D3D12_HEAP_FLAGS| {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: size,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: align,
            Flags: flags,
        };
        let mut heap: Option<ID3D12Heap> = None;
        unsafe { host.device.CreateHeap(&desc, &mut heap) }?;
        heap.ok_or_else(|| E_POINTER.into())
    };
    make(D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED)
        .or_else(|_| make(D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES))
}

fn create_placed(
    device: &ID3D12Device10,
    heap: &ID3D12Heap,
    desc: &D3D12_RESOURCE_DESC1,
    layout: u32,
    clear: Option<&[u32; 5]>,
    casts: &[DXGI_FORMAT],
) -> windows::core::Result<ID3D12Resource> {
    injected(Stage::Placed)?;
    let mut texture: Option<ID3D12Resource> = None;
    unsafe {
        device.CreatePlacedResource2(
            heap,
            0,
            desc,
            D3D12_BARRIER_LAYOUT(layout as i32),
            clear.map(|v| std::ptr::from_ref(v).cast()),
            (!casts.is_empty()).then_some(casts),
            &mut texture,
        )
    }?;
    texture.ok_or_else(|| E_POINTER.into())
}

fn hold(texture: &ID3D12Resource, heap: &ID3D12Heap) -> windows::core::Result<()> {
    injected(Stage::Hold)?;
    unsafe { texture.SetPrivateDataInterface(&KEY, heap) }
}

fn zero_fill(host: &crate::host::Host, texture: &ID3D12Resource, layout: u32) -> Result<(), InitError> {
    let mut init = INIT.lock().unwrap_or_else(|e| e.into_inner());
    if OFF.load(Ordering::Relaxed) {
        return Err(InitError::Off);
    }
    let device = host.device.as_raw() as usize;
    if init.as_ref().is_none_or(|i| i.device != device) {
        *init = Some(Init::new(&host.device).map_err(InitError::Failed)?);
    }
    let Some(ctx) = init.as_mut() else { return Err(InitError::Failed(E_POINTER.into())) };
    match ctx.run(&host.device, texture, layout) {
        Ok(()) => Ok(()),
        Err(InitError::Failed(e)) => {
            if e.code() == DXGI_ERROR_DEVICE_REMOVED {
                OFF.store(true, Ordering::Relaxed);
            }
            *init = None;
            Err(InitError::Failed(e))
        }
        Err(InitError::Parked) => {
            OFF.store(true, Ordering::Relaxed);
            std::mem::forget(init.take());
            Err(InitError::Parked)
        }
        Err(InitError::Off) => Err(InitError::Off),
    }
}

struct Init {
    device: usize,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList7,
    fence: ID3D12Fence,
    event: HANDLE,
    rtv: ID3D12DescriptorHeap,
    value: u64,
}

unsafe impl Send for Init {}

impl Drop for Init {
    fn drop(&mut self) {
        let _ = unsafe { CloseHandle(self.event) };
    }
}

impl Init {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        unsafe {
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList7 =
                crate::allocators::closed_list(crate::allocators::DIRECT, device)?.cast()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let rtv: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                ..Default::default()
            })?;
            let event = CreateEventW(None, false, false, None)?;
            Ok(Self { device: device.as_raw() as usize, queue, allocator, list, fence, event, rtv, value: 0 })
        }
    }

    fn run(&mut self, device: &ID3D12Device, texture: &ID3D12Resource, layout: u32) -> Result<(), InitError> {
        let list: ID3D12CommandList = self.record(device, texture, layout).map_err(InitError::Failed)?;
        unsafe { self.queue.ExecuteCommandLists(&[Some(list)]) };
        self.value += 1;
        if unsafe { self.queue.Signal(&self.fence, self.value) }.is_err() {
            return Err(unfinished(device));
        }
        if unsafe { self.fence.SetEventOnCompletion(self.value, self.event) }.is_ok() {
            unsafe { WaitForSingleObject(self.event, WAIT_MS) };
        } else {
            self.poll();
        }
        match unsafe { self.fence.GetCompletedValue() } {
            u64::MAX => Err(InitError::Failed(DXGI_ERROR_DEVICE_REMOVED.into())),
            done if done < self.value => Err(unfinished(device)),
            _ => Ok(()),
        }
    }

    fn poll(&self) {
        let start = Instant::now();
        while unsafe { self.fence.GetCompletedValue() } < self.value
            && start.elapsed() < std::time::Duration::from_millis(u64::from(WAIT_MS))
        {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    fn record(
        &mut self,
        device: &ID3D12Device,
        texture: &ID3D12Resource,
        layout: u32,
    ) -> windows::core::Result<ID3D12CommandList> {
        injected(Stage::Record)?;
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None::<&ID3D12PipelineState>)?;
            let desc = texture.GetDesc();
            let slices = u32::from(desc.DepthOrArraySize);
            barrier(
                &self.list,
                texture,
                [D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_SYNC_RENDER_TARGET],
                [D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_RENDER_TARGET],
                [D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_LAYOUT_RENDER_TARGET],
                D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
            );
            let slot = self.rtv.GetCPUDescriptorHandleForHeapStart();
            for mip in 0..mip_count(desc.Width, desc.Height, desc.MipLevels) {
                let view = target_view(desc.Format, mip, slices);
                device.CreateRenderTargetView(texture, Some(&raw const view), slot);
                self.list.ClearRenderTargetView(slot, &[0.0; 4], None);
            }
            let to = D3D12_BARRIER_LAYOUT(layout as i32);
            if to != D3D12_BARRIER_LAYOUT_RENDER_TARGET {
                barrier(
                    &self.list,
                    texture,
                    [D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_BARRIER_SYNC_NONE],
                    [D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_ACCESS_NO_ACCESS],
                    [D3D12_BARRIER_LAYOUT_RENDER_TARGET, to],
                    D3D12_TEXTURE_BARRIER_FLAG_NONE,
                );
            }
            self.list.Close()?;
        }
        self.list.cast()
    }
}

fn unfinished(device: &ID3D12Device) -> InitError {
    match unsafe { device.GetDeviceRemovedReason() } {
        Err(_) => InitError::Failed(DXGI_ERROR_DEVICE_REMOVED.into()),
        Ok(()) => InitError::Parked,
    }
}

fn barrier(
    list: &ID3D12GraphicsCommandList7,
    texture: &ID3D12Resource,
    sync: [D3D12_BARRIER_SYNC; 2],
    access: [D3D12_BARRIER_ACCESS; 2],
    layout: [D3D12_BARRIER_LAYOUT; 2],
    flags: D3D12_TEXTURE_BARRIER_FLAGS,
) {
    let one = D3D12_TEXTURE_BARRIER {
        SyncBefore: sync[0],
        SyncAfter: sync[1],
        AccessBefore: access[0],
        AccessAfter: access[1],
        LayoutBefore: layout[0],
        LayoutAfter: layout[1],
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: u32::MAX, ..Default::default() },
        Flags: flags,
    };
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_TEXTURE,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &raw const one },
    };
    unsafe { list.Barrier(&[group]) };
}

#[cfg(test)]
mod tests {
    use super::*;

    const RT: D3D12_RESOURCE_FLAGS = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    const COMMON: u32 = D3D12_BARRIER_LAYOUT_COMMON.0 as u32;
    const CHILD: &str = "LARP_TEST_PLACEDRT_CHILD";

    thread_local! {
        static WATCHING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    static GONE: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

    const WATCH_KEY: GUID = GUID::from_u128(0x7d41_c2a8_5e93_4b16_8f0a_e3b7_6c59_d204);

    #[repr(C)]
    struct Watch {
        methods: &'static WatchMethods,
        refs: std::sync::atomic::AtomicU32,
        name: &'static str,
    }

    #[repr(C)]
    struct WatchMethods {
        query: unsafe extern "system" fn(*mut std::ffi::c_void, *const GUID, *mut *mut std::ffi::c_void) -> windows::core::HRESULT,
        add_ref: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
        release: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
    }

    static WATCH_METHODS: WatchMethods = WatchMethods { query: Watch::query, add_ref: Watch::add_ref, release: Watch::release };

    impl Watch {
        unsafe extern "system" fn query(this: *mut std::ffi::c_void, iid: *const GUID, out: *mut *mut std::ffi::c_void) -> windows::core::HRESULT {
            if out.is_null() {
                return E_POINTER;
            }
            unsafe {
                if !iid.is_null() && *iid == windows::core::IUnknown::IID {
                    Watch::add_ref(this);
                    *out = this;
                    return windows::Win32::Foundation::S_OK;
                }
                *out = std::ptr::null_mut();
            }
            windows::Win32::Foundation::E_NOINTERFACE
        }

        unsafe extern "system" fn add_ref(this: *mut std::ffi::c_void) -> u32 {
            unsafe { &*this.cast::<Watch>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
        }

        unsafe extern "system" fn release(this: *mut std::ffi::c_void) -> u32 {
            let left = unsafe { &*this.cast::<Watch>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
            if left == 0 {
                let watch = unsafe { Box::from_raw(this.cast::<Watch>()) };
                GONE.lock().unwrap_or_else(|e| e.into_inner()).push(watch.name);
            }
            left
        }
    }

    pub(super) fn watch(object: &ID3D12Object, name: &'static str) {
        if !WATCHING.get() {
            return;
        }
        let raw = Box::into_raw(Box::new(Watch { methods: &WATCH_METHODS, refs: std::sync::atomic::AtomicU32::new(1), name }));
        let unknown = unsafe { windows::core::IUnknown::from_raw(raw.cast()) };
        unsafe { object.SetPrivateDataInterface(&WATCH_KEY, &unknown) }.expect("watch a host object");
    }

    fn gone() -> Vec<&'static str> {
        std::mem::take(&mut *GONE.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub(super) fn desc(format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS, width: u64, height: u32, slices: u16, mips: u16) -> D3D12_RESOURCE_DESC1 {
        D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: width,
            Height: height,
            DepthOrArraySize: slices,
            MipLevels: mips,
            Format: format,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: flags,
            ..Default::default()
        }
    }

    pub(super) fn in_child(name: &str, ignored: bool, env: &[(&str, &str)]) -> bool {
        if std::env::var(CHILD).as_deref() == Ok(name) {
            return false;
        }
        let mut command = std::process::Command::new(std::env::current_exe().expect("test executable"));
        command.args(["--exact", name, "--test-threads=1", "--nocapture"]).env(CHILD, name);
        if ignored {
            command.arg("--ignored");
        }
        for (key, value) in env {
            command.env(key, value);
        }
        let status = command.status().expect("placed render target test child");
        assert!(status.success(), "placed render target test child {name}: {status}");
        true
    }

    pub(super) fn textures_on_card() -> u64 {
        crate::hostmem::now().pools[crate::hostmem::Pool::Textures as usize][crate::hostmem::Place::Card as usize]
    }

    #[test]
    fn eligible_takes_only_the_four_unorm_target_formats() {
        for format in 0..=191 {
            let format = DXGI_FORMAT(format);
            assert_eq!(eligible(&desc(format, RT, 64, 64, 1, 1), COMMON), FORMATS.contains(&format), "{format:?}");
        }
    }

    #[test]
    fn eligible_rejects_msaa_other_dimensions_and_foreign_flags() {
        let good = desc(DXGI_FORMAT_R8G8B8A8_UNORM, RT, 64, 64, 1, 1);
        assert!(eligible(&good, COMMON));
        assert!(eligible(&desc(DXGI_FORMAT_R8G8B8A8_UNORM, RT | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 64, 64, 6, 0), COMMON));
        let changed = |f: &dyn Fn(&mut D3D12_RESOURCE_DESC1)| {
            let mut d = good;
            f(&mut d);
            eligible(&d, COMMON)
        };
        assert!(!changed(&|d| d.SampleDesc.Count = 2));
        assert!(!changed(&|d| d.SampleDesc.Count = 4));
        assert!(!changed(&|d| d.SampleDesc.Quality = 1));
        assert!(!changed(&|d| d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D));
        assert!(!changed(&|d| d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D));
        assert!(!changed(&|d| d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER));
        assert!(!changed(&|d| d.Flags = D3D12_RESOURCE_FLAG_NONE));
        assert!(!changed(&|d| d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
        for extra in [
            D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
            D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
            D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY,
        ] {
            assert!(!changed(&|d| d.Flags = RT | extra), "{extra:?}");
        }
        assert!(!changed(&|d| d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR));
        assert!(!changed(&|d| d.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE));
        assert!(!changed(&|d| d.SamplerFeedbackMipRegion.Width = 4));
    }

    #[test]
    fn eligible_keeps_direct_queue_layouts_and_rejects_the_rest() {
        let good = desc(DXGI_FORMAT_R8G8B8A8_UNORM, RT, 64, 64, 1, 1);
        let direct = [0, 1, 2, 3, 6, 7, 8, 9, 10, 18, 19, 20, 21, 22, 23];
        for layout in (0..=40).chain([u32::MAX]) {
            assert_eq!(eligible(&good, layout), direct.contains(&layout), "layout {layout}");
        }
        for rejected in [
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
            D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
            D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE,
            D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON,
            D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS,
            D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST,
            D3D12_BARRIER_LAYOUT_VIDEO_QUEUE_COMMON,
        ] {
            assert!(!eligible(&good, rejected.0 as u32), "{rejected:?}");
        }
    }

    #[test]
    fn heap_size_takes_the_larger_of_plain_and_castable() {
        assert_eq!(heap_size((3 << 20, PAGE), None), Some((3 << 20, PAGE)));
        assert_eq!(heap_size((3 << 20, PAGE), Some((4 << 20, PAGE))), Some((4 << 20, PAGE)));
        assert_eq!(heap_size((5 << 20, PAGE), Some((4 << 20, PAGE))), Some((5 << 20, PAGE)));
        assert_eq!(heap_size((3 << 20, PAGE), Some((3 << 20, MSAA_PAGE))), Some((4 << 20, MSAA_PAGE)));
    }

    #[test]
    fn heap_size_floors_alignment_at_64_kib_and_rounds_size_up() {
        assert_eq!(heap_size((1, 4096), None), Some((PAGE, PAGE)));
        assert_eq!(heap_size((PAGE + 1, 512), None), Some((2 * PAGE, PAGE)));
        assert_eq!(heap_size((PAGE, PAGE), None), Some((PAGE, PAGE)));
    }

    #[test]
    fn heap_size_rejects_zero_error_sentinels_odd_alignments_and_overflow() {
        assert_eq!(heap_size((0, PAGE), None), None);
        assert_eq!(heap_size((u64::MAX, PAGE), None), None);
        assert_eq!(heap_size((PAGE, 0), None), None);
        assert_eq!(heap_size((PAGE, 3 * 4096), None), None);
        assert_eq!(heap_size((PAGE, 1 << 21), None), None);
        assert_eq!(heap_size((PAGE, PAGE), Some((u64::MAX, PAGE))), None);
        assert_eq!(heap_size((PAGE, PAGE), Some((0, PAGE))), None);
        assert_eq!(heap_size((PAGE, PAGE), Some((PAGE, 0))), None);
        assert_eq!(heap_size((u64::MAX - 5, PAGE), None), None);
        assert_eq!(heap_size((PAGE, PAGE), Some((u64::MAX - 5, MSAA_PAGE))), None);
    }

    #[test]
    fn mip_count_resolves_a_full_chain_and_keeps_an_explicit_one() {
        assert_eq!(mip_count(1, 1, 0), 1);
        assert_eq!(mip_count(256, 256, 0), 9);
        assert_eq!(mip_count(300, 200, 0), 9);
        assert_eq!(mip_count(3840, 2160, 0), 12);
        assert_eq!(mip_count(64, 4096, 0), 13);
        assert_eq!(mip_count(3840, 2160, 3), 3);
        assert_eq!(mip_count(16, 16, 1), 1);
    }

    #[test]
    fn target_views_name_one_mip_and_every_slice() {
        let one = target_view(DXGI_FORMAT_B8G8R8A8_UNORM, 3, 1);
        assert_eq!(one.Format, DXGI_FORMAT_B8G8R8A8_UNORM);
        assert_eq!(one.ViewDimension, D3D12_RTV_DIMENSION_TEXTURE2D);
        let t = unsafe { one.Anonymous.Texture2D };
        assert_eq!((t.MipSlice, t.PlaneSlice), (3, 0));
        let many = target_view(DXGI_FORMAT_R10G10B10A2_UNORM, 2, 6);
        assert_eq!(many.ViewDimension, D3D12_RTV_DIMENSION_TEXTURE2DARRAY);
        let a = unsafe { many.Anonymous.Texture2DArray };
        assert_eq!((a.MipSlice, a.FirstArraySlice, a.ArraySize, a.PlaneSlice), (2, 0, 6, 0));
    }

    #[test]
    fn mode_reads_the_switch_words() {
        let read = |s: &str| mode(Some(OsStr::new(s)));
        assert_eq!(mode(None), Mode::Auto);
        for on in ["1", "on", " ON ", "true", "Yes"] {
            assert_eq!(read(on), Mode::On, "{on:?}");
        }
        for off in ["0", "off", "False", " no", "OFF"] {
            assert_eq!(read(off), Mode::Off, "{off:?}");
        }
        for auto in ["auto", " Auto ", "", "maybe", "2"] {
            assert_eq!(read(auto), Mode::Auto, "{auto:?}");
        }
    }

    #[test]
    fn auto_is_on_only_for_discrete_nvidia_on_native_windows() {
        let adapter = |discrete_nvidia, uma, wine| Adapter { discrete_nvidia, uma, wine };
        let nvidia = adapter(true, false, false);
        let others = [
            ("amd or intel discrete", adapter(false, false, false)),
            ("amd or intel integrated", adapter(false, true, false)),
            ("nvidia uma", adapter(true, true, false)),
            ("nvidia under wine", adapter(true, false, true)),
            ("amd under wine", adapter(false, false, true)),
        ];
        assert!(decide(Mode::Auto, nvidia));
        for (what, a) in others {
            assert!(!decide(Mode::Auto, a), "{what}");
            assert!(decide(Mode::On, a), "{what}");
            assert!(!decide(Mode::Off, a), "{what}");
        }
        assert!(!decide(Mode::Off, nvidia));
    }

    #[test]
    fn placed_heap_is_counted_once_and_released_with_the_texture() {
        let name = "placedrt::tests::placed_heap_is_counted_once_and_released_with_the_texture";
        if in_child(name, false, &[]) {
            return;
        }
        larp_core::logging::init();
        let host = crate::host::host().expect("D3D12 device");
        let device = host.device10().expect("ID3D12Device10");
        let before = textures_on_card();
        let d = desc(DXGI_FORMAT_R8G8B8A8_UNORM, RT, 256, 200, 2, 0);
        let (texture, bytes) = place(host, device, &d, COMMON, None, &[]).unwrap_or_else(|e| panic!("placed: {} {:?}", e.step(), e.error()));
        let plain = unsafe { host.device.GetResourceAllocationInfo(0, &[plain_desc(&d)]) };
        assert_eq!(bytes, plain.SizeInBytes.next_multiple_of(PAGE));
        assert_eq!(textures_on_card() - before, bytes, "the heap alone is counted, not the texture as well");
        let made = unsafe { texture.GetDesc() };
        assert_eq!(u32::from(made.MipLevels), mip_count(256, 200, 0));
        assert_eq!(made.DepthOrArraySize, 2);
        let mut size = 0u32;
        assert!(unsafe { texture.GetPrivateData(&KEY, &mut size, None) }.is_ok(), "the texture holds its heap");
        drop(texture);
        assert_eq!(textures_on_card(), before, "the heap went with the texture");
    }

    #[test]
    fn every_failed_step_falls_back_with_nothing_counted() {
        let name = "placedrt::tests::every_failed_step_falls_back_with_nothing_counted";
        if in_child(name, false, &[]) {
            return;
        }
        larp_core::logging::init();
        let host = crate::host::host().expect("D3D12 device");
        let device = host.device10().expect("ID3D12Device10");
        let d = desc(DXGI_FORMAT_B8G8R8A8_UNORM, RT, 128, 128, 1, 1);
        WATCHING.set(true);
        let released: [(Stage, &[&str]); 5] = [
            (Stage::Heap, &[]),
            (Stage::Placed, &["heap"]),
            (Stage::Hold, &["texture", "heap"]),
            (Stage::Tag, &["texture", "heap"]),
            (Stage::Record, &["texture", "heap"]),
        ];
        for (stage, order) in released {
            FAIL.set(Some(stage));
            gone();
            let (card, was) = (textures_on_card(), counts());
            assert!(attempt(host, device, &d, COMMON, None, &[], false).is_none(), "{stage:?}");
            let now = counts();
            assert_eq!(gone(), order, "{stage:?}: what was made is released, the texture before its heap");
            assert_eq!(textures_on_card(), card, "{stage:?}: nothing left counted");
            assert_eq!((now.fallbacks, now.placed, now.heap_bytes), (was.fallbacks + 1, was.placed, was.heap_bytes), "{stage:?}");
            assert!(!OFF.load(Ordering::Relaxed), "{stage:?}: an ordinary failure keeps placing on");
        }
        FAIL.set(None);
        WATCHING.set(false);
        let was = counts();
        let texture = attempt(host, device, &d, COMMON, None, &[], true).expect("placed again after the failures");
        let now = counts();
        assert_eq!((now.placed, now.alias_members, now.fallbacks), (was.placed + 1, was.alias_members + 1, was.fallbacks));
        drop(texture);
    }

    #[test]
    fn a_title_render_target_is_placed_and_its_heap_counted_once() {
        let name = "placedrt::tests::a_title_render_target_is_placed_and_its_heap_counted_once";
        if in_child(name, false, &[("LARP_PLACED_RT", "1")]) {
            return;
        }
        larp_core::logging::init();
        let host = crate::host::host().expect("D3D12 device");
        let (card, was) = (textures_on_card(), counts());
        let target: [u32; 14] = [3, 0, 0, 0, 640, 0, 360, 1 | 1 << 16, 28, 1, 0, 0, 1, 0];
        let texture = crate::resource::title_texture_for_test(&target).expect("a host render target");
        let now = counts();
        assert_eq!(now.placed, was.placed + 1, "the render target was placed");
        assert_eq!(textures_on_card() - card, now.heap_bytes - was.heap_bytes, "counted once, as its heap");
        drop(texture);
        assert_eq!(textures_on_card(), card);
        FAIL.set(Some(Stage::Hold));
        let before = counts();
        let fell_back = crate::resource::title_texture_for_test(&target).expect("a committed render target after a failed placement");
        FAIL.set(None);
        let now = counts();
        assert_eq!((now.placed, now.fallbacks), (before.placed, before.fallbacks + 1), "the failed placement fell back");
        let size = unsafe { host.device.GetResourceAllocationInfo(0, &[fell_back.GetDesc()]) }.SizeInBytes;
        assert_eq!(textures_on_card() - card, size, "the committed fallback is counted once");
        let mut held = 0u32;
        assert!(unsafe { fell_back.GetPrivateData(&KEY, &mut held, None) }.is_err(), "the fallback is committed, with no heap of its own");
        drop(fell_back);
        assert_eq!(textures_on_card(), card);
        let float: [u32; 14] = [3, 0, 0, 0, 640, 0, 360, 1 | 1 << 16, 10, 1, 0, 0, 1, 0];
        let committed = crate::resource::title_texture_for_test(&float).expect("a host float render target");
        assert_eq!(counts().placed, was.placed + 1, "a float target stays committed");
        let size = unsafe { host.device.GetResourceAllocationInfo(0, &[committed.GetDesc()]) }.SizeInBytes;
        assert_eq!(textures_on_card() - card, size);
    }
}

#[cfg(test)]
mod hw_tests {
    use super::tests::{desc, in_child, textures_on_card};
    use super::*;
    use windows::Win32::Foundation::WAIT_OBJECT_0;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    const RT: D3D12_RESOURCE_FLAGS = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    const UAV: D3D12_RESOURCE_FLAGS = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    struct Case {
        what: String,
        desc: D3D12_RESOURCE_DESC1,
        layout: D3D12_BARRIER_LAYOUT,
        clear: Option<[u32; 5]>,
        casts: Vec<DXGI_FORMAT>,
    }

    fn cases(castable: bool) -> Vec<Case> {
        let mut all = Vec::new();
        for format in FORMATS {
            let quarter = 0.25f32.to_bits();
            all.push(Case { what: format!("{format:?} one mip"), desc: desc(format, RT, 192, 96, 1, 1), layout: D3D12_BARRIER_LAYOUT_COMMON, clear: None, casts: vec![] });
            all.push(Case { what: format!("{format:?} full chain"), desc: desc(format, RT, 300, 200, 1, 0), layout: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, clear: None, casts: vec![] });
            all.push(Case {
                what: format!("{format:?} 4 slices 3 mips, clear colour"),
                desc: desc(format, RT, 128, 128, 4, 3),
                layout: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                clear: Some([format.0 as u32, quarter, quarter, quarter, 1.0f32.to_bits()]),
                casts: vec![],
            });
            all.push(Case { what: format!("{format:?} 6 slices full chain"), desc: desc(format, RT, 64, 32, 6, 0), layout: D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE, clear: None, casts: vec![] });
        }
        for layout in DIRECT_LAYOUTS {
            all.push(Case { what: format!("layout {layout:?}"), desc: desc(DXGI_FORMAT_R8G8B8A8_UNORM, RT | UAV, 96, 64, 2, 0), layout, clear: None, casts: vec![] });
        }
        if castable {
            all.push(Case {
                what: "castable to sRGB".into(),
                desc: desc(DXGI_FORMAT_R8G8B8A8_UNORM, RT, 160, 90, 1, 0),
                layout: D3D12_BARRIER_LAYOUT_COMMON,
                clear: None,
                casts: vec![DXGI_FORMAT_R8G8B8A8_UNORM_SRGB],
            });
        }
        all
    }

    fn readback(host: &crate::host::Host, bytes: u64) -> ID3D12Resource {
        let mut made: Option<ID3D12Resource> = None;
        unsafe {
            host.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: bytes,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut made,
            )
        }
        .expect("read-back buffer");
        made.expect("read-back buffer")
    }

    fn finish(host: &crate::host::Host, queue: &ID3D12CommandQueue) {
        unsafe {
            let done: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
            queue.Signal(&done, 1).expect("Signal");
            let event = CreateEventW(None, false, false, None).expect("CreateEventW");
            done.SetEventOnCompletion(1, event).expect("SetEventOnCompletion");
            let waited = WaitForSingleObject(event, 10_000);
            if waited != WAIT_OBJECT_0 {
                eprintln!("the test queue never finished; ending the test process with its work in flight");
                std::process::exit(101);
            }
            let _ = CloseHandle(event);
        }
    }

    fn read_all(host: &crate::host::Host, queue: &ID3D12CommandQueue, texture: &ID3D12Resource, layout: D3D12_BARRIER_LAYOUT, value: u8) -> Result<(), String> {
        let d = unsafe { texture.GetDesc() };
        let count = u32::from(d.MipLevels) * u32::from(d.DepthOrArraySize);
        let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
        let mut rows = vec![0u32; count as usize];
        let mut row_bytes = vec![0u64; count as usize];
        let mut total = 0u64;
        unsafe {
            host.device.GetCopyableFootprints(
                &d,
                0,
                count,
                0,
                Some(footprints.as_mut_ptr()),
                Some(rows.as_mut_ptr()),
                Some(row_bytes.as_mut_ptr()),
                Some(&mut total),
            )
        };
        let buffer = readback(host, total);
        unsafe {
            let mut at = std::ptr::null_mut();
            buffer.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut at)).expect("Map");
            std::ptr::write_bytes(at.cast::<u8>(), 0xA5, total as usize);
            buffer.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: total as usize }));
            let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("allocator");
            let list: ID3D12GraphicsCommandList7 = host
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None::<&ID3D12PipelineState>)
                .and_then(|l: ID3D12GraphicsCommandList| l.cast())
                .expect("list");
            barrier(
                &list,
                texture,
                [D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_SYNC_COPY],
                [D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_COPY_SOURCE],
                [layout, D3D12_BARRIER_LAYOUT_COPY_SOURCE],
                D3D12_TEXTURE_BARRIER_FLAG_NONE,
            );
            for (sub, footprint) in footprints.iter().enumerate() {
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&buffer),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
                };
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub as u32 },
                };
                list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            }
            list.Close().expect("Close");
            queue.ExecuteCommandLists(&[Some(list.cast().expect("command list"))]);
            finish(host, queue);
        }
        unsafe { host.device.GetDeviceRemovedReason() }.expect("device removed");
        unsafe {
            let mut at = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut at)).expect("Map");
            let base = at.cast::<u8>().cast_const();
            let mut bad = None;
            'all: for (sub, footprint) in footprints.iter().enumerate() {
                for row in 0..rows[sub] as usize {
                    let start = footprint.Offset as usize + row * footprint.Footprint.RowPitch as usize;
                    let bytes = std::slice::from_raw_parts(base.add(start), row_bytes[sub] as usize);
                    if let Some(i) = bytes.iter().position(|&b| b != value) {
                        bad = Some(format!("subresource {sub} row {row} byte {i} = {:#04x}", bytes[i]));
                        break 'all;
                    }
                }
            }
            buffer.Unmap(0, None);
            bad.map_or(Ok(()), Err)
        }
    }

    fn fill_with_ones(host: &crate::host::Host, queue: &ID3D12CommandQueue, texture: &ID3D12Resource, layout: D3D12_BARRIER_LAYOUT) {
        unsafe {
            let d = texture.GetDesc();
            let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("allocator");
            let list: ID3D12GraphicsCommandList7 = host
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None::<&ID3D12PipelineState>)
                .and_then(|l: ID3D12GraphicsCommandList| l.cast())
                .expect("list");
            let rtv: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() })
                .expect("RTV heap");
            let slot = rtv.GetCPUDescriptorHandleForHeapStart();
            barrier(
                &list,
                texture,
                [D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_SYNC_RENDER_TARGET],
                [D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_RENDER_TARGET],
                [D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_LAYOUT_RENDER_TARGET],
                D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
            );
            for mip in 0..u32::from(d.MipLevels) {
                let view = target_view(d.Format, mip, u32::from(d.DepthOrArraySize));
                host.device.CreateRenderTargetView(texture, Some(&raw const view), slot);
                list.ClearRenderTargetView(slot, &[1.0; 4], None);
            }
            barrier(
                &list,
                texture,
                [D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_BARRIER_SYNC_NONE],
                [D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_ACCESS_NO_ACCESS],
                [D3D12_BARRIER_LAYOUT_RENDER_TARGET, layout],
                D3D12_TEXTURE_BARRIER_FLAG_NONE,
            );
            list.Close().expect("Close");
            queue.ExecuteCommandLists(&[Some(list.cast().expect("command list"))]);
            finish(host, queue);
        }
    }

    fn local_use(host: &crate::host::Host) -> u64 {
        host.video_memory_segments()[0].expect("DXGI local segment")[1]
    }

    fn committed(device: &ID3D12Device10, d: &D3D12_RESOURCE_DESC1) -> ID3D12Resource {
        let mut made: Option<ID3D12Resource> = None;
        unsafe {
            device.CreateCommittedResource3(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                d,
                D3D12_BARRIER_LAYOUT_COMMON,
                None,
                None::<&ID3D12ProtectedResourceSession>,
                None,
                &mut made,
            )
        }
        .expect("committed render target");
        made.expect("committed render target")
    }

    fn settle() {
        std::thread::sleep(std::time::Duration::from_millis(500));
    }

    fn check(debug: bool) {
        larp_core::logging::init();
        let host = crate::host::host().expect("D3D12 device");
        let device = host.device10().expect("ID3D12Device10");
        if debug {
            assert!(host.debug_layer(), "the GBV run needs the D3D12 debug layer (LARP_D3D12_DEBUG=1)");
        }
        let queue: ID3D12CommandQueue = unsafe {
            host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
        }
        .expect("test queue");
        let castable = host.device.cast::<ID3D12Device12>().is_ok() && crate::formatviews::casting().is_some();
        let card = textures_on_card();
        let mut failures = Vec::new();
        let all = cases(castable);
        for case in &all {
            let was = counts();
            let Some(texture) = attempt(host, device, &case.desc, case.layout.0 as u32, case.clear.as_ref(), &case.casts, false) else {
                failures.push(format!("{}: not placed", case.what));
                continue;
            };
            let now = counts();
            assert_eq!(now.placed, was.placed + 1, "{}", case.what);
            let bytes = now.heap_bytes - was.heap_bytes;
            assert_eq!(textures_on_card() - card, bytes, "{}: the heap alone counted", case.what);
            let made = unsafe { texture.GetDesc() };
            assert_eq!(u32::from(made.MipLevels), mip_count(case.desc.Width, case.desc.Height, case.desc.MipLevels), "{}", case.what);
            if let Err(e) = read_all(host, &queue, &texture, case.layout, 0) {
                failures.push(format!("{}: {e}", case.what));
            } else {
                fill_with_ones(host, &queue, &texture, case.layout);
                if let Err(e) = read_all(host, &queue, &texture, case.layout, 0xff) {
                    failures.push(format!("{}: filling with ones missed bytes, so the zero fill is not tested there, {e}", case.what));
                } else if let Err(e) = zero_fill(host, &texture, case.layout.0 as u32) {
                    if matches!(e, InitError::Parked) {
                        eprintln!("{}: the second zero fill did not finish; ending the test process with its work in flight", case.what);
                        std::process::exit(101);
                    }
                    failures.push(format!("{}: the second zero fill failed", case.what));
                } else if let Err(e) = read_all(host, &queue, &texture, case.layout, 0) {
                    failures.push(format!("{}: ones survived the zero fill, {e}", case.what));
                }
            }
            drop(texture);
            assert_eq!(textures_on_card(), card, "{}: the heap was released with the texture", case.what);
        }
        assert!(failures.is_empty(), "placed render target cases that failed:\n{}", failures.join("\n"));
        eprintln!(
            "placed render targets: {} cases read back all zero, then all ones on every byte, then all zero after a second zero fill (castable case: {castable})",
            all.len()
        );
        if !debug {
            let big = desc(DXGI_FORMAT_R8G8B8A8_UNORM, RT, 2048, 2048, 1, 1);
            let n = 6;
            settle();
            let start = local_use(host);
            let kept: Vec<ID3D12Resource> = (0..n).map(|_| committed(device, &big)).collect();
            settle();
            let committed_delta = local_use(host).saturating_sub(start);
            drop(kept);
            settle();
            let was = counts();
            let start = local_use(host);
            let kept: Vec<ID3D12Resource> = (0..n)
                .map(|_| attempt(host, device, &big, D3D12_BARRIER_LAYOUT_COMMON.0 as u32, None, &[], false).expect("placed"))
                .collect();
            settle();
            let placed_delta = local_use(host).saturating_sub(start);
            let heaps = counts().heap_bytes - was.heap_bytes;
            drop(kept);
            let mib = |b: u64| b as f64 / f64::from(1 << 20);
            eprintln!(
                "placed render targets: {n} x 2048x2048 RGBA8, DXGI local use: committed {:.1} MiB, placed {:.1} MiB, heaps {:.1} MiB (committed {:.2}x, placed {:.2}x)",
                mib(committed_delta),
                mib(placed_delta),
                mib(heaps),
                committed_delta as f64 / heaps as f64,
                placed_delta as f64 / heaps as f64
            );
            assert!(placed_delta <= heaps + heaps / 8 + (8 << 20), "placed render targets took more than their heaps");
            assert!(placed_delta <= committed_delta + (4 << 20), "placed render targets took more than committed ones");
        }
        assert_eq!(host.log_messages(), None, "the D3D12 debug layer reported an error");
        if debug {
            eprintln!("placed render targets: debug layer and GPU-based validation clean");
        }
    }

    #[test]
    #[ignore = "requires D3D12 hardware"]
    fn placed_rt_clears_all_mips_and_slices_to_zero_and_releases_heap() {
        let name = "placedrt::hw_tests::placed_rt_clears_all_mips_and_slices_to_zero_and_releases_heap";
        if in_child(name, true, &[("LARP_D3D12_DEBUG", "0"), ("LARP_PLACED_RT", "1")]) {
            return;
        }
        check(false);
    }

    #[test]
    #[ignore = "requires D3D12 hardware and the debug layer"]
    fn placed_rt_clears_all_mips_and_slices_to_zero_under_gpu_based_validation() {
        let name = "placedrt::hw_tests::placed_rt_clears_all_mips_and_slices_to_zero_under_gpu_based_validation";
        if in_child(name, true, &[("LARP_D3D12_DEBUG", "1"), ("LARP_D3D12_GBV", "1"), ("LARP_PLACED_RT", "1")]) {
            return;
        }
        check(true);
    }
}
