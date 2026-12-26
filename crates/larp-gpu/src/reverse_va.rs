//! Reverse VA pinning (`LARP_REVERSE_VA_PIN=1`, off by default): GPU memory first, then the CPU range at its
//! GPU virtual address, so a title pointer and the GPU address are one number (`K = 0`) with no host RAM behind GPU-only memory.

use std::cell::Cell;
use std::ffi::c_void;
use std::fmt;
use std::sync::{Mutex, OnceLock, RwLock};
use std::sync::atomic::{AtomicIsize, AtomicU64, AtomicU8, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS16, D3D12_FEATURE_DATA_D3D12_OPTIONS16, D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT,
    D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER, D3D12_HEAP_FLAGS,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE, D3D12_RANGE, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_GPU_UPLOAD, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_FLAGS, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device, ID3D12Device3,
    ID3D12GraphicsCommandList, ID3D12Heap, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::Interface;
use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_FREE, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER,
    MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, PAGE_NOACCESS, PAGE_READWRITE, UnmapViewOfFile, VirtualFree, VirtualQuery,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// The granule of every pin: the Windows allocation granularity and the D3D12 placement alignment.
pub const ALIGN: u64 = 0x1_0000;
/// The end of the range `ADDRESS_32BIT` memory (`0x1e86440`, six sites) and the 32-bit table handles must stay under.
pub const LOW_4GIB: u64 = 1 << 32;
/// The end of the 40-bit GPU address space of GB202 (`MaxGPUVirtualAddressBitsPerProcess = 40`) and of the RT root caches.
pub const RT_VA_LIMIT: u64 = 1 << 40;
/// The largest direct shader UAV write allowed into a pinned write-back range (counters, fences, status words).
pub const SMALL_UAV_WRITE: u64 = 64 << 10;
const USER_VA_END: u64 = 0x7FFF_FFFF_0000;
const ATTEMPTS: usize = 8;
const MEM_WRITE_WATCH: u32 = 0x0020_0000;
const HARVEST_TAG: u32 = 0x0A11_0000;

static ON: OnceLock<bool> = OnceLock::new();
static KEEP_OUT: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());

fn switch(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim(), "1" | "on" | "true" | "yes"))
}

/// Whether `LARP_REVERSE_VA_PIN` asked for reverse VA pinning (read once).
pub fn on() -> bool {
    crate::gut_uma::on() || *ON.get_or_init(|| switch(std::env::var("LARP_REVERSE_VA_PIN").ok().as_deref()))
}

/// The CPU access a title allocation asks for, as `larp_recomp::mem` passes it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CpuAccessClass {
    GpuOnly,
    CpuWriteOnly,
    CpuRead,
    CpuReadWrite,
}

impl CpuAccessClass {
    /// The class of a `cpu_access` value: its low two bits, 0 GPU-only, 1 CPU-write, 2 CPU-read, 3 CPU read-write.
    pub fn of(cpu_access: u8) -> Self {
        match cpu_access & 3 {
            0 => Self::GpuOnly,
            1 => Self::CpuWriteOnly,
            2 => Self::CpuRead,
            _ => Self::CpuReadWrite,
        }
    }
}

/// What backs a pinned range.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Backing {
    ReservedPin,
    CommittedPin,
    PinnedFileMapping,
    GpuUpload,
    Upload,
}

/// What the device offers the policy.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Caps {
    pub gpu_upload_heap: bool,
    pub va_bits_per_process: u32,
}

impl Caps {
    /// The device's `OPTIONS16.GPUUploadHeapSupported` and GPU address width; a feature it does not answer reads as absent.
    pub fn query(device: &ID3D12Device) -> Self {
        let mut options16 = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
        let upload = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS16,
                (&raw mut options16).cast(),
                size_of_val(&options16) as u32,
            )
        }
        .is_ok_and(|()| options16.GPUUploadHeapSupported.as_bool());
        let mut va = D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT::default();
        let bits = unsafe {
            device.CheckFeatureSupport(D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT, (&raw mut va).cast(), size_of_val(&va) as u32)
        }
        .map_or(0, |()| va.MaxGPUVirtualAddressBitsPerProcess);
        Self { gpu_upload_heap: upload, va_bits_per_process: bits }
    }
}

/// One allocation asked of the pinning allocator.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Request {
    pub class: CpuAccessClass,
    pub size: u64,
    pub address_32bit: bool,
    pub require_k0: bool,
    pub reserved: bool,
    pub limit_40_bit: bool,
    pub above_4gib: bool,
}

impl Request {
    /// A request of `size` bytes for `class`, anywhere, `K = 0` where the class allows it, committed GPU memory.
    pub fn new(class: CpuAccessClass, size: u64) -> Self {
        Self { class, size, address_32bit: false, require_k0: false, reserved: false, limit_40_bit: false, above_4gib: false }
    }
}

/// How a request is served.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Plan {
    pub backing: Backing,
    pub size: u64,
    pub k0: bool,
    pub low_4gib: bool,
    pub limit_40_bit: bool,
    pub above_4gib: bool,
}

/// Why an allocation or a pin failed.
#[derive(Debug)]
pub enum Error {
    Empty,
    TooLarge(u64),
    Unavailable(&'static str),
    Misaligned { at: u64, size: u64 },
    OutsideUserVa { at: u64, size: u64 },
    Collision { at: u64, error: u32 },
    Moved { at: u64, got: u64 },
    NotLow4GiB { at: u64, size: u64 },
    Below4GiB { at: u64, size: u64 },
    KeptOut { at: u64, size: u64 },
    Past40Bit { at: u64, size: u64 },
    MissingCrossAdapter,
    BulkUavWrite { bytes: u64 },
    OutOfRange { offset: u64, bytes: u64, size: u64 },
    Exhausted { attempts: usize, first: Option<Box<Error>> },
    Win32 { call: &'static str, error: u32 },
    D3d(windows::core::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "an empty allocation"),
            Self::TooLarge(size) => write!(f, "{size:#x} bytes cannot be aligned to {ALIGN:#x}"),
            Self::Unavailable(name) => write!(f, "{name} is not exported by kernelbase.dll"),
            Self::Misaligned { at, size } => write!(f, "[{at:#x}, +{size:#x}) is not {ALIGN:#x} aligned"),
            Self::OutsideUserVa { at, size } => write!(f, "[{at:#x}, +{size:#x}) is outside the user address space"),
            Self::Collision { at, error } => write!(f, "the CPU range at {at:#x} is taken (error {error})"),
            Self::Moved { at, got } => write!(f, "asked for {at:#x}, the system placed {got:#x}"),
            Self::NotLow4GiB { at, size } => write!(f, "[{at:#x}, +{size:#x}) ends above 4 GiB"),
            Self::Below4GiB { at, size } => write!(f, "[{at:#x}, +{size:#x}) starts below 4 GiB"),
            Self::KeptOut { at, size } => write!(f, "[{at:#x}, +{size:#x}) meets address space kept for 32-bit title memory"),
            Self::Past40Bit { at, size } => write!(f, "[{at:#x}, +{size:#x}) reaches past 2^40"),
            Self::MissingCrossAdapter => {
                write!(f, "a placed buffer on a SHARED_CROSS_ADAPTER heap needs D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER")
            }
            Self::BulkUavWrite { bytes } => write!(
                f,
                "a {bytes:#x}-byte shader UAV write into L0 write-back memory runs at 0.11 GB/s on GB202; \
                 write DEFAULT memory and copy it (copy_from_default_to_pinned)"
            ),
            Self::OutOfRange { offset, bytes, size } => write!(f, "[{offset:#x}, +{bytes:#x}) is outside {size:#x} bytes"),
            Self::Exhausted { attempts, first: None } => write!(f, "no GPU address of {attempts} pinned at its CPU address"),
            Self::Exhausted { attempts, first: Some(first) } => {
                write!(f, "no GPU address of {attempts} pinned at its CPU address; the first refused: {first}")
            }
            Self::Win32 { call, error } => write!(f, "{call} failed (error {error})"),
            Self::D3d(e) => write!(f, "D3D12: {e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<windows::core::Error> for Error {
    fn from(e: windows::core::Error) -> Self {
        Self::D3d(e)
    }
}

fn align_up(size: u64) -> Result<u64, Error> {
    if size == 0 {
        return Err(Error::Empty);
    }
    size.checked_add(ALIGN - 1).map(|s| s & !(ALIGN - 1)).ok_or(Error::TooLarge(size))
}

/// The backing, aligned size and address promises for `request` on a device with `caps`.
pub fn plan(request: &Request, caps: Caps) -> Result<Plan, Error> {
    let size = align_up(request.size)?;
    if request.address_32bit && size > LOW_4GIB {
        return Err(Error::NotLow4GiB { at: 0, size });
    }
    let backing = match request.class {
        CpuAccessClass::GpuOnly if request.reserved => Backing::ReservedPin,
        CpuAccessClass::GpuOnly => Backing::CommittedPin,
        CpuAccessClass::CpuRead | CpuAccessClass::CpuReadWrite => Backing::PinnedFileMapping,
        CpuAccessClass::CpuWriteOnly if request.require_k0 || request.address_32bit => Backing::PinnedFileMapping,
        CpuAccessClass::CpuWriteOnly if caps.gpu_upload_heap => Backing::GpuUpload,
        CpuAccessClass::CpuWriteOnly => Backing::Upload,
    };
    let k0 = !matches!(backing, Backing::GpuUpload | Backing::Upload);
    Ok(Plan {
        backing,
        size,
        k0,
        low_4gib: request.address_32bit,
        limit_40_bit: request.limit_40_bit,
        above_4gib: request.above_4gib && !request.address_32bit,
    })
}

/// Whether `[at, at + size)` lies wholly below 4 GiB; GB202 hands the first small allocations after device creation `0x0F400000`.
pub fn fits_low_4gib(at: u64, size: u64) -> bool {
    at.checked_add(size).is_some_and(|end| end <= LOW_4GIB)
}

/// Keeps every pin but `ADDRESS_32BIT` memory out of `[at, at + len)`, address space promised to the title's 32-bit memory.
pub fn keep_out(at: u64, len: u64) {
    KEEP_OUT.write().unwrap_or_else(|e| e.into_inner()).push((at, len));
}

fn kept_out() -> Vec<(u64, u64)> {
    KEEP_OUT.read().unwrap_or_else(|e| e.into_inner()).clone()
}

fn meets(at: u64, size: u64, windows: &[(u64, u64)]) -> bool {
    windows.iter().any(|&(start, len)| at < start.saturating_add(len) && start < at.saturating_add(size))
}

fn placement(at: u64, plan: &Plan, windows: &[(u64, u64)]) -> Result<(), Error> {
    pin_shape(at, plan.size)?;
    if plan.low_4gib && !fits_low_4gib(at, plan.size) {
        return Err(Error::NotLow4GiB { at, size: plan.size });
    }
    if plan.above_4gib && at < LOW_4GIB {
        return Err(Error::Below4GiB { at, size: plan.size });
    }
    if !plan.low_4gib && meets(at, plan.size, windows) {
        return Err(Error::KeptOut { at, size: plan.size });
    }
    if at + plan.size > RT_VA_LIMIT {
        if plan.limit_40_bit {
            return Err(Error::Past40Bit { at, size: plan.size });
        }
        tracing::warn!("reverse va: [{at:#x}, +{:#x}) reaches past 2^40, beyond the 40-bit RT root caches", plan.size);
    }
    Ok(())
}

fn pin_shape(at: u64, size: u64) -> Result<(), Error> {
    if at == 0 || size == 0 || at % ALIGN != 0 || size % ALIGN != 0 {
        return Err(Error::Misaligned { at, size });
    }
    match at.checked_add(size) {
        Some(end) if end <= USER_VA_END => Ok(()),
        _ => Err(Error::OutsideUserVa { at, size }),
    }
}

/// The placed buffer description for a heap opened from a file mapping: a heap with `SHARED_CROSS_ADAPTER` (GB202 opens them
/// as `0x421`) takes only a resource with `ALLOW_CROSS_ADAPTER`, else `CreatePlacedResource` fails with `E_INVALIDARG`.
pub fn file_mapping_placed_desc(
    heap_flags: D3D12_HEAP_FLAGS,
    size: u64,
    flags: D3D12_RESOURCE_FLAGS,
) -> Result<D3D12_RESOURCE_DESC, Error> {
    if shared_across_adapters(heap_flags) && flags.0 & D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER.0 == 0 {
        return Err(Error::MissingCrossAdapter);
    }
    Ok(buffer_desc(size, flags))
}

fn shared_across_adapters(heap_flags: D3D12_HEAP_FLAGS) -> bool {
    heap_flags.0 & D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER.0 != 0
}

fn file_mapping_buffer_flags(heap_flags: D3D12_HEAP_FLAGS) -> D3D12_RESOURCE_FLAGS {
    let crossing = if shared_across_adapters(heap_flags) { D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER.0 } else { 0 };
    D3D12_RESOURCE_FLAGS(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 | crossing)
}

fn buffer_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
    }
}

/// Whether a shader may write `bytes` straight into a pinned write-back range: only small status words; bulk output goes
/// through [`copy_from_default_to_pinned`].
pub fn direct_uav_write(bytes: u64) -> Result<(), Error> {
    if bytes > SMALL_UAV_WRITE { Err(Error::BulkUavWrite { bytes }) } else { Ok(()) }
}

fn within(offset: u64, bytes: u64, size: u64) -> Result<(), Error> {
    match offset.checked_add(bytes) {
        Some(end) if end <= size => Ok(()),
        _ => Err(Error::OutOfRange { offset, bytes, size }),
    }
}

type VirtualAlloc2Fn = unsafe extern "system" fn(HANDLE, *const c_void, usize, u32, u32, *mut c_void, u32) -> *mut c_void;
type MapViewOfFile3Fn =
    unsafe extern "system" fn(HANDLE, HANDLE, *const c_void, u64, usize, u32, u32, *mut c_void, u32) -> *mut c_void;

#[derive(Clone, Copy)]
struct Kernelbase {
    virtual_alloc2: Option<VirtualAlloc2Fn>,
    map_view_of_file3: Option<MapViewOfFile3Fn>,
}

fn kernelbase() -> &'static Kernelbase {
    static K: OnceLock<Kernelbase> = OnceLock::new();
    K.get_or_init(|| {
        let name: Vec<u16> = "kernelbase.dll\0".encode_utf16().collect();
        let mut module = unsafe { GetModuleHandleW(name.as_ptr()) };
        if module.is_null() {
            module = unsafe { LoadLibraryW(name.as_ptr()) };
        }
        if module.is_null() {
            return Kernelbase { virtual_alloc2: None, map_view_of_file3: None };
        }
        let find = |symbol: &[u8]| unsafe { GetProcAddress(module, symbol.as_ptr()) };
        Kernelbase {
            virtual_alloc2: find(b"VirtualAlloc2\0")
                .map(|f| unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, VirtualAlloc2Fn>(f) }),
            map_view_of_file3: find(b"MapViewOfFile3\0")
                .map(|f| unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, MapViewOfFile3Fn>(f) }),
        }
    })
}

/// Which of the two placement calls this system exports (Windows 10 1803 and later, and Wine, export both).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Support {
    pub virtual_alloc2: bool,
    pub map_view_of_file3: bool,
}

/// What `kernelbase.dll` exports here (looked up once).
pub fn support() -> Support {
    let k = kernelbase();
    Support { virtual_alloc2: k.virtual_alloc2.is_some(), map_view_of_file3: k.map_view_of_file3.is_some() }
}

const RESERVATIONS: usize = 0;
const SECTIONS: usize = 1;
const VIEWS: usize = 2;
static LIVE: [AtomicIsize; 3] = [const { AtomicIsize::new(0) }; 3];

/// Reservations, sections and views this module holds now.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Live {
    pub reservations: isize,
    pub sections: isize,
    pub views: isize,
}

/// What this module holds now; every one goes back on drop.
pub fn live() -> Live {
    Live {
        reservations: LIVE[RESERVATIONS].load(Relaxed),
        sections: LIVE[SECTIONS].load(Relaxed),
        views: LIVE[VIEWS].load(Relaxed),
    }
}

/// A teardown step, in the order the owners take them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Step {
    UnregisterHarvest,
    UnmapView,
    ReleaseReservation,
    ReleaseResource,
    ReleaseHeap,
    CloseSection,
}

#[cfg(test)]
thread_local! {
    static STEPS: std::cell::RefCell<Vec<Step>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
fn step(s: Step) {
    STEPS.with(|v| v.borrow_mut().push(s));
}

#[cfg(not(test))]
fn step(_: Step) {}

fn place(at: u64, size: u64, kind: u32) -> Result<(), Error> {
    pin_shape(at, size)?;
    let alloc = kernelbase().virtual_alloc2.ok_or(Error::Unavailable("VirtualAlloc2"))?;
    let got = unsafe {
        alloc(GetCurrentProcess(), at as *const c_void, size as usize, kind, PAGE_NOACCESS, std::ptr::null_mut(), 0)
    } as u64;
    if got == at {
        LIVE[RESERVATIONS].fetch_add(1, Relaxed);
        return Ok(());
    }
    let error = unsafe { GetLastError() };
    if got != 0 {
        unsafe { VirtualFree(got as *mut c_void, 0, MEM_RELEASE) };
        return Err(Error::Moved { at, got });
    }
    Err(Error::Collision { at, error })
}

fn release(at: u64) {
    if unsafe { VirtualFree(at as *mut c_void, 0, MEM_RELEASE) } != 0 {
        LIVE[RESERVATIONS].fetch_sub(1, Relaxed);
    }
}

/// `[at, at + size)` reserved `PAGE_NOACCESS` at exactly `at`, with no page committed.
#[derive(Debug)]
pub struct Reservation {
    at: u64,
    size: u64,
}

impl Reservation {
    /// Reserves `[at, at + size)` at exactly `at`; a range already taken is [`Error::Collision`].
    pub fn at(at: u64, size: u64) -> Result<Self, Error> {
        place(at, size, MEM_RESERVE)?;
        Ok(Self { at, size })
    }

    /// As [`Reservation::at`], write-watched: once the CPU commits and writes part of the range, [`crate::watch`] sees
    /// just the pages written.
    pub fn watched_at(at: u64, size: u64) -> Result<Self, Error> {
        place(at, size, MEM_RESERVE | MEM_WRITE_WATCH)?;
        Ok(Self { at, size })
    }

    /// The reserved range.
    pub fn range(&self) -> (u64, u64) {
        (self.at, self.size)
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        release(self.at);
        step(Step::ReleaseReservation);
    }
}

/// An anonymous pagefile-backed section, the memory a pinned CPU-visible range shares with the GPU.
#[derive(Debug)]
pub struct Section {
    handle: HANDLE,
    size: u64,
}

unsafe impl Send for Section {}
unsafe impl Sync for Section {}

impl Section {
    /// A read-write section of `size` bytes.
    pub fn new(size: u64) -> Result<Self, Error> {
        Self::of_exactly(align_up(size)?)
    }

    fn of_exactly(size: u64) -> Result<Self, Error> {
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                (size >> 32) as u32,
                size as u32,
                std::ptr::null(),
            )
        };
        if handle.is_null() {
            return Err(Error::Win32 { call: "CreateFileMappingW", error: unsafe { GetLastError() } });
        }
        LIVE[SECTIONS].fetch_add(1, Relaxed);
        Ok(Self { handle, size })
    }

    /// The section's handle, for `OpenExistingHeapFromFileMapping`.
    pub fn handle(&self) -> HANDLE {
        self.handle
    }

    /// Maps the whole section at exactly `at` (a placeholder reserved there, then replaced by the view).
    pub fn map_at(&self, at: u64) -> Result<View, Error> {
        let map = kernelbase().map_view_of_file3.ok_or(Error::Unavailable("MapViewOfFile3"))?;
        place(at, self.size, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER)?;
        let got = unsafe {
            map(
                self.handle,
                GetCurrentProcess(),
                at as *const c_void,
                0,
                self.size as usize,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        } as u64;
        if got != at {
            let error = unsafe { GetLastError() };
            if got != 0 {
                unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: got as *mut c_void }) };
            }
            release(at);
            return Err(Error::Win32 { call: "MapViewOfFile3", error });
        }
        LIVE[RESERVATIONS].fetch_sub(1, Relaxed);
        LIVE[VIEWS].fetch_add(1, Relaxed);
        Ok(View { at, size: self.size })
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        if unsafe { CloseHandle(self.handle) } != 0 {
            LIVE[SECTIONS].fetch_sub(1, Relaxed);
        }
        step(Step::CloseSection);
    }
}

/// A section's view at a fixed address, cached write-back, read-write.
#[derive(Debug)]
pub struct View {
    at: u64,
    size: u64,
}

impl View {
    /// The mapped range.
    pub fn range(&self) -> (u64, u64) {
        (self.at, self.size)
    }
}

impl Drop for View {
    fn drop(&mut self) {
        if unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: self.at as *mut c_void }) } != 0 {
            LIVE[VIEWS].fetch_sub(1, Relaxed);
        }
        step(Step::UnmapView);
    }
}

pub(crate) fn pin_with_retry<T, P>(
    attempts: usize,
    mut make: impl FnMut() -> Result<(u64, T), Error>,
    mut pin: impl FnMut(u64, &T) -> Result<P, Error>,
    mut skip: impl FnMut(u64, T) -> Option<T>,
) -> Result<(u64, T, P, usize), Error> {
    let mut collided = Vec::new();
    let mut first = None;
    for _ in 0..attempts {
        let (at, made) = make()?;
        match pin(at, &made) {
            Ok(pinned) => {
                let skipped = collided.len();
                drop(collided);
                return Ok((at, made, pinned, skipped));
            }
            Err(
                e @ (Error::Collision { .. }
                | Error::Moved { .. }
                | Error::KeptOut { .. }
                | Error::Below4GiB { .. }
                | Error::Misaligned { .. }),
            ) => {
                let taken = matches!(e, Error::Collision { .. });
                first.get_or_insert(Box::new(e));
                collided.extend(if taken { skip(at, made) } else { Some(made) });
            }
            Err(e) => return Err(e),
        }
    }
    Err(Error::Exhausted { attempts, first })
}

const LOW_BLOCKS: [u64; 7] = [1 << 30, 256 << 20, 64 << 20, 16 << 20, 4 << 20, 1 << 20, ALIGN];
const MOST_LOW_BLOCKS: usize = 4096;
const MOST_HELD_BLOCKS: usize = 4 * MOST_LOW_BLOCKS;
const MOST_TAKEN_SPAN: u64 = 64 << 30;
const MOST_TAKEN_REGIONS: usize = 4096;
const MOST_SKIPPED_BYTES: u64 = 256 << 30;

fn fill_low_4gib<T>(reserve: impl FnMut(u64) -> Option<(u64, T)>) -> Vec<(u64, T)> {
    fill_span(0, LOW_4GIB, MOST_LOW_BLOCKS, reserve)
}

fn fill_span<T>(start: u64, end: u64, room: usize, mut reserve: impl FnMut(u64) -> Option<(u64, T)>) -> Vec<(u64, T)> {
    let mut held = Vec::new();
    let mut below = Vec::new();
    for size in LOW_BLOCKS {
        while held.len() + below.len() < room {
            let Some((at, made)) = reserve(size) else { break };
            match at.checked_add(size) {
                Some(reach) if reach <= start => below.push(made),
                Some(reach) if reach <= end => held.push((size, made)),
                _ => break,
            }
        }
    }
    drop(below);
    held
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct Taken {
    lo: u64,
    hi: u64,
    base: u64,
    state: u32,
    kind: u32,
    capped: bool,
}

fn region(at: u64) -> Option<MEMORY_BASIC_INFORMATION> {
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let got = unsafe { VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
    (got != 0).then_some(info)
}

fn region_end(info: &MEMORY_BASIC_INFORMATION) -> u64 {
    (info.BaseAddress as u64).saturating_add(info.RegionSize as u64)
}

fn taken_in(at: u64, size: u64) -> Option<Taken> {
    taken_by(at, size, region)
}

fn taken_by(at: u64, size: u64, mut region: impl FnMut(u64) -> Option<MEMORY_BASIC_INFORMATION>) -> Option<Taken> {
    let end = at.checked_add(size)?;
    let (mut looked, mut info) = (1, region(at)?);
    while info.State == MEM_FREE {
        let next = region_end(&info);
        if next >= end || looked == MOST_TAKEN_REGIONS {
            return None;
        }
        (looked, info) = (looked + 1, region(next)?);
    }
    let lo = (info.BaseAddress as u64).max(at) / ALIGN * ALIGN;
    let cap = lo.saturating_add(MOST_TAKEN_SPAN);
    let mut hi = region_end(&info);
    while hi < cap && looked < MOST_TAKEN_REGIONS {
        match region(hi) {
            Some(next) if next.State != MEM_FREE && region_end(&next) > hi => (looked, hi) = (looked + 1, region_end(&next)),
            _ => break,
        }
    }
    let capped = hi >= cap || looked == MOST_TAKEN_REGIONS;
    let (base, state, kind) = (info.AllocationBase as u64, info.State, info.Type);
    Some(Taken { lo, hi: hi.min(cap).next_multiple_of(ALIGN), base, state, kind, capped })
}

fn within_budget(taken: Taken, skipped: u64) -> Option<Taken> {
    let room = MOST_SKIPPED_BYTES.saturating_sub(skipped) / ALIGN * ALIGN;
    let hi = taken.hi.min(taken.lo.saturating_add(room));
    (hi > taken.lo).then_some(Taken { hi, capped: taken.capped || hi < taken.hi, ..taken })
}

struct Skips {
    count: AtomicU64,
    bytes: AtomicU64,
}

impl Skips {
    const fn new() -> Self {
        Self { count: AtomicU64::new(0), bytes: AtomicU64::new(0) }
    }
}

static TAKEN_SKIPS: Skips = Skips::new();

fn step_over<T>(skips: &Skips, span: Taken, held: usize, reserve: impl FnMut(u64) -> Option<(u64, T)>) -> (u64, Vec<(u64, T)>) {
    let room = MOST_LOW_BLOCKS.min(MOST_HELD_BLOCKS.saturating_sub(held));
    let blocks = fill_span(span.lo, span.hi, room, reserve);
    skips.bytes.fetch_add(blocks.iter().map(|(size, _)| size).sum(), Relaxed);
    (skips.count.fetch_add(1, Relaxed), blocks)
}

/// The CPU ranges another allocation held at a GPU address the driver offered, stepped over with reserved buffers: how
/// many, and the bytes those buffers cover.
pub fn taken_skipped() -> (u64, u64) {
    (TAKEN_SKIPS.count.load(Relaxed), TAKEN_SKIPS.bytes.load(Relaxed))
}

const NOTED_COLLISION: u8 = 1;
const NOTED_UNSKIPPED: u8 = 2;
const NOTED_CAPPED: u8 = 4;
static NOTED: AtomicU8 = AtomicU8::new(0);

fn noted_kind(taken: Option<Taken>, skipped: Option<(usize, u64)>) -> u8 {
    NOTED_COLLISION
        | match (taken, skipped) {
            (Some(t), Some(_)) if !t.capped => 0,
            (Some(_), Some(_)) => NOTED_CAPPED,
            _ => NOTED_UNSKIPPED,
        }
}

fn layout(at: u64, regions: usize) -> String {
    let mut out = String::new();
    let mut next = at;
    for _ in 0..regions {
        let Some(info) = region(next) else {
            out += &format!(" VirtualQuery({next:#x}) failed (error {});", unsafe { GetLastError() });
            break;
        };
        let end = region_end(&info);
        out += &format!(
            " [{:#x}, {end:#x}) state {:#x} type {:#x} allocation {:#x} protect {:#x};",
            info.BaseAddress as u64, info.State, info.Type, info.AllocationBase as u64, info.Protect
        );
        if end <= next {
            break;
        }
        next = end;
    }
    out
}

fn note_collision(at: u64, size: u64, taken: Option<Taken>, skipped: Option<(usize, u64)>) {
    let kind = noted_kind(taken, skipped);
    if NOTED.fetch_or(kind, Relaxed) & kind == kind {
        return;
    }
    let t = taken.unwrap_or_default();
    let (blocks, bytes) = skipped.unwrap_or_default();
    tracing::warn!(
        at = format_args!("{at:#x}"),
        size,
        found = taken.is_some(),
        lo = format_args!("{:#x}", t.lo),
        hi = format_args!("{:#x}", t.hi),
        span_mib = (t.hi - t.lo) >> 20,
        base = format_args!("{:#x}", t.base),
        state = format_args!("{:#x}", t.state),
        kind = format_args!("{:#x}", t.kind),
        capped = t.capped,
        skipped = skipped.is_some(),
        blocks,
        skipped_mib = bytes >> 20,
        layout = %layout(at, 4),
        "reverse va: first collision of its kind at a GPU address the driver offered"
    );
}

fn made_above_4gib<T>(
    wanted: bool,
    mut make: impl FnMut() -> Result<(u64, T), Error>,
    block: impl FnOnce(),
) -> Result<(u64, T), Error> {
    let (at, made) = make()?;
    if !wanted || at >= LOW_4GIB {
        return Ok((at, made));
    }
    drop(made);
    block();
    make()
}

/// GPU-only memory at `CPU_VA == GPU_VA`: the CPU range is reserved `PAGE_NOACCESS`, so a CPU touch faults and no
/// host RAM is committed.
pub struct GpuOnlyPin {
    backing: Backing,
    harvested: bool,
    reservation: Option<Reservation>,
    resource: Option<ID3D12Resource>,
    at: u64,
    size: u64,
}

impl Drop for GpuOnlyPin {
    fn drop(&mut self) {
        if self.harvested {
            crate::uma_harvest::unregister_range(self.at as usize);
            step(Step::UnregisterHarvest);
        }
        drop(self.reservation.take());
        if self.resource.take().is_some() {
            step(Step::ReleaseResource);
        }
    }
}

/// CPU-visible memory at `CPU_VA == GPU_VA`: a section opened as a D3D12 heap, a buffer placed in it, and the section
/// mapped at the buffer's GPU address (cached write-back on the CPU, coherent PCIe reads and copies on the GPU).
pub struct PinnedMapping {
    view: Option<View>,
    resource: Option<ID3D12Resource>,
    heap: Option<ID3D12Heap>,
    section: Option<Section>,
    at: u64,
    size: u64,
}

impl PinnedMapping {
    /// The placed buffer, for copies and SRV reads.
    pub fn resource(&self) -> Option<&ID3D12Resource> {
        self.resource.as_ref()
    }

    /// The GPU address for a direct shader UAV write of `bytes` at `offset`, refused above [`SMALL_UAV_WRITE`].
    pub fn uav_target(&self, offset: u64, bytes: u64) -> Result<u64, Error> {
        direct_uav_write(bytes)?;
        within(offset, bytes, self.size)?;
        Ok(self.at + offset)
    }
}

impl Drop for PinnedMapping {
    fn drop(&mut self) {
        drop(self.view.take());
        if self.resource.take().is_some() {
            step(Step::ReleaseResource);
        }
        if self.heap.take().is_some() {
            step(Step::ReleaseHeap);
        }
        drop(self.section.take());
    }
}

/// An `UPLOAD` or `GPU_UPLOAD` buffer: its CPU pointer and GPU address differ (`K != 0`).
pub struct UploadBuffer {
    resource: ID3D12Resource,
    cpu: *mut u8,
    size: u64,
    gpu_upload: bool,
}

/// Memory the pinning allocator handed out.
pub enum Allocation {
    GpuOnly(GpuOnlyPin),
    Pinned(PinnedMapping),
    Upload(UploadBuffer),
}

impl Allocation {
    /// The buffer's GPU virtual address.
    pub fn gpu_va(&self) -> u64 {
        match self {
            Self::GpuOnly(p) => p.at,
            Self::Pinned(p) => p.at,
            Self::Upload(u) => unsafe { u.resource.GetGPUVirtualAddress() },
        }
    }

    /// The CPU address the title reads and writes, none for GPU-only memory.
    pub fn cpu(&self) -> Option<*mut u8> {
        match self {
            Self::GpuOnly(_) => None,
            Self::Pinned(p) => Some(p.at as *mut u8),
            Self::Upload(u) => Some(u.cpu),
        }
    }

    /// Whether the CPU range, reserved or mapped, sits at the GPU address.
    pub fn k0(&self) -> bool {
        match self {
            Self::GpuOnly(_) | Self::Pinned(_) => true,
            Self::Upload(u) => u.cpu as u64 == self.gpu_va(),
        }
    }

    /// The buffer.
    pub fn resource(&self) -> Option<&ID3D12Resource> {
        match self {
            Self::GpuOnly(p) => p.resource.as_ref(),
            Self::Pinned(p) => p.resource.as_ref(),
            Self::Upload(u) => Some(&u.resource),
        }
    }

    /// The aligned size in bytes.
    pub fn size(&self) -> u64 {
        match self {
            Self::GpuOnly(p) => p.size,
            Self::Pinned(p) => p.size,
            Self::Upload(u) => u.size,
        }
    }

    /// The backing that serves it.
    pub fn backing(&self) -> Backing {
        match self {
            Self::GpuOnly(p) => p.backing,
            Self::Pinned(_) => Backing::PinnedFileMapping,
            Self::Upload(u) if u.gpu_upload => Backing::GpuUpload,
            Self::Upload(_) => Backing::Upload,
        }
    }
}

/// Records the bulk GPU-to-CPU path into a pinned range: a copy-engine `CopyBufferRegion` from `DEFAULT` memory
/// (28 GB/s on GB202 over PCIe 5.0 x8), never a shader UAV write into the L0 write-back heap (0.11 GB/s there).
pub fn copy_from_default_to_pinned(
    list: &ID3D12GraphicsCommandList,
    pinned: &PinnedMapping,
    dst_offset: u64,
    src: &ID3D12Resource,
    src_offset: u64,
    bytes: u64,
) -> Result<(), Error> {
    within(dst_offset, bytes, pinned.size)?;
    let Some(dst) = pinned.resource.as_ref() else { return Err(Error::Unavailable("a pinned buffer")) };
    unsafe { list.CopyBufferRegion(dst, dst_offset, src, src_offset, bytes) };
    Ok(())
}

/// The pinning allocator on one device.
pub struct ReverseVa {
    device: ID3D12Device,
    caps: Caps,
    low_block: Mutex<Vec<(u64, ID3D12Resource)>>,
}

impl ReverseVa {
    /// The allocator, only when `LARP_REVERSE_VA_PIN` asked for it.
    pub fn new(device: &ID3D12Device) -> Option<Self> {
        on().then(|| Self::on_device(device))
    }

    pub(crate) fn on_device(device: &ID3D12Device) -> Self {
        let caps = Caps::query(device);
        let s = support();
        tracing::info!(
            gpu_upload_heap = caps.gpu_upload_heap,
            va_bits = caps.va_bits_per_process,
            virtual_alloc2 = s.virtual_alloc2,
            map_view_of_file3 = s.map_view_of_file3,
            "reverse va: on"
        );
        Self { device: device.clone(), caps, low_block: Mutex::new(Vec::new()) }
    }

    /// What the device offers.
    pub fn caps(&self) -> Caps {
        self.caps
    }

    /// Serves `request` by its class: GPU-only memory first then its CPU range reserved at the GPU address; CPU-read
    /// memory as a section mapped there; CPU-write-only memory from `GPU_UPLOAD`, else `UPLOAD`, unless `K = 0` is required.
    pub fn allocate(&self, request: &Request) -> Result<Allocation, Error> {
        let plan = plan(request, self.caps)?;
        match plan.backing {
            Backing::ReservedPin | Backing::CommittedPin => self.gpu_only(&plan).map(Allocation::GpuOnly),
            Backing::PinnedFileMapping => self.pinned(&plan).map(Allocation::Pinned),
            Backing::GpuUpload => self
                .upload(&plan, D3D12_HEAP_TYPE_GPU_UPLOAD)
                .or_else(|_| self.upload(&plan, D3D12_HEAP_TYPE_UPLOAD))
                .map(Allocation::Upload),
            Backing::Upload => self.upload(&plan, D3D12_HEAP_TYPE_UPLOAD).map(Allocation::Upload),
        }
    }

    /// A `K = 0` allocation wholly below 4 GiB, for `ADDRESS_32BIT` memory; make it early, before larger allocations.
    pub fn allocate_low_4gib(&self, class: CpuAccessClass, size: u64) -> Result<Allocation, Error> {
        self.allocate(&Request { address_32bit: true, require_k0: true, ..Request::new(class, size) })
    }

    /// Fills what the driver has left of the GPU address space below 4 GiB with reserved buffers, which commit no memory,
    /// so the allocations after it land above 4 GiB; held until this allocator drops. The reserved buffers held and the
    /// bytes they cover.
    pub fn block_low_4gib(&self) -> (usize, u64) {
        let mut held = self.low_block.lock().unwrap_or_else(|e| e.into_inner());
        held.extend(fill_low_4gib(|size| {
            let resource = self.reserved_buffer(size).ok()?;
            Some((unsafe { resource.GetGPUVirtualAddress() }, resource))
        }));
        (held.len(), held.iter().map(|(size, _)| size).sum())
    }

    fn skip_taken<T>(&self, at: u64, size: u64, made: T) -> Option<T> {
        let mut held = self.low_block.lock().unwrap_or_else(|e| e.into_inner());
        let taken = taken_in(at, size);
        let Some(span) = taken.and_then(|t| within_budget(t, TAKEN_SKIPS.bytes.load(Relaxed))) else {
            note_collision(at, size, taken, None);
            return Some(made);
        };
        drop(made);
        let (skips, blocks) = step_over(&TAKEN_SKIPS, span, held.len(), |size| {
            let resource = self.reserved_buffer(size).ok()?;
            Some((unsafe { resource.GetGPUVirtualAddress() }, resource))
        });
        let bytes: u64 = blocks.iter().map(|(size, _)| size).sum();
        note_collision(at, size, Some(span), Some((blocks.len(), bytes)));
        if skips < 32 {
            tracing::info!(
                at = format_args!("{at:#x}"),
                taken = format_args!("[{:#x}, {:#x})", span.lo, span.hi),
                allocation = format_args!("{:#x}", span.base),
                kind = format_args!("{:#x}", span.kind),
                capped = span.capped,
                blocks = blocks.len(),
                mib = bytes >> 20,
                "reverse va: GPU address space over a taken CPU range held by reserved buffers, no memory committed"
            );
        }
        held.extend(blocks);
        None
    }

    fn reserved_buffer(&self, size: u64) -> Result<ID3D12Resource, Error> {
        let desc = buffer_desc(size, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let mut resource: Option<ID3D12Resource> = None;
        unsafe { self.device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut resource) }?;
        resource.ok_or(Error::Unavailable("a reserved buffer"))
    }

    fn above_4gib<T>(&self, plan: &Plan, make: impl FnMut() -> Result<(u64, T), Error>) -> Result<(u64, T), Error> {
        made_above_4gib(plan.above_4gib, make, || {
            self.block_low_4gib();
        })
    }

    fn gpu_buffer(&self, plan: &Plan) -> Result<ID3D12Resource, Error> {
        if plan.backing == Backing::ReservedPin {
            return self.reserved_buffer(plan.size);
        }
        let desc = buffer_desc(plan.size, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let mut resource: Option<ID3D12Resource> = None;
        let heap = heap_properties(D3D12_HEAP_TYPE_DEFAULT);
        unsafe {
            self.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut resource)
        }?;
        resource.ok_or(Error::Unavailable("a GPU buffer"))
    }

    fn gpu_only(&self, plan: &Plan) -> Result<GpuOnlyPin, Error> {
        let windows = kept_out();
        let (at, resource, reservation, _) = pin_with_retry(
            ATTEMPTS,
            || {
                self.above_4gib(plan, || {
                    let resource = self.gpu_buffer(plan)?;
                    let at = unsafe { resource.GetGPUVirtualAddress() };
                    Ok((at, resource))
                })
            },
            |at, _| {
                placement(at, plan, &windows)?;
                Reservation::watched_at(at, plan.size)
            },
            |at, made| self.skip_taken(at, plan.size, made),
        )?;
        let harvested = crate::uma_harvest::register_range(at as usize, plan.size as usize, HARVEST_TAG);
        Ok(GpuOnlyPin { backing: plan.backing, harvested, reservation: Some(reservation), resource: Some(resource), at, size: plan.size })
    }

    fn pinned(&self, plan: &Plan) -> Result<PinnedMapping, Error> {
        struct Parts {
            resource: ID3D12Resource,
            heap: ID3D12Heap,
            section: Section,
            pad: Option<(ID3D12Heap, Section)>,
        }
        let device3: ID3D12Device3 = self.device.cast()?;
        let windows = kept_out();
        let gap = Cell::new(0);
        let (at, parts, view, _) = pin_with_retry(
            ATTEMPTS,
            || {
                self.above_4gib(plan, || {
                    let pad = match gap.replace(0) {
                        0 => None,
                        bytes => {
                            let section = Section::of_exactly(bytes)?;
                            Some((file_mapping_heap(&device3, &section)?, section))
                        }
                    };
                    let section = Section::new(plan.size)?;
                    let heap = file_mapping_heap(&device3, &section)?;
                    let heap_flags = unsafe { heap.GetDesc() }.Flags;
                    let desc = file_mapping_placed_desc(heap_flags, plan.size, file_mapping_buffer_flags(heap_flags))?;
                    let mut resource: Option<ID3D12Resource> = None;
                    unsafe {
                        self.device.CreatePlacedResource(&heap, 0, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut resource)
                    }?;
                    let resource = resource.ok_or(Error::Unavailable("a placed buffer"))?;
                    let at = unsafe { resource.GetGPUVirtualAddress() };
                    Ok((at, Parts { resource, heap, section, pad }))
                })
            },
            |at, parts| {
                gap.set(pad_to_align(at));
                placement(at, plan, &windows)?;
                parts.section.map_at(at)
            },
            |at, made| self.skip_taken(at, plan.size, made),
        )?;
        let Parts { resource, heap, section, pad } = parts;
        drop(pad);
        Ok(PinnedMapping {
            view: Some(view),
            resource: Some(resource),
            heap: Some(heap),
            section: Some(section),
            at,
            size: plan.size,
        })
    }

    fn upload(&self, plan: &Plan, kind: D3D12_HEAP_TYPE) -> Result<UploadBuffer, Error> {
        let heap = heap_properties(kind);
        let desc = buffer_desc(plan.size, D3D12_RESOURCE_FLAG_NONE);
        let mut resource: Option<ID3D12Resource> = None;
        unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut resource,
            )
        }?;
        let resource = resource.ok_or(Error::Unavailable("an upload buffer"))?;
        let mut cpu: *mut c_void = std::ptr::null_mut();
        unsafe { resource.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut cpu)) }?;
        let at = unsafe { resource.GetGPUVirtualAddress() };
        if plan.low_4gib && !fits_low_4gib(at, plan.size) {
            return Err(Error::NotLow4GiB { at, size: plan.size });
        }
        Ok(UploadBuffer { resource, cpu: cpu.cast(), size: plan.size, gpu_upload: kind == D3D12_HEAP_TYPE_GPU_UPLOAD })
    }
}

/// The bytes a heap opened just after one at `at` must take so the next lands on [`ALIGN`]: GB202 packs file-mapping heaps
/// under 1 MiB at 4 KiB steps, one after another.
fn pad_to_align(at: u64) -> u64 {
    (ALIGN - at % ALIGN) % ALIGN
}

fn file_mapping_heap(device3: &ID3D12Device3, section: &Section) -> Result<ID3D12Heap, Error> {
    Ok(unsafe { device3.OpenExistingHeapFromFileMapping(windows::Win32::Foundation::HANDLE(section.handle())) }?)
}

fn heap_properties(kind: D3D12_HEAP_TYPE) -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES { Type: kind, CreationNodeMask: 1, VisibleNodeMask: 1, ..Default::default() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;
    use std::sync::Mutex;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualAlloc, VirtualQuery};

    static VA: Mutex<()> = Mutex::new(());

    fn state(at: u64) -> (u32, u32) {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let n = unsafe { VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
        assert_ne!(n, 0);
        (info.State, info.AllocationProtect)
    }

    fn free_range(size: u64) -> u64 {
        let at = unsafe { VirtualAlloc(std::ptr::null(), size as usize, MEM_RESERVE, PAGE_NOACCESS) } as u64;
        assert_ne!(at, 0);
        assert_ne!(unsafe { VirtualFree(at as *mut c_void, 0, MEM_RELEASE) }, 0);
        at
    }

    fn support_line() -> Support {
        let s = support();
        eprintln!("reverse va support under this system: VirtualAlloc2={} MapViewOfFile3={}", s.virtual_alloc2, s.map_view_of_file3);
        s
    }

    #[test]
    fn the_switch_is_off_unless_asked_for() {
        assert!(!switch(None));
        assert!(!switch(Some("0")));
        assert!(!switch(Some("")));
        assert!(switch(Some("1")));
        assert!(switch(Some(" on ")));
        if std::env::var_os("LARP_REVERSE_VA_PIN").is_none() && std::env::var_os("LARP_GUT_UMA").is_none() {
            assert!(!on());
        }
    }

    #[test]
    fn the_class_matrix_follows_the_gb202_rules() {
        use Backing::*;
        use CpuAccessClass::*;
        assert_eq!([0, 1, 2, 3, 4, 7].map(CpuAccessClass::of), [GpuOnly, CpuWriteOnly, CpuRead, CpuReadWrite, GpuOnly, CpuReadWrite]);
        let rebar = Caps { gpu_upload_heap: true, va_bits_per_process: 40 };
        let no_rebar = Caps { gpu_upload_heap: false, va_bits_per_process: 40 };
        let cases = [
            (GpuOnly, false, false, false, no_rebar, CommittedPin, true),
            (GpuOnly, false, false, true, no_rebar, ReservedPin, true),
            (GpuOnly, true, false, false, rebar, CommittedPin, true),
            (CpuRead, false, false, false, rebar, PinnedFileMapping, true),
            (CpuReadWrite, false, false, false, no_rebar, PinnedFileMapping, true),
            (CpuReadWrite, true, false, false, rebar, PinnedFileMapping, true),
            (CpuWriteOnly, false, false, false, rebar, GpuUpload, false),
            (CpuWriteOnly, false, false, false, no_rebar, Upload, false),
            (CpuWriteOnly, false, true, false, rebar, PinnedFileMapping, true),
            (CpuWriteOnly, false, true, false, no_rebar, PinnedFileMapping, true),
            (CpuWriteOnly, true, false, false, rebar, PinnedFileMapping, true),
        ];
        for (class, address_32bit, require_k0, reserved, caps, backing, k0) in cases {
            let request = Request { class, size: 1000, address_32bit, require_k0, reserved, limit_40_bit: false, above_4gib: false };
            let p = plan(&request, caps).unwrap();
            assert_eq!((p.backing, p.k0, p.low_4gib, p.size), (backing, k0, address_32bit, ALIGN), "{request:?} {caps:?}");
        }
        assert!(matches!(plan(&Request::new(GpuOnly, 0), rebar), Err(Error::Empty)));
        assert!(matches!(plan(&Request::new(GpuOnly, u64::MAX), rebar), Err(Error::TooLarge(_))));
        let too_big = Request { address_32bit: true, ..Request::new(GpuOnly, LOW_4GIB + 1) };
        assert!(matches!(plan(&too_big, rebar), Err(Error::NotLow4GiB { .. })));
        assert_eq!(plan(&Request::new(GpuOnly, ALIGN + 1), rebar).unwrap().size, 2 * ALIGN);
    }

    #[test]
    fn a_file_mapping_heap_rejects_a_placed_buffer_without_allow_cross_adapter() {
        let opened = D3D12_HEAP_FLAGS(0x421);
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let crossing = D3D12_RESOURCE_FLAGS(uav.0 | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER.0);
        assert!(matches!(file_mapping_placed_desc(opened, ALIGN, uav), Err(Error::MissingCrossAdapter)));
        assert!(matches!(file_mapping_placed_desc(opened, ALIGN, D3D12_RESOURCE_FLAG_NONE), Err(Error::MissingCrossAdapter)));
        let desc = file_mapping_placed_desc(opened, 16 << 20, crossing).unwrap();
        assert_eq!((desc.Width, desc.Flags, desc.Dimension, desc.Layout), (16 << 20, crossing, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_TEXTURE_LAYOUT_ROW_MAJOR));
        assert!(file_mapping_placed_desc(D3D12_HEAP_FLAGS(0x400), ALIGN, uav).is_ok());
    }

    #[test]
    fn a_file_mapping_buffer_asks_for_cross_adapter_only_on_a_heap_shared_across_adapters() {
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let crossing = D3D12_RESOURCE_FLAGS(uav.0 | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER.0);
        for (heap, wanted) in [(0x421, crossing), (0x400, uav), (0x0, uav)] {
            let heap = D3D12_HEAP_FLAGS(heap);
            let flags = file_mapping_buffer_flags(heap);
            assert_eq!(flags, wanted, "{heap:?}");
            assert_eq!(file_mapping_placed_desc(heap, ALIGN, flags).unwrap().Flags, wanted, "{heap:?}");
        }
    }

    #[test]
    fn placement_keeps_the_low_4gib_user_va_and_alignment_promises() {
        assert!(fits_low_4gib(0x0F40_0000, 256 << 20));
        assert!(fits_low_4gib(0xFFFF_0000, ALIGN));
        assert!(!fits_low_4gib(0xFFFF_0000, 2 * ALIGN));
        assert!(!fits_low_4gib(u64::MAX - 1, 4));
        let low = Plan { backing: Backing::CommittedPin, size: 256 << 20, k0: true, low_4gib: true, limit_40_bit: false, above_4gib: false };
        assert!(placement(0x0F40_0000, &low, &[]).is_ok());
        assert!(matches!(placement(0x2_E060_0000, &low, &[]), Err(Error::NotLow4GiB { .. })));
        let any = Plan { low_4gib: false, ..low };
        assert!(placement(0x2_E060_0000, &any, &[]).is_ok());
        assert!(placement(RT_VA_LIMIT - ALIGN, &Plan { size: 2 * ALIGN, ..any }, &[]).is_ok());
        assert!(matches!(placement(0x0F40_1000, &any, &[]), Err(Error::Misaligned { .. })));
        assert!(matches!(placement(0, &any, &[]), Err(Error::Misaligned { .. })));
        assert!(matches!(placement(USER_VA_END - ALIGN, &Plan { size: 2 * ALIGN, ..any }, &[]), Err(Error::OutsideUserVa { .. })));
        let routed = Plan { size: 2 * ALIGN, limit_40_bit: true, ..any };
        assert!(placement(RT_VA_LIMIT - 2 * ALIGN, &routed, &[]).is_ok());
        assert!(matches!(placement(RT_VA_LIMIT - ALIGN, &routed, &[]), Err(Error::Past40Bit { .. })));
        let above = Plan { above_4gib: true, ..routed };
        for at in [0x0F40_0000, 0x1144_0000, LOW_4GIB - 2 * ALIGN, LOW_4GIB - ALIGN] {
            assert!(matches!(placement(at, &above, &[]), Err(Error::Below4GiB { .. })), "{at:#x}");
        }
        assert!(placement(LOW_4GIB, &above, &[]).is_ok());
        assert!(placement(0x2_E060_0000, &above, &[]).is_ok());
    }

    #[test]
    fn above_4gib_is_asked_of_the_plan_and_address_32bit_memory_keeps_its_low_promise() {
        let request = Request { above_4gib: true, require_k0: true, ..Request::new(CpuAccessClass::GpuOnly, ALIGN) };
        let caps = Caps { gpu_upload_heap: false, va_bits_per_process: 40 };
        assert!(plan(&request, caps).unwrap().above_4gib);
        assert!(!plan(&Request::new(CpuAccessClass::GpuOnly, ALIGN), caps).unwrap().above_4gib);
        let low = plan(&Request { address_32bit: true, ..request }, caps).unwrap();
        assert!(low.low_4gib && !low.above_4gib);
    }

    #[test]
    fn the_low_4gib_is_filled_largest_first_and_nothing_that_lands_above_it_is_kept() {
        let (start, end) = (0x1144_0000u64, 0x2000_0000u64);
        let alive = Rc::new(Cell::new(0));
        let mut next = start;
        let mut asked = Vec::new();
        let held = fill_low_4gib(|size| {
            asked.push(size);
            alive.set(alive.get() + 1);
            let at = if next + size <= end {
                next += size;
                next - size
            } else {
                0x2_E060_0000
            };
            Some((at, Probe(alive.clone())))
        });
        assert_eq!(next, end);
        assert_eq!(held.iter().map(|(size, _)| size).sum::<u64>(), end - start);
        assert_eq!(alive.get(), held.len());
        let sizes: Vec<u64> = held.iter().map(|&(size, _)| size).collect();
        assert!(sizes.windows(2).all(|w| w[0] >= w[1]), "{sizes:x?}");
        assert_eq!(asked.iter().filter(|&&size| size == 1 << 30).count(), 1);
        assert_eq!(asked.last(), Some(&ALIGN));
        drop(held);
        assert_eq!(alive.get(), 0);

        assert!(fill_low_4gib(|_| None::<(u64, ())>).is_empty());
        let straddling = fill_low_4gib(|size| Some((LOW_4GIB - ALIGN, size)));
        assert_eq!(straddling.iter().map(|&(size, _)| size).collect::<Vec<_>>(), vec![ALIGN; MOST_LOW_BLOCKS]);
    }

    #[test]
    fn a_gpu_address_below_4gib_is_let_go_before_the_low_space_is_blocked_and_made_once_more() {
        let alive = Rc::new(Cell::new(0));
        let mut offered = [0x1144_0000u64, 0x2_E060_0000].into_iter();
        let make = || {
            alive.set(alive.get() + 1);
            Ok((offered.next().unwrap(), Probe(alive.clone())))
        };
        let blocked = Cell::new(None);
        let (at, made) = made_above_4gib(true, make, || blocked.set(Some(alive.get()))).unwrap();
        assert_eq!((at, blocked.get(), alive.get()), (0x2_E060_0000, Some(0), 1));
        drop(made);

        let mut offered = [0x1144_0000u64].into_iter();
        let make = || Ok((offered.next().unwrap(), ()));
        let (at, ()) = made_above_4gib(false, make, || panic!("blocked without asking")).unwrap();
        assert_eq!(at, 0x1144_0000);
        let mut offered = [LOW_4GIB].into_iter();
        let make = || Ok((offered.next().unwrap(), ()));
        assert_eq!(made_above_4gib(true, make, || panic!("blocked above 4 GiB")).unwrap().0, LOW_4GIB);
        let mut offered = [0x1144_0000u64, 0x1154_0000].into_iter();
        let make = || Ok((offered.next().unwrap(), ()));
        assert_eq!(made_above_4gib(true, make, || ()).unwrap().0, 0x1154_0000);
    }

    #[test]
    fn the_32bit_window_is_kept_out_of_every_pin_but_address_32bit_memory_and_the_rest_of_the_low_4gib_pins() {
        let cushion = [(0x0F40_0000, 512 << 20)];
        let end = 0x0F40_0000 + (512 << 20);
        let routed = Plan { backing: Backing::PinnedFileMapping, size: 2 * ALIGN, k0: true, low_4gib: false, limit_40_bit: true, above_4gib: false };
        for at in [0x0F40_0000, 0x0F40_0000 - ALIGN, end - ALIGN, end - 2 * ALIGN] {
            assert!(matches!(placement(at, &routed, &cushion), Err(Error::KeptOut { .. })), "{at:#x}");
        }
        for at in [0x0DA0_0000, 0x0F40_0000 - 2 * ALIGN, end, 0xFFFE_0000, LOW_4GIB] {
            assert!(placement(at, &routed, &cushion).is_ok(), "{at:#x}");
        }
        let address_32bit = Plan { low_4gib: true, ..routed };
        assert!(placement(0x0F40_0000, &address_32bit, &cushion).is_ok());
        assert!(matches!(placement(0x0F40_0000, &routed, &[(0, LOW_4GIB)]), Err(Error::KeptOut { .. })));
        assert!(placement(LOW_4GIB, &routed, &[(0, LOW_4GIB)]).is_ok());
    }

    #[test]
    fn a_kept_out_or_misaligned_gpu_address_is_held_and_retried_and_one_past_2_40_is_refused() {
        let cushion = [(0x0F40_0000, 512 << 20)];
        let end = 0x0F40_0000 + (512 << 20);
        let routed = Plan { backing: Backing::CommittedPin, size: ALIGN, k0: true, low_4gib: false, limit_40_bit: true, above_4gib: false };
        let mut offered = [0x0F40_0000, end - ALIGN, 0x0518_1000, end].into_iter();
        let (at, _, _, skipped) =
            pin_with_retry(ATTEMPTS, || Ok((offered.next().unwrap(), ())), |at, _| placement(at, &routed, &cushion), held).unwrap();
        assert_eq!((at, skipped), (end, 3));
        let mut offered = [RT_VA_LIMIT, 0x2_0000_0000].into_iter();
        assert!(matches!(
            pin_with_retry(ATTEMPTS, || Ok((offered.next().unwrap(), ())), |at, _| placement(at, &routed, &cushion), held),
            Err(Error::Past40Bit { .. })
        ));
    }

    #[test]
    fn a_heap_after_a_misaligned_one_is_padded_by_exactly_the_gap() {
        assert_eq!(pad_to_align(0x0518_1000), 0xF000);
        assert_eq!(pad_to_align(0x2_0057_8000), 0x8000);
        let after_first = 0x0518_1000 + 0x2_0000;
        assert_eq!(after_first + pad_to_align(after_first), 0x051B_0000);
        assert_eq!(pad_to_align(0x051B_0000), 0);
        assert_eq!(pad_to_align(0x0DA0_0000), 0);
    }

    #[test]
    fn bulk_uav_writes_into_a_pinned_range_are_refused_and_copies_stay_in_range() {
        assert!(direct_uav_write(8).is_ok());
        assert!(direct_uav_write(SMALL_UAV_WRITE).is_ok());
        assert!(matches!(direct_uav_write(SMALL_UAV_WRITE + 1), Err(Error::BulkUavWrite { bytes }) if bytes == SMALL_UAV_WRITE + 1));
        assert!(matches!(direct_uav_write(16 << 20), Err(Error::BulkUavWrite { .. })));
        assert!(within(0, ALIGN, ALIGN).is_ok());
        assert!(matches!(within(8, ALIGN, ALIGN), Err(Error::OutOfRange { .. })));
        assert!(matches!(within(u64::MAX, 2, ALIGN), Err(Error::OutOfRange { .. })));
    }

    fn held<T>(_: u64, made: T) -> Option<T> {
        Some(made)
    }

    struct Probe(Rc<Cell<usize>>);

    impl Drop for Probe {
        fn drop(&mut self) {
            self.0.set(self.0.get() - 1);
        }
    }

    #[test]
    fn the_retry_holds_collided_gpu_memory_until_one_pins_then_lets_it_all_go() {
        let alive = Rc::new(Cell::new(0));
        let addresses = [0x10_0000u64, 0x20_0000, 0x30_0000, 0x40_0000];
        let mut next = addresses.iter();
        let make = || {
            alive.set(alive.get() + 1);
            Ok((*next.next().unwrap(), Probe(alive.clone())))
        };
        let mut seen = Vec::new();
        let (at, made, pinned, skipped) = pin_with_retry(4, make, |at, _: &Probe| {
            seen.push((at, alive.get()));
            if at < 0x30_0000 { Err(Error::Collision { at, error: 487 }) } else { Ok(at + 1) }
        }, held)
        .unwrap();
        assert_eq!((at, pinned, skipped), (0x30_0000, 0x30_0001, 2));
        assert_eq!(seen, [(0x10_0000, 1), (0x20_0000, 2), (0x30_0000, 3)]);
        assert_eq!(alive.get(), 1);
        drop(made);
        assert_eq!(alive.get(), 0);

        let mut tries = 0;
        let exhausted = pin_with_retry(3, || {
            alive.set(alive.get() + 1);
            Ok((ALIGN, Probe(alive.clone())))
        }, |at, _| {
            tries += 1;
            Err::<(), _>(Error::Moved { at, got: at + ALIGN })
        }, |_, _| unreachable!("only a taken CPU range is skipped"));
        let Err(Error::Exhausted { attempts: 3, first: Some(first) }) = exhausted else { panic!("not exhausted") };
        assert!(matches!(*first, Error::Moved { at: ALIGN, got } if got == 2 * ALIGN));
        assert_eq!((tries, alive.get()), (3, 0));
        let said = Error::Exhausted { attempts: 3, first: Some(first) }.to_string();
        assert!(said.ends_with("the first refused: asked for 0x10000, the system placed 0x20000"), "{said}");

        let mut offered = [0x1144_0000u64, 0x1154_0000, LOW_4GIB].into_iter();
        let above = Plan { backing: Backing::CommittedPin, size: ALIGN, k0: true, low_4gib: false, limit_40_bit: true, above_4gib: true };
        let (at, _, _, skipped) =
            pin_with_retry(ATTEMPTS, || Ok((offered.next().unwrap(), ())), |at, _| placement(at, &above, &[]), held).unwrap();
        assert_eq!((at, skipped), (LOW_4GIB, 2));
        let mut offered = [0x1144_0000u64, 0x1154_0000].into_iter();
        let low = pin_with_retry(2, || Ok((offered.next().unwrap(), ())), |at, _| placement(at, &above, &[]), held);
        let said = low.err().unwrap().to_string();
        assert!(said.ends_with("the first refused: [0x11440000, +0x10000) starts below 4 GiB"), "{said}");

        let mut tries = 0;
        let fatal = pin_with_retry(5, || {
            alive.set(alive.get() + 1);
            Ok((ALIGN, Probe(alive.clone())))
        }, |_, _| {
            tries += 1;
            Err::<(), _>(Error::Unavailable("VirtualAlloc2"))
        }, held);
        assert!(matches!(fatal, Err(Error::Unavailable(_))));
        assert_eq!((tries, alive.get()), (1, 0));
    }

    #[test]
    fn a_gpu_only_reservation_is_write_watched_so_a_promoted_range_shows_only_the_pages_written() {
        let _va = VA.lock().unwrap_or_else(|e| e.into_inner());
        if !support_line().virtual_alloc2 {
            eprintln!("SKIP: VirtualAlloc2 is not exported here");
            return;
        }
        let size = 4 * ALIGN;
        for watched in [true, false] {
            let base = free_range(size);
            let reservation = if watched { Reservation::watched_at(base, size) } else { Reservation::at(base, size) }.unwrap();
            assert_eq!(state(base), (MEM_RESERVE, PAGE_NOACCESS));
            assert!(!unsafe { VirtualAlloc(base as *const c_void, size as usize, MEM_COMMIT, PAGE_READWRITE) }.is_null());
            let baseline = crate::watch::dirty_4k_spans(base as usize, size as usize, 0);
            assert_eq!(baseline.is_some(), watched);
            unsafe { std::ptr::write_volatile((base + ALIGN + 8) as *mut u32, 0xD00D) };
            if let Some((since, _)) = baseline {
                let (_, spans) = crate::watch::dirty_4k_spans(base as usize, size as usize, since).unwrap();
                let written = (ALIGN as usize + 8, ALIGN as usize + 12);
                assert!(spans.iter().any(|&(a, b)| a <= written.0 && written.1 <= b), "{spans:x?}");
                assert!(spans.iter().map(|&(a, b)| b - a).sum::<usize>() <= ALIGN as usize, "{spans:x?}");
            }
            drop(reservation);
        }
    }

    #[test]
    fn virtual_alloc2_pins_at_the_exact_address_and_a_taken_range_collides_and_is_skipped() {
        let _va = VA.lock().unwrap_or_else(|e| e.into_inner());
        if !support_line().virtual_alloc2 {
            eprintln!("SKIP: VirtualAlloc2 is not exported here");
            return;
        }
        let before = live();
        let base = free_range(4 * ALIGN);
        let first = Reservation::at(base, ALIGN).unwrap();
        assert_eq!(first.range(), (base, ALIGN));
        assert_eq!(state(base), (MEM_RESERVE, PAGE_NOACCESS));
        assert_eq!(live().reservations, before.reservations + 1);
        assert!(matches!(Reservation::at(base, ALIGN), Err(Error::Collision { at, .. }) if at == base));
        assert!(matches!(Reservation::at(base + 1, ALIGN), Err(Error::Misaligned { .. })));

        let mut offered = [base, base + 2 * ALIGN].into_iter();
        let (at, (), pin, skipped) =
            pin_with_retry(4, || Ok((offered.next().unwrap(), ())), |at, ()| Reservation::at(at, 2 * ALIGN), held).unwrap();
        assert_eq!((at, skipped, pin.range()), (base + 2 * ALIGN, 1, (base + 2 * ALIGN, 2 * ALIGN)));
        assert_eq!(state(base + 3 * ALIGN), (MEM_RESERVE, PAGE_NOACCESS));
        assert_eq!(live().reservations, before.reservations + 2);
        drop(pin);
        drop(first);
        assert_eq!(state(base).0, MEM_FREE);
        assert_eq!(state(base + 2 * ALIGN).0, MEM_FREE);
        assert_eq!(live(), before);
    }

    #[test]
    fn a_pinned_section_maps_at_its_address_and_tears_down_in_reverse_order_without_leaks() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::{D3D12_HEAP_DESC, D3D12CreateDevice};
        use windows_sys::Win32::System::Memory::{FILE_MAP_ALL_ACCESS, MapViewOfFile};
        let _va = VA.lock().unwrap_or_else(|e| e.into_inner());
        let s = support_line();
        if !(s.virtual_alloc2 && s.map_view_of_file3) {
            eprintln!("SKIP: VirtualAlloc2 or MapViewOfFile3 is not exported here");
            return;
        }
        let before = live();
        let size = 2 * ALIGN;
        let section = Section::new(size).unwrap();
        let at = free_range(size);
        let view = section.map_at(at).unwrap();
        assert_eq!(view.range(), (at, size));
        assert_eq!(live(), Live { sections: before.sections + 1, views: before.views + 1, ..before });
        assert!(matches!(section.map_at(at), Err(Error::Collision { .. })));
        assert_eq!(live(), Live { sections: before.sections + 1, views: before.views + 1, ..before });

        unsafe { std::ptr::write_volatile((at + ALIGN + 8) as *mut u32, 0xA5A5_5A5A) };
        let other = unsafe { MapViewOfFile(section.handle(), FILE_MAP_ALL_ACCESS, 0, 0, size as usize) };
        assert!(!other.Value.is_null());
        assert_eq!(unsafe { std::ptr::read_volatile((other.Value as usize + ALIGN as usize + 8) as *const u32) }, 0xA5A5_5A5A);
        unsafe { UnmapViewOfFile(other) };

        let mut device: Option<ID3D12Device> = None;
        let parts = unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device) }.ok().and(device).and_then(|device| {
            let desc = D3D12_HEAP_DESC { SizeInBytes: ALIGN, Properties: heap_properties(D3D12_HEAP_TYPE_DEFAULT), ..Default::default() };
            let mut heap: Option<ID3D12Heap> = None;
            unsafe { device.CreateHeap(&desc, &mut heap) }.ok()?;
            let heap = heap?;
            let mut resource: Option<ID3D12Resource> = None;
            unsafe { device.CreatePlacedResource(&heap, 0, &buffer_desc(ALIGN, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COMMON, None, &mut resource) }.ok()?;
            Some((resource?, heap))
        });
        eprintln!("reverse va teardown test: D3D12 heap and placed buffer {}", if parts.is_some() { "made" } else { "unavailable, CPU parts only" });
        let d3d = parts.is_some();
        let (resource, heap) = parts.unzip();
        let pinned = PinnedMapping { view: Some(view), resource, heap, section: Some(section), at, size };
        assert!(matches!(pinned.uav_target(0, SMALL_UAV_WRITE + 1), Err(Error::BulkUavWrite { .. })));
        assert_eq!(pinned.uav_target(16, 8).unwrap(), at + 16);
        STEPS.with(|v| v.borrow_mut().clear());
        drop(pinned);
        let steps = STEPS.with(|v| std::mem::take(&mut *v.borrow_mut()));
        if d3d {
            assert_eq!(steps, [Step::UnmapView, Step::ReleaseResource, Step::ReleaseHeap, Step::CloseSection]);
        } else {
            assert_eq!(steps, [Step::UnmapView, Step::CloseSection]);
        }
        assert_eq!(state(at).0, MEM_FREE);
        assert_eq!(live(), before);
    }

    #[test]
    fn a_gpu_only_pin_lets_go_of_its_harvest_range_then_its_reservation_then_its_buffer() {
        let _va = VA.lock().unwrap_or_else(|e| e.into_inner());
        if !support_line().virtual_alloc2 {
            eprintln!("SKIP: VirtualAlloc2 is not exported here");
            return;
        }
        let before = live();
        let at = free_range(ALIGN);
        let pin = GpuOnlyPin { backing: Backing::ReservedPin, harvested: true, reservation: Some(Reservation::at(at, ALIGN).unwrap()), resource: None, at, size: ALIGN };
        assert_eq!(state(at), (MEM_RESERVE, PAGE_NOACCESS));
        STEPS.with(|v| v.borrow_mut().clear());
        drop(pin);
        assert_eq!(STEPS.with(|v| std::mem::take(&mut *v.borrow_mut())), [Step::UnregisterHarvest, Step::ReleaseReservation]);
        assert_eq!(state(at).0, MEM_FREE);
        assert_eq!(live(), before);
    }

    #[test]
    fn every_class_served_on_the_wine_device_keeps_its_k0_promise_and_gives_everything_back() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::D3D12CreateDevice;
        let _va = VA.lock().unwrap_or_else(|e| e.into_inner());
        let s = support_line();
        let mut device: Option<ID3D12Device> = None;
        let Some(device) = unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device) }.ok().and(device) else {
            eprintln!("SKIP: no D3D12 device here");
            return;
        };
        let va = ReverseVa::on_device(&device);
        eprintln!("reverse va wine caps {:?}", va.caps());
        let before = live();
        let upload = va.allocate(&Request::new(CpuAccessClass::CpuWriteOnly, 1000)).expect("an UPLOAD buffer on any device");
        assert_eq!((upload.size(), upload.backing()), (ALIGN, if va.caps().gpu_upload_heap { Backing::GpuUpload } else { Backing::Upload }));
        assert!(upload.cpu().is_some_and(|p| !p.is_null()) && upload.gpu_va() != 0);
        let requests = [
            Request::new(CpuAccessClass::GpuOnly, ALIGN),
            Request { reserved: true, ..Request::new(CpuAccessClass::GpuOnly, 4 * ALIGN) },
            Request::new(CpuAccessClass::CpuRead, ALIGN),
            Request::new(CpuAccessClass::CpuReadWrite, 2 * ALIGN),
            Request { require_k0: true, ..Request::new(CpuAccessClass::CpuWriteOnly, ALIGN) },
        ];
        let mut served = Vec::new();
        for request in requests {
            match va.allocate(&request) {
                Ok(a) => {
                    eprintln!("reverse va wine {:?} {:#x}: {:?} at {:#x}", request.class, request.size, a.backing(), a.gpu_va());
                    assert!(a.k0(), "{request:?}");
                    assert_eq!(a.size(), request.size);
                    match a.cpu() {
                        None => assert_eq!(state(a.gpu_va()), (MEM_RESERVE, PAGE_NOACCESS)),
                        Some(cpu) => {
                            assert_eq!(cpu as u64, a.gpu_va());
                            unsafe { std::ptr::write_volatile(cpu.cast::<u64>(), 0x5EED) };
                            assert_eq!(unsafe { std::ptr::read_volatile(cpu.cast::<u64>()) }, 0x5EED);
                        }
                    }
                    served.push(a.gpu_va());
                    drop(a);
                    assert_eq!(state(*served.last().unwrap()).0, MEM_FREE);
                }
                Err(e) => eprintln!("reverse va wine {:?} {:#x}: not served here: {e}", request.class, request.size),
            }
            assert_eq!(live(), before);
        }
        eprintln!("reverse va wine: {} of {} K = 0 classes served (VirtualAlloc2={} MapViewOfFile3={})", served.len(), requests.len(), s.virtual_alloc2, s.map_view_of_file3);
        drop(upload);
        assert_eq!(live(), before);
    }

    #[test]
    #[ignore = "requires native D3D12 hardware (GB202 hardware); run in isolation"]
    fn reverse_va_gb202_hardware_smoke() {
        use windows::Win32::Foundation::HANDLE as EventHandle;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_FENCE_FLAG_NONE, D3D12CreateDevice,
            ID3D12CommandAllocator, ID3D12CommandList, ID3D12CommandQueue, ID3D12Fence,
        };
        use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
        let private = || {
            let mut c: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
            c.cb = size_of_val(&c) as u32;
            assert_ne!(unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) }, 0);
            c.PrivateUsage
        };
        let s = support_line();
        assert!(s.virtual_alloc2 && s.map_view_of_file3);
        let mut device: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.expect("a D3D12 device");
        let device = device.unwrap();
        let va = ReverseVa::on_device(&device);
        eprintln!("caps {:?}", va.caps());
        let before = live();

        let low = va
            .allocate(&Request { reserved: true, address_32bit: true, require_k0: true, ..Request::new(CpuAccessClass::GpuOnly, 256 << 20) })
            .expect("an early low-4-GiB reserved GPU-only pin (0x0F400000 in report 03)");
        eprintln!("low 4 GiB GPU-only at {:#x}", low.gpu_va());
        assert!(low.k0() && fits_low_4gib(low.gpu_va(), 256 << 20) && low.cpu().is_none());
        assert_eq!(state(low.gpu_va()), (MEM_RESERVE, PAGE_NOACCESS));

        let committed_before = private();
        let arena = va.allocate(&Request { reserved: true, ..Request::new(CpuAccessClass::GpuOnly, 4 << 30) }).expect("a 4 GiB reserved pin");
        eprintln!("4 GiB reserved GPU-only at {:#x}, private usage delta {}", arena.gpu_va(), private() as i64 - committed_before as i64);
        assert!(arena.k0() && arena.backing() == Backing::ReservedPin && arena.gpu_va() + arena.size() <= RT_VA_LIMIT);
        assert!(private() < committed_before + (64 << 20), "a reserve-only pin commits no host RAM");

        let size = 16u64 << 20;
        let source = va.allocate(&Request::new(CpuAccessClass::CpuReadWrite, size)).expect("a pinned read-write mapping");
        let target = va.allocate(&Request::new(CpuAccessClass::CpuRead, size)).expect("a pinned read mapping");
        for a in [&source, &target] {
            assert!(a.k0() && a.cpu() == Some(a.gpu_va() as *mut u8), "K = 0 at {:#x}", a.gpu_va());
        }
        let words = (size / 4) as usize;
        let src = unsafe { std::slice::from_raw_parts_mut(source.cpu().unwrap().cast::<u32>(), words) };
        for (i, w) in src.iter_mut().enumerate() {
            *w = (i as u32).wrapping_mul(0x9E37_79B9) ^ 0x1234_5678;
        }
        let vram = va.allocate(&Request::new(CpuAccessClass::GpuOnly, size)).expect("a DEFAULT buffer");

        let queue: ID3D12CommandQueue =
            unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }) }.unwrap();
        let allocator: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let run = |n: u64, record: &dyn Fn(&ID3D12GraphicsCommandList)| {
            unsafe { allocator.Reset() }.unwrap();
            let list: ID3D12GraphicsCommandList =
                unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None) }.unwrap();
            record(&list);
            unsafe { list.Close() }.unwrap();
            unsafe { queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]) };
            unsafe { queue.Signal(&fence, n) }.unwrap();
            unsafe { fence.SetEventOnCompletion(n, EventHandle::default()) }.unwrap();
        };
        run(1, &|list| unsafe { list.CopyBufferRegion(vram.resource().unwrap(), 0, source.resource().unwrap(), 0, size) });
        let Allocation::Pinned(pinned) = &target else { panic!("a pinned mapping") };
        run(2, &|list| copy_from_default_to_pinned(list, pinned, 0, vram.resource().unwrap(), 0, size).unwrap());
        let dst = unsafe { std::slice::from_raw_parts(target.cpu().unwrap().cast::<u32>(), words) };
        let mismatches = src.iter().zip(dst).filter(|(a, b)| a != b).count();
        assert_eq!(mismatches, 0, "pinned -> DEFAULT -> pinned round trip");
        assert!(matches!(pinned.uav_target(0, size), Err(Error::BulkUavWrite { .. })));

        let write_only = va.allocate(&Request::new(CpuAccessClass::CpuWriteOnly, 64 << 20)).expect("a write-only buffer");
        eprintln!("write-only backing {:?}, K = 0: {}", write_only.backing(), write_only.k0());
        assert_eq!(write_only.backing(), if va.caps().gpu_upload_heap { Backing::GpuUpload } else { Backing::Upload });
        let strict = va.allocate(&Request { require_k0: true, ..Request::new(CpuAccessClass::CpuWriteOnly, size) }).expect("a K = 0 write-only mapping");
        assert!(strict.k0() && strict.backing() == Backing::PinnedFileMapping);

        drop((low, arena, source, target, vram, write_only, strict));
        assert_eq!(live(), before);
    }

    #[test]
    fn a_taken_cpu_range_is_handed_to_the_skip_which_lets_the_refused_memory_go_before_blocking() {
        let alive = Rc::new(Cell::new(0));
        let blocked = Cell::new(false);
        let make = || {
            alive.set(alive.get() + 1);
            Ok((if blocked.get() { 0x50_0000u64 } else { 0x10_0000 }, Probe(alive.clone())))
        };
        let mut skips = Vec::new();
        let (at, made, pinned, held) = pin_with_retry(
            3,
            make,
            |at, _: &Probe| if at == 0x10_0000 { Err(Error::Collision { at, error: 487 }) } else { Ok(at) },
            |at, made| {
                let before = alive.get();
                drop(made);
                skips.push((at, before, alive.get()));
                blocked.set(true);
                None
            },
        )
        .unwrap();
        assert_eq!((at, pinned, held), (0x50_0000, 0x50_0000, 0));
        assert_eq!(skips, [(0x10_0000, 1, 0)]);
        assert_eq!(alive.get(), 1);
        drop(made);

        let mut asked = 0;
        let unskipped = pin_with_retry(
            3,
            || {
                alive.set(alive.get() + 1);
                Ok((0x10_0000u64, Probe(alive.clone())))
            },
            |at, _| Err::<(), _>(Error::Collision { at, error: 487 }),
            |_, made| {
                asked += 1;
                Some(made)
            },
        );
        assert!(matches!(unskipped, Err(Error::Exhausted { attempts: 3, .. })));
        assert_eq!((asked, alive.get()), (3, 0));
    }

    struct FirstFit(Rc<std::cell::RefCell<Vec<(u64, u64)>>>, u64);

    impl Drop for FirstFit {
        fn drop(&mut self) {
            self.0.borrow_mut().retain(|&(at, _)| at != self.1);
        }
    }

    fn first_fit(used: &Rc<std::cell::RefCell<Vec<(u64, u64)>>>, size: u64) -> (u64, FirstFit) {
        let mut taken = used.borrow_mut();
        taken.sort_unstable();
        let mut at = 0;
        for &(a, e) in taken.iter() {
            if at + size <= a {
                break;
            }
            at = at.max(e);
        }
        taken.push((at, at + size));
        (at, FirstFit(used.clone(), at))
    }

    #[test]
    fn a_taken_span_is_filled_from_its_start_to_its_end_and_the_space_below_it_is_given_back() {
        let used = Rc::new(std::cell::RefCell::new(vec![(0, 0x1000_0000u64), (0x1002_0000, 0x1004_0000)]));
        let (start, end) = (0x1004_0000u64, 0x1448_0000u64);
        let held = fill_span(start, end, MOST_LOW_BLOCKS, |size| Some(first_fit(&used, size)));
        assert!(held.iter().all(|(size, made)| made.1 >= start && made.1 + size <= end), "{:x?}", used.borrow());
        assert_eq!(held.iter().map(|(size, _)| size).sum::<u64>(), end - start);
        assert_eq!(used.borrow().len(), held.len() + 2);
        assert_eq!(first_fit(&used, ALIGN).0, 0x1000_0000);
        assert_eq!(first_fit(&used, 1 << 20).0, end);
        drop(held);
        assert_eq!(first_fit(&used, 1 << 20).0, start);

        let used = Rc::new(std::cell::RefCell::new(vec![(0, 0x1004_0000u64)]));
        assert!(fill_span(start, end, 2, |size| Some(first_fit(&used, size))).len() <= 2);
        assert!(fill_span(start, end, MOST_LOW_BLOCKS, |_| None::<(u64, ())>).is_empty());
    }

    #[test]
    fn a_taken_span_runs_from_the_first_taken_page_through_every_taken_region_after_it() {
        let _va = VA.lock().unwrap_or_else(|e| e.into_inner());
        let base = free_range(8 * ALIGN);
        let reserve = |at: u64, size: u64| {
            let got = unsafe { VirtualAlloc(at as *const c_void, size as usize, MEM_RESERVE, PAGE_NOACCESS) } as u64;
            assert_eq!(got, at);
        };
        reserve(base + 2 * ALIGN, 2 * ALIGN);
        reserve(base + 4 * ALIGN, ALIGN);
        let span = |at: u64, size: u64| taken_in(at, size).map(|t| (t.lo, t.hi));
        assert_eq!(span(base, 8 * ALIGN), Some((base + 2 * ALIGN, base + 5 * ALIGN)));
        assert_eq!(span(base + 3 * ALIGN, ALIGN), Some((base + 3 * ALIGN, base + 5 * ALIGN)));
        assert_eq!(span(base, 2 * ALIGN), None);
        assert_eq!(span(base + 5 * ALIGN, 3 * ALIGN), None);
        let taken = taken_in(base, 8 * ALIGN).unwrap();
        assert_eq!((taken.base, taken.kind), (base + 2 * ALIGN, 0x2_0000));
        for at in [base + 2 * ALIGN, base + 4 * ALIGN] {
            assert_ne!(unsafe { VirtualFree(at as *mut c_void, 0, MEM_RELEASE) }, 0);
        }
        assert_eq!(span(base, 8 * ALIGN), None);
    }

    fn info(base: u64, size: u64, state: u32) -> MEMORY_BASIC_INFORMATION {
        MEMORY_BASIC_INFORMATION {
            BaseAddress: base as *mut c_void,
            AllocationBase: base as *mut c_void,
            RegionSize: size as usize,
            State: state,
            Type: if state == MEM_FREE { 0 } else { 0x2_0000 },
            ..unsafe { std::mem::zeroed() }
        }
    }

    fn walker(taken: &[(u64, u64)]) -> impl FnMut(u64) -> Option<MEMORY_BASIC_INFORMATION> + '_ {
        move |at| match taken.iter().find(|&&(base, size)| (base..base + size).contains(&at)) {
            Some(&(base, size)) => Some(info(base, size, MEM_RESERVE)),
            None => {
                let next = taken.iter().map(|&(base, _)| base).filter(|&base| base > at).min().unwrap_or(USER_VA_END);
                Some(info(at, next - at, MEM_FREE))
            }
        }
    }

    const TAKEN_AT: u64 = 0x16_0000_0000;

    #[test]
    fn a_taken_span_past_16_gib_is_kept_and_stepped_over_by_reserved_buffers_within_the_block_budget() {
        let taken = [(TAKEN_AT, 12 << 30), (TAKEN_AT + (12 << 30), 8 << 30)];
        let span = taken_by(TAKEN_AT, 1 << 20, walker(&taken)).expect("a 20 GiB taken span");
        assert_eq!(span, Taken { lo: TAKEN_AT, hi: TAKEN_AT + (20 << 30), base: TAKEN_AT, state: MEM_RESERVE, kind: 0x2_0000, capped: false });
        let span = within_budget(span, 0).unwrap();

        let used = Rc::new(std::cell::RefCell::new(vec![(0, TAKEN_AT)]));
        let skips = Skips::new();
        let (first, held) = step_over(&skips, span, 0, |size| Some(first_fit(&used, size)));
        assert_eq!(first, 0);
        assert!(held.iter().all(|(size, made)| made.1 >= span.lo && made.1 + size <= span.hi));
        assert_eq!(held.len(), 20);
        assert_eq!((skips.count.load(Relaxed), skips.bytes.load(Relaxed)), (1, 20 << 30));
        assert_eq!(first_fit(&used, 1 << 20).0, TAKEN_AT + (20 << 30));
    }

    #[test]
    fn a_huge_taken_span_is_stepped_over_in_bounded_chunks_that_stop_at_the_byte_and_block_budgets() {
        let looked = Cell::new(0);
        let gib_regions = |at: u64| {
            looked.set(looked.get() + 1);
            let base = at & !((1 << 30) - 1);
            Some(info(base, if base < TAKEN_AT + (1 << 40) { 1 << 30 } else { 1 << 20 }, if base < TAKEN_AT + (1 << 40) { MEM_RESERVE } else { MEM_FREE }))
        };
        let span = taken_by(TAKEN_AT, 1 << 20, gib_regions).unwrap();
        assert_eq!((span.lo, span.hi, span.capped), (TAKEN_AT, TAKEN_AT + MOST_TAKEN_SPAN, true));
        assert_eq!(looked.get(), (MOST_TAKEN_SPAN >> 30) as usize);

        looked.set(0);
        let page_regions = |at: u64| {
            looked.set(looked.get() + 1);
            Some(info(at / ALIGN * ALIGN, ALIGN, MEM_RESERVE))
        };
        let span = taken_by(TAKEN_AT, 1 << 20, page_regions).unwrap();
        assert_eq!((span.hi - span.lo, span.capped, looked.get()), (MOST_TAKEN_REGIONS as u64 * ALIGN, true, MOST_TAKEN_REGIONS));
        looked.set(0);
        assert_eq!(taken_by(TAKEN_AT, 1 << 40, |at| {
            looked.set(looked.get() + 1);
            Some(info(at, 0, MEM_FREE))
        }), None);
        assert_eq!(looked.get(), MOST_TAKEN_REGIONS);

        let used = Rc::new(std::cell::RefCell::new(vec![(0, TAKEN_AT)]));
        let skips = Skips::new();
        let mut held = Vec::new();
        let mut at = TAKEN_AT;
        let mut retries = 0;
        while let Some(span) = taken_by(at, 1 << 20, gib_regions).and_then(|t| within_budget(t, skips.bytes.load(Relaxed))) {
            retries += 1;
            assert!(retries <= ATTEMPTS, "stepping never stopped");
            let (_, blocks) = step_over(&skips, span, held.len(), |size| Some(first_fit(&used, size)));
            held.extend(blocks);
            at = first_fit(&used, ALIGN).0;
        }
        assert_eq!(retries as u64, MOST_SKIPPED_BYTES / MOST_TAKEN_SPAN);
        assert_eq!((skips.count.load(Relaxed), skips.bytes.load(Relaxed)), (retries as u64, MOST_SKIPPED_BYTES));
        assert!(held.len() <= MOST_HELD_BLOCKS);

        let used = Rc::new(std::cell::RefCell::new(vec![(0, TAKEN_AT)]));
        let skips = Skips::new();
        let span = Taken { lo: TAKEN_AT, hi: TAKEN_AT + MOST_TAKEN_SPAN, ..Taken::default() };
        let (_, near_full) = step_over(&skips, span, MOST_HELD_BLOCKS - 3, |size| Some(first_fit(&used, size)));
        assert_eq!(near_full.len(), 3);
        let (_, full) = step_over(&skips, span, MOST_HELD_BLOCKS, |size| Some(first_fit(&used, size)));
        assert!(full.is_empty());
    }

    #[test]
    fn each_kind_of_collision_is_noted_once_whether_it_was_skipped_capped_or_left() {
        let found = Taken { lo: TAKEN_AT, hi: TAKEN_AT + ALIGN, ..Taken::default() };
        let capped = Taken { capped: true, ..found };
        assert_eq!(noted_kind(Some(found), Some((1, ALIGN))), NOTED_COLLISION);
        assert_eq!(noted_kind(Some(capped), Some((1, ALIGN))), NOTED_COLLISION | NOTED_CAPPED);
        assert_eq!(noted_kind(None, None), NOTED_COLLISION | NOTED_UNSKIPPED);
        assert_eq!(noted_kind(Some(found), None), NOTED_COLLISION | NOTED_UNSKIPPED);
        assert_eq!(within_budget(found, MOST_SKIPPED_BYTES), None);
        assert_eq!(within_budget(Taken { hi: TAKEN_AT + (2 << 30), ..found }, MOST_SKIPPED_BYTES - (1 << 30)), Some(Taken { hi: TAKEN_AT + (1 << 30), capped: true, ..found }));
    }

    #[test]
    #[ignore = "requires native D3D12 hardware (GB202 hardware); run in isolation"]
    fn a_taken_cpu_range_at_the_next_gpu_address_is_stepped_over_with_no_memory_committed_on_gb202() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::D3D12CreateDevice;
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory1, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3, IDXGIFactory4,
        };
        let mut device: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.expect("a D3D12 device");
        let device = device.unwrap();
        let factory: IDXGIFactory4 = unsafe { CreateDXGIFactory1() }.unwrap();
        let adapter: IDXGIAdapter3 = unsafe { factory.EnumAdapterByLuid(device.GetAdapterLuid()) }.unwrap();
        let local = || {
            let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            unsafe { adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) }.unwrap();
            info.CurrentUsage as i64
        };
        let va = ReverseVa::on_device(&device);
        va.block_low_4gib();
        let request = Request { reserved: true, require_k0: true, above_4gib: true, ..Request::new(CpuAccessClass::GpuOnly, 1 << 20) };
        for taken in [ALIGN, 64 << 20, 1 << 30] {
            let probe = va.reserved_buffer(1 << 20).unwrap();
            let next = unsafe { probe.GetGPUVirtualAddress() };
            drop(probe);
            let squatter = Reservation::at(next, taken).expect("the CPU range at the next GPU address");
            let (skips, before) = (taken_skipped().0, local());
            let pinned = va.allocate(&request).expect("a GPU-only pin past the taken CPU range");
            let grew = local() - before;
            eprintln!(
                "taken {taken:#x} at {next:#x}: pinned at {:#x}, skips {}, local usage {grew:+} bytes",
                pinned.gpu_va(),
                taken_skipped().0 - skips
            );
            assert!(taken_skipped().0 > skips, "the driver did not offer {next:#x} again");
            assert!(pinned.k0() && pinned.gpu_va() >= next + taken);
            assert!(grew <= 2 << 20, "stepping over a taken range committed {grew} bytes of video memory");
            drop((pinned, squatter));
        }
    }
}
