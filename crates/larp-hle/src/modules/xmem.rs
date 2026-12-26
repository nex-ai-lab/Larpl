//! `xmem.dll`: console memory, served from host memory. The GPU side works
//! from CPU addresses (unified memory), so memory types and bandwidth
//! classes change nothing here; what constrains addresses (alignment,
//! 2 MiB pages, address-bit limits) is honoured.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{GlobalAlloc, Layout, System, alloc, dealloc};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_COMMITMENT_LIMIT, ERROR_NOT_ENOUGH_MEMORY, ERROR_OUTOFMEMORY, GetLastError,
    HANDLE, INVALID_HANDLE_VALUE, SetLastError,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER,
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3,
    MemExtendedParameterAddressRequirements, PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT,
    SEC_RESERVE, UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2, VirtualFree, VirtualQueryEx,
};

use windows_sys::Win32::System::ProcessStatus::{
    K32GetPerformanceInfo, K32GetProcessMemoryInfo, PERFORMANCE_INFORMATION,
    PROCESS_MEMORY_COUNTERS,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use crate::{HleModule, hle_export};
use larp_core::large_pages::{self, DEFAULT_LARGE_PAGE_BYTES, GuestPageFallback};

const MIB: usize = 1 << 20;

/// Standard memory the title has handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a
/// privilege.
const PAGES_2M: u32 = 0x2000_0000;
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory.
const PAGES_64K_BIT: u32 = 0x40_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console
/// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
/// dropped too: our GPU side reads this memory through the CPU.
const HOST_PROTECTION: u32 = 0x1ff;
/// XMem flags of memory both processors reach: all of ours.
const GRAPHICS: u64 = 3;
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;
/// With `MEM_RELEASE`: joins placeholders that lie side by side (not in
/// windows-sys' memory module).
const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;

/// Virtual address space reserved below 4 GiB before `D3D12CreateDevice` runs,
/// so AMD's `amdxc64.dll` cannot exhaust the low 4 GiB before the title's
/// `ADDRESS_32BIT` `XMemVirtualAlloc` (185 MiB descriptor heap) runs.
static LOW4G_CUSHION: Mutex<Option<usize>> = Mutex::new(None);

/// Reserves a 512 MiB virtual-only (`MEM_RESERVE`, zero commit) cushion below
/// 4 GiB before the host D3D12 device is created. Released automatically if a
/// 32-bit `XMemVirtualAlloc` needs the space.
pub fn reserve_low4g_cushion() {
    let mut slot = LOW4G_CUSHION.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_some() {
        return;
    }
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: std::ptr::null_mut(),
        HighestEndingAddress: u32::MAX as usize as *mut c_void,
        Alignment: 0,
    };
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    for mb in [512usize, 384, 256] {
        // SAFETY: reserves virtual address space only (no commit).
        let at = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                mb * MIB,
                MEM_RESERVE,
                PAGE_NOACCESS,
                &mut parameter,
                1,
            )
        };
        if !at.is_null() {
            *slot = Some(at as usize);
            tracing::info!(
                at = format_args!("{at:p}"),
                size_mb = mb,
                "xmem: reserved low-4GiB cushion for 32-bit title allocations"
            );
            larp_gpu::log_startup_commit("guest address space reserved");
            return;
        }
    }
}

fn allocate_with_cushion(
    cushion: &Mutex<Option<usize>>,
    base: *mut c_void,
    flags: u64,
    mut allocate: impl FnMut() -> Result<*mut c_void, u32>,
) -> Result<*mut c_void, u32> {
    if !base.is_null() || flags & ADDRESS_32BIT == 0 {
        return allocate();
    }
    // Serialize low-address requests through the retry so another title
    // allocation cannot take the freed span before this request uses it.
    let mut held = cushion.lock().unwrap_or_else(|e| e.into_inner());
    if held.is_none() {
        drop(held);
        return allocate();
    }
    let first = allocate();
    let (Err(ERROR_NOT_ENOUGH_MEMORY | ERROR_OUTOFMEMORY), Some(at)) = (first, *held) else {
        return first;
    };
    // SAFETY: only the base of our own private reservation is stored here.
    if unsafe { VirtualFree(at as *mut c_void, 0, MEM_RELEASE) } == 0 {
        // SAFETY: VirtualFree just failed on this thread.
        let error = unsafe { GetLastError() };
        tracing::warn!(error, "xmem: could not release low address space");
        return first;
    }
    *held = None;
    let result = allocate();
    drop(held);
    tracing::info!(
        recovered = result.is_ok(),
        "xmem: released low address space and retried 32-bit allocation"
    );
    result
}

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for
/// 32-bit memory; else from 4 GiB (kept for 32-bit requests, which the
/// title's big pools would otherwise crowd out) up to 46 down to 40 bits
/// from the field at bit 12, or 40 bits without one: the console keeps
/// title memory there, and its ray-tracing structures must be (
/// the title's BVH builder refuses one above; the title asks for its GPU heap
/// with no field). Decision 0001.
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScopedWatch {
    Off,
    Auto,
    On,
}

fn parse_scoped_watch(value: Option<&str>) -> ScopedWatch {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("auto") => ScopedWatch::Auto,
        Some("1" | "on" | "true" | "yes") => ScopedWatch::On,
        _ => ScopedWatch::Off,
    }
}

fn parse_align_2m(value: Option<&str>) -> bool {
    !matches!(value.map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("0" | "off" | "false" | "no"))
}

#[derive(Clone, Copy, Debug)]
struct ReservePolicy {
    align_2m: bool,
    scoped: ScopedWatch,
    lp_arenas: &'static [larp_gpu::regions::LpSignature],
}

impl ReservePolicy {
    fn from_env() -> Self {
        static POLICY: OnceLock<ReservePolicy> = OnceLock::new();
        *POLICY.get_or_init(|| ReservePolicy {
            align_2m: parse_align_2m(std::env::var("LARP_XMEM_ALIGN_2M").ok().as_deref()),
            scoped: parse_scoped_watch(std::env::var("LARP_XMEM_SCOPED_WATCH").ok().as_deref()),
            lp_arenas: larp_gpu::regions::lp_arena_signatures(),
        })
    }
}

fn wants_2m_alignment(constrained: bool, placeholder: bool, flags: u64, size: usize) -> bool {
    constrained && !placeholder && flags & ADDRESS_32BIT == 0 && size >= DEFAULT_LARGE_PAGE_BYTES
}

fn scoped_watch_candidate(constrained: bool, placeholder: bool, on_demand: bool, kind: u32, flags: u64, protect: u32, size: usize) -> bool {
    constrained
        && !placeholder
        && !on_demand
        && kind & MEM_COMMIT != 0
        && size >= DEFAULT_LARGE_PAGE_BYTES
        && larp_gpu::regions::ReservationClass::of(flags, protect) == larp_gpu::regions::ReservationClass::CpuOnly
}

fn lp_eligible(constrained: bool, placeholder: bool, on_demand: bool, kind: u32, flags: u64, protect: u32, size: usize) -> bool {
    constrained
        && !placeholder
        && !on_demand
        && kind & MEM_COMMIT != 0
        && flags & ADDRESS_32BIT == 0
        && protect == PAGE_READWRITE
        && size >= DEFAULT_LARGE_PAGE_BYTES
        && size.is_multiple_of(DEFAULT_LARGE_PAGE_BYTES)
}

fn lp_selected(policy: ReservePolicy, eligible: bool, size: usize, flags: u64, asked_protect: u32) -> bool {
    eligible && policy.lp_arenas.contains(&larp_gpu::regions::LpSignature { len: size, flags, protect: asked_protect })
}

fn virtual_alloc2(
    base: *mut c_void,
    size: usize,
    kind: u32,
    protect: u32,
    requirements: Option<MEM_ADDRESS_REQUIREMENTS>,
) -> Result<*mut c_void, u32> {
    let mut requirements = requirements;
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    let parameters = match requirements.as_mut() {
        Some(r) => {
            parameter.Anonymous2.Pointer = (r as *mut MEM_ADDRESS_REQUIREMENTS).cast();
            &raw mut parameter
        }
        None => std::ptr::null_mut(),
    };
    // SAFETY: the title's own arguments, cleaned of console bits; the
    // parameter points at `requirements`, which outlives the call.
    let at = unsafe {
        VirtualAlloc2(GetCurrentProcess(), base, size, kind, protect, parameters, u32::from(!parameters.is_null()))
    };
    if at.is_null() {
        // SAFETY: read this thread's error before any logging or cleanup.
        Err(unsafe { GetLastError() })
    } else {
        Ok(at)
    }
}

pub extern "system" fn XMemVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    virtual_alloc(base, size, kind, flags, protect, ReservePolicy::from_env())
}

fn virtual_alloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
    policy: ReservePolicy,
) -> *mut c_void {
    let (asked_kind, asked_protect) = (kind, protect);
    let (lowest, highest) = address_range(flags);
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M {
            2 * MIB
        } else {
            0
        },
    };
    let mut protect = match protect & HOST_PROTECTION {
        0 => PAGE_NOACCESS,
        p => p,
    };
    // A reservation of 64 KiB pages takes physical pages later
    // (`XMemMapPhysicalPages`); on the host only a placeholder can.
    // shortcut: committing part of such a reservation later would fail
    // (the title's 23 calls never do); replace that part of the
    // placeholder then.
    let placeholder = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    if placeholder {
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            // Part of a placeholder the title split: it stays one.
            larp_gpu::regions::reserved(base as usize, size, asked_kind, flags, asked_protect, true);
            return base;
        }
        protect = PAGE_NOACCESS;
    }
    let mut kind = kind & !(PAGES_2M | PAGES_64K_BIT);
    // The write-combined heap is committed as the title allocates from it
    // (`larp_gpu::wcdemand`), where its allocator's entries are hooked.
    let on_demand = base.is_null() && larp_gpu::wcdemand::on_demand(asked_kind, flags, asked_protect);
    if on_demand {
        kind &= !MEM_COMMIT;
    }
    if placeholder {
        kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    }
    // Address requirements apply to reservations at an address of our choice.
    let constrained = base.is_null();
    let align_2m = policy.align_2m && requirements.Alignment == 0 && wants_2m_alignment(constrained, placeholder, flags, size);
    if align_2m {
        requirements.Alignment = DEFAULT_LARGE_PAGE_BYTES;
    }
    let scoped = policy.scoped != ScopedWatch::Off
        && scoped_watch_candidate(constrained, placeholder, on_demand, kind, flags, asked_protect, size);
    let eligible = lp_eligible(constrained, placeholder, on_demand, kind, flags, protect, size);
    let selected = lp_selected(policy, eligible, size, flags, asked_protect);
    let arena = (((scoped && protect == PAGE_READWRITE) || selected) && large_pages::can_auto_promote_arena(size))
        .then(|| large_pages::try_guest_arena(size, lowest, highest).ok())
        .flatten();
    let drop_watch = arena.is_some() || (scoped && policy.scoped == ScopedWatch::On);
    if constrained {
        kind |= MEM_RESERVE;
        // The GPU side copies only the pages the title wrote since its last
        // copy (`larp_gpu`, decision 0007); placeholders cannot be
        // watched (their physical-page views are copied whole).
        if kind & MEM_RESERVE_PLACEHOLDER == 0 && !drop_watch {
            kind |= MEM_WRITE_WATCH;
        }
    }
    let allocated = match arena {
        Some((at, _)) => Ok(at.as_ptr().cast::<c_void>()),
        None => allocate_with_cushion(&LOW4G_CUSHION, base, flags, || {
            let wanted = constrained.then_some(requirements);
            match virtual_alloc2(base, size, kind, protect, wanted) {
                Err(_) if align_2m => {
                    let unaligned = MEM_ADDRESS_REQUIREMENTS { Alignment: 0, ..requirements };
                    virtual_alloc2(base, size, kind, protect, Some(unaligned))
                }
                other => other,
            }
        }),
    };
    let at = match allocated {
        Ok(at) => at,
        Err(error) => {
            tracing::warn!(
                base = format_args!("{base:p}"),
                size,
                size_mb = size / MIB,
                asked_kind = format_args!("{asked_kind:#x}"),
                kind = format_args!("{kind:#x}"),
                flags = format_args!("{flags:#x}"),
                lowest = format_args!("{lowest:#x}"),
                highest = format_args!("{highest:#x}"),
                error,
                "XMemVirtualAlloc: failed"
            );
            if base.is_null() && flags & ADDRESS_32BIT != 0 {
                log_low4g_map();
            }
            // SAFETY: restore the allocation error for the title after logging.
            unsafe { SetLastError(error) };
            return std::ptr::null_mut();
        }
    };
    if base.is_null() {
        tracing::debug!(
            size,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            at = format_args!("{at:p}"),
            "XMemVirtualAlloc: placed by the host"
        );
    }
    if !at.is_null() {
        larp_gpu::regions::reserved(at as usize, size, asked_kind, flags, asked_protect, !base.is_null());
        let committed = if kind & MEM_COMMIT != 0 { size } else { 0 };
        if constrained {
            if arena.is_none() {
                large_pages::forget_guest_slabs_in(at as usize, at as usize + size);
            }
            larp_gpu::regions::census_reserved(larp_gpu::regions::CensusReservation {
                base: at as usize,
                len: size,
                committed,
                class: larp_gpu::regions::ReservationClass::of(flags, asked_protect),
                dropped_watch: drop_watch,
                large_pages: arena.is_some(),
                aligned_2m: align_2m && (at as usize).is_multiple_of(DEFAULT_LARGE_PAGE_BYTES),
                alloc_kind: asked_kind,
                flags,
                protect: asked_protect,
                write_watch: kind & MEM_WRITE_WATCH != 0,
                lp_eligible: eligible,
            });
        } else if committed != 0 {
            larp_gpu::regions::census_committed(at as usize, committed);
        }
        // Fixed coherent heaps still rely on write-watch. Existing reserves,
        // guards, placeholders and on-demand commits keep their original API.
        if constrained && kind & MEM_COMMIT != 0 && arena.is_none() {
            large_pages::record_guest_commit(size, 0, None);
        }
    }
    if guest_allocation_log() {
        let reason = if on_demand {
            "write_combined_on_demand"
        } else if placeholder {
            "physical_placeholder"
        } else if !constrained {
            "fixed_address"
        } else if kind & MEM_COMMIT == 0 {
            "reserve_only"
        } else if arena.is_some() {
            "large_page_arena"
        } else if drop_watch {
            "scoped_unwatched"
        } else {
            "write_watch"
        };
        tracing::info!(
            allocator = "XMemVirtualAlloc", reason, size, asked_kind, kind, flags,
            asked_protect, protect, base = at as usize,
            large_mib = arena.map_or(0.0, |(_, rounded)| rounded as f64 / MIB as f64),
            small_4k_mib = if kind & MEM_COMMIT != 0 && arena.is_none() { size as f64 / MIB as f64 } else { 0.0 },
            "xmem guest allocation"
        );
    }
    if on_demand && !at.is_null() {
        larp_gpu::wcdemand::reserved(at as usize, size, protect);
    }
    // What physical pages are mapped into, for their places
    // (`Physical::wanted`).
    if kind & MEM_RESERVE_PLACEHOLDER != 0 && !at.is_null() {
        physical().insert_reservation(at as usize, size);
    }
    at
}

/// Logs the largest free gap and large occupied regions (>= 32 MiB) below 4 GiB
/// when a 32-bit `XMemVirtualAlloc` fails.
fn log_low4g_map() {
    use windows_sys::Win32::System::Memory::MEM_FREE;
    let mut addr: usize = 0;
    let limit: usize = 1usize << 32;
    let mut max_free: usize = 0;
    let mut total_free: usize = 0;
    let mut busy = Vec::new();
    while addr < limit {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: querying our own process.
        let got = unsafe {
            VirtualQueryEx(
                GetCurrentProcess(),
                addr as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got == 0 || info.RegionSize == 0 {
            break;
        }
        let end = addr.saturating_add(info.RegionSize).min(limit);
        let span = end.saturating_sub(addr);
        if info.State == MEM_FREE {
            max_free = max_free.max(span);
            total_free += span;
        } else if span >= 32 * MIB {
            busy.push(format!(
                "{addr:#x}..{end:#x} ({} MiB, state={:#x}, type={:#x})",
                span / MIB,
                info.State,
                info.Type
            ));
        }
        addr = end;
    }
    tracing::warn!(
        max_free_mb = max_free / MIB,
        total_free_mb = total_free / MIB,
        large_regions = ?busy,
        "XMemVirtualAlloc: low 4 GiB address space map"
    );
}

/// `MEMORY_BASIC_INFORMATION` (the console's first 0x30 bytes are the
/// same), then the XMem flags and tag.
#[repr(C)]
pub struct BasicInformation {
    host: MEMORY_BASIC_INFORMATION,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

// shortcut: every committed page reports graphics memory and no tag, since
// all of it is GPU-reachable here (the title's BVH builder, the
// only caller, wants graphics memory); remember the flags of
// `XMemVirtualAlloc` regions if a title tells CPU-only memory apart.
pub extern "system" fn XMemVirtualQuery(
    process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: the title passes room for the whole structure; the host
    // fails on a null one.
    unsafe {
        if VirtualQueryEx(process, address, out.cast(), size) == 0 {
            return 0;
        }
        let info = &mut *out;
        info.flags = if info.host.State == MEM_COMMIT {
            GRAPHICS
        } else {
            0
        };
        info.tag_code = 0;
        info.tag = [0; 4];
    }
    1
}

// `XMemAlloc` attributes: alignment as log2 (5 bits at 24, 4 bytes and up
// from 2), then the memory type, then bit 33: a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
/// Our block header: the block's size and alignment, just below the
/// pointer handed out.
const HEADER: usize = 2 * size_of::<usize>();
// The rest of the alignment word is a power of two of at least 16.
const SYSTEM_HEAP: usize = 1;

fn layout(size: usize, attributes: u64) -> Option<Layout> {
    // An alignment of at least 16 leaves room for the header.
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4);
    Layout::from_size_align(size.checked_add(align)?, align).ok()
}

type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
type FreeRoutine = extern "system" fn(*mut c_void, u64);

/// The allocation and free routines the title's exe exports as
/// `__XMemAllocationHooks__` (the title does): `XMemAlloc` and
/// `XMemFree` call them, for the title's own calls and its middleware's;
/// the `…Default` exports do not.
fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        // Looked up once the title is mapped, which is before it runs.
        None => match crate::runtime::main_image() {
            Some(base) => *AT.get_or_init(|| {
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                // SAFETY: a mapped image and a NUL-terminated name.
                let at = unsafe {
                    GetProcAddress(base as _, c"__XMemAllocationHooks__".as_ptr().cast())
                }
                .map_or(0, |f| f as usize);
                tracing::debug!(found = at != 0, "xmem allocation hooks: looked up");
                at
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: the export is two routine pointers.
    unsafe { (at as *const [usize; 2]).read() }
}

/// The title's general allocator, for middleware too: its hook if it has
/// one, else [`XMemAllocDefault`].
pub extern "system" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let alloc: AllocRoutine = unsafe { std::mem::transmute(hook) };
            alloc(size, attributes)
        }
    }
}

/// See [`XMemAlloc`].
pub extern "system" fn XMemFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let free: FreeRoutine = unsafe { std::mem::transmute(hook) };
            free(address, attributes)
        }
    }
}

/// The system allocator behind [`XMemAlloc`].
pub extern "system" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if attributes & ALLOC_32BIT != 0 {
        return XMemVirtualAlloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_READWRITE,
        );
    }
    let Some(layout) = layout(size, attributes) else {
        return std::ptr::null_mut();
    };
    alloc_guest_block(size, layout, large_pages::try_guest_slab)
}

fn guest_allocation_log() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_LARGE_PAGES_GUEST_LOG").as_deref() == Ok("1"))
}

fn log_guest_allocation(allocator: &str, reason: &str, size: usize, large: usize, fallback: Option<GuestPageFallback>) {
    if guest_allocation_log() {
        tracing::info!(
            allocator, reason, size, ?fallback,
            large_mib = large as f64 / MIB as f64,
            small_4k_mib = if fallback.is_some_and(|reason| reason != GuestPageFallback::Disabled) { size as f64 / MIB as f64 } else { 0.0 },
            "xmem guest allocation"
        );
    }
}

fn wants_pageable_fallback(reason: GuestPageFallback) -> bool {
    !matches!(reason, GuestPageFallback::Disabled | GuestPageFallback::PrivilegeUnavailable(_))
}

fn alloc_guest_block(
    size: usize,
    layout: Layout,
    try_slab: impl FnOnce(usize) -> Result<(std::ptr::NonNull<u8>, usize), GuestPageFallback>,
) -> *mut c_void {
    use larp_core::large_pages::record_guest_commit;

    // These general-allocator blocks are independently backed and only
    // released whole by XMemFreeDefault. The VM API above serves allocations
    // whose addresses or page-level behavior the guest controls.
    let fallback = if size >= DEFAULT_LARGE_PAGE_BYTES && layout.align() <= DEFAULT_LARGE_PAGE_BYTES {
        match try_slab(size) {
            Ok((ptr, rounded)) => {
                // SAFETY: the callback returned a whole private reservation.
                unsafe {
                    large_pages::track_guest_slab(ptr.as_ptr() as usize, rounded);
                    larp_gpu::regions::note_live_read_source(ptr.as_ptr() as usize, size);
                }
                record_guest_commit(0, rounded, None);
                log_guest_allocation("XMemAllocDefault", "whole_release", size, rounded, None);
                return ptr.as_ptr().cast();
            }
            Err(reason) => Some(reason),
        }
    } else {
        log_guest_allocation("XMemAllocDefault", "size_or_alignment", size, 0, None);
        None
    };

    // An opted-in fallback must use pageable backing even when the global
    // mimalloc allocator itself is configured to use large OS pages.
    let use_system = fallback.is_some_and(wants_pageable_fallback);
    // SAFETY: layout has non-zero size and room for the header.
    let block = unsafe {
        if use_system { System.alloc(layout) } else { alloc(layout) }
    };
    if block.is_null() {
        return block.cast();
    }
    if fallback.is_some() {
        record_guest_commit(layout.size(), 0, fallback);
        log_guest_allocation("XMemAllocDefault", "whole_release_fallback", size, 0, fallback);
    }
    // SAFETY: the block holds the alignment (at least the header) and then
    // the payload.
    unsafe {
        let user = block.add(layout.align());
        user.sub(HEADER)
            .cast::<[usize; 2]>()
            .write([layout.size(), layout.align() | usize::from(use_system)]);
        // This exact payload stays committed and unguarded in either allocator
        // until XMemFreeDefault retires it, including pageable fallback blocks.
        larp_gpu::regions::note_live_read_source(user as usize, size);
        user.cast()
    }
}

/// Frees what [`XMemAllocDefault`] returned, given the same attributes.
pub extern "system" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    // SAFETY: the address came from `XMemAlloc` with these attributes: a
    // whole reservation, a slab, or a header-prefixed block.
    unsafe {
        if attributes & ALLOC_32BIT != 0 {
            if VirtualFree(address, 0, MEM_RELEASE) != 0 {
                physical().remove_reservation(address as usize);
            }
            return;
        }
        larp_gpu::regions::forget_live_read_source(address as usize);
        if (address as usize).is_multiple_of(DEFAULT_LARGE_PAGE_BYTES)
            && large_pages::release_guest_slab(address as usize)
        {
            return;
        }
        let user = address.cast::<u8>();
        let [size, align_and_source] = user.sub(HEADER).cast::<[usize; 2]>().read();
        let align = align_and_source & !SYSTEM_HEAP;
        let base = user.sub(align);
        let layout = Layout::from_size_align_unchecked(size, align);
        if align_and_source & SYSTEM_HEAP != 0 {
            System.dealloc(base, layout);
        } else {
            dealloc(base, layout);
        }
    }
}

/// A retail console has no tools memory.
pub extern "system" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}

// Physical pages: on the console, 64 KiB frames a title maps into its own
// reservations, at more than one address if it likes. Here each allocation
// is a pagefile-backed section, its pages are 64 KiB slices of it, and a
// mapping is a view of consecutive slices in place of a host placeholder.

const PAGE: usize = 64 << 10;

/// A section, and which of its pages are committed (a bit each, in order;
/// `commit`; all of them from the start in a section committed whole): once
/// committed through any view, a page is committed for all.
/// Then its bytes, which places hold a page, whether it was committed
/// whole, and whether it is the alias pool's ([`alias_pool_pages`]).
/// The alias pool's views stay reserved when mapped.
struct Section(HANDLE, Box<[std::sync::atomic::AtomicU64]>, usize, Mutex<Places>, bool, bool);

/// The count of pages the title asks for its alias pool, 0 when not known
/// ([`alias_pool_pages`]).
static ALIAS_POOL_PAGES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Pages of the alias pool committed for an access of title memory there.
static ALIAS_POOL_TOUCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The title's alias pool is the allocation of `count` physical pages (the
/// count the build's hooks gave the title in place of the console's). The
/// pool's targets and buffers live on the card only and neither the title
/// nor the layer reads or writes their bytes in title memory
/// (`larp_gpu::regions`), so its pages are a reserved section whose
/// views stay uncommitted: addresses for the title to place resources at,
/// and no memory. An access there all the same commits its page, with a
/// warning that counts them. Call before the title runs.
pub fn alias_pool_pages(count: usize) {
    ALIAS_POOL_PAGES.store(count, std::sync::atomic::Ordering::Relaxed);
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn touched(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 || r.ExceptionInformation[0] > 1 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        // Whether the page is the pool's is read from the host's own record
        // of it, with no lock: the mapping table is held across a whole
        // change of mapping, a wait for readers included, and a fault passed
        // on while it is held is one no later handler serves: the process
        // dies. A reserved page of a mapped view, outside a change of
        // mapping, is a page of the pool:
        // - only this module of the layer makes sections
        //   (`XMemAllocatePhysicalPages`), so a mapped view of ours is a
        //   view of physical pages (a reserved page of a mapped view made
        //   by another library in the process is committed as well, and
        //   warned of below as the pool's: the address it names tells);
        // - a section committed whole has no reserved page;
        // - an ordinary reserved section has every page of a view
        //   committed (`commit`) before the mapping change ends,
        //   or the view is taken away again;
        // - during a change, a fault inside it is waited out by
        //   `larp_gpu::title_memory_remapping`'s handler, which is registered
        //   after this one (at the first change; this one before the title
        //   runs) and so is called first.
        // The state test also keeps a committed page, whatever protection
        // another part of the layer set on it, from being committed again
        // read-write: its fault is not this handler's.
        use windows_sys::Win32::System::Memory::{MEM_MAPPED, VirtualQuery};
        let page = at & !0xFFF;
        // SAFETY: MEMORY_BASIC_INFORMATION is plain data.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: queries the process's own address space into `info`.
        let known = unsafe { VirtualQuery(page as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } != 0;
        if !known || info.Type != MEM_MAPPED || info.State != MEM_RESERVE {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        // SAFETY: a reserved page of a view of the pool's reserved section.
        // The pool's pages are never marked in `Section`'s committed bits
        // (`commit` returns at once for the pool), so none is left unset here
        // for a later `commit` to trust.
        if unsafe { VirtualAlloc(page as *const c_void, 0x1000, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let n = ALIAS_POOL_TOUCHED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            tracing::warn!(
                n,
                at = format_args!("{at:#x}"),
                code = format_args!("{:#x}", r.ExceptionAddress as usize),
                write = r.ExceptionInformation[0] == 1,
                "alias pool: the title accessed its memory, the page committed"
            );
        }
        EXCEPTION_CONTINUE_EXECUTION
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: a handler that reads the record it is given and commits
    // memory of a view of ours.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(touched));
    });
}


/// Which places of a section (64 KiB each, in order) hold a page, a bit
/// each, and where the search for a free one starts.
#[derive(Default)]
struct Places {
    taken: Vec<u64>,
    next: usize,
}

impl Section {
    /// Takes a place for a page: `wanted` if it is in the section and
    /// free, else the first free one. There is one for every page of the
    /// allocation, and none is given back.
    fn take(&self, wanted: Option<usize>) -> usize {
        let n = self.2 / PAGE;
        let mut places = self.3.lock().unwrap_or_else(|e| e.into_inner());
        if places.taken.is_empty() {
            places.taken = vec![0; n.div_ceil(64)];
        }
        let free = |places: &Places, i: usize| places.taken[i / 64] >> (i % 64) & 1 == 0;
        let at = match wanted.filter(|&i| i < n && free(&places, i)) {
            Some(i) => i,
            None => {
                while places.next < n && !free(&places, places.next) {
                    places.next += 1;
                }
                places.next.min(n.saturating_sub(1))
            }
        };
        places.taken[at / 64] |= 1 << (at % 64);
        at
    }
}

// SAFETY: a section handle may be used from any thread.
unsafe impl Send for Section {}
// SAFETY: as above.
unsafe impl Sync for Section {}

impl Drop for Section {
    fn drop(&mut self) {
        // SAFETY: our handle; views keep the section alive on their own.
        unsafe { CloseHandle(self.0) };
    }
}

/// Where a page lives, or what a view starts with: a section and a page
/// index in it.
#[derive(Clone)]
struct Slice {
    section: Arc<Section>,
    index: usize,
}

/// A page the title holds: its section, and its place in it once it has
/// one ([`Physical::slice`]).
struct Page {
    section: Arc<Section>,
    place: Option<usize>,
}

#[derive(Default)]
struct Physical {
    next_page: usize,
    pages: HashMap<usize, Page>,
    /// The title's reservations that take physical pages, by base: their
    /// length ([`Physical::wanted`]).
    reservations: BTreeMap<usize, usize>,
    /// Mapped views by address: their length and what they show.
    views: BTreeMap<usize, (usize, Slice)>,
    /// The placeholders known to cover exactly a range (`map` needs no
    /// split there).
    placeholders: Placeholders,
}

/// Placeholders known to cover exactly `[start, start + len)`, by start:
/// what our own calls left behind. A view taken away with its placeholder
/// kept leaves one of exactly its range, and a split one of exactly the
/// range split out (and, if the placeholder split was known, one of exactly
/// each part left over on either side). The system never joins
/// placeholders on its own, and we never ask it to. A mapping, or anything
/// that makes a belief doubtful, forgets every placeholder it touches.
/// Belief is never trusted: a view mapped where a placeholder is believed
/// to be, and failing, is mapped again after the split the belief spared.
#[derive(Default)]
struct Placeholders(BTreeMap<usize, usize>);

impl Placeholders {
    /// Whether `[base, base + len)` is known to be exactly one placeholder.
    fn exact(&self, base: usize, len: usize) -> bool {
        self.0.get(&base) == Some(&len)
    }

    /// Whether a placeholder is known to start at `at`.
    fn starts(&self, at: usize) -> bool {
        self.0.contains_key(&at)
    }

    /// Whether a placeholder is known to end at `at`.
    fn ends(&self, at: usize) -> bool {
        self.0.range(..at).next_back().is_some_and(|(&start, &len)| start + len == at)
    }

    /// Forgets the placeholders known to meet `[base, base + len)`.
    fn forget(&mut self, base: usize, len: usize) {
        let end = base + len;
        if let Some((&at, &size)) = self.0.range(..base).next_back()
            && at + size > base
        {
            self.0.remove(&at);
        }
        let inside: Vec<usize> = self.0.range(base..end).map(|(&at, _)| at).collect();
        for at in inside {
            self.0.remove(&at);
        }
    }

    /// `[base, base + len)` is now exactly one placeholder: a view of it
    /// taken away with its placeholder kept.
    fn one(&mut self, base: usize, len: usize) {
        self.forget(base, len);
        self.0.insert(base, len);
    }

    /// `[base, base + len)` was split out of the placeholder holding it.
    fn split(&mut self, base: usize, len: usize) {
        let end = base + len;
        let holder = self
            .0
            .range(..=base)
            .next_back()
            .map(|(&at, &size)| (at, at + size))
            .filter(|&(_, past)| past >= end);
        self.one(base, len);
        if let Some((at, past)) = holder {
            if at < base {
                self.0.insert(at, base - at);
            }
            if past > end {
                self.0.insert(end, past - end);
            }
        }
    }
}

impl Physical {
    /// Where `page` lives. A page gets its place in its section the first
    /// time it is asked for: `wanted` if that place is free, else the
    /// first free one. The title chooses which of an allocation's pages go
    /// where, and maps one allocation over a whole reservation in an order
    /// of its own (its graphics heap: the fourth region first); with the
    /// place taken from the address ([`Physical::wanted`]) the section
    /// follows the addresses, and memory that is consecutive for the
    /// title is consecutive in the section.
    fn slice(&mut self, page: usize, wanted: Option<usize>) -> Option<Slice> {
        let p = self.pages.get_mut(&page)?;
        let index = match p.place {
            Some(index) => index,
            None => {
                let index = p.section.take(wanted);
                p.place = Some(index);
                index
            }
        };
        Some(Slice { section: p.section.clone(), index })
    }

    /// Where `page` lives, if it has a place yet.
    fn placed(&self, page: usize) -> Option<Slice> {
        let p = self.pages.get(&page)?;
        Some(Slice { section: p.section.clone(), index: p.place? })
    }

    /// Records a new placeholder reservation `[base, base + size)`, pruning any
    /// stale overlapping reservations from addresses the OS has since reused.
    fn insert_reservation(&mut self, base: usize, size: usize) {
        let end = base.saturating_add(size);
        if let Some((&prev_base, &prev_len)) = self.reservations.range(..base).next_back()
            && prev_base.saturating_add(prev_len) > base
        {
            self.reservations.remove(&prev_base);
        }
        let overlapping: Vec<usize> = self.reservations.range(base..end).map(|(&at, _)| at).collect();
        for at in overlapping {
            self.reservations.remove(&at);
        }
        self.reservations.insert(base, size);
    }

    /// Removes a placeholder reservation when its address range is released.
    fn remove_reservation(&mut self, base: usize) {
        self.reservations.remove(&base);
    }

    /// The place that keeps a page mapped at `address` in the order of
    /// the addresses: its distance in pages from the start of the
    /// reservation it is mapped into.
    fn wanted(&self, address: usize) -> Option<usize> {
        let (&base, &len) = self.reservations.range(..=address).next_back()?;
        (address < base + len).then(|| (address - base) / PAGE)
    }
}

static PHYSICAL: LazyLock<Mutex<Physical>> = LazyLock::new(|| {
    Mutex::new(Physical {
        // Page numbers are opaque to titles; 0 stays unused.
        next_page: 0x10_0000,
        ..Default::default()
    })
});

fn physical() -> MutexGuard<'static, Physical> {
    PHYSICAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn lazy_commit_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_XMEM_LAZY_COMMIT").ok().is_some_and(|value| {
            matches!(value.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    })
}

fn reserve_section(pool: bool, lazy_commit: bool) -> bool {
    pool || lazy_commit
}

/// `count` is in and out (pages wanted, pages given); all or nothing here.
pub extern "system" fn XMemAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> BOOL {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    let n = unsafe { *count };
    let Some(size) = n.checked_mul(PAGE).filter(|&s| s > 0) else {
        return 0;
    };
    // A pagefile-backed section of `size` bytes. Ordinary reserved
    // sections commit as their views are mapped (`commit`). Windows charges
    // whole-section commit at creation, so fall back to committing views
    // if the host denies it.
    let make = |kind| {
        // SAFETY: plain section creation.
        unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | kind,
                (size as u64 >> 32) as u32,
                size as u32,
                std::ptr::null(),
            )
        }
    };
    let pool = n == ALIAS_POOL_PAGES.load(Ordering::Relaxed);
    let used_sec_commit = !reserve_section(pool, lazy_commit_on());
    if !pool && !used_sec_commit {
        static LOG_POLICY: std::sync::Once = std::sync::Once::new();
        LOG_POLICY.call_once(|| {
            tracing::info!("xmem: physical sections use lazy commit-on-map (LARP_XMEM_LAZY_COMMIT=1)");
        });
    }
    let mut handle = make(if used_sec_commit { SEC_COMMIT } else { SEC_RESERVE });
    let whole = !pool && used_sec_commit && !handle.is_null();
    if used_sec_commit && handle.is_null() {
        let error = std::io::Error::last_os_error();
        tracing::warn!(
            n,
            %error,
            "physical pages: a section could not be committed whole, made reserved with its pages committed as they are mapped"
        );
        handle = make(SEC_RESERVE);
    }
    if handle.is_null() {
        let error = std::io::Error::last_os_error();
        tracing::warn!(n, %error, "XMemAllocatePhysicalPages: failed");
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
        return 0;
    }
    static FIRST_SECTIONS: [std::sync::Once; 2] = [const { std::sync::Once::new() }; 2];
    FIRST_SECTIONS[usize::from(pool)].call_once(|| {
        larp_gpu::log_startup_commit(if pool { "guest alias pool reserved" } else { "first guest physical section created" });
    });
    if guest_allocation_log() {
        tracing::info!(
            allocator = "XMemAllocatePhysicalPages", size, flags, pool, whole,
            small_4k_mib = if whole { size as f64 / MIB as f64 } else { 0.0 },
            reason = "physical_section",
            "xmem guest allocation"
        );
    }
    tracing::debug!(
        n,
        flags = format_args!("{flags:#x}"),
        "XMemAllocatePhysicalPages: allocated"
    );
    // Every page of a section committed whole is committed.
    let committed = (0..n.div_ceil(64)).map(|_| std::sync::atomic::AtomicU64::new(if whole { u64::MAX } else { 0 })).collect();
    let section = Arc::new(Section(handle, committed, size, Mutex::default(), whole, pool));
    let mut physical = physical();
    let first = physical.next_page;
    physical.next_page += n * FRAMES;
    for index in 0..n {
        let number = first + index * FRAMES;
        physical.pages.insert(number, Page { section: section.clone(), place: None });
        // SAFETY: the title passes room for `n` page numbers.
        unsafe { pages.add(index).write(number) };
    }
    1
}

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of
/// 16: the title keeps them as 21-bit `number >> 4` and rebuilds
/// them with `<< 4` (128 GiB of pages at most).
const FRAMES: usize = PAGE >> 12;

/// Pages still mapped stay readable through their views until unmapped.
pub extern "system" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    if pages.is_null() {
        return 0;
    }
    let mut physical = physical();
    for i in 0..n {
        // SAFETY: the title passes `n` page numbers.
        physical.pages.remove(&unsafe { *pages.add(i) });
    }
    1
}

fn empty_clear(physical: &Physical, base: usize, n: usize) -> bool {
    if n == 0 {
        return true;
    }
    let Some(end) = n.checked_mul(PAGE).and_then(|len| base.checked_add(len)) else {
        return false;
    };
    if base == 0 || !base.is_multiple_of(PAGE) {
        return false;
    }
    physical.views.range(..end).next_back().is_none_or(|(&at, &(size, _))| {
        size != 0
            && at.is_multiple_of(PAGE)
            && size.is_multiple_of(PAGE)
            && at.checked_add(size).is_some_and(|to| to <= base)
    })
}

/// Maps `n` pages at `address`, in place of what is mapped there; null
/// `pages` unmaps. Returns `address`, or null if a page or the host fails.
pub extern "system" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    let base = address as usize;
    #[cfg(feature = "diagnostics")]
    count_change(n, !pages.is_null());
    let mut physical = physical();
    if pages.is_null() && empty_clear(&physical, base, n) {
        return address;
    }
    // Pages already shown where the title maps them are left as they are.
    // Each change of mapping takes whole views away and maps them again,
    // and under Wine each of those holds the lock over the process's memory
    // map across wineserver requests, which every write-watch asking and
    // protection change of ours waits for. Pages that stay where they are
    // show the same bytes: nothing is told to the GPU side either.
    if !pages.is_null() && n > 0 {
        // SAFETY: the title passes `n` page numbers.
        let wanted = unsafe { std::slice::from_raw_parts(pages, n) };
        if shown_already(&physical, base, wanted) {
            larp_gpu::mapping_note(3, n as u64);
            return address;
        }
    }
    // Until the pages are mapped again: `unmap` takes whole views away and
    // maps what stays of them again, and a mapped view is a reservation
    // until it is committed. A read of title memory in place must not fall
    // into that gap (`larp_gpu::title_memory_remapping`); reads of other
    // bytes go on.
    //
    // The table is held across that wait, so a change that waits for a
    // reader in place stops every other mapping call (and `mapped_pages`
    // gives nothing) until the read ends. What that costs is the log's
    // "ms of them waiting for reads in place" on the line of changes of
    // title memory's mapping. No exception handler needs the table
    // (`alias_pool_pages`), so a fault never waits on it. When
    // that figure is no longer zero, the steps that lift it: under the table,
    // compute the range and whether it is shown already; let the table go;
    // wait for the readers holding nothing; take the table again and compute
    // the range again; go on if it lies inside the range waited for, else
    // wait again over the union of the two. The lock order is then the
    // spans' wait before the table, never the table and then the wait.
    let (from, to) = reach(&physical, base, n * PAGE);
    let (from, to) = if pages.is_null() { (from, to) } else { joins(&physical, from, to) };
    let _changing = larp_gpu::title_memory_remapping(from, to - from);
    unmap(&mut physical, base, n * PAGE);
    if pages.is_null() {
        return address;
    }
    // SAFETY: the title passes `n` page numbers.
    let pages = unsafe { std::slice::from_raw_parts(pages, n) };
    // Pages mapped for the first time take their places by their
    // addresses (`Physical::slice`).
    let wanted = physical.wanted(base);
    for (k, page) in pages.iter().enumerate() {
        physical.slice(*page, wanted.map(|w| w + k));
    }
    let mut i = 0;
    while i < n {
        let Some(first) = physical.placed(pages[i]) else {
            tracing::warn!(page = pages[i], "XMemMapPhysicalPages: unknown page");
            return std::ptr::null_mut();
        };
        // One view per run of consecutive slices of one section.
        let run = 1 + pages[i + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(page, k)| {
                physical.placed(*page).is_some_and(|s| {
                    Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k
                })
            })
            .count();
        if let Some(next) = pages.get(i + run).and_then(|page| physical.placed(*page)) {
            let why = if Arc::ptr_eq(&next.section, &first.section) {
                larp_gpu::ViewShort::Place
            } else {
                larp_gpu::ViewShort::Section
            };
            larp_gpu::title_memory_view_short(why, 1);
        }
        if let Err(error) = map_joined(&mut physical, base + i * PAGE, run * PAGE, first) {
            drop(physical);
            drop(_changing);
            // SAFETY: restore the original mapping/commit failure for the title.
            unsafe { SetLastError(error) };
            return std::ptr::null_mut();
        }
        i += run;
    }
    address
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// Whether the thread is in `XMemMapPhysicalPagesScatter`.
    static IN_SCATTER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Diagnostics: an `XMemMapPhysicalPages` call of `n` pages, mapping them
/// (`map`) or clearing them, counted by who called: the scattered mapping,
/// or the title from where it returns to (taken from the stack; first frame
/// skipped is this function, the second `XMemMapPhysicalPages`).
#[cfg(feature = "diagnostics")]
#[inline(never)]
fn count_change(n: usize, map: bool) {
    let origin = if IN_SCATTER.get() {
        larp_gpu::MappingOrigin::Scatter
    } else {
        use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
        let mut frame = std::ptr::null_mut();
        // SAFETY: room for one frame.
        let found = unsafe { RtlCaptureStackBackTrace(2, 1, &mut frame, std::ptr::null_mut()) } == 1;
        larp_gpu::MappingOrigin::Title {
            at: if found { frame as usize } else { 0 },
            image: crate::runtime::main_image().unwrap_or(0),
        }
    };
    larp_gpu::mapping_change(origin, map, n as u64);
}

/// For the alias pool's layout on the host and its diagnostics line
/// (`larp_gpu::regions::pool_pages`, `log_pool`): each 64 KiB page of `[from, to)` a view shows now, as its address and
/// the physical page it shows, named by its section and its place there
/// ([`Physical::slice`]: one place for each page, kept while the page
/// lives). The views are what is mapped, so nothing more is kept for it.
/// `false`, with nothing listed, while a mapping call holds the table: the
/// askers hold locks of `larp_gpu`'s and do not wait for one (a mapping
/// call waits for the title memory's readers under the table's lock).
fn mapped_pages(from: usize, to: usize, out: &mut Vec<(usize, [usize; 2])>) -> bool {
    let physical = match PHYSICAL.try_lock() {
        Ok(physical) => physical,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return false,
    };
    let first = physical
        .views
        .range(..=from)
        .next_back()
        .filter(|(base, (len, _))| **base + len > from)
        .map_or(from, |(&base, _)| base);
    for (&base, (len, slice)) in physical.views.range(first..to) {
        let section = Arc::as_ptr(&slice.section) as usize;
        let mut at = if base < from { base + (from - base).next_multiple_of(PAGE) } else { base };
        while at < (base + len).min(to) {
            out.push((at, [section, slice.index + (at - base) / PAGE]));
            at += PAGE;
        }
    }
    true
}

fn section_sharing() -> Option<(u64, u64)> {
    let physical = match PHYSICAL.try_lock() {
        Ok(physical) => physical,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return None,
    };
    Some(sharing_of(physical.views.values().map(|(len, slice)| (Arc::as_ptr(&slice.section) as usize, slice.index, len / PAGE))))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SectionRow {
    size: usize,
    whole: bool,
    pool: bool,
    views: usize,
    mapped: usize,
    single: usize,
    aliased: usize,
    first_at: Option<usize>,
}

const SECTION_ROWS_MOST: usize = 32;

fn section_rows(physical: &Physical) -> Vec<SectionRow> {
    let blank = |section: &Section| SectionRow { size: section.2, whole: section.4, pool: section.5, ..SectionRow::default() };
    let mut rows: HashMap<usize, (SectionRow, HashMap<usize, u32>)> = HashMap::new();
    for page in physical.pages.values() {
        rows.entry(Arc::as_ptr(&page.section) as usize).or_insert_with(|| (blank(&page.section), HashMap::new()));
    }
    for (&at, (len, slice)) in &physical.views {
        let (row, shown) = rows.entry(Arc::as_ptr(&slice.section) as usize).or_insert_with(|| (blank(&slice.section), HashMap::new()));
        row.views += 1;
        row.mapped += len / PAGE * PAGE;
        row.first_at = Some(row.first_at.map_or(at, |first| first.min(at)));
        for page in slice.index..slice.index + len / PAGE {
            *shown.entry(page).or_default() += 1;
        }
    }
    let mut rows: Vec<SectionRow> = rows
        .into_values()
        .map(|(row, shown)| {
            let aliased = shown.values().filter(|&&n| n > 1).count();
            SectionRow { single: (shown.len() - aliased) * PAGE, aliased: aliased * PAGE, ..row }
        })
        .collect();
    rows.sort_by_key(|row| (std::cmp::Reverse(row.size), row.first_at));
    rows
}

fn log_section_rows(when: &'static str) {
    let rows = match PHYSICAL.try_lock() {
        Ok(physical) => section_rows(&physical),
        Err(std::sync::TryLockError::Poisoned(e)) => section_rows(&e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => {
            tracing::info!(when, busy = true, "xmem_lp_sections");
            return;
        }
    };
    let mib = |bytes: usize| bytes as f64 / MIB as f64;
    tracing::info!(
        when,
        busy = false,
        sections = rows.len(),
        shown = rows.len().min(SECTION_ROWS_MOST),
        size_mib = mib(rows.iter().map(|r| r.size).sum()),
        single_mib = mib(rows.iter().map(|r| r.single).sum()),
        aliased_mib = mib(rows.iter().map(|r| r.aliased).sum()),
        "xmem_lp_sections"
    );
    for (idx, row) in rows.iter().take(SECTION_ROWS_MOST).enumerate() {
        tracing::info!(
            when,
            idx,
            size_mib = mib(row.size),
            whole_commit = row.whole,
            pool = row.pool,
            views = row.views,
            mapped_mib = mib(row.mapped),
            single_mib = mib(row.single),
            aliased_mib = mib(row.aliased),
            first_at = format_args!("{:#x}", row.first_at.unwrap_or(0)),
            "xmem_lp_section"
        );
    }
}

fn log_census_at_exit() {
    larp_gpu::regions::log_census("shutdown");
    if larp_gpu::regions::census_detail() {
        larp_gpu::regions::log_census_reservations("shutdown");
    }
}

fn sharing_of(views: impl Iterator<Item = (usize, usize, usize)>) -> (u64, u64) {
    let mut shown: HashMap<(usize, usize), u32> = HashMap::new();
    for (section, index, pages) in views {
        for page in index..index + pages {
            *shown.entry((section, page)).or_default() += 1;
        }
    }
    let aliased = shown.values().filter(|&&n| n > 1).count() as u64;
    let single = shown.len() as u64 - aliased;
    (single * PAGE as u64, aliased * PAGE as u64)
}

/// Whether every page of `pages` is shown at `base` on, page after page, by
/// the views mapped now: mapping them there again changes nothing.
fn shown_already(physical: &Physical, base: usize, pages: &[usize]) -> bool {
    pages.iter().enumerate().all(|(k, page)| {
        let at = base + k * PAGE;
        let Some(want) = physical.placed(*page) else {
            return false;
        };
        physical
            .views
            .range(..=at)
            .next_back()
            .filter(|(start, (size, _))| at < *start + size)
            .is_some_and(|(start, (_, slice))| {
                Arc::ptr_eq(&slice.section, &want.section) && slice.index + (at - start) / PAGE == want.index
            })
    })
}

/// One page at each address; null `pages`, or a page number 0, unmaps
/// (the title passes 0 for addresses to clear).
pub extern "system" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    if addresses.is_null() {
        return 0;
    }
    // Addresses that follow one another and are all mapped or all cleared
    // go to `XMemMapPhysicalPages` as one run: one view for the pages that
    // also follow one another in their section, one call to take a run
    // away. A view per page made tens of thousands of views, and under
    // Wine every view mapped or taken away costs a walk of the server's
    // list of them all, under the lock over the process's memory map (0.3
    // to 0.4 ms each with the world loaded). Windows cannot cut
    // a mapped view, so a later change of one page of a run takes its view
    // away whole and maps the rest again; a title thread touching the rest
    // in that moment faults, waits and goes on
    // (`larp_gpu::title_memory_remapping`'s handler).
    #[cfg(feature = "diagnostics")]
    {
        // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
        let (addresses, pages) = unsafe {
            (std::slice::from_raw_parts(addresses, n), (!pages.is_null()).then(|| std::slice::from_raw_parts(pages, n)))
        };
        let clear = |i: usize| pages.is_none_or(|p| p[i] == 0);
        let runs = (0..n)
            .filter(|&i| i == 0 || addresses[i] as usize != addresses[i - 1] as usize + PAGE || clear(i) != clear(i - 1))
            .count();
        larp_gpu::mapping_note(0, 1);
        larp_gpu::mapping_note(1, n as u64);
        larp_gpu::mapping_note(2, runs as u64);
    }
    // The runs' calls below are counted as the scattered mapping's.
    #[cfg(feature = "diagnostics")]
    let _scattering = {
        struct Scattering;
        impl Drop for Scattering {
            fn drop(&mut self) {
                IN_SCATTER.set(false);
            }
        }
        IN_SCATTER.set(true);
        Scattering
    };
    // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
    let address = |i: usize| unsafe { *addresses.add(i) };
    // SAFETY: as above.
    let clear = |i: usize| pages.is_null() || unsafe { *pages.add(i) } == 0;
    // Pages shown already where the title maps them stay out of the runs
    // (a run with one of them inside would be taken away and mapped again
    // whole, a gap over a page that does not change).
    let shown: Vec<bool> = {
        let physical = physical();
        (0..n)
            .map(|i| {
                // SAFETY: inside the title's `n` pages.
                !clear(i) && shown_already(&physical, address(i) as usize, unsafe { std::slice::from_raw_parts(pages.add(i), 1) })
            })
            .collect()
    };
    let mut i = 0;
    while i < n {
        if shown[i] {
            larp_gpu::mapping_note(3, 1);
            i += 1;
            continue;
        }
        let mut run = 1;
        while i + run < n
            && !shown[i + run]
            && address(i + run) as usize == address(i) as usize + run * PAGE
            && clear(i + run) == clear(i)
        {
            run += 1;
        }
        // SAFETY: inside the title's `n` pages.
        let page = if clear(i) { std::ptr::null() } else { unsafe { pages.add(i) } };
        if XMemMapPhysicalPages(address(i), run, page).is_null() {
            return 0;
        }
        i += run;
    }
    1
}

/// The most a view grows to by joining its neighbours ([`map_joined`]). A
/// view is taken away and mapped again whole for every page that joins it
/// and for every page of it the title changes, and for that moment none of
/// it is mapped.
const VIEW_MOST: usize = 64 * PAGE;

/// [`map`], after joining the view to its neighbours: where the view that
/// ends at `base` shows the places just before `slice`'s in the same
/// section, or the view that starts at the range's end those just after,
/// that view is taken away and one view is mapped over both, up to
/// [`VIEW_MOST`]. So the views follow the places whatever the order the
/// title maps its pages in: its pool at start-up goes page by page, 47,380
/// calls, and one view a page left as many views for the system to keep,
/// which under Wine every later change of mapping walks (the server's list
/// of a process's views: 0.3 to 0.4 ms a call with 50,000 of them,
/// in two runs). The caller's change of mapping holds the neighbours
/// too ([`joins`]).
fn map_joined(physical: &mut Physical, mut base: usize, mut len: usize, mut slice: Slice) -> Result<(), u32> {
    let fresh = (base, base + len);
    let mut joined = 0;
    if let Some((&at, (size, s))) = physical.views.range(..base).next_back()
        && at + size == base
        && size + len <= VIEW_MOST
        && Arc::ptr_eq(&s.section, &slice.section)
        && s.index + size / PAGE == slice.index
    {
        let (size, s) = (*size, s.clone());
        lift(physical, at);
        (base, len, slice) = (at, len + size, s);
        joined += 1;
    }
    if let Some((size, s)) = physical.views.get(&(base + len))
        && size + len <= VIEW_MOST
        && Arc::ptr_eq(&s.section, &slice.section)
        && s.index == slice.index + len / PAGE
    {
        let size = *size;
        lift(physical, base + len);
        len += size;
        joined += 1;
    }
    if joined > 0 {
        larp_gpu::title_memory_view_short(larp_gpu::ViewShort::Joined, joined);
        // One placeholder under the view to be: `map` then maps at once.
        join(physical, base, len);
    }
    map_lifted(physical, base, len, slice, fresh, map)
}

/// Restores any unmapped holes in lifted neighbour views outside `fresh` after a
/// failed joined mapping/commit, preserving the original Win32 error code.
fn map_lifted(
    physical: &mut Physical,
    base: usize,
    len: usize,
    slice: Slice,
    fresh: (usize, usize),
    mut place: impl FnMut(&mut Physical, usize, usize, Slice, (usize, usize)) -> Result<(), u32>,
) -> Result<(), u32> {
    let Err(original) = place(physical, base, len, slice.clone(), fresh) else {
        return Ok(());
    };
    for (mut at, end) in [(base, fresh.0), (fresh.1, base + len)] {
        while at < end {
            if let Some((&start, &(size, _))) = physical.views.range(..=at).next_back()
                && start + size > at
            {
                at = start + size;
                continue;
            }
            let next = physical
                .views
                .range(at..end)
                .next()
                .map_or(end, |(&start, _)| start);
            let missing = Slice {
                section: slice.section.clone(),
                index: slice.index + (at - base) / PAGE,
            };
            if let Err(error) = place(physical, at, next - at, missing, (at, at)) {
                tracing::error!(
                    address = format_args!("{at:#x}"),
                    len = next - at,
                    error,
                    original,
                    "physical pages: could not fully restore lifted neighbour"
                );
            }
            at = next;
        }
    }
    Err(original)
}

/// The bytes a mapping of `[from, to)` changes with the neighbours
/// [`map_joined`] may join: the view ending at `from` and the one starting
/// at `to`, where they could still grow.
fn joins(physical: &Physical, from: usize, to: usize) -> (usize, usize) {
    let mut reach = (from, to);
    if let Some((&at, &(size, _))) = physical.views.range(..from).next_back()
        && at + size == from
        && size < VIEW_MOST
    {
        reach.0 = at;
    }
    if let Some(&(size, _)) = physical.views.get(&to)
        && size < VIEW_MOST
    {
        reach.1 = to + size;
    }
    reach
}

/// Takes the whole view at `at` away, to be mapped again at once as part
/// of a longer one: what it shows does not change, and the GPU side is
/// told so (`larp_gpu::title_memory_view_again`: as for what stays of a
/// view `unmap` cuts).
fn lift(physical: &mut Physical, at: usize) {
    let Some((size, _)) = physical.views.remove(&at) else {
        return;
    };
    larp_gpu::title_memory_view_again(at, size);
    // SAFETY: a view we mapped; it becomes a placeholder again.
    let unmapped = larp_gpu::mapping_call(true, || unsafe {
        UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut c_void }, MEM_PRESERVE_PLACEHOLDER)
    });
    if unmapped != 0 {
        physical.placeholders.one(at, size);
    }
    larp_gpu::title_memory_view_call(false, size / PAGE, physical.views.len());
}

/// Joins the placeholders `[base, base + len)` lies over into one of
/// exactly that range: its first and last page are split out of the
/// placeholders that hold them unless already known placeholder ends, and
/// those between are joined. Falls back to splitting both ends if a spared
/// join fails.
fn join(physical: &mut Physical, base: usize, len: usize) -> bool {
    if physical.placeholders.exact(base, len) {
        return true;
    }
    let known = [physical.placeholders.starts(base), physical.placeholders.ends(base + len)];
    join_split(physical, base, len, known) || (known != [false; 2] && join_split(physical, base, len, [false; 2]))
}

/// [`join`] with the range's first and last page split out, skipping ends
/// listed in `spared` (start, end).
fn join_split(physical: &mut Physical, base: usize, len: usize, spared: [bool; 2]) -> bool {
    for (edge, spared) in [base, base + len - PAGE].into_iter().zip(spared) {
        if spared {
            continue;
        }
        // SAFETY: splits a placeholder around one page (failing harmlessly
        // when the page is the whole placeholder); acts only on
        // placeholders.
        let split = larp_gpu::mapping_call_of(
            larp_gpu::MappingCall::Split,
            || unsafe { VirtualFree(edge as *mut c_void, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0 },
            |&split| split,
        );
        if split {
            physical.placeholders.split(edge, PAGE);
        }
    }
    // SAFETY: joins placeholders that lie side by side over exactly the
    // range; fails and changes nothing otherwise.
    let joined = larp_gpu::mapping_call_of(
        larp_gpu::MappingCall::Split,
        || unsafe { VirtualFree(base as *mut c_void, len, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) != 0 },
        |&joined| joined,
    );
    if joined {
        physical.placeholders.one(base, len);
    }
    joined
}

/// Maps `slice` and the slices after it over `[base, base + len)`, which
/// must lie in one placeholder. `fresh` (start, end) is the part of the
/// range that shows the title something new; the rest showed the same
/// pages a moment ago in a view taken away for this one (what stays of a
/// view cut, a neighbour joined), and the GPU side is told nothing of it
/// but the view.
fn map(
    physical: &mut Physical,
    base: usize,
    len: usize,
    slice: Slice,
    fresh: (usize, usize),
) -> Result<(), u32> {
    // SAFETY: maps the section in place of the placeholder that is exactly
    // the range; changes nothing where there is none.
    // (Timed with larp_gpu's memory-map calls in diagnostics builds.)
    let replace = || {
        larp_gpu::mapping_call(false, || unsafe {
            let view = MapViewOfFile3(
                slice.section.0,
                GetCurrentProcess(),
                base as *const c_void,
                (slice.index * PAGE) as u64,
                len,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            if view.Value as usize == base {
                Ok(view)
            } else {
                Err(GetLastError())
            }
        })
    };
    // Where the range is known to be exactly one placeholder (a page mapped
    // before and taken away since: every mapping of it after the first), a
    // split would fail and change nothing: the view is mapped without one.
    // If that fails the belief was wrong; it is forgotten and the mapping
    // goes on as it would have: split, map.
    let mut view = Err(0);
    if physical.placeholders.exact(base, len) {
        larp_gpu::mapping_note(4, 1);
        view = replace();
        if view.is_err() {
            larp_gpu::mapping_note(5, 1);
            physical.placeholders.forget(base, len);
        }
    }
    if view.is_err() {
        // SAFETY: splits the placeholder around the range (failing
        // harmlessly when the range is the whole placeholder or lies over
        // several); acts only on placeholders.
        let split = larp_gpu::mapping_call_of(
            larp_gpu::MappingCall::Split,
            || unsafe { VirtualFree(base as *mut c_void, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0 },
            |&split| split,
        );
        if split {
            physical.placeholders.split(base, len);
        }
        view = replace();
    }
    // A range of several pages may lie over several placeholders (pages
    // taken away one by one leave one each, and the split above only works
    // inside one): they are joined into one, which the view replaces.
    if view.is_err() && len > PAGE && join(physical, base, len) {
        view = replace();
    }
    // Still not: page by page, each inside the placeholder that holds it.
    if view.is_err() && len > PAGE {
        larp_gpu::title_memory_view_short(larp_gpu::ViewShort::Placeholders, len / PAGE);
        for k in 0..len / PAGE {
            let slice = Slice { index: slice.index + k, section: slice.section.clone() };
            map(physical, base + k * PAGE, PAGE, slice, fresh)?;
        }
        return Ok(());
    }
    let view = match view {
        Ok(view) => view,
        Err(error) => {
            tracing::warn!(
                address = format_args!("{base:#x}"),
                len,
                error = %std::io::Error::from_raw_os_error(error as i32),
                "physical pages: mapping failed"
            );
            return Err(error);
        }
    };
    // A view now: no placeholder there.
    physical.placeholders.forget(base, len);
    if let Err(error) = commit(base, len, &slice) {
        // SAFETY: the view just mapped, back to a placeholder.
        if unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) } != 0 {
            physical.placeholders.one(base, len);
        }
        return Err(error);
    }
    // New contents, read-write: the GPU side's copies no longer guard it.
    let (from, to) = (fresh.0.clamp(base, base + len), fresh.1.clamp(base, base + len));
    if from < to {
        larp_gpu::title_memory_remapped(from, to - from);
    }
    // What the range shows now: what the GPU side reads in place, and the
    // addresses that show the same bytes (`larp_gpu` `titleviews`).
    larp_gpu::title_memory_view(base, len, slice.section.0 as usize, (slice.index * PAGE) as u64);
    physical.views.insert(base, (len, slice));
    larp_gpu::title_memory_view_call(true, len / PAGE, physical.views.len());
    Ok(())
}

/// Commits the section pages a view shows, `slice` and those after it (once
/// per page, whichever view: a page committed through one view is committed
/// in the section, for all).
fn commit(base: usize, len: usize, slice: &Slice) -> Result<(), u32> {
    use std::sync::atomic::Ordering::{Acquire, Release};
    if slice.section.4 || slice.section.5 {
        return Ok(());
    }
    let pages = slice.index..slice.index + len.div_ceil(PAGE);
    let committed = &slice.section.1;
    if pages.clone().all(|i| committed[i / 64].load(Acquire) >> (i % 64) & 1 != 0) {
        return Ok(());
    }
    // SAFETY: `[base, base + len)` is a view of a reserved section.
    if !unsafe { VirtualAlloc(base as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
        for i in pages {
            committed[i / 64].fetch_or(1 << (i % 64), Release);
        }
        if guest_allocation_log() {
            tracing::info!(
                allocator = "XMemMapPhysicalPages", reason = "partial_section_commit", base, len,
                "xmem guest mapping commit"
            );
        }
        return Ok(());
    }
    // SAFETY: VirtualAlloc just failed on this thread.
    let code = unsafe { GetLastError() };
    let error = std::io::Error::from_raw_os_error(code as i32);
    if code == ERROR_COMMITMENT_LIMIT {
        let mut info = PERFORMANCE_INFORMATION {
            cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
            ..Default::default()
        };
        // SAFETY: the buffer and size describe a writable PERFORMANCE_INFORMATION.
        let queried = unsafe { K32GetPerformanceInfo(&mut info, info.cb) } != 0;
        larp_loader::log_crash(&commit_limit_message(len, &error, queried.then_some(&info)));
    } else {
        tracing::warn!(len, %error, "physical pages: committing failed");
    }
    Err(code)
}

fn commit_limit_message(
    len: usize,
    error: &std::io::Error,
    info: Option<&PERFORMANCE_INFORMATION>,
) -> String {
    let mut message = format!(
        "larp: Windows commit limit reached while committing {len} bytes of physical pages: {error}.\n"
    );
    if let Some(info) = info {
        use std::fmt::Write;

        let committed = info.CommitTotal * info.PageSize / MIB;
        let limit = info.CommitLimit * info.PageSize / MIB;
        let _ = writeln!(
            message,
            "System commit: {committed} MiB of {limit} MiB in use."
        );
    }
    message.push_str(
        "Close other applications or increase the Windows paging file size, then retry.\n",
    );
    message
}

/// Start and end of the bytes whose mapping `unmap(physical, base, len)`
/// and mapping `[base, base + len)` again change: the range, and the whole
/// of the views reaching out of it (`unmap` takes them away and maps what
/// stays of them again).
fn reach(physical: &Physical, base: usize, len: usize) -> (usize, usize) {
    let end = base.saturating_add(len);
    if len == 0 {
        return (base, end); // `unmap` changes nothing
    }
    let mut reach = (base, end);
    // As `unmap` finds them: the view holding `base`, the last starting
    // inside (views do not overlap).
    if let Some((&at, &(size, _))) = physical.views.range(..=base).next_back()
        && at + size > base
    {
        reach = (at, end.max(at + size));
    }
    if let Some((&at, &(size, _))) = physical.views.range(base + 1..end).next_back() {
        reach.1 = reach.1.max(at + size);
    }
    reach
}

/// Returns `[base, base + len)` to placeholders; views reaching past it
/// are mapped again outside it.
fn unmap(physical: &mut Physical, base: usize, len: usize) {
    // No bytes: no view to return. The search below would still find the
    // view holding `base` and cut it in two there, and its range of views
    // starting inside would run backwards (which `BTreeMap` panics on).
    if len == 0 {
        return;
    }
    let end = base + len;
    // Views do not overlap: the one holding `base`, then those starting
    // inside.
    let first = physical
        .views
        .range(..=base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base)
        .map(|(at, _)| *at);
    let hit: Vec<usize> = first
        .into_iter()
        .chain(physical.views.range(base + 1..end).map(|(at, _)| *at))
        .collect();
    for at in hit {
        let Some((size, slice)) = physical.views.remove(&at) else {
            continue;
        };
        // The part that goes shows nothing from here on; the rest is mapped
        // again below at the same addresses and shows what it showed: the
        // GPU side gives up its guards there (the new views are read-write)
        // and is told nothing else, so that no page the title still uses
        // reads as gone for a moment (a placed texture looked at again).
        let (gone, gone_end) = (at.max(base), (at + size).min(end));
        larp_gpu::title_memory_remapped(gone, gone_end - gone);
        if at < gone {
            larp_gpu::title_memory_view_again(at, gone - at);
        }
        if gone_end < at + size {
            larp_gpu::title_memory_view_again(gone_end, at + size - gone_end);
        }
        // SAFETY: a view we mapped; it becomes a placeholder again.
        let unmapped = larp_gpu::mapping_call(true, || unsafe {
            UnmapViewOfFile2(
                GetCurrentProcess(),
                MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: at as *mut c_void,
                },
                MEM_PRESERVE_PLACEHOLDER,
            )
        });
        // A placeholder of exactly the view's range (what is mapped again
        // of it below splits it).
        if unmapped != 0 {
            physical.placeholders.one(at, size);
        }
        larp_gpu::title_memory_view_call(false, size / PAGE, physical.views.len());
        let again = base.saturating_sub(at) + (at + size).saturating_sub(end);
        if again > 0 {
            larp_gpu::title_memory_view_cut(again / PAGE);
        }
        if at < base {
            let _ = map(physical, at, base - at, slice.clone(), (at, at));
        }
        if at + size > end {
            let index = slice.index + (end - at) / PAGE;
            let _ = map(physical, end, at + size - end, Slice { index, ..slice }, (end, end));
        }
    }
}

/// The oldest layout we know; newer titles pass other flag values (Minecraft
/// 0x20000001) and read the same leading fields.
#[repr(C)]
#[derive(Debug, Default)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

/// The title's budget and our process's commit as what it uses. No tools
/// memory: a retail console.
// shortcut: all fields are filled whatever the flags ask for, and use is
// not split by bandwidth class (GPU-optimal use reads 0); track
// allocations per class if a title budgets from that field.
pub extern "system" fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    let (gpu_optimal, standard) = larp_gpu::console::current().title_memory();
    let stats = WorkingSet {
        title_limit: gpu_optimal + standard - TRANSFERRED.load(Ordering::Relaxed),
        title_used: counters.PagefileUsage,
        gpu_optimal_limit: gpu_optimal,
        ..Default::default()
    };
    // What the title is told, logged at the first asking and at every
    // 1,024th: "used" is all the process has committed, the layer's own
    // memory and the card's included (27 GB in one run's gameplay against a
    // limit of 13.5 GB). A title that budgets its streaming from these two
    // figures believes it is far over its limit.
    // shortcut: the figure is not yet the title's own memory alone (its
    // heaps and the pages it mapped); count those if this line shows the
    // title asking.
    static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let asked = ASKED.fetch_add(1, Ordering::Relaxed);
    if asked.is_multiple_of(1024) {
        tracing::debug!(
            asked = asked + 1,
            which = _which,
            limit_mb = stats.title_limit >> 20,
            used_mb = stats.title_used >> 20,
            "title memory: the title asked how much it uses"
        );
    }
    // SAFETY: checked non-null; the title passes room for the structure.
    unsafe { out.write(stats) };
    1
}

/// Hands title memory (standard, in 2 MiB pages) to the system. The other
/// transfers involve tools memory, which a retail console has none of.
pub extern "system" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::debug!(kind, size, "XMemTransferMemory: called");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = larp_gpu::console::current().title_memory().1;
    let moved = kind == TITLE_TO_SYSTEM
        && TRANSFERRED
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                t.checked_add(size).filter(|&t| t <= standard)
            })
            .is_ok();
    moved.into()
}

pub(crate) fn module() -> HleModule {
    larp_gpu::regions::mapped_pages_from(mapped_pages);
    larp_gpu::regions::section_sharing_from(section_sharing);
    larp_gpu::regions::census_extra_from(log_section_rows);
    crate::modules::lifecycle::log_at_exit(log_census_at_exit);
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll"],
        exports: vec![
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}


#[cfg(test)]
mod guest_page_tests {
    use super::*;

    #[test]
    fn guest_large_pages_live_probe_and_release() {
        let size = DEFAULT_LARGE_PAGE_BYTES;
        let block = XMemAllocDefault(size, 0);
        assert!(!block.is_null());
        // SAFETY: the allocation holds the entire requested payload.
        unsafe {
            let user = block.cast::<u8>();
            user.add(size - 1).write(0xa5);
            assert_eq!(user.add(size - 1).read(), 0xa5);
        }
        let large = large_pages::overlaps_guest_slab(block as usize, block as usize + size);
        println!("guest slab: {}", if large { "2 MiB pages" } else { "standard fallback" });
        if large {
            assert!((block as usize).is_multiple_of(DEFAULT_LARGE_PAGE_BYTES));
        }
        XMemFreeDefault(block, 0);
        assert!(!large_pages::overlaps_guest_slab(block as usize, block as usize + size));
        if std::env::var("LARP_GUEST_LARGE_PAGES").as_deref() == Ok("0") {
            assert!(!large);
        }
    }

    #[test]
    fn guest_slabs_below_minimum_or_above_maximum_alignment_keep_the_ordinary_allocator() {
        for (size, attributes) in [
            (DEFAULT_LARGE_PAGE_BYTES - 1, 0),
            (DEFAULT_LARGE_PAGE_BYTES, 22 << ALIGNMENT_SHIFT),
        ] {
            let layout = layout(size, attributes).unwrap();
            let ptr = alloc_guest_block(size, layout, |_| panic!("unexpected slab attempt"));
            assert!(!ptr.is_null());
            assert!((ptr as usize).is_multiple_of(layout.align()));
            assert!(!large_pages::overlaps_guest_slab(ptr as usize, ptr as usize + size));
            XMemFreeDefault(ptr, attributes);
        }
    }

    #[test]
    fn guest_slab_uses_exact_base_and_whole_release() {
        let size = DEFAULT_LARGE_PAGE_BYTES;
        let ptr = alloc_guest_block(size, layout(size, 0).unwrap(), |bytes| {
            let mut requirements = MEM_ADDRESS_REQUIREMENTS { Alignment: size, ..Default::default() };
            let mut parameter = MEM_EXTENDED_PARAMETER::default();
            parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
            parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
            let base = unsafe {
                VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), bytes,
                    MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, &mut parameter, 1)
            };
            Ok((std::ptr::NonNull::new(base.cast()).expect("aligned test reservation"), bytes))
        });
        let base = ptr as usize;
        assert!(large_pages::overlaps_guest_slab(base + 4096, base + 8192));
        assert!(!large_pages::overlaps_guest_slab(base - 4096, base));
        assert!(!large_pages::overlaps_guest_slab(base + size, base + size + 4096));
        // A lookup by interior address must leave the allocation intact.
        assert!(!unsafe { large_pages::release_guest_slab(base + 4096) });
        XMemFreeDefault(ptr, 0);
        assert!(!large_pages::overlaps_guest_slab(base, base + size));
        let mut info = MEMORY_BASIC_INFORMATION::default();
        assert_ne!(unsafe {
            VirtualQueryEx(GetCurrentProcess(), ptr, &mut info, size_of::<MEMORY_BASIC_INFORMATION>())
        }, 0);
        assert_eq!(info.State, windows_sys::Win32::System::Memory::MEM_FREE);
    }

    #[test]
    fn guest_large_pages_fall_back_to_the_regular_allocator() {
        let size = DEFAULT_LARGE_PAGE_BYTES;
        let layout = layout(size, 0).unwrap();
        let block = alloc_guest_block(size, layout, |bytes| {
            assert_eq!(bytes, size);
            Err(GuestPageFallback::AllocationFailed(windows_sys::Win32::Foundation::ERROR_NO_SYSTEM_RESOURCES))
        });
        assert!(!block.is_null());
        assert!((block as usize).is_multiple_of(layout.align()));
        // SAFETY: the block owns size bytes and the header directly before it.
        unsafe {
            let user = block.cast::<u8>();
            assert_eq!(user.sub(HEADER).cast::<[usize; 2]>().read(), [layout.size(), layout.align() | SYSTEM_HEAP]);
            user.write(0xa5);
            user.add(size - 1).write(0x5a);
            assert_eq!(user.read(), 0xa5);
            assert_eq!(user.add(size - 1).read(), 0x5a);
        }
        XMemFreeDefault(block, 0);
    }

    #[test]
    fn unprivileged_guest_blocks_stay_in_the_global_allocator() {
        let size = DEFAULT_LARGE_PAGE_BYTES;
        let layout = layout(size, 0).unwrap();
        let block = alloc_guest_block(size, layout, |_| {
            Err(GuestPageFallback::PrivilegeUnavailable(large_pages::ERROR_NOT_ALL_ASSIGNED_CODE))
        });
        assert!(!block.is_null());
        unsafe {
            let user = block.cast::<u8>();
            assert_eq!(user.sub(HEADER).cast::<[usize; 2]>().read(), [layout.size(), layout.align()]);
            user.add(size - 1).write(0x3c);
            assert_eq!(user.add(size - 1).read(), 0x3c);
        }
        XMemFreeDefault(block, 0);
        assert!(!wants_pageable_fallback(GuestPageFallback::Disabled));
        assert!(!wants_pageable_fallback(GuestPageFallback::PrivilegeUnavailable(0)));
        assert!(wants_pageable_fallback(GuestPageFallback::CapacityLimit));
        assert!(wants_pageable_fallback(GuestPageFallback::AllocationFailed(1450)));
    }

    #[test]
    fn allocate_with_cushion_skips_pinned_non32_and_non_oom_errors() {
        let cushion = Mutex::new(Some(0x1000usize));
        // Pinned base never touches the cushion.
        let err = allocate_with_cushion(&cushion, 0x2000 as *mut c_void, ADDRESS_32BIT, || {
            Err(ERROR_NOT_ENOUGH_MEMORY)
        });
        assert_eq!(err, Err(ERROR_NOT_ENOUGH_MEMORY));
        assert_eq!(*cushion.lock().unwrap(), Some(0x1000));

        // Non-32-bit allocation never touches the cushion.
        let err = allocate_with_cushion(&cushion, std::ptr::null_mut(), 0, || {
            Err(ERROR_OUTOFMEMORY)
        });
        assert_eq!(err, Err(ERROR_OUTOFMEMORY));
        assert_eq!(*cushion.lock().unwrap(), Some(0x1000));

        // Non-OOM error on 32-bit allocation leaves the cushion intact.
        let err = allocate_with_cushion(&cushion, std::ptr::null_mut(), ADDRESS_32BIT, || Err(87));
        assert_eq!(err, Err(87));
        assert_eq!(*cushion.lock().unwrap(), Some(0x1000));

        // Real reserved cushion is released and retried on ERROR_NOT_ENOUGH_MEMORY.
        // SAFETY: private 64 KiB MEM_RESERVE for testing release + retry.
        let reserved = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!reserved.is_null());
        let real_cushion = Mutex::new(Some(reserved as usize));
        let mut attempts = 0usize;
        let ok = allocate_with_cushion(&real_cushion, std::ptr::null_mut(), ADDRESS_32BIT, || {
            attempts += 1;
            if attempts == 1 {
                Err(ERROR_NOT_ENOUGH_MEMORY)
            } else {
                Ok(0x4000 as *mut c_void)
            }
        });
        assert_eq!(ok, Ok(0x4000 as *mut c_void));
        assert_eq!(attempts, 2);
        assert_eq!(*real_cushion.lock().unwrap(), None);
    }

    #[test]
    fn placeholders_track_known_starts_and_ends_and_map_lifted_restores_neighbours() {
        let mut ph = Placeholders::default();
        ph.one(0x10_0000, 2 * PAGE);
        assert!(ph.starts(0x10_0000));
        assert!(ph.ends(0x10_0000 + 2 * PAGE));
        assert!(!ph.starts(0x10_0000 + PAGE));
        assert!(!ph.ends(0x10_0000 + PAGE));

        // Build a synthetic Physical and Section to verify map_lifted restores lifted
        // left/right neighbours without remapping the failed `fresh` range.
        // SAFETY: anonymous reserved section handle for clean Drop in unit test.
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                PAGE as u32,
                std::ptr::null(),
            )
        };
        assert!(!handle.is_null());
        let section = Arc::new(Section(handle, Box::new([]), PAGE, Mutex::new(Places::default()), false, true));
        let mut phys = Physical::default();
        let base = 0x20_0000;
        let fresh = (base + 2 * PAGE, base + 3 * PAGE);
        let len = 5 * PAGE; // left: 2 pages, fresh: 1 page, right: 2 pages
        let mut calls = Vec::new();
        let res = map_lifted(
            &mut phys,
            base,
            len,
            Slice { section: section.clone(), index: 10 },
            fresh,
            |p, at, size, sl, fr| {
                calls.push((at, size, sl.index, fr));
                if calls.len() == 1 {
                    // Simulate partial page fallback that restored the first left page
                    // before failing with ERROR_COMMITMENT_LIMIT.
                    p.views.insert(base, (PAGE, Slice { section: sl.section.clone(), index: 10 }));
                    Err(ERROR_COMMITMENT_LIMIT)
                } else {
                    p.views.insert(at, (size, sl));
                    Ok(())
                }
            },
        );
        assert_eq!(res, Err(ERROR_COMMITMENT_LIMIT));
        // Only the remaining unmapped neighbour holes outside `fresh` are restored.
        assert_eq!(
            calls,
            vec![
                (base, len, 10, fresh),
                (base + PAGE, PAGE, 11, (base + PAGE, base + PAGE)),
                (base + 3 * PAGE, 2 * PAGE, 13, (base + 3 * PAGE, base + 3 * PAGE)),
            ]
        );
        assert!(phys.views.contains_key(&base));
        assert!(phys.views.contains_key(&(base + PAGE)));
        assert!(!phys.views.contains_key(&(base + 2 * PAGE)));
        assert!(phys.views.contains_key(&(base + 3 * PAGE)));
    }
}

#[cfg(test)]
mod physical_page_tests {
    use super::*;

    fn test_section() -> Arc<Section> {
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                PAGE as u32,
                std::ptr::null(),
            )
        };
        assert!(!handle.is_null());
        Arc::new(Section(handle, Box::new([]), PAGE, Mutex::new(Places::default()), false, true))
    }

    #[test]
    fn section_rows_split_each_sections_single_and_aliased_pages_and_list_unmapped_ones() {
        let (a, b) = (test_section(), test_section());
        let mut table = Physical::default();
        table.pages.insert(1, Page { section: a.clone(), place: None });
        table.pages.insert(2, Page { section: b.clone(), place: None });
        table.views.insert(8 * PAGE, (4 * PAGE, Slice { section: a.clone(), index: 0 }));
        table.views.insert(2 * PAGE, (2 * PAGE, Slice { section: a.clone(), index: 2 }));
        let rows = section_rows(&table);
        assert_eq!(rows.len(), 2);
        let mapped = rows.iter().find(|r| r.views > 0).expect("mapped section");
        assert_eq!(
            *mapped,
            SectionRow { size: PAGE, whole: false, pool: true, views: 2, mapped: 6 * PAGE, single: 2 * PAGE, aliased: 2 * PAGE, first_at: Some(2 * PAGE) }
        );
        let unmapped = rows.iter().find(|r| r.views == 0).expect("unmapped section");
        assert_eq!(*unmapped, SectionRow { size: PAGE, pool: true, ..SectionRow::default() });
        assert!(section_rows(&Physical::default()).is_empty());
    }

    #[test]
    fn empty_clears_exclude_adjacent_views_but_never_skip_an_intersection() {
        let section = test_section();
        let mut table = Physical::default();
        let slice = || Slice { section: section.clone(), index: 0 };
        table.views.insert(3 * PAGE, (3 * PAGE, slice()));
        table.views.insert(9 * PAGE, (PAGE, slice()));
        for base in 1..=12 {
            for count in 0..=10 {
                let overlaps = (base..base + count).any(|p| (3..6).contains(&p) || p == 9);
                assert_eq!(empty_clear(&table, base * PAGE, count), !overlaps, "{base} {count}");
            }
        }
        assert!(empty_clear(&table, usize::MAX, 0));
        assert!(!empty_clear(&table, PAGE, usize::MAX / PAGE + 1));
        let last = usize::MAX - (PAGE - 1);
        assert!(!empty_clear(&table, last, 1));
        assert!(!empty_clear(&table, PAGE + 1, 1));
        assert!(!empty_clear(&table, 0, 1));
        for size in [0, PAGE - 1, last] {
            table.views.insert(12 * PAGE, (size, slice()));
            assert!(!empty_clear(&table, 14 * PAGE, 1));
        }
    }

    #[test]
    fn repeated_empty_clears_and_scattered_zero_pages_succeed() {
        let at = |page: usize| (page * PAGE) as *mut c_void;
        let addresses = [at(12), at(13), at(8), at(12), at(9)];
        let zeros = [0usize; 5];
        for pages in [std::ptr::null(), zeros.as_ptr()] {
            assert_eq!(XMemMapPhysicalPages(at(12), 0, std::ptr::null()), at(12));
            assert_eq!(XMemMapPhysicalPages(at(12), 2, std::ptr::null()), at(12));
            assert_eq!(XMemMapPhysicalPagesScatter(addresses.as_ptr(), addresses.len(), pages), 1);
        }
    }

    #[test]
    fn physical_section_commit_policy() {
        for (pool, lazy_commit, reserve) in [
            (false, false, false),
            (false, true, true),
            (true, false, true),
            (true, true, true),
        ] {
            assert_eq!(reserve_section(pool, lazy_commit), reserve);
        }
    }

    #[test]
    fn physical_pages_commit_on_map_and_survive_remapping() {
        let mut pages = [0; 2];
        let mut count = pages.len();
        assert_ne!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 0);
        assert_eq!(count, pages.len());
        let section = physical().pages[&pages[0]].section.clone();
        assert!(!section.5);
        if reserve_section(false, lazy_commit_on()) {
            assert!(!section.4);
        }
        let initial_bits = section.1[0].load(Ordering::Acquire);
        assert_eq!(initial_bits, if section.4 { u64::MAX } else { 0 });

        // SAFETY: reserve a new one-page placeholder for a physical view.
        let at = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            )
        };
        assert!(!at.is_null());
        assert_eq!(XMemMapPhysicalPages(at, 1, pages.as_ptr()), at);
        assert_eq!(section.1[0].load(Ordering::Acquire), initial_bits | 1);
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // Check the mapping is accessible before the first read or write.
        // SAFETY: the query writes into the sized info structure.
        assert_ne!(unsafe {
            VirtualQueryEx(GetCurrentProcess(), at, &mut info, size_of::<MEMORY_BASIC_INFORMATION>())
        }, 0);
        assert_eq!(info.State, MEM_COMMIT);
        // SAFETY: the view is committed read-write for a full page.
        unsafe { at.cast::<u32>().write(0x1234_abcd) };
        assert_eq!(XMemMapPhysicalPages(at, 1, std::ptr::null()), at);
        assert_eq!(XMemMapPhysicalPages(at, 1, pages.as_ptr()), at);
        // SAFETY: the mapped view of the same section page is committed.
        assert_eq!(unsafe { at.cast::<u32>().read() }, 0x1234_abcd);
        assert_eq!(XMemMapPhysicalPages(at, 1, std::ptr::null()), at);
        physical().placeholders.forget(at as usize, PAGE);
        // SAFETY: unmapping restored the placeholder; release it.
        assert_ne!(unsafe { VirtualFree(at, 0, MEM_RELEASE) }, 0);
        assert_ne!(XMemFreePhysicalPages(count, pages.as_ptr()), 0);
    }
    #[test]
    fn placeholder_reservations_prune_overlaps_and_remove_on_release() {
        let mut phys = Physical::default();
        phys.insert_reservation(0x10_0000, 4 * PAGE);
        assert_eq!(phys.wanted(0x10_0000 + 2 * PAGE), Some(2));
        // A new reservation overlapping the previous range prunes the stale entry.
        phys.insert_reservation(0x10_0000 + PAGE, 4 * PAGE);
        assert_eq!(phys.reservations.len(), 1);
        assert_eq!(phys.wanted(0x10_0000), None);
        assert_eq!(phys.wanted(0x10_0000 + 2 * PAGE), Some(1));
        phys.remove_reservation(0x10_0000 + PAGE);
        assert!(phys.reservations.is_empty());
        assert_eq!(phys.wanted(0x10_0000 + 2 * PAGE), None);
    }
}

#[cfg(test)]
mod reserve_policy_tests {
    use super::*;
    use windows_sys::Win32::System::Memory::GetWriteWatch;

    const CPU_ONLY: u64 = 1;
    const ON: ReservePolicy = ReservePolicy { align_2m: true, scoped: ScopedWatch::On, lp_arenas: &[] };
    const OFF: ReservePolicy = ReservePolicy { align_2m: true, scoped: ScopedWatch::Off, lp_arenas: &[] };

    fn write_watched(at: *mut c_void, len: usize) -> bool {
        let mut pages = [std::ptr::null_mut::<c_void>(); 1];
        let (mut count, mut granularity) = (pages.len(), 0u32);
        unsafe { GetWriteWatch(0, at, len, pages.as_mut_ptr(), &mut count, &mut granularity) == 0 }
    }

    fn release(at: *mut c_void) {
        assert!(!at.is_null());
        assert_ne!(unsafe { VirtualFree(at, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn reserve_switches_default_to_aligned_and_unscoped() {
        assert_eq!(parse_scoped_watch(None), ScopedWatch::Off);
        for (word, mode) in [("0", ScopedWatch::Off), ("off", ScopedWatch::Off), ("x", ScopedWatch::Off),
            (" AUTO ", ScopedWatch::Auto), ("1", ScopedWatch::On), ("on", ScopedWatch::On), ("yes", ScopedWatch::On)] {
            assert_eq!(parse_scoped_watch(Some(word)), mode, "{word:?}");
        }
        assert!(parse_align_2m(None));
        assert!(parse_align_2m(Some("1")));
        for word in ["0", "off", " FALSE ", "no"] {
            assert!(!parse_align_2m(Some(word)), "{word:?}");
        }
    }

    #[test]
    fn scoped_watch_candidates_are_big_cpu_only_commits_we_place() {
        let commit = MEM_RESERVE | MEM_COMMIT;
        let big = 4 * MIB;
        assert!(scoped_watch_candidate(true, false, false, commit, CPU_ONLY, PAGE_READWRITE, big));
        assert!(scoped_watch_candidate(true, false, false, commit, 0, PAGE_READWRITE, DEFAULT_LARGE_PAGE_BYTES));
        assert!(!scoped_watch_candidate(false, false, false, commit, CPU_ONLY, PAGE_READWRITE, big));
        assert!(!scoped_watch_candidate(true, true, false, commit, CPU_ONLY, PAGE_READWRITE, big));
        assert!(!scoped_watch_candidate(true, false, true, commit, CPU_ONLY, PAGE_READWRITE, big));
        assert!(!scoped_watch_candidate(true, false, false, MEM_RESERVE, CPU_ONLY, PAGE_READWRITE, big));
        assert!(!scoped_watch_candidate(true, false, false, commit, CPU_ONLY, PAGE_READWRITE, DEFAULT_LARGE_PAGE_BYTES - 1));
        assert!(!scoped_watch_candidate(true, false, false, commit, GRAPHICS, PAGE_READWRITE, big));
        assert!(!scoped_watch_candidate(true, false, false, commit, 2, PAGE_READWRITE, big));
        assert!(!scoped_watch_candidate(true, false, false, commit, CPU_ONLY, PAGE_READWRITE | 0x1000, big));
        assert!(!scoped_watch_candidate(true, false, false, commit, CPU_ONLY | ADDRESS_32BIT, PAGE_READWRITE, big));
    }

    #[test]
    fn host_placed_reservations_of_2mib_or_more_are_2mib_aligned_outside_32bit_memory() {
        for (size, kind) in [(DEFAULT_LARGE_PAGE_BYTES, MEM_RESERVE), (3 * MIB, MEM_RESERVE | MEM_COMMIT), (64 * MIB, MEM_RESERVE)] {
            let at = virtual_alloc(std::ptr::null_mut(), size, kind, 0, PAGE_READWRITE, ON);
            assert!(!at.is_null(), "{size:#x}");
            assert!((at as usize).is_multiple_of(DEFAULT_LARGE_PAGE_BYTES), "{at:p}");
            assert!(at as usize >= 1 << 32);
            release(at);
        }
        let low = virtual_alloc(std::ptr::null_mut(), 4 * MIB, MEM_RESERVE | MEM_COMMIT, GRAPHICS | ADDRESS_32BIT, PAGE_READWRITE, ON);
        assert!(!low.is_null());
        assert!((low as usize) < u32::MAX as usize);
        release(low);
    }

    #[test]
    fn scoped_watch_drops_the_watch_of_a_cpu_only_commit() {
        let size = 4 * MIB;
        let at = virtual_alloc(std::ptr::null_mut(), size, MEM_RESERVE | MEM_COMMIT, CPU_ONLY, PAGE_READWRITE, ON);
        assert!(!at.is_null());
        assert!(!write_watched(at, size));
        assert!((at as usize).is_multiple_of(DEFAULT_LARGE_PAGE_BYTES));
        assert_eq!(larp_gpu::regions::census_misses_at(at as usize), Some(0));
        unsafe { at.cast::<u8>().add(size - 1).write(0x5a) };
        if large_pages::overlaps_guest_slab(at as usize, at as usize + size) {
            assert_eq!(large_pages::verify_large_page_va(at.cast(), size).small_slots, 0);
        }
        release(at);
        let kept = virtual_alloc(std::ptr::null_mut(), size, MEM_RESERVE | MEM_COMMIT, CPU_ONLY, PAGE_READWRITE, OFF);
        assert!(write_watched(kept, size));
        release(kept);
    }

    #[test]
    fn scoped_watch_keeps_the_watch_of_gpu_and_32bit_reservations() {
        let size = 4 * MIB;
        for (flags, protect) in [(GRAPHICS, PAGE_READWRITE), (2, PAGE_READWRITE), (CPU_ONLY, PAGE_READWRITE | 0x1000),
            (CPU_ONLY, PAGE_READWRITE | 0x800), (CPU_ONLY | ADDRESS_32BIT, PAGE_READWRITE)] {
            let at = virtual_alloc(std::ptr::null_mut(), size, MEM_RESERVE | MEM_COMMIT, flags, protect, ON);
            assert!(!at.is_null(), "{flags:#x} {protect:#x}");
            assert!(write_watched(at, size), "{flags:#x} {protect:#x}");
            assert!(!large_pages::overlaps_guest_slab(at as usize, at as usize + size));
            release(at);
        }
    }

    #[test]
    fn lp_eligible_reservations_are_whole_2mib_read_write_commits_we_place() {
        let commit = MEM_RESERVE | MEM_COMMIT;
        let big = 4 * MIB;
        assert!(lp_eligible(true, false, false, commit, GRAPHICS, PAGE_READWRITE, big));
        assert!(lp_eligible(true, false, false, commit, CPU_ONLY, PAGE_READWRITE, DEFAULT_LARGE_PAGE_BYTES));
        assert!(!lp_eligible(false, false, false, commit, GRAPHICS, PAGE_READWRITE, big));
        assert!(!lp_eligible(true, true, false, commit, GRAPHICS, PAGE_READWRITE, big));
        assert!(!lp_eligible(true, false, true, commit, GRAPHICS, PAGE_READWRITE, big));
        assert!(!lp_eligible(true, false, false, MEM_RESERVE, GRAPHICS, PAGE_READWRITE, big));
        assert!(!lp_eligible(true, false, false, commit, GRAPHICS | ADDRESS_32BIT, PAGE_READWRITE, big));
        assert!(!lp_eligible(true, false, false, commit, GRAPHICS, PAGE_READWRITE | 0x100, big));
        assert!(!lp_eligible(true, false, false, commit, GRAPHICS, 0x2, big));
        assert!(!lp_eligible(true, false, false, commit, GRAPHICS, PAGE_READWRITE, 3 * MIB));
        assert!(!lp_eligible(true, false, false, commit, GRAPHICS, PAGE_READWRITE, DEFAULT_LARGE_PAGE_BYTES - 4096));
    }

    #[test]
    fn lp_selection_needs_an_eligible_reservation_with_a_listed_signature() {
        static LISTED: [larp_gpu::regions::LpSignature; 1] =
            [larp_gpu::regions::LpSignature { len: 4 << 20, flags: GRAPHICS, protect: 0x2000_0004 }];
        let policy = ReservePolicy { lp_arenas: &LISTED, ..OFF };
        assert!(lp_selected(policy, true, 4 * MIB, GRAPHICS, 0x2000_0004));
        assert!(!lp_selected(policy, false, 4 * MIB, GRAPHICS, 0x2000_0004));
        assert!(!lp_selected(policy, true, 6 * MIB, GRAPHICS, 0x2000_0004));
        assert!(!lp_selected(policy, true, 4 * MIB, CPU_ONLY, 0x2000_0004));
        assert!(!lp_selected(policy, true, 4 * MIB, GRAPHICS, PAGE_READWRITE));
        assert!(!lp_selected(OFF, true, 4 * MIB, GRAPHICS, 0x2000_0004));
    }

    fn census_row(at: *mut c_void) -> larp_gpu::regions::ReservationRow {
        larp_gpu::regions::census_rows().into_iter().find(|r| r.base == at as usize).expect("census row")
    }

    #[test]
    fn a_selected_signature_gets_a_whole_large_page_arena_or_keeps_its_watch() {
        static LISTED: [larp_gpu::regions::LpSignature; 2] = [
            larp_gpu::regions::LpSignature { len: 4 << 20, flags: GRAPHICS, protect: 0x2000_0004 },
            larp_gpu::regions::LpSignature { len: 3 << 20, flags: GRAPHICS, protect: 0x2000_0004 },
        ];
        let policy = ReservePolicy { lp_arenas: &LISTED, ..OFF };
        let size = 4 * MIB;
        let at = virtual_alloc(std::ptr::null_mut(), size, MEM_RESERVE | MEM_COMMIT, GRAPHICS, 0x2000_0004, policy);
        assert!(!at.is_null());
        let row = census_row(at);
        assert_eq!(row.signature(), LISTED[0]);
        assert_eq!((row.class, row.upfront, row.lp_eligible), (larp_gpu::regions::ReservationClass::GraphicsFlag, size, true));
        let arena = large_pages::overlaps_guest_slab(at as usize, at as usize + size);
        assert_eq!((row.large_pages, row.write_watch, row.dropped_watch), (arena, !arena, arena));
        assert_eq!(write_watched(at, size), !arena);
        unsafe { at.cast::<u8>().add(size - 1).write(0x5a) };
        if arena {
            assert_eq!(large_pages::verify_large_page_va(at.cast(), size).small_slots, 0);
        }
        release(at);

        let odd = virtual_alloc(std::ptr::null_mut(), 3 * MIB, MEM_RESERVE | MEM_COMMIT, GRAPHICS, 0x2000_0004, policy);
        assert!(write_watched(odd, 3 * MIB));
        assert!(!large_pages::overlaps_guest_slab(odd as usize, odd as usize + 3 * MIB));
        assert!(!census_row(odd).lp_eligible);
        release(odd);

        let unlisted = virtual_alloc(std::ptr::null_mut(), size, MEM_RESERVE | MEM_COMMIT, GRAPHICS, PAGE_READWRITE, policy);
        assert!(write_watched(unlisted, size));
        assert!(!large_pages::overlaps_guest_slab(unlisted as usize, unlisted as usize + size));
        let row = census_row(unlisted);
        assert!(row.lp_eligible && row.write_watch && !row.large_pages);
        release(unlisted);
    }

    #[test]
    fn reserve_only_reservations_are_never_lp_eligible_and_keep_their_watch() {
        static LISTED: [larp_gpu::regions::LpSignature; 1] = [larp_gpu::regions::LpSignature { len: 4 << 20, flags: GRAPHICS, protect: 0x4 }];
        let policy = ReservePolicy { lp_arenas: &LISTED, ..OFF };
        let at = virtual_alloc(std::ptr::null_mut(), 4 * MIB, MEM_RESERVE, GRAPHICS, PAGE_READWRITE, policy);
        assert!(!at.is_null());
        let row = census_row(at);
        assert!(!row.lp_eligible && row.write_watch && !row.large_pages);
        assert_eq!((row.upfront, row.committed), (0, 0));
        release(at);
    }

    #[test]
    fn section_sharing_splits_pages_shown_once_from_pages_shown_at_several_addresses() {
        let page = PAGE as u64;
        assert_eq!(sharing_of(std::iter::empty()), (0, 0));
        assert_eq!(sharing_of([(1, 0, 4)].into_iter()), (4 * page, 0));
        assert_eq!(sharing_of([(1, 0, 4), (1, 2, 4), (2, 0, 1)].into_iter()), (5 * page, 2 * page));
    }
}
