//! Standalone PC implementations for lightweight OS/query/memory primitives when no external
//! runtime backend is registered via `nvi_hal_register_backend`.

use core::ffi::c_void;
use core::ptr;

#[cfg(windows)]
use std::{collections::BTreeSet, sync::Mutex};

use crate::abi::{
    WinBool, XMEM_DEFAULT_GPU_OPTIMAL_BYTES, XMEM_DEFAULT_TITLE_LIMIT_BYTES,
    XMemWorkingSetStatistics, XSYSTEM_DEVICE_TYPE_XBOX_SCARLETT_ANACONDA, XSystemAnalyticsInfo,
    XSystemVersion,
};

#[cfg(windows)]
const MEM_COMMIT: u32 = 0x0000_1000;
#[cfg(windows)]
const MEM_RESERVE: u32 = 0x0000_2000;
#[cfg(windows)]
const MEM_RESET: u32 = 0x0008_0000;
#[cfg(windows)]
const MEM_TOP_DOWN: u32 = 0x0010_0000;
#[cfg(windows)]
const MEM_RELEASE: u32 = 0x0000_8000;
#[cfg(windows)]
const WIN32_ALLOC_MASK: u32 = MEM_COMMIT | MEM_RESERVE | MEM_RESET | MEM_TOP_DOWN;

#[cfg(windows)]
const PAGE_READWRITE: u32 = 0x04;
#[cfg(windows)]
const WIN32_PROTECT_MASK: u32 = 0x01 | 0x02 | 0x04 | 0x08 | 0x10 | 0x20 | 0x40 | 0x80;

#[cfg(windows)]
static XMEM_ALLOCATIONS: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());

#[cfg(windows)]
unsafe extern "system" {
    fn VirtualAlloc(
        lp_address: *mut c_void,
        dw_size: usize,
        fl_allocation_type: u32,
        fl_protect: u32,
    ) -> *mut c_void;
    fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> WinBool;
}

#[cfg(not(windows))]
mod host_alloc {
    use core::ffi::c_void;
    use std::alloc::{Layout, alloc_zeroed, dealloc};
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    fn table() -> &'static Mutex<HashMap<usize, Layout>> {
        static TABLE: OnceLock<Mutex<HashMap<usize, Layout>>> = OnceLock::new();
        TABLE.get_or_init(|| Mutex::new(HashMap::new()))
    }

    pub fn alloc_pages(size: usize) -> *mut c_void {
        let Some(len) = size.max(1).checked_next_multiple_of(4096) else {
            return core::ptr::null_mut();
        };
        let Ok(layout) = Layout::from_size_align(len, 4096) else {
            return core::ptr::null_mut();
        };
        // SAFETY: `layout` has non-zero size and power-of-two alignment.
        let ptr = unsafe { alloc_zeroed(layout) };
        if !ptr.is_null() {
            table().lock().unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(ptr as usize, layout);
        }
        ptr.cast()
    }

    pub fn free_pages(ptr: *mut c_void) -> bool {
        if ptr.is_null() {
            return false;
        }
        let layout = table().lock().unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(ptr as usize));
        if let Some(layout) = layout {
            // SAFETY: `ptr` was allocated by `alloc_pages` with `layout`.
            unsafe { dealloc(ptr.cast(), layout) };
        }
        layout.is_some()
    }
}

fn copy_cstr_fixed(src: &[u8]) -> [u8; 64] {
    let mut out = [0u8; 64];
    let n = src.len().min(63);
    out[..n].copy_from_slice(&src[..n]);
    out
}

pub fn xsystem_get_device_type() -> u32 {
    XSYSTEM_DEVICE_TYPE_XBOX_SCARLETT_ANACONDA
}

/// # Safety
/// If non-null, `out` must point to writable storage for `XSystemAnalyticsInfo`.
pub unsafe fn xsystem_get_analytics_info(
    out: *mut XSystemAnalyticsInfo,
) -> *mut XSystemAnalyticsInfo {
    if out.is_null() {
        return ptr::null_mut();
    }
    let os = XSystemVersion {
        major: 10,
        minor: 0,
        build: 26100,
        revision: 0,
    };
    let info = XSystemAnalyticsInfo {
        os,
        hosting_os: os,
        family: copy_cstr_fixed(b"Xbox"),
        form: copy_cstr_fixed(b"Xbox Series X"),
    };
    // SAFETY: Caller passes writable storage for `XSystemAnalyticsInfo`.
    unsafe { out.write(info) };
    out
}

/// # Safety
/// Caller must ensure `base` (if non-null) is a valid virtual address hint for `VirtualAlloc`.
pub unsafe fn xmem_virtual_alloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    _flags: u64,
    protect: u32,
) -> *mut c_void {
    if size == 0 {
        return ptr::null_mut();
    }
    #[cfg(windows)]
    {
        let alloc_type = match kind & WIN32_ALLOC_MASK {
            0 => MEM_COMMIT | MEM_RESERVE,
            v => v,
        };
        let win_protect = match protect & WIN32_PROTECT_MASK {
            0 => PAGE_READWRITE,
            p => p,
        };
        // SAFETY: Delegates directly to kernel32 `VirtualAlloc` with sanitized Win32 flags.
        unsafe { VirtualAlloc(base, size, alloc_type, win_protect) }
    }
    #[cfg(not(windows))]
    {
        let _ = (base, kind, protect);
        host_alloc::alloc_pages(size)
    }
}

pub fn xmem_alloc(size: usize, _attributes: u64) -> *mut c_void {
    let alloc_size = size.max(1);
    #[cfg(windows)]
    {
        let address = unsafe {
            VirtualAlloc(
                ptr::null_mut(),
                alloc_size,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        };
        if !address.is_null() {
            XMEM_ALLOCATIONS.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(address as usize);
        }
        address
    }
    #[cfg(not(windows))]
    {
        host_alloc::alloc_pages(alloc_size)
    }
}

/// Claim and free a fallback allocation even after the runtime registers its own allocator.
/// # Safety
/// If non-null, `address` must be a live allocation accepted by the XMem ABI.
pub(crate) unsafe fn try_free_xmem_allocation(address: *mut c_void) -> bool {
    #[cfg(windows)]
    {
        let owned = XMEM_ALLOCATIONS.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(address as usize));
        if owned {
            let _ = unsafe { VirtualFree(address, 0, MEM_RELEASE) };
        }
        owned
    }
    #[cfg(not(windows))]
    {
        host_alloc::free_pages(address)
    }
}

/// # Safety
/// If non-null, `address` must have been returned by `xmem_alloc` or `xmem_virtual_alloc`.
pub unsafe fn xmem_free(address: *mut c_void, _attributes: u64) {
    if address.is_null() {
        return;
    }
    #[cfg(windows)]
    {
        if !unsafe { try_free_xmem_allocation(address) } {
            // Untracked XMemVirtualAlloc calls retain the original VirtualFree fallback.
            let _ = unsafe { VirtualFree(address, 0, MEM_RELEASE) };
        }
    }
    #[cfg(not(windows))]
    {
        let _ = host_alloc::free_pages(address);
    }
}

pub fn xmem_is_tools_mem_available() -> WinBool {
    0
}

/// # Safety
/// If non-null, `out` must point to writable storage for `XMemWorkingSetStatistics`.
pub unsafe fn xmem_get_working_set_statistics(
    _which: u32,
    out: *mut XMemWorkingSetStatistics,
) -> WinBool {
    if out.is_null() {
        return 0;
    }
    let stats = XMemWorkingSetStatistics {
        title_limit: XMEM_DEFAULT_TITLE_LIMIT_BYTES,
        title_used: 0,
        tools_limit: 0,
        tools_used: 0,
        stack_used: 0,
        physical_pages: 0,
        gpu_optimal_limit: XMEM_DEFAULT_GPU_OPTIMAL_BYTES,
        gpu_optimal_used: 0,
        tools_gpu_optimal_limit: 0,
        tools_gpu_optimal_used: 0,
        kernel_pool_used: 0,
        kernel_pool_limit: 0,
    };
    // SAFETY: Caller provides writable `XMemWorkingSetStatistics`.
    unsafe { out.write(stats) };
    1
}

pub fn xmem_transfer_memory(_kind: u32, size: usize) -> WinBool {
    const TWO_MIB: usize = 2 * 1024 * 1024;
    if size == 0 || size.checked_next_multiple_of(TWO_MIB).is_some() {
        1
    } else {
        0
    }
}
