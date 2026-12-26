//! Title-relative addresses and module names used in fault diagnostics.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

const RVA_BITS: u64 = (1 << 40) - 1;
/// Set in a caller offset that lies outside the title image (its low 39
/// address bits follow).
pub const NOT_TITLE: u64 = 1 << 39;
static TITLE_BASE: AtomicUsize = AtomicUsize::new(0);
static TITLE_SIZE: AtomicUsize = AtomicUsize::new(0);

/// `addr` as an offset in the title image, or [`NOT_TITLE`] with its low
/// address bits when it lies outside.
pub fn title_offset(addr: usize) -> u64 {
    let base = TITLE_BASE.load(Relaxed);
    let size = TITLE_SIZE.load(Relaxed);
    match addr.checked_sub(base) {
        Some(off) if base != 0 && off < size => off as u64 & RVA_BITS & !NOT_TITLE,
        _ => NOT_TITLE | (addr as u64 & (NOT_TITLE - 1)),
    }
}

/// Where the title image lies, so callers are told as offsets in it.
pub fn set_title(base: usize, size: usize) {
    TITLE_BASE.store(base, Relaxed);
    TITLE_SIZE.store(size, Relaxed);
    crate::regions::protection_changed();
}

/// Bounds of the process-loaded title image when it contains the whole read.
/// The PE extent alone says nothing about commitment or page protections.
pub(crate) fn in_title_image(at: usize, len: usize) -> Option<(usize, usize)> {
    let base = TITLE_BASE.load(Relaxed);
    let stop = base.checked_add(TITLE_SIZE.load(Relaxed))?;
    let end = at.checked_add(len.max(1))?;
    (base != 0 && base <= at && end <= stop).then_some((base, stop))
}

pub(crate) fn fault_module(address: u64, missing: &str) -> String {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW, GetModuleHandleExW,
    };
    let mut module = std::ptr::null_mut();
    let flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    if unsafe { GetModuleHandleExW(flags, address as *const u16, &mut module) } == 0 {
        return missing.to_owned();
    }
    let mut path = [0u16; 260];
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
    let path = String::from_utf16_lossy(&path[..len.min(path.len())]);
    let name = path.rsplit(['\\', '/']).next().unwrap_or_default();
    format!("{name}+{:#x}", address.saturating_sub(module as u64))
}
