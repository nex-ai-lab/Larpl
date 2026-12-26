//! Optional Win64 ABI v2. The v1 platform and SGA tables stay unchanged.
use crate::abi::{E_INVALIDARG, HResult, S_OK};
use core::{
    ffi::c_void,
    sync::atomic::{AtomicPtr, Ordering},
};
use std::sync::OnceLock;

pub const NVI_EXTRA_ABI_VERSION: u32 = 2;
#[repr(C)]
pub struct ExtraBindingV2 {
    pub title_rva: u32,
    pub continuation_rva: u32,
    pub entry: *const c_void,
}
#[repr(C)]
pub struct ExtraRegistrationV2 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub count: usize,
    pub slots: *const ExtraBindingV2,
}

macro_rules! trampoline {
    ($ident:ident,$export:literal,$index:literal)=>{
        #[unsafe(naked)]
        #[unsafe(export_name=$export)]
        unsafe extern "system" fn $ident() {
            // An aligned x64 load acquires the release-published target. No
            // scratch registers, return address, or stack arguments change.
            core::arch::naked_asm!("jmp qword ptr [rip + {slots} + {offset}]",
                slots=sym SLOTS,offset=const $index*size_of::<AtomicPtr<c_void>>());
        }
    }
}
include!(concat!(env!("OUT_DIR"), "/extra.rs"));
static READY: OnceLock<()> = OnceLock::new();
static SLOTS: [AtomicPtr<c_void>; KEYS.len()] =
    [const { AtomicPtr::new(unregistered as *mut c_void) }; KEYS.len()];
extern "system" fn unregistered() -> ! {
    std::process::abort()
}

#[cfg(feature = "full-sga157")]
pub(crate) fn registered() -> bool {
    READY.get().is_some()
}

#[unsafe(no_mangle)]
pub extern "system" fn nvi_hal_extra_abi_version() -> u32 {
    NVI_EXTRA_ABI_VERSION
}

#[unsafe(no_mangle)]
pub extern "system" fn nvi_hal_extra_continuation_rva(title_rva: u32) -> u32 {
    KEYS.iter().find(|k| k.0 == title_rva).map_or(0, |k| k.1)
}

/// # Safety
/// Provide a readable header and, for a matching size and version, the complete
/// registration and aligned binding array. Each target must have the original
/// Win64 signature and remain callable for process lifetime. Do not dispatch
/// until registration returns S_OK.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn nvi_hal_register_extra_detours(
    reg: *const ExtraRegistrationV2,
) -> HResult {
    if reg.is_null()
        || !reg.is_aligned()
        || unsafe { reg.cast::<[u32; 2]>().read() }
            != [
                NVI_EXTRA_ABI_VERSION,
                size_of::<ExtraRegistrationV2>() as u32,
            ]
    {
        return E_INVALIDARG;
    }
    let reg = unsafe { &*reg };
    if reg.count != KEYS.len() || reg.slots.is_null() || !reg.slots.is_aligned() {
        return E_INVALIDARG;
    }
    let bindings = unsafe { core::slice::from_raw_parts(reg.slots, reg.count) };
    if bindings
        .iter()
        .zip(KEYS)
        .any(|(b, k)| b.entry.is_null() || (b.title_rva, b.continuation_rva) != k)
    {
        return E_INVALIDARG;
    }
    let mut published = false;
    READY.get_or_init(|| {
        for (slot, b) in SLOTS.iter().zip(bindings) {
            slot.store(b.entry.cast_mut(), Ordering::Release);
        }
        published = true;
    });
    if published {
        S_OK
    } else {
        0x8000_4005_u32 as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validate_all_keys_before_one_time_publication_and_forward_arguments() {
        extern "win64" fn target(a: u64, b: u64, c: u64, d: u64, e: u64) -> u64 {
            a + 2 * b + 3 * c + 4 * d + 5 * e
        }
        let mut entries = KEYS.map(|(title_rva, continuation_rva)| ExtraBindingV2 {
            title_rva,
            continuation_rva,
            entry: target as *const c_void,
        });
        let mut reg = ExtraRegistrationV2 {
            abi_version: 1,
            struct_size: size_of::<ExtraRegistrationV2>() as u32,
            count: entries.len(),
            slots: entries.as_ptr(),
        };
        let register = |r: &ExtraRegistrationV2| unsafe { nvi_hal_register_extra_detours(r) };
        assert_eq!(register(&reg), E_INVALIDARG);
        reg.abi_version = nvi_hal_extra_abi_version();
        reg.count -= 1;
        assert_eq!(register(&reg), E_INVALIDARG);
        reg.count += 1;
        entries.last_mut().unwrap().continuation_rva ^= 1;
        assert_eq!(register(&reg), E_INVALIDARG);
        assert!(
            SLOTS
                .iter()
                .all(|s| s.load(Ordering::Acquire) == unregistered as *mut c_void)
        );
        entries.last_mut().unwrap().continuation_rva ^= 1;
        assert_eq!(register(&reg), S_OK);
        assert_ne!(register(&reg), S_OK);
        let f: unsafe extern "win64" fn(u64, u64, u64, u64, u64) -> u64 =
            unsafe { core::mem::transmute(extra_0 as *const ()) };
        assert_eq!(unsafe { f(1, 2, 3, 4, 5) }, 55);
        for (title, rva) in KEYS {
            assert_eq!(nvi_hal_extra_continuation_rva(title), rva);
        }
    }
}
