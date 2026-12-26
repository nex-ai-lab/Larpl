//! Independently versioned offline HTTP dispatch, in the retail IAT order.
#![allow(non_snake_case)]

use core::ffi::{c_char, c_void};
use core::ptr;
use std::sync::OnceLock;

use crate::abi::{E_INVALIDARG, HResult, S_OK};
use crate::typed::typed_exports;

type H = *mut c_void;
type B = *mut c_void; // XAsyncBlock, owned by the title.
type C = *const c_char;
type O = *mut C;

const HC_ABI_VERSION: u32 = 1;
const E_HC_NOT_INITIALISED: HResult = 0x8923_5001_u32 as i32;
const E_FAIL: HResult = 0x8000_4005_u32 as i32;
static BACKEND: OnceLock<HcVtableV1> = OnceLock::new();

typed_exports! {
    HcVtableV1, BACKEND,
    "Callers must follow the GDK ABI and keep input/output storage and async blocks valid for their documented lifetimes.";
    HCCleanupAsync(block: B) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallCloseHandle(call: H) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallCreate(out: *mut H) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallDuplicateHandle(call: H) -> H = ptr::null_mut();
    HCHttpCallGetRequestUrl(call: H, url: O) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallPerformAsync(call: H, block: B) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallRequestGetHeaderAtIndex(call: H, index: u32, name: O, value: O) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallRequestGetNumHeaders(call: H, out: *mut u32) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallRequestGetRequestBodyBytes(call: H, bytes: *mut *const u8, size: *mut u32) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallRequestGetRetryAllowed(call: H, out: *mut bool) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallRequestGetRetryCacheId(call: H, out: *mut u32) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallRequestGetRetryDelay(call: H, out: *mut u32) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallRequestGetTimeout(call: H, out: *mut u32) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallRequestGetTimeoutWindow(call: H, out: *mut u32) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallRequestGetUrl(call: H, method: O, url: O) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallRequestSetHeader(call: H, name: C, value: C, allow_tracing: bool) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallRequestSetRequestBodyBytes(call: H, bytes: *const u8, size: u32) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallRequestSetRequestBodyString(call: H, body: C) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallRequestSetRetryAllowed(call: H, value: bool) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallRequestSetRetryCacheId(call: H, value: u32) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallRequestSetRetryDelay(call: H, value: u32) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallRequestSetTimeout(call: H, value: u32) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallRequestSetTimeoutWindow(call: H, value: u32) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallRequestSetUrl(call: H, method: C, url: C) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallResponseGetHeader(call: H, name: C, value: O) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallResponseGetHeaderAtIndex(call: H, index: u32, name: O, value: O) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallResponseGetNetworkErrorCode(call: H, network: *mut HResult, platform: *mut u32) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallResponseGetNumHeaders(call: H, out: *mut u32) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallResponseGetPlatformNetworkErrorMessage(call: H, out: O) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallResponseGetResponseBodyBytes(call: H, size: usize, buffer: *mut u8, used: *mut usize) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallResponseGetResponseBodyBytesSize(call: H, out: *mut usize) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallResponseGetResponseString(call: H, out: O) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallResponseGetStatusCode(call: H, out: *mut u32) -> HResult = E_HC_NOT_INITIALISED;
    HCHttpCallSetTracing(call: H, enabled: bool) -> HResult = E_HC_NOT_INITIALISED;
    HCInitialize(args: *mut c_void) -> HResult = E_HC_NOT_INITIALISED;
    HCSettingsGetTraceLevel(out: *mut u32) -> HResult = E_HC_NOT_INITIALISED;
    HCTraceSetEtwEnabled(enabled: bool) -> () = ();
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HcRegistrationV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub slots: HcVtableV1,
}

/// Publish all 37 fixed HTTP entries together. The HAL owns the variadic trace export.
///
/// # Safety
/// A non-null argument must point to a readable header and, for ABI v1,
/// the complete table. All entries must stay callable until process exit.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn nvi_hal_register_hc_v1(
    registration: *const HcRegistrationV1,
) -> HResult {
    if registration.is_null()
        || unsafe { registration.cast::<[u32; 2]>().read_unaligned() }
            != [
                HC_ABI_VERSION,
                core::mem::size_of::<HcRegistrationV1>() as u32,
            ]
    {
        return E_INVALIDARG;
    }
    let slots = unsafe { registration.read_unaligned() }.slots;
    if !slots.complete() {
        return E_INVALIDARG;
    }
    if BACKEND.set(slots).is_ok() {
        S_OK
    } else {
        E_FAIL
    }
}

/// # Safety
/// Win64 variadic trace entry. No arguments are accessed.
#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
#[unsafe(no_mangle)]
pub unsafe extern "system" fn HCTraceImplMessage() {
    core::arch::naked_asm!("ret");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_requires_a_complete_registration_and_forwards_typed_arguments() {
        unsafe extern "system" fn get_body(
            call: H,
            size: usize,
            body: *mut u8,
            used: *mut usize,
        ) -> HResult {
            assert_eq!(call.addr(), 0x1000);
            assert_eq!(size, 0x1_0000_0001);
            assert!(body.is_null());
            unsafe { used.write(size) };
            S_OK
        }

        unsafe {
            assert_eq!(HCInitialize(ptr::null_mut()), E_HC_NOT_INITIALISED);
            assert!(HCHttpCallDuplicateHandle(ptr::null_mut()).is_null());
            assert_eq!(nvi_hal_register_hc_v1(ptr::null()), E_INVALIDARG);
            assert_eq!(core::mem::size_of::<HcRegistrationV1>(), 304);
            let mut registration = HcRegistrationV1 {
                abi_version: HC_ABI_VERSION,
                struct_size: 8,
                slots: HcVtableV1::default(),
            };
            assert_eq!(nvi_hal_register_hc_v1(&registration), E_INVALIDARG);
            registration.struct_size = core::mem::size_of_val(&registration) as u32;
            assert_eq!(nvi_hal_register_hc_v1(&registration), E_INVALIDARG);
            registration.slots = test_table();
            registration.slots.HCHttpCallResponseGetResponseBodyBytes = Some(get_body);
            assert_eq!(nvi_hal_register_hc_v1(&registration), S_OK);
            assert_eq!(nvi_hal_register_hc_v1(&registration), E_FAIL);
            let mut used = 0;
            assert_eq!(
                HCHttpCallResponseGetResponseBodyBytes(
                    0x1000 as H,
                    0x1_0000_0001,
                    ptr::null_mut(),
                    &mut used
                ),
                S_OK
            );
            assert_eq!(used, 0x1_0000_0001);
        }
        for def in [
            include_str!("../def/native_vi_hal_base.def"),
            include_str!("../def/native_vi_hal_legacy_detours.def"),
            include_str!("../def/native_vi_hal_full.def"),
        ] {
            assert!(def.lines().any(|line| line.trim() == "GameInputCreate @1"));
            assert!(def.lines().any(|line| line.trim() == "HCTraceImplMessage"));
            assert_eq!(
                def.lines()
                    .filter(|line| line.trim().starts_with("HC"))
                    .count(),
                38
            );
        }
    }
}
