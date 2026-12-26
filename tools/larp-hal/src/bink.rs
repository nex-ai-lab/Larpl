//! Independently versioned Bink 2 dispatch, in the retail IAT order.
#![allow(non_snake_case)]

use core::ffi::c_void;
use core::ptr;
use std::sync::OnceLock;

use crate::abi::{E_INVALIDARG, HResult, S_OK};
use crate::typed::typed_exports;

type H = *mut c_void;
type P = *const c_void;

const BINK_ABI_VERSION: u32 = 1;
const E_FAIL: HResult = 0x8000_4005_u32 as i32;
static BACKEND: OnceLock<BinkVtableV1> = OnceLock::new();

typed_exports! {
    BinkVtableV1, BACKEND,
    "Callers must follow the title's Bink 2 ABI and keep movie handles, frame-buffer tables and worker lists valid for their documented lifetimes.";
    BinkClose(movie: H) -> () = ();
    BinkDoFrame(movie: H) -> i32 = 0;
    BinkDoFrameAsyncMulti(movie: H, workers: *const u32, count: i32) -> i32 = 0;
    BinkDoFrameAsyncWait(movie: H, timeout: i32) -> i32 = 0;
    BinkFreeGlobals() -> () = ();
    BinkGetFrameBuffersInfo(movie: H, buffers: *mut c_void) -> () = ();
    BinkGetKeyFrame(movie: H, frame: u32, flags: i32) -> u32 = 0;
    BinkGetPlatformInfo(selector: i32, out: *mut c_void) -> i32 = 0;
    BinkGoto(movie: H, frame: u32, flags: i32) -> () = ();
    BinkNextFrame(movie: H) -> () = ();
    BinkOpenWithOptions(source: P, options: P, flags: u32) -> H = ptr::null_mut();
    BinkPause(movie: H, pause: i32) -> i32 = 0;
    BinkRegisterFrameBuffers(movie: H, buffers: *mut c_void) -> () = ();
    BinkRequestStopAsyncThreadsMulti(workers: *const u32, count: i32) -> () = ();
    BinkSetMemory(allocate: P, release: P) -> () = ();
    BinkSetOSFileCallbacks(open: P, read: P, seek: P, close: P) -> () = ();
    BinkSetSoundSystem(open: P, context: usize) -> i32 = 0;
    BinkSetVolume(movie: H, track: u32, volume: i32) -> () = ();
    BinkSetWillLoop(movie: H, looping: i32) -> () = ();
    BinkShouldSkip(movie: H) -> i32 = 0;
    BinkStartAsyncThread(worker: i32, params: P) -> i32 = 0;
    BinkWait(movie: H) -> i32 = 0;
    BinkWaitStopAsyncThreadsMulti(workers: *const u32, count: i32) -> () = ();
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BinkRegistrationV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub slots: BinkVtableV1,
}

/// Publish all 23 Bink entries together.
///
/// # Safety
/// A non-null argument must point to a readable header and, for ABI v1,
/// the complete table. All entries must stay callable until process exit.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn nvi_hal_register_bink_v1(
    registration: *const BinkRegistrationV1,
) -> HResult {
    if registration.is_null()
        || unsafe { registration.cast::<[u32; 2]>().read_unaligned() }
            != [
                BINK_ABI_VERSION,
                core::mem::size_of::<BinkRegistrationV1>() as u32,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_requires_a_complete_registration_and_forwards_typed_arguments() {
        unsafe extern "system" fn open(source: P, options: P, flags: u32) -> H {
            assert_eq!((source.addr(), options.addr()), (0x1000, 0x2000));
            flags as usize as H
        }
        unsafe extern "system" fn key_frame(movie: H, frame: u32, flags: i32) -> u32 {
            assert_eq!(movie.addr(), 0x3000);
            frame + flags as u32
        }
        unsafe extern "system" fn platform_info(selector: i32, out: *mut c_void) -> i32 {
            unsafe { out.cast::<u64>().write(selector as u64 + 7) };
            1
        }
        unsafe extern "system" fn file_callbacks(open: P, read: P, seek: P, close: P) {
            assert_eq!(
                [open.addr(), read.addr(), seek.addr(), close.addr()],
                [1, 2, 3, 4]
            );
        }

        unsafe {
            let mut thread = u64::MAX;
            assert!(BinkOpenWithOptions(ptr::null(), ptr::null(), 0).is_null());
            assert_eq!(BinkStartAsyncThread(0, ptr::null()), 0);
            assert_eq!(BinkGetPlatformInfo(0x400, (&raw mut thread).cast()), 0);
            assert_eq!(thread, u64::MAX);
            BinkClose(ptr::null_mut());
            assert_eq!(nvi_hal_register_bink_v1(ptr::null()), E_INVALIDARG);
            assert_eq!(core::mem::size_of::<BinkRegistrationV1>(), 192);
            let mut registration = BinkRegistrationV1 {
                abi_version: BINK_ABI_VERSION,
                struct_size: 8,
                slots: BinkVtableV1::default(),
            };
            assert_eq!(nvi_hal_register_bink_v1(&registration), E_INVALIDARG);
            registration.struct_size = core::mem::size_of_val(&registration) as u32;
            assert_eq!(nvi_hal_register_bink_v1(&registration), E_INVALIDARG);
            registration.slots = test_table();
            registration.slots.BinkWait = None;
            assert_eq!(nvi_hal_register_bink_v1(&registration), E_INVALIDARG);
            registration.slots = test_table();
            registration.slots.BinkOpenWithOptions = Some(open);
            registration.slots.BinkGetKeyFrame = Some(key_frame);
            registration.slots.BinkGetPlatformInfo = Some(platform_info);
            registration.slots.BinkSetOSFileCallbacks = Some(file_callbacks);
            assert_eq!(nvi_hal_register_bink_v1(&registration), S_OK);
            assert_eq!(nvi_hal_register_bink_v1(&registration), E_FAIL);
            assert_eq!(
                BinkOpenWithOptions(0x1000 as P, 0x2000 as P, 0x0c20_4440).addr(),
                0x0c20_4440
            );
            assert_eq!(BinkGetKeyFrame(0x3000 as H, 40, 2), 42);
            assert_eq!(BinkGetPlatformInfo(0x401, (&raw mut thread).cast()), 1);
            assert_eq!(thread, 0x408);
            BinkSetOSFileCallbacks(1 as P, 2 as P, 3 as P, 4 as P);
        }
        for def in [
            include_str!("../def/native_vi_hal_base.def"),
            include_str!("../def/native_vi_hal_legacy_detours.def"),
            include_str!("../def/native_vi_hal_full.def"),
        ] {
            let exported = |prefix: &str| {
                def.lines()
                    .filter(|line| line.trim().starts_with(prefix))
                    .count()
            };
            assert!(def.lines().any(|line| line.trim() == "GameInputCreate @1"));
            assert!(
                def.lines()
                    .any(|line| line.trim() == "nvi_hal_register_bink_v1")
            );
            assert_eq!((exported("Bink"), exported("HC")), (23, 38));
        }
    }
}
