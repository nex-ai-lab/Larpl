//! Load the real Win64 HAL and exercise its nine-argument trampoline under Wine.

use std::ffi::{CStr, c_char, c_void};
use std::mem::{size_of, transmute};
use std::ptr;

macro_rules! declare_sga_vtable {
    ($($index:literal: $rva:literal => $name:ident($($arg:ident: $ty:ty),*) -> $ret:ty;)*) => {
        const SLOT_RVAS: [u32; 157] = [$($rva),*];
    };
}
include!("../src/sga157_slots.rs");

#[repr(C)]
struct Binding {
    title_rva: u32,
    reserved: u32,
    entry: *const c_void,
}

#[repr(C)]
struct Registration {
    version: u32,
    size: u32,
    slots: [Binding; SLOT_RVAS.len()],
}

type Entry = unsafe extern "system" fn();
type Register = unsafe extern "system" fn(*const Registration) -> i32;
type NewBuffer = unsafe extern "system" fn(u32, u32, u32, u64, u32, u8, u8, u8, u64) -> u64;
type InitDirect = unsafe extern "system" fn(*const c_void) -> i32;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(name: *const c_char) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const c_char) -> Option<Entry>;
}

fn export(module: *mut c_void, name: &CStr) -> Entry {
    unsafe { GetProcAddress(module, name.as_ptr()) }.unwrap_or_else(|| panic!("missing {name:?}"))
}

extern "system" fn unused_binding() {
    panic!("unexpected SGA backend");
}

extern "system" fn new_buffer(
    count: u32,
    stride: u32,
    format: u32,
    init_info: u64,
    flags: u32,
    a6: u8,
    a7: u8,
    a8: u8,
    old_buf: u64,
) -> u64 {
    assert_eq!(
        (count, stride, format, init_info, flags, a6, a7, a8, old_buf),
        (11, 22, 33, 0x1234_5678_9abc_def0, 55, 66, 77, 88, 0xfedc_ba98_7654_3210)
    );
    old_buf.rotate_left(13)
}

fn main() {
    // The probe executable and the DLL are staged in the same directory.
    let module = unsafe { LoadLibraryA(c"larp_hal.dll".as_ptr()) };
    assert!(!module.is_null(), "LoadLibraryA: {}", std::io::Error::last_os_error());
    let mode = std::env::args().nth(1);
    if mode.as_deref() == Some("--direct-missing-runtime") {
        let init: InitDirect = unsafe { transmute(export(module, c"nvi_hal_init_direct")) };
        let status = unsafe { init(ptr::null()) };
        panic!("direct init returned instead of terminating with a missing runtime: {status:#010x}");
    }
    let register: Register = unsafe { transmute(export(module, c"nvi_hal_register_sga157_v1")) };
    let trampoline: NewBuffer = unsafe { transmute(export(module, c"nvi_sga_gbuf_new_rw_6ebaa0")) };
    let call = || unsafe {
        trampoline(11, 22, 33, 0x1234_5678_9abc_def0, 55, 66, 77, 88, 0xfedc_ba98_7654_3210)
    };

    if mode.as_deref() == Some("--unregistered") {
        call();
        panic!("unregistered trampoline returned");
    }

    const INVALIDARG: i32 = 0x8007_0057_u32 as i32;
    const ALREADY_REGISTERED: i32 = 0x8000_4005_u32 as i32;
    let mut registration = Registration {
        version: 1,
        size: size_of::<Registration>() as u32,
        slots: SLOT_RVAS.map(|title_rva| Binding {
            title_rva,
            reserved: 0,
            entry: if title_rva == 0x6ebaa0 {
                new_buffer as *const c_void
            } else {
                unused_binding as *const c_void
            },
        }),
    };
    assert_eq!(registration.size, 2520);
    let last = registration.slots.last_mut().unwrap();
    let last_entry = last.entry;
    last.entry = ptr::null();
    let invalid = unsafe { register(&registration) };
    assert_eq!(invalid, INVALIDARG);
    registration.slots.last_mut().unwrap().entry = last_entry;
    let registered = unsafe { register(&registration) };
    assert_eq!(registered, 0);
    let duplicate = unsafe { register(&registration) };
    assert_eq!(duplicate, ALREADY_REGISTERED);
    let result = call();
    assert_eq!(result, 0x9753_0eca_8642_1fdb);
    println!("SGA157 register: invalid=0x{invalid:08x} valid=0x{registered:08x} duplicate=0x{duplicate:08x}");
    println!("nvi_sga_gbuf_new_rw_6ebaa0: all 9 Win64 arguments and u64 return verified, result=0x{result:016x}");
}
