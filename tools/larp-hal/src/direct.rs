//! Versioned direct-executable startup ABI. The legacy HalVtable stays at ABI v1.

use core::ffi::c_void;
#[cfg(target_arch = "x86_64")]
use core::sync::atomic::AtomicPtr;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use crate::abi::{E_INVALIDARG, HResult, HalVtable, S_OK};

pub const NVI_DIRECT_ABI_VERSION: u32 = 1;
pub const SGA_SLOT_COUNT: usize = 157;
const E_FAIL: HResult = 0x8000_4005_u32 as i32;
const E_PENDING: HResult = 0x8000_000a_u32 as i32;

#[repr(C)]
pub struct DirectInitV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub image_base: *mut c_void,
    pub image_size: usize,
}

#[repr(C)]
pub struct SgaBindingV1 {
    pub title_rva: u32,
    pub reserved: u32,
    pub entry: *const c_void,
}

#[repr(C)]
pub struct SgaRegistrationV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub slots: [SgaBindingV1; SGA_SLOT_COUNT],
}

macro_rules! declare_sga_vtable {
    ($($index:literal: $rva:literal => $name:ident($($arg:ident: $ty:ty),*) -> $ret:ty;)*) => {
        #[cfg(all(test, target_arch = "x86_64"))]
        const SGA_SLOT_RVAS: [u32; SGA_SLOT_COUNT] = [$($rva),*];

        /// Fields are ordered by title RVA and contain the corresponding Win64 entries.
        #[repr(C)]
        #[derive(Default)]
        pub struct SgaVtableV1 {
            $(pub $name: Option<unsafe extern "system" fn($($ty),*) -> $ret>,)*
        }

        impl SgaVtableV1 {
            #[cfg(test)]
            fn complete(&self) -> bool {
                $(self.$name.is_some())&&*
            }

            fn from_registration(registration: &SgaRegistrationV1) -> Result<Self, HResult> {
                let mut slots = registration.slots.iter();
                let table = Self {
                    $($name: {
                        let slot = slots.next().ok_or(E_INVALIDARG)?;
                        if slot.title_rva != $rva || slot.reserved != 0 || slot.entry.is_null() {
                            return Err(E_INVALIDARG);
                        }
                        type Entry = unsafe extern "system" fn($($ty),*) -> $ret;
                        // The v1 caller owns the ABI and lifetime of each supplied entry.
                        Some(unsafe { core::mem::transmute::<*const c_void, Entry>(slot.entry) })
                    },)*
                };
                if slots.next().is_some() {
                    return Err(E_INVALIDARG);
                }
                Ok(table)
            }
        }

        $(
            /// # Safety
            /// Callers must honor the title's Win64 ABI and the registered backend's
            /// pointer and lifetime requirements.
            #[cfg(target_arch = "x86_64")]
            #[unsafe(naked)]
            #[unsafe(no_mangle)]
            pub unsafe extern "system" fn $name() {
                // An aligned x86-64 pointer load is atomic and has acquire ordering.
                core::arch::naked_asm!(
                    "jmp qword ptr [rip + {slots} + {offset}]",
                    slots = sym SGA157_SLOTS,
                    offset = const $index * core::mem::size_of::<AtomicPtr<c_void>>(),
                );
            }

            /// # Safety
            /// Callers must honor the registered backend's ABI and pointer requirements.
            #[cfg(not(target_arch = "x86_64"))]
            #[unsafe(no_mangle)]
            pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret {
                let Some(call) = SGA_BACKEND.get().and_then(|table| table.$name) else {
                    nvi_sga_unregistered_abort();
                };
                unsafe { call($($arg),*) }
            }
        )*
    };
}

include!("sga157_slots.rs");

#[repr(C)]
pub struct DirectBackendV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub platform: HalVtable,
    pub sga: SgaVtableV1,
}

static SGA_BACKEND: OnceLock<SgaVtableV1> = OnceLock::new();
#[cfg(target_arch = "x86_64")]
static SGA157_SLOTS: [AtomicPtr<c_void>; SGA_SLOT_COUNT] =
    [const { AtomicPtr::new(nvi_sga_unregistered_abort as *mut c_void) }; SGA_SLOT_COUNT];
static INITIALIZING: AtomicBool = AtomicBool::new(false);
static INIT_RESULT: OnceLock<HResult> = OnceLock::new();

extern "system" fn nvi_sga_unregistered_abort() -> ! {
    use std::io::Write;
    let _ = writeln!(
        std::io::stderr(),
        "Larp HAL: SGA called before nvi_hal_register_sga157_v1 published its slot"
    );
    std::process::abort();
}

/// Publish a baked SGA backend for an existing host process.
///
/// # Safety
/// The caller must supply a readable ABI header and, for version 1, a fully
/// initialized table. Its entries must match the prescribed Win64 signatures
/// and stay callable for the life of the process. Start SGA calls only after
/// successful registration.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn nvi_hal_register_sga157_v1(
    registration: *const SgaRegistrationV1,
) -> HResult {
    if registration.is_null() {
        return E_INVALIDARG;
    }
    let header = unsafe { registration.cast::<[u32; 2]>().read_unaligned() };
    if header
        != [
            NVI_DIRECT_ABI_VERSION,
            core::mem::size_of::<SgaRegistrationV1>() as u32,
        ]
    {
        return E_INVALIDARG;
    }
    let registration = unsafe { &*registration };
    let table = match SgaVtableV1::from_registration(registration) {
        Ok(table) => table,
        Err(status) => return status,
    };
    let mut published = false;
    SGA_BACKEND.get_or_init(|| {
        // The full table was validated above. Direct boot sees a ready
        // SGA_BACKEND only after the winning initializer publishes every slot.
        #[cfg(target_arch = "x86_64")]
        for (slot, binding) in SGA157_SLOTS.iter().zip(&registration.slots) {
            slot.store(binding.entry.cast_mut(), Ordering::Release);
        }
        published = true;
        table
    });
    if published { S_OK } else { E_FAIL }
}

/// Called by the executable entry shim after Windows has finished loader callbacks.
///
/// # Safety
/// The entry shim passes null to use the Windows main image. A non-null caller
/// supplies a readable ABI header and full DirectInitV1 for the same image.
/// Call outside the loader lock and before any detour can run.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn nvi_hal_init_direct(args: *const DirectInitV1) -> HResult {
    let supplied = if args.is_null() {
        if cfg!(not(windows)) {
            return E_INVALIDARG;
        }
        None
    } else {
        let header = unsafe { args.cast::<[u32; 2]>().read_unaligned() };
        if header[0] != NVI_DIRECT_ABI_VERSION
            || (header[1] as usize) < core::mem::size_of::<DirectInitV1>()
        {
            return E_INVALIDARG;
        }
        let args = unsafe { &*args };
        if args.image_base.is_null() || args.image_size < 4096 {
            return E_INVALIDARG;
        }
        Some(args)
    };
    if let Some(&status) = INIT_RESULT.get() {
        return status;
    }
    if INITIALIZING.swap(true, Ordering::AcqRel) {
        return INIT_RESULT.get().copied().unwrap_or(E_PENDING);
    }
    #[cfg(windows)]
    let hosted = SGA_BACKEND.get().is_some() && crate::dispatch::has_all_rehosted_slots();
    #[cfg(not(windows))]
    let hosted = false;
    let status = if hosted {
        S_OK
    } else {
        initialize(supplied).map_or_else(|hr| hr, |()| S_OK)
    };
    #[cfg(nvi_extra)]
    let status = if status == S_OK && !crate::extra::registered() {
        E_FAIL
    } else {
        status
    };
    #[cfg(all(nvi_boot_cells, windows))]
    let status = if status == S_OK && hosted
        && !supplied.is_some_and(|args| crate::boot::ready(args.image_base as usize, args.image_size))
    {
        E_FAIL
    } else {
        status
    };
    let _ = INIT_RESULT.set(status);
    status
}

#[cfg(not(windows))]
fn initialize(_: Option<&DirectInitV1>) -> Result<(), HResult> {
    Err(crate::abi::E_NOTIMPL)
}

#[cfg(windows)]
#[repr(C)]
struct RuntimeInitV1 {
    abi_version: u32,
    struct_size: u32,
    image_base: *mut c_void,
    image_size: usize,
    exe_path: *const u16,
    exe_path_len: usize,
    hal_module: *mut c_void,
}

#[cfg(windows)]
fn initialize(supplied: Option<&DirectInitV1>) -> Result<(), HResult> {
    match load_runtime(supplied) {
        Ok(()) => Ok(()),
        Err((status, message)) => {
            report_failure(&message);
            if supplied.is_none() {
                // The shim must never transfer control to the title on failure.
                unsafe { ExitProcess(status as u32) };
            }
            Err(status)
        }
    }
}

#[cfg(windows)]
type Module = *mut c_void;

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleExW(flags: u32, name_or_address: *const u16, module: *mut Module) -> i32;
    fn GetModuleHandleW(name: *const u16) -> Module;
    fn GetModuleFileNameW(module: Module, file: *mut u16, len: u32) -> u32;
    fn LoadLibraryExW(file: *const u16, reserved: *mut c_void, flags: u32) -> Module;
    fn GetProcAddress(
        module: Module,
        export: *const core::ffi::c_char,
    ) -> Option<unsafe extern "system" fn()>;
    fn OutputDebugStringA(message: *const core::ffi::c_char);
    fn ExitProcess(status: u32) -> !;
}

#[cfg(windows)]
fn module_path(module: Module) -> Result<Vec<u16>, (HResult, String)> {
    let mut path = vec![0_u16; 32768];
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
    if len == 0 || len >= path.len() {
        return Err((E_FAIL, format!("GetModuleFileNameW failed: {}", std::io::Error::last_os_error())));
    }
    path.truncate(len);
    Ok(path)
}

#[cfg(any(windows, test))]
const RUNTIME_DLLS: [&str; 2] = ["larp_runtime.dll", "native_vi_runtime.dll"];
#[cfg(any(windows, test))]
const RUNTIME_OVERRIDES: [&str; 2] = ["LARP_RUNTIME_DLL", "LARP_NATIVE_VI_RUNTIME"];

#[cfg(any(windows, test))]
fn runtime_override(var: impl Fn(&str) -> Option<std::ffi::OsString>) -> Option<std::path::PathBuf> {
    RUNTIME_OVERRIDES.into_iter().find_map(|name| var(name).filter(|path| !path.is_empty())).map(Into::into)
}

#[cfg(any(windows, test))]
fn runtime_beside(hal: &std::path::Path) -> std::path::PathBuf {
    let [current, legacy] = RUNTIME_DLLS.map(|name| hal.with_file_name(name));
    if !current.is_file() && legacy.is_file() { legacy } else { current }
}

#[cfg(windows)]
fn load_runtime(supplied: Option<&DirectInitV1>) -> Result<(), (HResult, String)> {
    use std::os::windows::ffi::{OsStrExt, OsStringExt};

    type RuntimeInit = unsafe extern "system" fn(*const RuntimeInitV1) -> HResult;
    const FROM_ADDRESS_UNCHANGED_REFCOUNT: u32 = 0x0000_0006;
    const FROM_ADDRESS_PIN: u32 = 0x0000_0005;
    const DLL_LOAD_DIR_AND_DEFAULT_DIRS: u32 = 0x0000_1100;
    const ERROR_MOD_NOT_FOUND: HResult = 0x8007_007e_u32 as i32;
    const ERROR_PROC_NOT_FOUND: HResult = 0x8007_007f_u32 as i32;

    let mut this_module = core::ptr::null_mut();
    // Obtain the path of this exact DLL, even when the process has multiple DLL search directories.
    if unsafe {
        GetModuleHandleExW(
            FROM_ADDRESS_UNCHANGED_REFCOUNT,
            nvi_hal_init_direct as *const () as *const u16,
            &mut this_module,
        )
    } == 0
    {
        return Err((E_FAIL, format!("cannot locate larp_hal.dll: {}", std::io::Error::last_os_error())));
    }
    let main = unsafe { GetModuleHandleW(core::ptr::null()) };
    if main.is_null() {
        return Err((E_FAIL, "cannot locate the Windows main image".into()));
    }
    // Windows has validated and mapped the executable. Bound the reads to
    // its first header page before taking SizeOfImage from the PE32+ header.
    let image_size = unsafe {
        let base = main.cast::<u8>();
        let offset = base.add(0x3c).cast::<u32>().read_unaligned() as usize;
        if offset > 4096 - 84
            || base.cast::<u16>().read_unaligned() != 0x5a4d
            || base.add(offset).cast::<u32>().read_unaligned() != 0x4550
            || base.add(offset + 24).cast::<u16>().read_unaligned() != 0x20b
        {
            return Err((E_INVALIDARG, "the main image has an invalid PE32+ header".into()));
        }
        base.add(offset + 24 + 56).cast::<u32>().read_unaligned() as usize
    };
    if supplied.is_some_and(|args| args.image_base != main || args.image_size != image_size) {
        return Err((E_INVALIDARG, "the supplied title image is not the Windows main image".into()));
    }
    let exe_path = module_path(main)?;
    let path = match runtime_override(|name| std::env::var_os(name)) {
        Some(path) => path,
        None => runtime_beside(std::path::Path::new(&std::ffi::OsString::from_wide(&module_path(this_module)?))),
    };
    if !path.is_absolute() {
        return Err((E_INVALIDARG, "LARP_RUNTIME_DLL must be an absolute DLL path".into()));
    }
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    // Keep this reference for the process lifetime. The runtime owns function pointers
    // and state that may remain reachable even if its initializer reports a failure.
    let runtime = unsafe {
        LoadLibraryExW(
            wide.as_ptr(),
            core::ptr::null_mut(),
            DLL_LOAD_DIR_AND_DEFAULT_DIRS,
        )
    };
    if runtime.is_null() {
        return Err((ERROR_MOD_NOT_FOUND, format!(
            "could not load {}: {}. Install larp_runtime.dll beside larp_hal.dll and check its dependencies",
            path.display(), std::io::Error::last_os_error()
        )));
    }
    let mut pinned = core::ptr::null_mut();
    if unsafe { GetModuleHandleExW(FROM_ADDRESS_PIN, runtime.cast(), &mut pinned) } == 0 {
        return Err((E_FAIL, format!("could not pin {}: {}", path.display(), std::io::Error::last_os_error())));
    }
    let symbol = unsafe { GetProcAddress(runtime, c"nvi_runtime_init_v1".as_ptr()) }
        .ok_or_else(|| (ERROR_PROC_NOT_FOUND, format!(
            "{} does not export nvi_runtime_init_v1. Install the matching Larp runtime", path.display()
        )))?;
    let init: RuntimeInit = unsafe { core::mem::transmute(symbol) };
    let args = RuntimeInitV1 {
        abi_version: NVI_DIRECT_ABI_VERSION,
        struct_size: core::mem::size_of::<RuntimeInitV1>() as u32,
        image_base: main,
        image_size,
        exe_path: exe_path.as_ptr(),
        exe_path_len: exe_path.len(),
        hal_module: this_module,
    };
    let status = unsafe { init(&args) };
    if status != S_OK {
        return Err((status, format!("{} failed to initialize (HRESULT {status:#010x}). See larp-startup.log", path.display())));
    }
    #[cfg(nvi_boot_cells)]
    if !crate::boot::ready(main as usize, image_size) {
        return Err((E_FAIL, "the runtime did not populate the mapped .nvbc boot cells".into()));
    }
    #[cfg(nvi_extra)]
    if !crate::extra::registered() {
        return Err((E_FAIL, "the runtime did not register the extra detour table".into()));
    }
    if SGA_BACKEND.get().is_none() || !crate::dispatch::has_all_rehosted_slots() {
        return Err((E_FAIL, "the runtime did not register all 49 platform and 157 SGA slots".into()));
    }
    Ok(())
}

#[cfg(windows)]
fn report_failure(message: &str) {
    use std::io::Write;
    #[repr(C)]
    struct WindowStationFlags { inherit: i32, reserved: i32, flags: u32 }
    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetProcessWindowStation() -> *mut c_void;
        fn GetUserObjectInformationW(handle: *mut c_void, index: i32, out: *mut c_void, len: u32, needed: *mut u32) -> i32;
        fn MessageBoxW(window: *mut c_void, text: *const u16, title: *const u16, flags: u32) -> i32;
    }
    let message = format!("Larp startup: {message}");
    let _ = writeln!(std::io::stderr(), "{message}");
    if let Ok(debug) = std::ffi::CString::new(message.as_str()) {
        unsafe { OutputDebugStringA(debug.as_ptr()) };
    }
    if std::env::var_os("LARP_NO_UI").is_none() {
        let mut flags = WindowStationFlags { inherit: 0, reserved: 0, flags: 0 };
        let mut needed = 0;
        if unsafe { GetUserObjectInformationW(GetProcessWindowStation(), 1, (&mut flags as *mut WindowStationFlags).cast(),
            core::mem::size_of::<WindowStationFlags>() as u32, &mut needed) } != 0 && flags.flags & 1 != 0
        {
            let wide: Vec<_> = message.encode_utf16().chain(Some(0)).collect();
            let title: Vec<_> = "Larp".encode_utf16().chain(Some(0)).collect();
            unsafe { MessageBoxW(core::ptr::null_mut(), wide.as_ptr(), title.as_ptr(), 0x10) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn registration_validates_and_forwards_nine_win64_arguments() {
        type BufferNew = unsafe extern "win64" fn(u32, u32, u32, u64, u32, u8, u8, u8, u64) -> u64;

        extern "win64" fn backend(
            count: u32, stride: u32, format: u32, init_info: u64,
            flags: u32, a6: u8, a7: u8, a8: u8, old_buf: u64,
        ) -> u64 {
            if (count, stride, format, init_info, flags, a6, a7, a8)
                == (11, 22, 33, 0x1234_5678_9abc_def0, 55, 66, 77, 88)
            {
                old_buf.rotate_left(13)
            } else {
                0
            }
        }

        let mut registration = SgaRegistrationV1 {
            abi_version: NVI_DIRECT_ABI_VERSION,
            struct_size: core::mem::size_of::<SgaRegistrationV1>() as u32,
            slots: SGA_SLOT_RVAS.map(|title_rva| SgaBindingV1 {
                title_rva,
                reserved: 0,
                entry: backend as *const c_void,
            }),
        };
        assert_eq!(registration.struct_size, 2520);
        let register = |table: &SgaRegistrationV1| unsafe { nvi_hal_register_sga157_v1(table) };
        registration.abi_version += 1;
        assert_eq!(register(&registration), E_INVALIDARG);
        registration.abi_version -= 1;
        registration.struct_size -= 1;
        assert_eq!(register(&registration), E_INVALIDARG);
        registration.struct_size += 1;
        registration.slots.swap(0, 1);
        assert_eq!(register(&registration), E_INVALIDARG);
        registration.slots.swap(0, 1);
        let last = SGA_SLOT_COUNT - 1;
        registration.slots[last].reserved = 1;
        assert_eq!(register(&registration), E_INVALIDARG);
        registration.slots[last].reserved = 0;
        registration.slots[last].entry = core::ptr::null();
        assert_eq!(register(&registration), E_INVALIDARG);
        assert!(SGA_BACKEND.get().is_none());
        assert!(SGA157_SLOTS.iter().all(|slot| {
            slot.load(Ordering::Acquire) == nvi_sga_unregistered_abort as *mut c_void
        }));

        registration.slots[last].entry = backend as *const c_void;
        assert_eq!(register(&registration), S_OK);
        assert!(SGA_BACKEND.get().unwrap().complete());
        for slot in &mut registration.slots {
            slot.entry = nvi_sga_unregistered_abort as *const c_void;
        }
        assert_eq!(register(&registration), E_FAIL);
        assert!(SGA157_SLOTS.iter().all(|slot| {
            slot.load(Ordering::Acquire) == backend as *mut c_void
        }));

        // Use Win64 even on Linux so arguments 5 through 9 arrive on the stack.
        let entry: BufferNew = unsafe {
            core::mem::transmute(nvi_sga_gbuf_new_rw_6ebaa0 as *const ())
        };
        let old_buf = 0xfedc_ba98_7654_3210_u64;
        assert_eq!(
            unsafe { entry(11, 22, 33, 0x1234_5678_9abc_def0, 55, 66, 77, 88, old_buf) },
            old_buf.rotate_left(13)
        );
    }

    #[cfg(all(unix, target_arch = "x86_64"))]
    #[test]
    fn unregistered_trampoline_aborts() {
        use std::os::unix::process::ExitStatusExt;
        const CHILD: &str = "NVI_SGA_TEST_UNREGISTERED_CHILD";
        if std::env::var_os(CHILD).is_some() {
            unsafe { nvi_sga_close_gfx_list_7270() };
            panic!("unregistered SGA slot returned");
        }

        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "direct::tests::unregistered_trampoline_aborts", "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.signal(), Some(6), "{stderr}");
        assert!(stderr.contains("Larp HAL: SGA called before nvi_hal_register_sga157_v1"));
    }

    #[test]
    fn runtime_prefers_the_current_name_and_accepts_the_legacy_one() {
        let dir = std::env::temp_dir().join(format!("larp-hal-runtime-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let hal = dir.join("larp_hal.dll");
        let [current, legacy] = RUNTIME_DLLS.map(|name| dir.join(name));
        assert_eq!(runtime_beside(&hal), current);
        std::fs::write(&legacy, b"legacy").unwrap();
        assert_eq!(runtime_beside(&hal), legacy);
        std::fs::write(&current, b"current").unwrap();
        assert_eq!(runtime_beside(&hal), current);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn runtime_override_prefers_the_current_variable() {
        let set = |values: &'static [(&str, &str)]| move |name: &str| {
            values.iter().find(|(key, _)| *key == name).map(|(_, value)| value.into())
        };
        assert_eq!(runtime_override(set(&[])), None);
        assert_eq!(runtime_override(set(&[("LARP_RUNTIME_DLL", "")])), None);
        assert_eq!(runtime_override(set(&[("LARP_NATIVE_VI_RUNTIME", "old")])), Some("old".into()));
        assert_eq!(
            runtime_override(set(&[("LARP_NATIVE_VI_RUNTIME", "old"), ("LARP_RUNTIME_DLL", "new")])),
            Some("new".into())
        );
    }

    #[test]
    fn direct_tables_are_separate_from_legacy_abi() {
        assert_eq!(core::mem::size_of::<HalVtable>(), 664);
        assert_eq!(core::mem::size_of::<SgaVtableV1>(), 157 * 8);
        assert!(!SgaVtableV1::default().complete());
        #[cfg(not(windows))]
        assert_eq!(
            unsafe { nvi_hal_init_direct(core::ptr::null()) },
            E_INVALIDARG
        );
        let mut init = DirectInitV1 {
            abi_version: NVI_DIRECT_ABI_VERSION + 1,
            struct_size: 0,
            image_base: core::ptr::null_mut(),
            image_size: 0,
        };
        assert_eq!(unsafe { nvi_hal_init_direct(&init) }, E_INVALIDARG);
        init.abi_version = NVI_DIRECT_ABI_VERSION;
        init.struct_size = core::mem::size_of::<DirectInitV1>() as u32;
        assert_eq!(unsafe { nvi_hal_init_direct(&init) }, E_INVALIDARG);
    }
}
