//! PIX on Windows (`LARP_PIX=1`): Microsoft's capture libraries loaded
//! before the host device is made.
//!
//! PIX takes a GPU capture (a frame's D3D12 calls, each timed when it is
//! replayed) or a timing capture of a program it launched, or of one that
//! loaded `WinPixGpuCapturer.dll` and `WinPixTimingCapturer.dll` itself
//! before its first D3D12 call: PIX then attaches to the running process.
//! They are loaded from the newest version folder of PIX's installation
//! (`%ProgramFiles%\Microsoft PIX\<version>`), as Microsoft's
//! `PIXLoadLatestWinPixGpuCapturerLibrary` does. Nothing is loaded without
//! the switch: the capturer hooks the device's calls.

use std::os::windows::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::{Once, OnceLock};
use std::sync::atomic::{AtomicBool, Ordering};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, LoadLibraryW};

/// Whether the GPU capture library is in this process. The host then takes
/// only compiled pipelines that were made with it there, and without it
/// only those made without (`crate::pipeline`, the blobs' folder).
static CAPTURING: AtomicBool = AtomicBool::new(false);

/// Whether PIX's GPU capture library was loaded ([`load`]).
pub(crate) fn capturing() -> bool {
    CAPTURING.load(Ordering::Relaxed)
}

pub(crate) fn gpu_capturer_loaded() -> bool {
    static LOADED: OnceLock<bool> = OnceLock::new();
    *LOADED.get_or_init(|| {
        load();
        let loaded =
            capturing() || !unsafe { GetModuleHandleW(windows_sys::w!("WinPixGpuCapturer.dll")) }.is_null();
        if loaded {
            tracing::info!(
                "PIX: WinPixGpuCapturer.dll is loaded, so LARP_RT_NVAPI_NATIVE, LARP_RT_NVAPI_ELIDE_COPIES and \
                 LARP_RT_OWN_COMPACTION default to off; set one to 1 to keep it on"
            );
        }
        loaded
    })
}

/// The newest version folder of PIX's installation.
fn installed() -> Option<PathBuf> {
    let root = PathBuf::from(std::env::var_os("ProgramFiles")?).join("Microsoft PIX");
    std::fs::read_dir(root)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.join("WinPixGpuCapturer.dll").is_file())
        .max()
}

/// Loads the capture libraries if the switch is set; says which, or why not.
pub(crate) fn load() {
    static ONCE: Once = Once::new();
    ONCE.call_once(load_requested);
}

fn load_requested() {
    if std::env::var_os("LARP_PIX").is_none() {
        return;
    }
    let Some(folder) = installed() else {
        tracing::warn!("PIX (LARP_PIX): no WinPixGpuCapturer.dll under %ProgramFiles%\\Microsoft PIX; not loaded");
        return;
    };
    for name in ["WinPixGpuCapturer.dll", "WinPixTimingCapturer.dll"] {
        let path = folder.join(name);
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        // SAFETY: a null-terminated path.
        let module = unsafe { LoadLibraryW(wide.as_ptr()) };
        if module.is_null() {
            let error = std::io::Error::last_os_error();
            tracing::warn!(path = %path.display(), %error, "PIX (LARP_PIX): a capture library did not load");
        } else {
            if name == "WinPixGpuCapturer.dll" {
                CAPTURING.store(true, Ordering::Relaxed);
            }
            tracing::debug!(path = %path.display(), "PIX (LARP_PIX): capture library loaded; PIX can attach to the process");
        }
    }
}

#[cfg(test)]
mod rt_default_tests {
    use super::*;

    const FLAGS: [&str; 3] = ["LARP_RT_NVAPI_NATIVE", "LARP_RT_NVAPI_ELIDE_COPIES", "LARP_RT_OWN_COMPACTION"];

    fn in_child(name: &str, pix: bool, flags: Option<&str>, test: impl FnOnce()) {
        let case = name.rsplit("::").next().unwrap();
        let programs = std::env::temp_dir().join(format!("larp-pix-{}-{case}", std::process::id()));
        let version = programs.join("Microsoft PIX").join("1");
        std::fs::create_dir_all(&version).unwrap();
        let system = PathBuf::from(std::env::var_os("SystemRoot").unwrap()).join("System32");
        std::fs::copy(system.join("version.dll"), version.join("WinPixGpuCapturer.dll")).unwrap();
        let mut env = vec![("LARP_PIX", pix.then_some("1")), ("ProgramFiles", programs.to_str())];
        env.extend(FLAGS.map(|flag| (flag, flags)));
        crate::cardmem::isolated_gpu_test_env(name, None, &env, test);
        std::fs::remove_dir_all(&programs).unwrap();
    }

    fn flags() -> [bool; 3] {
        let nvapi = [crate::perf_flags::rt_nvapi_native(), crate::perf_flags::rt_nvapi_elide_copies()];
        crate::host::host().expect("D3D12 host");
        [nvapi[0], nvapi[1], crate::rt::own_compaction()]
    }

    #[test]
    fn without_pix_the_rt_defaults_are_unchanged() {
        in_child(concat!(module_path!(), "::without_pix_the_rt_defaults_are_unchanged"), false, None, || {
            let native = !crate::host::on_wine();
            assert_eq!(flags(), [native, native, true]);
            assert!(!gpu_capturer_loaded());
        });
    }

    #[test]
    fn a_flag_read_before_the_host_loads_pix_and_defaults_off() {
        in_child(concat!(module_path!(), "::a_flag_read_before_the_host_loads_pix_and_defaults_off"), true, None, || {
            assert!(!capturing());
            assert!(!crate::perf_flags::rt_nvapi_native());
            assert!(capturing());
            assert!(crate::host::host_if_initialized().is_none());
            assert_eq!(flags(), [false; 3]);
        });
    }

    #[test]
    fn a_capturer_injected_without_the_switch_defaults_the_rt_flags_off() {
        in_child(concat!(module_path!(), "::a_capturer_injected_without_the_switch_defaults_the_rt_flags_off"), false, None, || {
            let dll = installed().unwrap().join("WinPixGpuCapturer.dll");
            let wide: Vec<u16> = dll.as_os_str().encode_wide().chain(Some(0)).collect();
            assert!(!unsafe { LoadLibraryW(wide.as_ptr()) }.is_null());
            assert_eq!(flags(), [false; 3]);
            assert!(gpu_capturer_loaded());
            assert!(!capturing());
        });
    }

    #[test]
    fn an_explicit_one_keeps_the_rt_flags_on_under_pix() {
        in_child(concat!(module_path!(), "::an_explicit_one_keeps_the_rt_flags_on_under_pix"), true, Some("1"), || {
            assert_eq!(flags(), [true; 3]);
            assert!(gpu_capturer_loaded());
        });
    }
}
