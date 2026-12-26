//! Initializes the existing runner in an executable mapped by Windows.

use std::collections::HashMap;
use std::ffi::{OsStr, OsString, c_void};
use std::io::Write;
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use windows::Win32::Graphics::Direct3D12::{CLSID_D3D12SDKConfiguration, ID3D12DeviceFactory, ID3D12SDKConfiguration1};
use windows::core::{GUID, HRESULT, Interface};
use windows_sys::Win32::Foundation::{HINSTANCE, HMODULE, HWND, LPARAM, LRESULT, WPARAM};
use windows_sys::Win32::System::LibraryLoader::{
    GetModuleFileNameW, GetModuleHandleW, GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
};
use windows_sys::Win32::System::Threading::ExitProcess;
use windows_sys::Win32::UI::WindowsAndMessaging as wm;

use larp_hle::modules::lifecycle;

use crate::run::DirectTitle;

const ABI: u32 = 1;
const E_INVALIDARG: i32 = 0x8007_0057_u32 as i32;
const E_FAIL: i32 = 0x8000_4005_u32 as i32;
const STATIC_CLASS: &[u16] = &[83, 84, 65, 84, 73, 67, 0];

#[repr(C)]
pub struct NviDirectInitArgsV1 {
    abi_version: u32,
    struct_size: u32,
    image_base: *mut c_void,
    image_size: usize,
    exe_path: *const u16,
    exe_path_len: usize,
    hal_module: HMODULE,
}

/// Called once by the pinned HAL before title code starts.
///
/// # Safety
/// The caller supplies a readable v1 header and arguments for the live Windows
/// main module. The UTF-16 path remains readable for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn nvi_runtime_init_v1(args: *const NviDirectInitArgsV1) -> i32 {
    if args.is_null() || unsafe { args.cast::<[u32; 2]>().read_unaligned() }
        != [ABI, size_of::<NviDirectInitArgsV1>() as u32]
    {
        return E_INVALIDARG;
    }
    let args = unsafe { &*args };
    if args.image_base.is_null() || args.hal_module.is_null() || args.image_size < 4096
        || args.exe_path.is_null() || !(1..32768).contains(&args.exe_path_len)
        || args.image_base != unsafe { GetModuleHandleW(std::ptr::null()) }
    {
        return E_INVALIDARG;
    }
    let wide = unsafe { std::slice::from_raw_parts(args.exe_path, args.exe_path_len) };
    let exe = PathBuf::from(OsString::from_wide(wide));
    match std::panic::catch_unwind(|| {
        match DirectCommand::from_args(std::env::args_os().skip(1)) {
            DirectCommand::NvProfile(options) => {
                let code = crate::nvprofile::direct_command(&exe, options);
                // SAFETY: maintenance mode exits before setting up or entering the title.
                unsafe { ExitProcess(code) }
            }
            DirectCommand::Title(title_args) => initialize(args, &exe, &title_args),
        }
    }) {
        Ok(Ok(())) => 0,
        Ok(Err(error)) => report_startup_error(error),
        Err(_) => {
            let _ = writeln!(std::io::stderr(), "Larp runtime panicked during startup");
            E_FAIL
        }
    }
}

fn report_startup_error(error: anyhow::Error) -> i32 {
    tracing::error!("{error:#}");
    let _ = writeln!(std::io::stderr(), "Larp runtime: {error:#}");
    larp_core::logging::flush(larp_core::logging::FLUSH_LIMIT);
    E_FAIL
}

enum DirectCommand {
    Title(Vec<String>),
    NvProfile(Vec<OsString>),
}

impl DirectCommand {
    fn from_args(args: impl Iterator<Item = OsString>) -> Self {
        let mut args = args.peekable();
        if args.peek().is_some_and(|arg| arg == "nv-profile") {
            args.next();
            Self::NvProfile(args.collect())
        } else {
            // The Windows process command line is already the title's. Mirror it into
            // the same narrow CRT argument hooks the hosted runner provides.
            Self::Title(args.map(|arg| arg.to_string_lossy().into_owned()).collect())
        }
    }
}

fn initialize(args: &NviDirectInitArgsV1, exe: &Path, title_args: &[String]) -> Result<()> {
    ensure!(exe.is_absolute(), "Windows main-image path must be absolute");
    let exe_dir = exe.parent().context("missing executable directory")?;
    set_default("LARP_LOG_FILE", &exe_dir.join("larp-startup.log"));
    let cache_dir = exe_dir.join("cache");
    if cache_dir.join("shaders/shaders.index").is_file() && cache_dir.join("shaders/shaders.data").is_file() {
        set_default("LARP_CACHE_DIR", &cache_dir);
        set_default("LARP_SHADER_PACK_ONLY", "1");
    }
    let tune = exe_dir.join("shader_tune_table.json");
    if tune.is_file() {
        set_default("LARP_SHADER_TUNE_JSON", tune);
    }
    load_profile_switches(exe_dir)?;
    set_default("LARP_REBAR_UPLOADED", "1");
    configure_directstorage(exe_dir);
    crate::initialize_process();
    let game_dir = game_dir(exe_dir)?;
    configure_direct(exe_dir)?;
    larp_core::i18n::initialize(None);
    let active_cfg = larp_hle::settings::lmb_config::resolve_active_path(None);
    larp_gpu::bug_bundle::set_lmb_config_path(active_cfg.clone());
    larp_gpu::bug_bundle::set_runtime_meta_provider(crate::collect_host_runtime_meta);
    larp_hle::settings::lmb_config::set_active_path(active_cfg);
    larp_gpu::progress::init_from_env();
    larp_gpu::progress::emit("starting", 0, 0, "Starting engine...");
    let host = crate::host_name::apply();
    let (stream, card) = crate::run::menu_choices(&game_dir.join("scarlett.exe"), None, None);
    crate::mods::load_xinput()?;
    larp_hle::settings::shader_heap_is(crate::nvprofile::startup_shader_heap(), crate::nvprofile::running_heap_mb);
    let deferred = crate::mods::load_early(host);
    crate::advisor::check();
    crate::thread_policy::start();

    crate::run::run(exe, stream, card, title_args, deferred, DirectTitle {
        module: args.image_base,
        size: args.image_size,
        hal_module: args.hal_module,
        hal_path: module_path(args.hal_module)?,
        game_dir,
    })
}

fn configure_directstorage(exe_dir: &Path) {
    use larp_gpu::ttpf_packs::{PACKS, SEAL};

    const PC_DSTORAGE: &str = "LARP_PC_DSTORAGE";
    const NVDS_PACK: &str = "LARP_NVDS_PACK";

    if std::env::var_os(PC_DSTORAGE).is_none()
        && ["dstorage.dll", "dstoragecore.dll"].into_iter().all(|dll| exe_dir.join(dll).is_file())
    {
        set_default(PC_DSTORAGE, "1");
    }
    if std::env::var_os(PC_DSTORAGE).as_deref() != Some(OsStr::new("1")) {
        return;
    }

    let packs = exe_dir.join("packs");
    if std::env::var_os(NVDS_PACK).is_none()
        && let Some(pack) = [exe_dir.join("nvds.pack"), packs.join("nvds.pack")]
            .into_iter().find(|path| path.is_file())
    {
        set_default(NVDS_PACK, pack);
    }

    if std::env::var_os(PACKS).is_none() {
        let depth = walkdir::WalkDir::new(&packs)
            .min_depth(1)
            .into_iter()
            .filter_map(Result::ok)
            .filter(|entry| entry.file_type().is_file()
                && entry.path().extension().is_some_and(|ext| ext.eq_ignore_ascii_case("txp")))
            .map(|entry| entry.depth())
            .max();
        if let Some(depth) = depth {
            set_default(PACKS, packs);
            if depth == 1 {
                set_default(SEAL, "preflight");
            }
        }
    }
}

const MANIFESTS: [&str; 2] = ["larp-manifest.json", "native-vi-manifest.json"];
const GAME_DIR_FILES: [&str; 2] = ["larp-game-dir.txt", "native-vi-game-dir.txt"];

fn read_first(dir: &Path, names: &[&str]) -> Result<Option<Vec<u8>>> {
    for name in names {
        match std::fs::read(dir.join(name)) {
            Ok(bytes) => return Ok(Some(bytes)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error).with_context(|| format!("reading {name}")),
        }
    }
    Ok(None)
}

fn load_profile_switches(exe_dir: &Path) -> Result<()> {
    let Some(bytes) = read_first(exe_dir, &MANIFESTS)? else {
        return Ok(());
    };
    let manifest: serde_json::Value = serde_json::from_slice(&bytes).context("parsing the installation manifest")?;
    if let Some(switches) = manifest.pointer("/flags/direct_shader_switches").and_then(|v| v.as_object()) {
        for (key, value) in switches {
            let value = value.as_str().context("shader profile switch must be a string")?;
            ensure!(key.starts_with("LARP_")
                && key.bytes().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_')
                && !value.contains('\0'), "invalid shader profile switch {key:?}");
            set_default(key, value);
        }
    }
    Ok(())
}

pub(crate) struct DirectImports<'a>(pub &'a dyn larp_loader::ImportResolver);

impl larp_loader::ImportResolver for DirectImports<'_> {
    fn resolve(&self, dll: &str, symbol: &larp_pe::ImportSymbol) -> larp_loader::Resolution {
        use larp_loader::{Provenance, Resolution};

        if larp_hle::hal_bridge::is_hal_dll(dll) {
            return Resolution::Missing;
        }
        let resolved = self.0.resolve(dll, symbol);
        match resolved {
            Resolution::Found { address, provenance: Provenance::Hle }
                if address == lifecycle::CreateWindowExW as *const () as usize =>
            {
                Resolution::Found { address: create_window_w as *const () as usize, provenance: Provenance::Hle }
            }
            Resolution::Found { address, provenance: Provenance::Hle }
                if address == lifecycle::CreateWindowExA as *const () as usize =>
            {
                Resolution::Found { address: create_window_a as *const () as usize, provenance: Provenance::Hle }
            }
            _ => resolved,
        }
    }
}

macro_rules! direct_window {
    ($name:ident, $create:ident, $text:ty) => {
        extern "system" fn $name(
            ex_style: u32, class: $text, name: $text, style: u32,
            x: i32, y: i32, width: i32, height: i32, parent: HWND,
            menu: wm::HMENU, instance: HINSTANCE, param: *const c_void,
        ) -> HWND {
            let hwnd = lifecycle::$create(
                ex_style, class, name, style, x, y, width, height, parent, menu, instance, param,
            );
            if parent.is_null() && style & wm::WS_CHILD == 0 && !hwnd.is_null() {
                hook_close(hwnd);
            }
            hwnd
        }
    };
}

direct_window!(create_window_a, CreateWindowExA, windows_sys::core::PCSTR);
direct_window!(create_window_w, CreateWindowExW, windows_sys::core::PCWSTR);

static LIFECYCLE_PROCS: LazyLock<Mutex<HashMap<usize, isize>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn hook_close(hwnd: HWND) {
    // SAFETY: the caller just created this window on this thread. The HLE
    // window procedure is already installed and stays alive for this process.
    let previous = unsafe { wm::GetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC) };
    if previous == 0 {
        return;
    }
    let procs = || LIFECYCLE_PROCS.lock().unwrap_or_else(|e| e.into_inner());
    procs().insert(hwnd as usize, previous);
    // SAFETY: this thread owns hwnd, and the previous procedure is recorded.
    let replaced = unsafe {
        wm::SetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC, close_window as *const () as isize)
    };
    if replaced == 0 {
        let error = std::io::Error::last_os_error();
        procs().remove(&(hwnd as usize));
        tracing::warn!(%error, "larp: failed to install WM_CLOSE handler");
    } else if replaced != previous {
        procs().insert(hwnd as usize, replaced);
    }
}

unsafe extern "system" fn close_window(
    hwnd: HWND, message: u32, wparam: WPARAM, lparam: LPARAM,
) -> LRESULT {
    let previous = {
        let mut procs = LIFECYCLE_PROCS.lock().unwrap_or_else(|e| e.into_inner());
        if message == wm::WM_NCDESTROY {
            procs.remove(&(hwnd as usize))
        } else {
            procs.get(&(hwnd as usize)).copied()
        }
    };
    let (message, wparam) = if message == wm::WM_CLOSE {
        (wm::WM_SYSCOMMAND, wm::SC_CLOSE as WPARAM)
    } else {
        (message, wparam)
    };
    // SAFETY: CallWindowProcW accepts the previous procedure or ANSI/Unicode
    // token returned by GetWindowLongPtrW.
    unsafe {
        match previous {
            Some(proc) => wm::CallWindowProcW(std::mem::transmute::<isize, wm::WNDPROC>(proc), hwnd, message, wparam, lparam),
            None => wm::DefWindowProcW(hwnd, message, wparam, lparam),
        }
    }
}

fn stop_after(value: Option<&str>) -> Option<Duration> {
    const MAX_SECONDS: u64 = 86_400;
    let seconds = value?.trim().parse::<u64>().ok()?;
    (seconds != 0).then(|| Duration::from_secs(seconds.min(MAX_SECONDS)))
}

pub(crate) fn start_stop_timer() -> std::io::Result<()> {
    if let Some(delay) = stop_after(std::env::var("LARP_STOP_AFTER_S").ok().as_deref()) {
        std::thread::Builder::new().name("larp-stop".into()).spawn(move || {
            std::thread::sleep(delay);
            tracing::info!("larp: LARP_STOP_AFTER_S elapsed");
            request_timed_shutdown();
        })?;
    }
    Ok(())
}

fn request_timed_shutdown() {
    // Use a message-only window on the timer thread so this also works before the
    // game window exists or while its thread is stalled. HLE owns shutdown.
    let hwnd = lifecycle::CreateWindowExW(
        0, STATIC_CLASS.as_ptr(), std::ptr::null(), 0, 0, 0, 0, 0, wm::HWND_MESSAGE,
        std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null(),
    );
    if hwnd.is_null() {
        tracing::warn!(error = %std::io::Error::last_os_error(), "larp: timed shutdown window failed");
        larp_gpu::pipeline::save_pipeline_cache();
        larp_hle::modules::kernel::exit(0);
    }
    // SAFETY: this thread owns hwnd. The lifecycle starts suspend on a separate thread.
    unsafe {
        wm::SendMessageW(hwnd, wm::WM_SYSCOMMAND, wm::SC_CLOSE as WPARAM, 0);
        wm::DestroyWindow(hwnd);
    }
}

fn set_default(name: &str, value: impl AsRef<OsStr>) {
    if std::env::var_os(name).is_none() {
        // Windows serializes mutations of the process environment.
        unsafe { std::env::set_var(name, value) };
    }
}

fn recorded_game_dir(exe_dir: &Path) -> Result<PathBuf> {
    let Some(bytes) = read_first(exe_dir, &GAME_DIR_FILES)? else {
        return Ok(exe_dir.to_owned());
    };
    let text = String::from_utf8(bytes).context("the recorded game directory is not UTF-8")?;
    Ok(PathBuf::from(text.trim_end_matches(['\r', '\n'])))
}

fn game_dir(exe_dir: &Path) -> Result<PathBuf> {
    let dir = match std::env::var_os("LARP_GAME_DIR").filter(|s| !s.is_empty()) {
        Some(dir) => PathBuf::from(dir),
        None => recorded_game_dir(exe_dir)?,
    };
    ensure!(dir.is_absolute() && dir.is_dir(), "The game directory is missing: {}. Set LARP_GAME_DIR to the installed game directory", dir.display());
    Ok(dir)
}

fn module_path(module: HMODULE) -> Result<PathBuf> {
    let mut path = vec![0_u16; 32768];
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
    ensure!(len != 0 && len < path.len(), "cannot resolve Windows module path");
    Ok(PathBuf::from(OsString::from_wide(&path[..len])))
}

pub(crate) fn title_dlls(
    image: &larp_pe::ImageInfo,
    exe_dir: &Path,
) -> Result<Vec<(String, larp_loader::LoadedImage)>> {
    let mut dlls = Vec::new();
    for name in ["Bink2Scarlett.dll", "libHttpClient.GDK.dll"] {
        if !image.imports.iter().any(|module| module.dll.eq_ignore_ascii_case(name)) {
            continue;
        }
        let path = exe_dir.join(name);
        let wide: Vec<_> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        let module = unsafe { GetModuleHandleW(wide.as_ptr()) };
        ensure!(!module.is_null(), "Windows did not bind the app-local {}", path.display());
        let info = larp_pe::ImageInfo::parse(&std::fs::read(&path)?)?;
        ensure!(info.is_dll(), "{} is not a DLL", path.display());
        // SAFETY: this exact path was statically bound by the main image's loader.
        let dll = unsafe { larp_loader::LoadedImage::from_process_module(module, path.clone(), info) }?;
        dlls.push((name.to_owned(), dll));
    }
    Ok(dlls)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recorded_files_prefer_the_current_name_and_fall_back_to_the_old_one() {
        let dir = std::env::temp_dir().join(format!("larp-recorded-files-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(recorded_game_dir(&dir).unwrap(), dir);
        assert_eq!(read_first(&dir, &MANIFESTS).unwrap(), None);
        std::fs::write(dir.join("native-vi-game-dir.txt"), "C:\\old\r\n").unwrap();
        std::fs::write(dir.join("native-vi-manifest.json"), "old").unwrap();
        assert_eq!(recorded_game_dir(&dir).unwrap(), Path::new("C:\\old"));
        assert_eq!(read_first(&dir, &MANIFESTS).unwrap().as_deref(), Some(&b"old"[..]));
        std::fs::write(dir.join("larp-game-dir.txt"), "C:\\new\n").unwrap();
        std::fs::write(dir.join("larp-manifest.json"), "new").unwrap();
        assert_eq!(recorded_game_dir(&dir).unwrap(), Path::new("C:\\new"));
        assert_eq!(read_first(&dir, &MANIFESTS).unwrap().as_deref(), Some(&b"new"[..]));
        std::fs::remove_dir_all(dir).unwrap();
    }
    use std::ffi::CStr;

    #[test]
    fn direct_title_flags_reach_the_title_crt_in_order() {
        use larp_hle::modules::kernel::{__p___argc, __p___argv, set_title_args};

        let args = ["-skipToIIS", "--scene", "scene with spaces", "nv-profile", ""];
        let DirectCommand::Title(title_args) = DirectCommand::from_args(args.into_iter().map(Into::into)) else {
            panic!("title flags were interpreted as a runtime command");
        };
        set_title_args(Path::new("larp.exe"), &title_args);
        // SAFETY: set_title_args installed a CRT vector with argc entries and a null terminator.
        let argv = unsafe {
            let count = *__p___argc() as usize;
            let argv = *__p___argv();
            assert!((*argv.add(count)).is_null());
            std::slice::from_raw_parts(argv, count)
                .iter().map(|&arg| CStr::from_ptr(arg).to_str().unwrap()).collect::<Vec<_>>()
        };
        assert_eq!(argv, ["larp.exe", "-skipToIIS", "--scene", "scene with spaces", "nv-profile", ""]);
        let DirectCommand::NvProfile(options) =
            DirectCommand::from_args(["nv-profile", "--status"].into_iter().map(Into::into))
        else {
            panic!("a leading nv-profile should be handled before the title");
        };
        assert_eq!(options, ["--status"]);
    }

    #[test]
    fn direct_storage_discovery_honors_app_local_files_and_overrides() {
        use larp_gpu::ttpf_packs::{PACKS, SEAL};
        const SCENARIO: &str = "LARP_TEST_DIRECT_STORAGE_SCENARIO";
        const PC: &str = "LARP_PC_DSTORAGE";
        const NVDS: &str = "LARP_NVDS_PACK";

        if let Ok(mode) = std::env::var(SCENARIO) {
            let dir = std::env::temp_dir().join(format!("larp-direct-storage-{}-{mode}", std::process::id()));
            let packs = dir.join("packs");
            std::fs::create_dir_all(&packs).unwrap();
            std::fs::write(dir.join("dstorage.dll"), []).unwrap();
            if mode != "missing-core" {
                std::fs::write(dir.join("dstoragecore.dll"), []).unwrap();
            }
            std::fs::write(packs.join("nvds.pack"), []).unwrap();
            if mode == "local" {
                std::fs::write(dir.join("nvds.pack"), []).unwrap();
            }
            if mode == "missing-txp" {
                std::fs::create_dir(packs.join("texture.txp")).unwrap();
            } else if matches!(mode.as_str(), "nested" | "mixed") {
                let inner = packs.join("data").join("textures");
                std::fs::create_dir_all(&inner).unwrap();
                std::fs::write(inner.join("texture.TXP"), []).unwrap();
                if mode == "mixed" {
                    std::fs::write(packs.join("other.txp"), []).unwrap();
                }
            } else {
                std::fs::write(packs.join("texture.TXP"), []).unwrap();
            }

            configure_directstorage(&dir);
            std::fs::remove_dir_all(&dir).unwrap();

            let value = |key| std::env::var_os(key);
            match mode.as_str() {
                "missing-core" | "off" => {
                    assert_eq!(value(PC), (mode == "off").then(|| "0".into()));
                    assert_eq!(value(NVDS), None);
                    assert_eq!(value(PACKS), None);
                    assert_eq!(value(SEAL), None);
                }
                "overrides" => {
                    assert_eq!(value(PC), Some("1".into()));
                    assert_eq!(value(NVDS), Some("caller.pack".into()));
                    assert_eq!(value(PACKS), Some("caller-packs".into()));
                    assert_eq!(value(SEAL), None);
                }
                _ => {
                    assert_eq!(value(PC), Some("1".into()));
                    let nvds = if mode == "local" { dir.join("nvds.pack") } else { packs.join("nvds.pack") };
                    assert_eq!(value(NVDS), Some(nvds.into_os_string()));
                    assert_eq!(value(PACKS), (mode != "missing-txp").then(|| packs.into_os_string()));
                    let seal = match mode.as_str() {
                        "missing-txp" | "nested" | "mixed" => None,
                        "seal-override" => Some("0".into()),
                        _ => Some("preflight".into()),
                    };
                    assert_eq!(value(SEAL), seal);
                }
            }
            return;
        }
        for mode in ["local", "nested", "mixed", "missing-core", "missing-txp", "off", "overrides", "seal-override"] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child.args(["--exact", "direct::tests::direct_storage_discovery_honors_app_local_files_and_overrides"]);
            child.env(SCENARIO, mode);
            for key in [PC, NVDS, PACKS, SEAL] {
                child.env_remove(key);
            }
            match mode {
                "off" => { child.env(PC, "0"); }
                "overrides" => { child.env(PC, "1").env(NVDS, "caller.pack").env(PACKS, "caller-packs"); }
                "seal-override" => { child.env(SEAL, "0"); }
                _ => {}
            }
            let output = child.output().unwrap();
            assert!(output.status.success(), "{mode}: {}", String::from_utf8_lossy(&output.stdout));
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
        }
    }

    fn no_system_probe() -> bool {
        panic!("the system runtime is only probed when the SDK configuration is unavailable")
    }

    #[test]
    fn an_available_sdk_configuration_selects_the_app_local_runtime() {
        let applied = std::cell::Cell::new(0);
        let apply = |version| {
            applied.set(version);
            Ok(())
        };
        assert_eq!(select_runtime(Ok(621), apply, no_system_probe).unwrap(), D3d12Runtime::AppLocal);
        assert_eq!(applied.get(), 621);
    }

    #[test]
    fn a_refused_app_local_runtime_stays_an_error_and_is_no_windows_update_advice() {
        let refuse = |_: u32| Err(anyhow::anyhow!("creating the app-local D3D12 device factory"));
        let error = select_runtime(Ok(621), refuse, no_system_probe).unwrap_err();
        assert_eq!(format!("{error:#}"), "creating the app-local D3D12 device factory");
    }

    #[test]
    fn without_the_sdk_configuration_a_capable_system_runtime_is_used() {
        let apply = |_: ID3D12SDKConfiguration1| panic!("nothing to apply");
        assert_eq!(select_runtime(sdk_configuration(None), apply, || true).unwrap(), D3d12Runtime::System);
    }

    #[test]
    fn an_older_windows_without_enhanced_barriers_is_told_which_update_it_needs() {
        const CHILD: &str = "NVI_TEST_DIRECT_WINDOWS_UPDATE";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "direct::tests::an_older_windows_without_enhanced_barriers_is_told_which_update_it_needs"])
                .env(CHILD, "1")
                .env("LARP_LOG", "error")
                .env("LARP_LOG_SYNC", "1")
                .env_remove("LARP_LOG_FILE")
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{}\n{stderr}", String::from_utf8_lossy(&output.stdout));
            assert!(stderr.lines().any(|line| line.contains("ERROR") && line.contains("Windows Update")), "{stderr}");
            assert!(stderr.contains("Larp runtime: This version of Windows is too old"), "{stderr}");
            return;
        }
        larp_core::logging::init();
        let apply = |_: ID3D12SDKConfiguration1| panic!("nothing to apply");
        let error = select_runtime(sdk_configuration(None), apply, || false).unwrap_err();
        let text = format!("{error:#}");
        for part in ["Windows Update", "Windows 10 needs version 22H2 (build 19045)", "Windows 11 version 22H2", "D3D12GetInterface"] {
            assert!(text.contains(part), "{part}: {text}");
        }
        assert!(!text.contains("  "), "{text}");
        assert_eq!(report_startup_error(error), E_FAIL);
    }

    #[test]
    fn a_get_interface_that_refuses_or_returns_nothing_is_an_unavailable_configuration() {
        unsafe extern "system" fn refuses(_: *const GUID, _: *const GUID, _: *mut *mut c_void) -> HRESULT {
            windows::Win32::Foundation::E_NOINTERFACE
        }
        unsafe extern "system" fn returns_nothing(clsid: *const GUID, iid: *const GUID, _: *mut *mut c_void) -> HRESULT {
            assert_eq!(unsafe { (*clsid, *iid) }, (CLSID_D3D12SDKConfiguration, ID3D12SDKConfiguration1::IID));
            HRESULT(0)
        }
        for get_interface in [refuses as GetInterface, returns_nothing] {
            let error = sdk_configuration(Some(get_interface)).unwrap_err();
            assert!(format!("{error:#}").contains("ID3D12SDKConfiguration1"), "{error:#}");
        }
    }

    #[test]
    fn a_cold_start_loads_d3d12_and_finds_get_interface() {
        const CHILD: &str = "NVI_TEST_DIRECT_COLD_D3D12";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "direct::tests::a_cold_start_loads_d3d12_and_finds_get_interface"])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&output.stderr));
            assert!(stdout.contains("1 passed"), "{stdout}");
            return;
        }
        let resident = || unsafe { GetModuleHandleW(windows_sys::w!("d3d12.dll")) };
        assert!(resident().is_null(), "d3d12.dll was loaded before its first use");
        let get_interface = d3d12_get_interface().expect("D3D12GetInterface");
        assert!(!resident().is_null());
        assert_eq!(resident(), system_d3d12());
        assert_eq!(d3d12_get_interface().map(|f| f as usize), Some(get_interface as usize));
    }

    #[test]
    fn direct_stop_timer_parses_positive_seconds_and_caps_one_day() {
        for value in [None, Some(""), Some("0"), Some("-1"), Some("bad")] {
            assert_eq!(stop_after(value), None);
        }
        assert_eq!(stop_after(Some(" 12 ")), Some(Duration::from_secs(12)));
        assert_eq!(stop_after(Some("86400")), Some(Duration::from_secs(86_400)));
        assert_eq!(stop_after(Some("18446744073709551615")), Some(Duration::from_secs(86_400)));
    }

    #[test]
    fn direct_shutdown_flushes_exit_summaries() {
        for mode in ["window", "timer"] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "direct::tests::direct_exit_child", "--nocapture"])
                .env("NVI_TEST_DIRECT_EXIT", mode)
                .env("LARP_STOP_AFTER_S", "1")
                .env("LARP_SHADER_PACK_ONLY", "1")
                .env("LARP_LOG", "info")
                .env_remove("LARP_LOG_SYNC")
                .env_remove("LARP_LOG_FILE")
                .env_remove("LARP_PGO_STOP_FILE")
                .output().unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.code(), Some(0), "{mode}: {stderr}");
            assert!(stderr.contains("title: constraining then suspending"), "{mode}: {stderr}");
            assert!(stderr.contains("shader_pack_only: hits=0 misses=0"), "{mode}: {stderr}");
            assert!(stderr.contains("direct test exit summary"), "{mode}: {stderr}");
        }
    }

    #[test]
    fn direct_exit_child() {
        let Ok(mode) = std::env::var("NVI_TEST_DIRECT_EXIT") else { return };
        larp_core::logging::init();
        lifecycle::log_at_exit(|| tracing::info!("direct test exit summary"));
        if mode == "window" {
            let hwnd = create_window_a(
                0, c"STATIC".as_ptr().cast(), std::ptr::null(), 0, 0, 0, 0, 0,
                std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null(),
            );
            assert!(!hwnd.is_null());
            // SAFETY: the test owns this window on the calling thread.
            unsafe { wm::SendMessageW(hwnd, wm::WM_CLOSE, 0, 0) };
        } else {
            start_stop_timer().unwrap();
        }
        std::thread::sleep(Duration::from_secs(5));
        panic!("direct exit did not terminate the test process");
    }
}

const D3D12_NEEDS_WINDOWS_UPDATE: &str = "This version of Windows is too old for the Direct3D 12 features the game \
needs (Agility SDK runtime selection and enhanced barriers). Open Settings > Windows Update and install every update: \
Windows 10 needs version 22H2 (build 19045) with its latest cumulative update. If this message stays after that, \
update to Windows 11 version 22H2 or newer. Then update the graphics driver and start the game again.";

type GetInterface = unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut c_void) -> HRESULT;

#[derive(Debug, PartialEq)]
enum D3d12Runtime {
    AppLocal,
    System,
}

fn system_d3d12() -> HMODULE {
    static MODULE: OnceLock<usize> = OnceLock::new();
    *MODULE.get_or_init(|| unsafe {
        LoadLibraryExW(windows_sys::w!("d3d12.dll"), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) as usize
    }) as HMODULE
}

fn d3d12_get_interface() -> Option<GetInterface> {
    unsafe {
        let d3d12 = system_d3d12();
        if d3d12.is_null() {
            return None;
        }
        GetProcAddress(d3d12, c"D3D12GetInterface".as_ptr().cast())
            .map(|proc| std::mem::transmute::<unsafe extern "system" fn() -> isize, GetInterface>(proc))
    }
}

fn sdk_configuration(get_interface: Option<GetInterface>) -> Result<ID3D12SDKConfiguration1> {
    let get_interface = get_interface.context("d3d12.dll does not export D3D12GetInterface")?;
    let mut sdk = std::ptr::null_mut();
    unsafe {
        get_interface(&CLSID_D3D12SDKConfiguration, &ID3D12SDKConfiguration1::IID, &mut sdk)
            .ok()
            .context("D3D12GetInterface has no ID3D12SDKConfiguration1")?;
        ensure!(!sdk.is_null(), "D3D12GetInterface returned no ID3D12SDKConfiguration1");
        Ok(ID3D12SDKConfiguration1::from_raw(sdk))
    }
}

fn select_runtime<S>(
    configuration: Result<S>,
    apply: impl FnOnce(S) -> Result<()>,
    system_has_enhanced_barriers: impl FnOnce() -> bool,
) -> Result<D3d12Runtime> {
    match configuration {
        Ok(sdk) => apply(sdk).map(|()| D3d12Runtime::AppLocal),
        Err(error) if system_has_enhanced_barriers() => {
            tracing::warn!(error = format_args!("{error:#}"), "D3D12 runtime: app-local SDK unavailable, using Windows' own");
            Ok(D3d12Runtime::System)
        }
        Err(error) => Err(error.context(D3D12_NEEDS_WINDOWS_UPDATE)),
    }
}

pub(crate) fn configure_direct(exe_dir: &Path) -> Result<()> {
    let off = std::env::var("LARP_AGILITY").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "system"));
    let core = exe_dir.join("D3D12").join("D3D12Core.dll");
    if off || !core.is_file() {
        return Ok(());
    }
    let version = crate::agility::agility_version(&std::fs::read(&core)?).context("invalid app-local D3D12Core.dll")?;
    if version <= crate::agility::os_runtime() {
        return Ok(());
    }
    let apply = |sdk: ID3D12SDKConfiguration1| {
        // SAFETY: apply the factory configuration before creating any D3D12 device.
        unsafe {
            let factory: ID3D12DeviceFactory = sdk
                .CreateDeviceFactory(version, windows::core::PCSTR(c".\\D3D12\\".as_ptr().cast()))
                .context("creating the app-local D3D12 device factory")?;
            factory.ApplyToGlobalState().context("selecting the app-local D3D12 SDK")
        }
    };
    select_runtime(
        sdk_configuration(d3d12_get_interface()),
        apply,
        larp_gpu::device::Device::system_d3d12_has_enhanced_barriers,
    )
    .map(drop)
}
