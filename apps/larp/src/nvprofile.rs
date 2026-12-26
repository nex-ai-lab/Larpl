//! `larp nv-profile`: NVIDIA's shader heap for the game, through the driver's own profiles.
//!
//! NVIDIA driver profile helper (GPL-3.0-or-later).
//! The driver keeps the compiled code of every pipeline in a heap of 512 MiB by default.
//! Setting `0x001ABC0F` to 1024 or 2048 MiB prevents `0x887A0005` (`-2005270523`) Device Lost
//! crashes without needing NVIDIA Profile Inspector manually.

use std::ffi::{OsString, c_void};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

/// The driver setting: the size of the shader heap, in bytes (a DWORD).
pub const SHADER_HEAP_SETTING: u32 = 0x001A_BC0F;
/// The driver setting: the folder of the driver's own shader disk cache (a string).
pub const SHADER_DISK_CACHE_PATH_SETTING: u32 = 0x0019_9FFF;
/// The driver setting: the most the driver's shader disk cache keeps, MiB (a DWORD).
pub const SHADER_DISK_CACHE_MAX_SIZE_SETTING: u32 = 0x00AC_8497;
/// No limit on the driver's shader disk cache.
pub const SHADER_DISK_CACHE_UNLIMITED: u32 = u32::MAX;
/// The smallest and largest finite disk cache sizes accepted, MiB.
pub const MIN_DXCACHE_MB: u32 = 4096;
pub const MAX_DXCACHE_MB: u32 = 1_048_576;
/// The disk cache size set with the folder unless another is asked for, MiB.
pub const DEFAULT_DXCACHE_MB: u32 = 16384;
/// Our profile's name.
pub const PROFILE: &str = "Larp (shader heap)";
/// The sizes offered, MiB.
pub const SIZES_MB: [u32; 2] = [1024, 2048];
/// The minimum NVIDIA shader heap required for stable runtime operation, MiB.
pub const REQUIRED_HEAP_MB: u32 = 2048;
/// Known shipping engine executable file names that share a release `bin\` folder.
const KNOWN_ENGINE_EXES: [&str; 3] = ["larp.exe", "larp-znver5.exe", "larp-alderlake.exe"];

const MAX_DXCACHE_DIR_UTF16: usize = 230;
const NVDRS_DWORD_TYPE: u32 = 0;
const NVDRS_WSTRING_TYPE: u32 = 3;
const DRIVE_FIXED: u32 = 3;
const DRIVE_RAMDISK: u32 = 6;

const UNICODE_LEN: usize = 2048;
type Unicode = [u16; UNICODE_LEN];

const OK: i32 = 0;
const SETTING_NOT_FOUND: i32 = -160;
const PROFILE_NOT_FOUND: i32 = -163;
const EXECUTABLE_NOT_FOUND: i32 = -166;
const EXECUTABLE_PATH_IS_AMBIGUOUS: i32 = -182;
const INVALID_USER_PRIVILEGE: i32 = -137;

/// Returned when NVIDIA DRS refuses a write because the process is not elevated.
#[derive(Debug)]
pub struct AdminPrivilegeRequired {
    call: String,
    status: i32,
    manual_command: String,
}

impl std::fmt::Display for AdminPrivilegeRequired {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}: the driver refused the change ({}): run this from an administrator prompt (right-click Terminal or PowerShell, Run as administrator):\n  {}",
            self.call, self.status, self.manual_command
        )
    }
}

impl std::error::Error for AdminPrivilegeRequired {}

/// True when `err` represents an NvAPI `INVALID_USER_PRIVILEGE` (`-137`) failure.
pub fn is_admin_required_error(err: &anyhow::Error) -> bool {
    err.downcast_ref::<AdminPrivilegeRequired>().is_some()
}

/// Formats an exact, copy-pasteable Administrator PowerShell command targeting
/// `exe_path`'s actual folder and executable filename (never a hardcoded version folder).
fn manual_powershell_command(exe_path: Option<&Path>, mb: u32, heap_only: bool) -> String {
    manual_powershell_command_from_str(exe_path.and_then(Path::to_str), mb, heap_only)
}

fn manual_powershell_command_from_str(exe_path: Option<&str>, mb: u32, heap_only: bool) -> String {
    let stripped = exe_path
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.strip_prefix(r"\\?\").unwrap_or(s));
    let (bin_dir, exe_leaf) = match stripped {
        Some(path) => match path.rsplit_once(['\\', '/']) {
            Some((dir, leaf)) if !dir.is_empty() && !leaf.is_empty() => (dir, leaf),
            _ => (r"<your-extracted-folder>\bin", path),
        },
        None => (r"<your-extracted-folder>\bin", "larp.exe"),
    };
    let quoted_dir = if bin_dir.contains(['"', '$', '`']) {
        format!("'{}'", bin_dir.replace('\'', "''"))
    } else {
        format!("\"{bin_dir}\"")
    };
    let exe_call = if exe_leaf
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        format!(r".\{exe_leaf}")
    } else {
        format!("& '.\\{}'", exe_leaf.replace('\'', "''"))
    };
    let heap_flag = if heap_only { " --heap-only" } else { "" };
    format!("Set-Location -LiteralPath {quoted_dir}; {exe_call} nv-profile --mb {mb}{heap_flag}")
}

/// What a refused write of the driver's settings says to the user: NvAPI
/// answers [`INVALID_USER_PRIVILEGE`] outside an administrator prompt, and
/// depending on the driver it does so already at the first write (setting,
/// profile, application), not only when the session is saved.
fn write_failed(call: &str, status: i32) -> anyhow::Error {
    if status == INVALID_USER_PRIVILEGE {
        let running = std::env::current_exe().ok();
        anyhow::Error::new(AdminPrivilegeRequired {
            call: call.to_owned(),
            status,
            manual_command: manual_powershell_command(running.as_deref(), REQUIRED_HEAP_MB, true),
        })
    } else {
        anyhow::anyhow!("{call} failed ({status})")
    }
}

const fn version<T>(v: u32) -> u32 {
    size_of::<T>() as u32 | (v << 16)
}

#[repr(C)]
struct Profile {
    version: u32,
    name: Unicode,
    gpu_support: u32,
    is_predefined: u32,
    num_apps: u32,
    num_settings: u32,
}

#[repr(C)]
struct Application {
    version: u32,
    is_predefined: u32,
    app_name: Unicode,
    friendly_name: Unicode,
    launcher: Unicode,
}

#[repr(C)]
struct Setting {
    version: u32,
    name: Unicode,
    id: u32,
    kind: u32,
    location: u32,
    is_current_predefined: u32,
    is_predefined_valid: u32,
    predefined: [u8; 4100],
    current: [u8; 4100],
}

const _: () = assert!(size_of::<Profile>() == 4116);
const _: () = assert!(size_of::<Application>() == 12296);
const _: () = assert!(size_of::<Setting>() == 12320);

fn unicode(s: &str) -> Box<Unicode> {
    let mut out = Box::new([0u16; UNICODE_LEN]);
    for (slot, unit) in out.iter_mut().take(UNICODE_LEN - 1).zip(s.encode_utf16()) {
        *slot = unit;
    }
    out
}

fn from_unicode(s: &Unicode) -> String {
    let end = s.iter().position(|&c| c == 0).unwrap_or(s.len());
    String::from_utf16_lossy(&s[..end])
}

fn zeroed<T>() -> Box<T> {
    // SAFETY: every structure here is plain integers and arrays of them; all zero is valid.
    unsafe { Box::new(std::mem::zeroed()) }
}

fn encode_wstring(s: &str, dst: &mut [u8; 4100]) -> Result<()> {
    if s.contains('\0') {
        bail!("string setting contains an interior NUL");
    }
    let units: Vec<u16> = s.encode_utf16().collect();
    if units.len() >= UNICODE_LEN {
        bail!("string setting exceeds {UNICODE_LEN}-unit NUL-terminated buffer");
    }
    dst.fill(0);
    for (idx, unit) in units.into_iter().enumerate() {
        dst[idx * 2..idx * 2 + 2].copy_from_slice(&unit.to_le_bytes());
    }
    Ok(())
}

fn normalize_dxcache_dir(raw: &str) -> Result<(String, char)> {
    use std::path::{Component, Prefix};

    if raw.is_empty() {
        bail!("DXCache directory path cannot be empty");
    }
    if raw.contains('\0') {
        bail!("DXCache directory path cannot contain NUL");
    }
    if raw.starts_with('%') {
        bail!("NVIDIA's NvMemMapStoragex.dll requires a literal local drive path, not an unexpanded %ENVVAR%");
    }
    let s = raw.replace('/', "\\");
    if s.starts_with(r"\\?\") && s.split('\\').any(|part| part.ends_with(['.', ' '])) {
        bail!("stripping the verbatim path prefix would change the directory path");
    }
    if s.split('\\').any(|part| part == "." || part == "..") {
        bail!("NVIDIA DXCache directory path cannot contain '.' or '..' components");
    }
    let path = Path::new(&s);
    let mut components = path.components();
    let drive = match (components.next(), components.next()) {
        (Some(Component::Prefix(p)), Some(Component::RootDir)) => match p.kind() {
            Prefix::Disk(b) | Prefix::VerbatimDisk(b) => char::from(b).to_ascii_uppercase(),
            Prefix::UNC(_, _) | Prefix::VerbatimUNC(_, _) => {
                bail!("NVIDIA DXCache directory must be on a local fixed drive, not a UNC share")
            }
            _ => bail!("NVIDIA DXCache directory must be a local DOS drive path (e.g. C:\\path\\to\\dir)"),
        },
        _ => bail!("NVIDIA DXCache directory must be an absolute local drive path (e.g. C:\\path\\to\\dir)"),
    };
    let mut segments = Vec::new();
    for comp in components {
        match comp {
            Component::Normal(seg) => segments.push(seg.to_str().context("DXCache directory path is not valid Unicode")?),
            _ => bail!("unexpected path component in DXCache directory"),
        }
    }
    if segments.is_empty() {
        bail!("refusing to place NVIDIA DXCache directly at drive root {drive}:\\; use a dedicated subdirectory");
    }
    let normalized = format!("{drive}:\\{}", segments.join("\\"));
    let utf16_len = normalized.encode_utf16().count();
    if utf16_len > MAX_DXCACHE_DIR_UTF16 {
        bail!(
            "NVIDIA DXCache directory path is {utf16_len} UTF-16 units (max {MAX_DXCACHE_DIR_UTF16} so .nvph paths fit the driver's buffer)"
        );
    }
    Ok((normalized, drive))
}

fn check_fixed_drive(drive: char) -> Result<()> {
    unsafe extern "system" {
        fn GetDriveTypeW(lp_root_path_name: *const u16) -> u32;
    }
    let root = [drive as u16, u16::from(b':'), u16::from(b'\\'), 0];
    let kind = unsafe { GetDriveTypeW(root.as_ptr()) };
    if kind != DRIVE_FIXED && kind != DRIVE_RAMDISK {
        bail!(
            "drive {drive}:\\ is not a fixed local or RAM disk (GetDriveTypeW={kind}); NVIDIA DXCache refuses removable/network drives"
        );
    }
    Ok(())
}

fn dxcache_dir(var: impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    if var("LARP_CACHE_DIR").is_some() {
        return None;
    }
    let local = PathBuf::from(var("LOCALAPPDATA").filter(|v| !v.is_empty())?);
    Some(local.join("larp-epoch3-frontier").join("cache-v06").join("dxcache"))
}

fn prepare_dxcache_dir(path: &Path) -> Result<String> {
    let abs = std::path::absolute(path).with_context(|| format!("resolving DXCache directory {}", path.display()))?;
    let abs = abs.to_str().context("resolved DXCache directory path is not valid Unicode")?;
    let (normalized, drive) = normalize_dxcache_dir(abs)?;
    larp_core::ensure_outside_repo(Path::new(&normalized))?;
    check_fixed_drive(drive)?;
    std::fs::create_dir_all(&normalized).with_context(|| format!("creating NVIDIA DXCache directory {normalized}"))?;
    Ok(normalized)
}

fn default_dxcache_cap(isolated: bool, settings: &[(u32, u32)]) -> Option<(u32, u32)> {
    (isolated && !settings.iter().any(|&(id, _)| id == SHADER_DISK_CACHE_MAX_SIZE_SETTING))
        .then_some((SHADER_DISK_CACHE_MAX_SIZE_SETTING, DEFAULT_DXCACHE_MB))
}

fn driver_dwords(run_cache_set: bool, isolated: bool, settings: &[(u32, u32)]) -> Vec<(u32, u32)> {
    settings
        .iter()
        .copied()
        .filter(|&(id, _)| !(run_cache_set && id == SHADER_DISK_CACHE_MAX_SIZE_SETTING))
        .chain(default_dxcache_cap(isolated, settings))
        .collect()
}

pub fn bytes_of(mb: u32) -> u32 {
    mb << 20
}

/// Resolves the ordered, case-insensitively deduplicated executable list for
/// `nv-profile`, defaulting first to the actual running executable filename
/// (e.g. `larp-znver5.exe` when invoked as `larp-znver5.exe`), followed by
/// `larp.exe` and any explicit `--exe` additions.
pub fn exe_names(own: Option<&str>, extra: &[String]) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    let candidates = own
        .into_iter()
        .chain(std::iter::once("larp.exe"))
        .chain(extra.iter().map(String::as_str));
    for name in candidates {
        let name = name.rsplit(['\\', '/']).next().unwrap_or(name).trim();
        if name.is_empty() {
            continue;
        }
        let name = if name.to_ascii_lowercase().ends_with(".exe") {
            name.to_owned()
        } else {
            format!("{name}.exe")
        };
        if !names.iter().any(|n| n.eq_ignore_ascii_case(&name)) {
            names.push(name);
        }
    }
    names
}

/// Executable list for `nv-profile --mb <MB>`: starts with [`exe_names`] (actual
/// running exe first, then `larp.exe` and any explicit `--exe` args) and also
/// includes any sibling engine binaries (`larp-znver5.exe`, `larp-alderlake.exe`,
/// `larp.exe`) present beside `running` so one admin run covers the whole install.
pub fn install_exe_names(running: Option<&Path>, extra: &[String]) -> Vec<String> {
    let own = running
        .and_then(Path::file_name)
        .and_then(|n| n.to_str());
    let mut names = exe_names(own, extra);
    if let Some(dir) = running.and_then(Path::parent) {
        for cand in KNOWN_ENGINE_EXES {
            if dir.join(cand).is_file()
                && !names.iter().any(|n| n.eq_ignore_ascii_case(cand))
            {
                names.push(cand.to_owned());
            }
        }
    }
    names
}

type Session = *mut c_void;
type Handle = *mut c_void;

struct Api {
    create_session: unsafe extern "C" fn(*mut Session) -> i32,
    destroy_session: unsafe extern "C" fn(Session) -> i32,
    load_settings: unsafe extern "C" fn(Session) -> i32,
    save_settings: unsafe extern "C" fn(Session) -> i32,
    find_profile: unsafe extern "C" fn(Session, *const u16, *mut Handle) -> i32,
    create_profile: unsafe extern "C" fn(Session, *mut Profile, *mut Handle) -> i32,
    delete_profile: unsafe extern "C" fn(Session, Handle) -> i32,
    create_application: unsafe extern "C" fn(Session, Handle, *mut Application) -> i32,
    find_application: unsafe extern "C" fn(Session, *const u16, *mut Handle, *mut Application) -> i32,
    set_setting: unsafe extern "C" fn(Session, Handle, *mut Setting) -> i32,
    get_setting: unsafe extern "C" fn(Session, Handle, u32, *mut Setting) -> i32,
    get_base_profile: unsafe extern "C" fn(Session, *mut Handle) -> i32,
    get_profile_info: unsafe extern "C" fn(Session, Handle, *mut Profile) -> i32,
}

impl Api {
    fn load() -> Result<Self> {
        use windows_sys::Win32::System::LibraryLoader::{
            GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
        };
        let name: Vec<u16> = "nvapi64.dll\0".encode_utf16().collect();
        let module = unsafe {
            LoadLibraryExW(
                name.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        if module.is_null() {
            bail!("nvapi64.dll is not on this PC: no NVIDIA driver, nothing to do");
        }
        let query = unsafe { GetProcAddress(module, c"nvapi_QueryInterface".as_ptr().cast()) }
            .context("nvapi64.dll has no nvapi_QueryInterface")?;
        let query: unsafe extern "C" fn(u32) -> *mut c_void = unsafe { std::mem::transmute(query) };
        let get = |id: u32, what: &str| -> Result<*mut c_void> {
            let f = unsafe { query(id) };
            if f.is_null() {
                bail!("this NVIDIA driver does not give {what}")
            } else {
                Ok(f)
            }
        };
        let initialize = get(0x0150_E828, "NvAPI_Initialize")?;
        let status =
            unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> i32>(initialize)() };
        if status != OK {
            bail!("NvAPI_Initialize failed ({status}): no NVIDIA card in use?");
        }
        unsafe {
            Ok(Self {
                create_session: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut Session) -> i32>(get(0x0694_D52E, "NvAPI_DRS_CreateSession")?),
                destroy_session: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session) -> i32>(get(0xDAD9_CFF8, "NvAPI_DRS_DestroySession")?),
                load_settings: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session) -> i32>(get(0x375D_BD6B, "NvAPI_DRS_LoadSettings")?),
                save_settings: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session) -> i32>(get(0xFCBC_7E14, "NvAPI_DRS_SaveSettings")?),
                find_profile: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, *const u16, *mut Handle) -> i32>(get(0x7E4A_9A0B, "NvAPI_DRS_FindProfileByName")?),
                create_profile: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, *mut Profile, *mut Handle) -> i32>(get(0xCC17_6068, "NvAPI_DRS_CreateProfile")?),
                delete_profile: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, Handle) -> i32>(get(0x1709_3206, "NvAPI_DRS_DeleteProfile")?),
                create_application: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, Handle, *mut Application) -> i32>(get(0x4347_A9DE, "NvAPI_DRS_CreateApplication")?),
                find_application: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, *const u16, *mut Handle, *mut Application) -> i32>(get(0xEEE5_66B2, "NvAPI_DRS_FindApplicationByName")?),
                set_setting: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, Handle, *mut Setting) -> i32>(get(0x577D_D202, "NvAPI_DRS_SetSetting")?),
                get_setting: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, Handle, u32, *mut Setting) -> i32>(get(0x73BF_8338, "NvAPI_DRS_GetSetting")?),
                get_base_profile: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, *mut Handle) -> i32>(get(0xDA84_66A0, "NvAPI_DRS_GetBaseProfile")?),
                get_profile_info: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, Handle, *mut Profile) -> i32>(get(0x61CD_6FD6, "NvAPI_DRS_GetProfileInfo")?),
            })
        }
    }
}

struct Drs {
    api: Api,
    session: Session,
}

impl Drs {
    fn open() -> Result<Self> {
        let api = Api::load()?;
        let mut session: Session = std::ptr::null_mut();
        let status = unsafe { (api.create_session)(&mut session) };
        if status != OK {
            bail!("NvAPI_DRS_CreateSession failed ({status})");
        }
        let drs = Self { api, session };
        let status = unsafe { (drs.api.load_settings)(drs.session) };
        if status != OK {
            bail!("NvAPI_DRS_LoadSettings failed ({status})");
        }
        Ok(drs)
    }

    fn find_profile(&self, name: &str) -> Result<Option<Handle>> {
        let name = unicode(name);
        let mut handle: Handle = std::ptr::null_mut();
        match unsafe { (self.api.find_profile)(self.session, name.as_ptr(), &mut handle) } {
            OK => Ok(Some(handle)),
            PROFILE_NOT_FOUND => Ok(None),
            status => bail!("NvAPI_DRS_FindProfileByName failed ({status})"),
        }
    }

    fn profile_of(&self, exe: &str) -> Result<Option<(Handle, String)>> {
        let name = unicode(exe);
        let mut handle: Handle = std::ptr::null_mut();
        let mut app = zeroed::<Application>();
        app.version = version::<Application>(1);
        match unsafe { (self.api.find_application)(self.session, name.as_ptr(), &mut handle, &mut *app) } {
            OK => Ok(Some((handle, self.profile_name(handle)?))),
            EXECUTABLE_NOT_FOUND | EXECUTABLE_PATH_IS_AMBIGUOUS => Ok(None),
            status => bail!("NvAPI_DRS_FindApplicationByName({exe}) failed ({status})"),
        }
    }

    fn profile_for_exe(&self, exe: &str) -> Result<Option<(Handle, String)>> {
        if let Some(profile) = self.profile_of(exe)? {
            return Ok(Some(profile));
        }
        match exe_path(exe) {
            Some(path) => self.profile_of(&path),
            None => Ok(None),
        }
    }

    fn base_profile(&self) -> Result<Handle> {
        let mut handle = std::ptr::null_mut();
        match unsafe { (self.api.get_base_profile)(self.session, &mut handle) } {
            OK => Ok(handle),
            status => bail!("NvAPI_DRS_GetBaseProfile failed ({status})"),
        }
    }

    fn profile_name(&self, handle: Handle) -> Result<String> {
        let mut info = zeroed::<Profile>();
        info.version = version::<Profile>(1);
        let status = unsafe { (self.api.get_profile_info)(self.session, handle, &mut *info) };
        if status != OK {
            bail!("NvAPI_DRS_GetProfileInfo failed ({status})");
        }
        Ok(from_unicode(&info.name))
    }

    fn heap(&self, profile: Handle) -> Result<Option<u32>> {
        let mut setting = zeroed::<Setting>();
        setting.version = version::<Setting>(1);
        match unsafe {
            (self.api.get_setting)(self.session, profile, SHADER_HEAP_SETTING, &mut *setting)
        } {
            OK => Ok(Some(u32::from_le_bytes(
                setting.current[..4].try_into().expect("4 bytes"),
            ))),
            SETTING_NOT_FOUND => Ok(None),
            status => bail!("NvAPI_DRS_GetSetting failed ({status})"),
        }
    }

    fn set_dword(&self, profile: Handle, id: u32, value: u32) -> Result<()> {
        let mut setting = zeroed::<Setting>();
        setting.version = version::<Setting>(1);
        setting.id = id;
        setting.kind = NVDRS_DWORD_TYPE;
        setting.current[..4].copy_from_slice(&value.to_le_bytes());
        let status = unsafe { (self.api.set_setting)(self.session, profile, &mut *setting) };
        if status != OK {
            return Err(write_failed("NvAPI_DRS_SetSetting", status));
        }
        Ok(())
    }

    fn set_wstring(&self, profile: Handle, id: u32, value: &str) -> Result<()> {
        let mut setting = zeroed::<Setting>();
        setting.version = version::<Setting>(1);
        setting.id = id;
        setting.kind = NVDRS_WSTRING_TYPE;
        encode_wstring(value, &mut setting.current)?;
        let status = unsafe { (self.api.set_setting)(self.session, profile, &mut *setting) };
        if status != OK {
            return Err(write_failed("NvAPI_DRS_SetSetting", status));
        }
        Ok(())
    }

    fn create_profile(&self, name: &str) -> Result<Handle> {
        let mut profile = zeroed::<Profile>();
        profile.version = version::<Profile>(1);
        profile.name = *unicode(name);
        let mut handle: Handle = std::ptr::null_mut();
        let status = unsafe { (self.api.create_profile)(self.session, &mut *profile, &mut handle) };
        if status != OK {
            return Err(write_failed("NvAPI_DRS_CreateProfile", status));
        }
        Ok(handle)
    }

    fn add_app(&self, profile: Handle, exe: &str) -> Result<()> {
        let mut app = zeroed::<Application>();
        app.version = version::<Application>(1);
        app.app_name = *unicode(exe);
        app.friendly_name = *unicode(exe);
        let status = unsafe { (self.api.create_application)(self.session, profile, &mut *app) };
        if status != OK {
            let call = format!("NvAPI_DRS_CreateApplication({exe})");
            return Err(write_failed(&call, status));
        }
        Ok(())
    }

    fn delete_profile(&self, profile: Handle) -> Result<()> {
        let status = unsafe { (self.api.delete_profile)(self.session, profile) };
        if status != OK {
            return Err(write_failed("NvAPI_DRS_DeleteProfile", status));
        }
        Ok(())
    }

    fn save(&self) -> Result<()> {
        match unsafe { (self.api.save_settings)(self.session) } {
            OK => Ok(()),
            status => Err(write_failed("NvAPI_DRS_SaveSettings", status)),
        }
    }
}

impl Drop for Drs {
    fn drop(&mut self) {
        unsafe { (self.api.destroy_session)(self.session) };
    }
}

fn describe(value: Option<u32>) -> String {
    match value {
        Some(bytes) => format!("{} MiB (0x{bytes:08X})", bytes >> 20),
        None => "not set (the driver's 512 MiB)".to_owned(),
    }
}

/// Status can be requested for another executable in the same install.
fn exe_path(exe: &str) -> Option<String> {
    let running = std::env::current_exe().ok()?;
    let path = if running.file_name()?.to_str()?.eq_ignore_ascii_case(exe) {
        running
    } else {
        running.with_file_name(exe)
    };
    let path = path.to_str()?;
    Some(path.strip_prefix(r"\\?\").unwrap_or(path).replace('\\', "/"))
}

fn effective_heap(drs: &Drs, exe: &str) -> Result<(Option<u32>, Option<String>)> {
    if let Some((handle, name)) = drs.profile_of(exe)?
        && let Some(bytes) = drs.heap(handle)?
    {
        return Ok((Some(bytes), Some(name)));
    }
    if let Some(path) = exe_path(exe)
        && let Some((handle, name)) = drs.profile_of(&path)?
        && let Some(bytes) = drs.heap(handle)?
    {
        return Ok((Some(bytes), Some(name)));
    }
    let bytes = drs.heap(drs.base_profile()?)?;
    Ok((bytes, bytes.map(|_| "Base Profile".to_owned())))
}

pub fn status(exes: &[String]) -> Result<()> {
    let drs = Drs::open()?;
    for exe in exes {
        let (bytes, name) = effective_heap(&drs, exe)?;
        if let Some(name) = name {
            println!("{exe}: profile \"{name}\", shader heap {}", describe(bytes));
        } else {
            println!("{exe}: shader heap {}", describe(bytes));
        }
    }
    Ok(())
}

/// Read-only query for the startup advisor: returns Some(Some(mb)) for a
/// configured heap, Some(None) for the driver default, and None if unavailable.
fn heap_mb_in(drs: &Drs, exe: &str) -> Option<Option<u32>> {
    let (bytes, _) = effective_heap(drs, exe).ok()?;
    Some(bytes.map(|b| b >> 20))
}

pub(crate) fn skip_drs_under_wine() -> bool {
    static WINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WINE.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: ntdll is loaded by the Windows runtime. Only check for the export.
        let wine = unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        };
        if wine {
            tracing::info!("Windows NVIDIA driver profile check skipped under Wine/Proton");
        }
        wine
    })
}

pub fn query_heap_mb(exe: &str) -> Option<Option<u32>> {
    if skip_drs_under_wine() {
        return None;
    }
    let drs = Drs::open().ok()?;
    heap_mb_in(&drs, exe)
}

pub fn running_heap_mb() -> Option<Option<u32>> {
    let exe = std::env::current_exe().ok()?;
    query_heap_mb(exe.file_name()?.to_str()?)
}

fn query_startup_heaps(exe: &str) -> (Option<Option<u32>>, Option<Option<u32>>) {
    let Ok(drs) = Drs::open() else {
        return (None, None);
    };
    let own = heap_mb_in(&drs, exe);
    let larp = if !exe.eq_ignore_ascii_case("larp.exe") && own == Some(None) {
        heap_mb_in(&drs, "larp.exe")
    } else {
        own
    };
    (own, larp)
}

pub fn startup_shader_heap() -> Option<Option<u32>> {
    if skip_drs_under_wine() {
        return None;
    }
    let running = std::env::current_exe().ok();
    let exe = running
        .as_deref()
        .and_then(std::path::Path::file_name)
        .and_then(|n| n.to_str())
        .unwrap_or("larp.exe")
        .to_owned();
    let agility_core = running
        .as_deref()
        .and_then(std::path::Path::parent)
        .is_some_and(|d| d.join("D3D12").join("D3D12Core.dll").is_file());
    let (own, larp) = query_startup_heaps(&exe);
    let (warn, line) = shader_heap_report(&exe, own, larp, agility_core);
    if warn {
        tracing::warn!("{line}");
    } else {
        tracing::info!("{line}");
    }
    own
}

pub fn shader_heap_report(
    exe: &str,
    own: Option<Option<u32>>,
    larp: Option<Option<u32>>,
    agility_core: bool,
) -> (bool, String) {
    let renamed = !exe.eq_ignore_ascii_case("larp.exe");
    let (mut warn, mut line) = match own {
        None => (false, format!("NVIDIA shader heap (DRS 0x001ABC0F) for {exe}: no NVIDIA profile store")),
        Some(Some(mb)) if mb >= 2048 => (false, format!("NVIDIA shader heap (DRS 0x001ABC0F) for {exe}: {mb} MiB")),
        Some(Some(mb)) => (true, format!("NVIDIA shader heap (DRS 0x001ABC0F) for {exe}: {mb} MiB, under 2048 MiB")),
        Some(None) => (true, format!("NVIDIA shader heap (DRS 0x001ABC0F) for {exe}: not set, the driver default 512 MiB")),
    };
    if renamed && let (Some(None), Some(Some(mb))) = (own, larp) {
        line.push_str(&format!(
            "; larp.exe has {mb} MiB but the driver matches by file name, so run `{exe} nv-profile --mb 2048` as admin"
        ));
    }
    if !agility_core {
        warn = true;
        line.push_str(&format!(
            "; no D3D12\\D3D12Core.dll beside {exe}: the Agility SDK runtime is not used"
        ));
    }
    (warn, line)
}

pub fn parse_driver_setting(arg: &str) -> std::result::Result<(u32, u32), String> {
    fn dword(s: &str) -> Option<u32> {
        match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => s.parse().ok(),
        }
    }

    let (id, value) = arg.split_once('=').ok_or_else(|| "expected ID=VALUE".to_owned())?;
    let id = dword(id).ok_or_else(|| "expected a decimal or hexadecimal setting ID".to_owned())?;
    let value = dword(value).ok_or_else(|| "expected a decimal or hexadecimal DWORD value".to_owned())?;
    let valid = match id {
        0x1057_EB71 => matches!(value, 0 | 1 | 5), // power
        0x007B_A09E | 0x1083_5000 => value <= 1, // low latency
        0x0005_F543 => value <= 2,
        0x00A8_79CF => matches!(value, 0x6092_5292 | 0x0841_6747 | 0x4781_4940 | 0x1888_8888), // v-sync
        SHADER_DISK_CACHE_MAX_SIZE_SETTING => {
            (MIN_DXCACHE_MB..=MAX_DXCACHE_MB).contains(&value) || value == SHADER_DISK_CACHE_UNLIMITED
        }
        0xB0D3_84C0 | 0xB0CC_0875 => value <= 1, // smooth motion
        _ => false,
    };
    if valid {
        Ok((id, value))
    } else {
        Err(format!("unsupported driver setting {id:#010x}={value:#010x}"))
    }
}

fn prepare_extra_settings(
    heap_only: bool,
    settings: &[(u32, u32)],
    var: impl Fn(&str) -> Option<OsString>,
    prepare_dir: impl FnOnce(&Path) -> Result<String>,
) -> (Option<String>, Vec<(u32, u32)>) {
    if heap_only {
        return (None, Vec::new());
    }

    let dxcache = match dxcache_dir(&var) {
        Some(dir) => match prepare_dir(&dir) {
            Ok(path) => Some(path),
            Err(e) => {
                println!("NVIDIA DXCache: left as it is ({e:#})");
                None
            }
        },
        None => {
            println!("NVIDIA DXCache: left as it is (LARP_CACHE_DIR is set, or there is no LOCALAPPDATA)");
            None
        }
    };
    let run_cache_set = var("LARP_CACHE_DIR").is_some();
    let dwords = driver_dwords(run_cache_set, dxcache.is_some(), settings);
    if run_cache_set && settings.iter().any(|&(id, _)| id == SHADER_DISK_CACHE_MAX_SIZE_SETTING) {
        println!("NVIDIA DXCache size: left as it is (LARP_CACHE_DIR is set)");
    }
    (dxcache, dwords)
}

fn install(mb: u32, exes: &[String], settings: &[(u32, u32)], heap_only: bool) -> Result<()> {
    if !SIZES_MB.contains(&mb) {
        bail!("--mb {mb}: use 1024 or 2048");
    }
    let bytes = bytes_of(mb);
    let drs = Drs::open()?;
    let ours = match drs.find_profile(PROFILE)? {
        Some(handle) => handle,
        None => drs.create_profile(PROFILE)?,
    };
    let (dxcache, dwords) = prepare_extra_settings(
        heap_only,
        settings,
        |name| std::env::var_os(name),
        prepare_dxcache_dir,
    );
    let write = |profile| {
        drs.set_dword(profile, SHADER_HEAP_SETTING, bytes)?;
        for &(id, value) in &dwords {
            drs.set_dword(profile, id, value)?;
        }
        if let Some(path) = &dxcache {
            drs.set_wstring(profile, SHADER_DISK_CACHE_PATH_SETTING, path)?;
        }
        Ok::<_, anyhow::Error>(())
    };
    write(ours)?;
    for exe in exes {
        match drs.profile_for_exe(exe)? {
            Some((_, name)) if name == PROFILE => println!("{exe}: already in \"{PROFILE}\""),
            Some((handle, name)) => {
                write(handle)?;
                println!(
                    "{exe}: is in the profile \"{name}\"; the requested settings are set there (remove will not undo that one)"
                );
            }
            None => {
                drs.add_app(ours, exe)?;
                println!("{exe}: added to \"{PROFILE}\"");
            }
        }
    }
    drs.save()?;
    let own_exe = exes.first().map(String::as_str).unwrap_or("larp.exe");
    let targets = exes.join(", ");
    println!(
        "NVIDIA shader heap set to {mb} MiB for {targets}. Start the game again for it to apply; `.\\{own_exe} nv-profile --remove` takes it away."
    );
    if let Some(path) = &dxcache {
        let mb = default_dxcache_cap(true, settings).map_or_else(
            || "the size asked for".to_owned(),
            |(_, mb)| format!("{mb} MiB"),
        );
        println!("NVIDIA DXCache: {path}, up to {mb}");
    }
    Ok(())
}

pub fn remove(force: bool) -> Result<()> {
    if let Some(refusal) = remove_refusal(|name| std::env::var_os(name), force) {
        bail!(refusal);
    }
    let drs = Drs::open()?;
    match drs.find_profile(PROFILE)? {
        Some(handle) => {
            drs.delete_profile(handle)?;
            drs.save()?;
            println!(
                "removed the profile \"{PROFILE}\"; the driver's own settings apply again"
            );
        }
        None => println!("there is no profile \"{PROFILE}\": nothing to remove"),
    }
    Ok(())
}

fn remove_refusal(var: impl Fn(&str) -> Option<OsString>, force: bool) -> Option<String> {
    remove_refusal_for(var, force, PROFILE)
}

fn remove_refusal_for(var: impl Fn(&str) -> Option<OsString>, force: bool, profile: &str) -> Option<String> {
    let preset = var("LARP_CACHE_DIR").filter(|v| !v.is_empty())?;
    (!force).then(|| {
        format!(
            "LARP_CACHE_DIR is set ({}), so this run belongs to a preset cache; removing the profile \"{profile}\" \
             would change the driver settings every run of this executable uses. Pass --force to remove it anyway",
            preset.to_string_lossy()
        )
    })
}

// --------------------------------------------------------- startup guard & UAC

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptBypassReason {
    SkipEnv,
    AllowLowHeapEnv,
    AlreadyRelaunched,
    BenchEnv,
    BenchArg,
    CiOrTestEnv,
    NonInteractiveSession,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardChoice {
    ApplyNow,
    ContinueAnyway,
    Cancel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartupGuardOutcome {
    Continue,
    Relaunch,
    Exit(i32),
}

fn env_truthy(val: &str) -> bool {
    matches!(
        val.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Returns `Some(current_mb)` when an NVIDIA DRS store is active and the
/// configured heap is below [`REQUIRED_HEAP_MB`] (2048 MiB). Returns `None` on
/// non-NVIDIA systems or when `>= 2048 MiB` is already active.
pub fn missing_required_heap(startup_heap: Option<Option<u32>>) -> Option<Option<u32>> {
    match startup_heap {
        Some(Some(mb)) if mb >= REQUIRED_HEAP_MB => None,
        Some(current) => Some(current),
        None => None,
    }
}

/// Pure policy check deciding whether interactive NVIDIA shader-heap dialogs
/// must be bypassed (benchmarks, automated QA/CI, explicit env opt-out, or
/// non-interactive Windows sessions).
pub fn prompt_bypass_reason<'a>(
    vars: impl IntoIterator<Item = (&'a str, &'a str)>,
    args: impl IntoIterator<Item = &'a str>,
    interactive_session: bool,
) -> Option<PromptBypassReason> {
    let mut saw_skip = false;
    let mut saw_allow_low = false;
    let mut saw_relaunched = false;
    let mut saw_bench_env = false;
    let mut saw_ci_env = false;

    for (k, v) in vars {
        if k.eq_ignore_ascii_case("LARP_SKIP_NV_PROFILE_PROMPT") && env_truthy(v) {
            saw_skip = true;
        } else if k.eq_ignore_ascii_case("LARP_ALLOW_LOW_NV_HEAP") && env_truthy(v) {
            saw_allow_low = true;
        } else if k.eq_ignore_ascii_case("LARP_NV_PROFILE_RELAUNCHED") && env_truthy(v) {
            saw_relaunched = true;
        } else if (k
            .as_bytes()
            .get(..11)
            .is_some_and(|p| p.eq_ignore_ascii_case(b"LARP_BENCH_"))
            && !v.trim().is_empty())
            || (k.eq_ignore_ascii_case("LARP_INPUT_SCRIPT") && !v.trim().is_empty())
        {
            saw_bench_env = true;
        } else if (k.eq_ignore_ascii_case("CI") && env_truthy(v))
            || ((k.eq_ignore_ascii_case("GITHUB_ACTIONS")
                || k.eq_ignore_ascii_case("TF_BUILD")
                || k.eq_ignore_ascii_case("JENKINS_URL")
                || k.eq_ignore_ascii_case("BUILDKITE")
                || k.eq_ignore_ascii_case("GITLAB_CI")
                || k.eq_ignore_ascii_case("RUST_TEST_THREADS"))
                && !v.trim().is_empty())
        {
            saw_ci_env = true;
        }
    }

    if saw_skip {
        return Some(PromptBypassReason::SkipEnv);
    }
    if saw_allow_low {
        return Some(PromptBypassReason::AllowLowHeapEnv);
    }
    if saw_relaunched {
        return Some(PromptBypassReason::AlreadyRelaunched);
    }
    if saw_bench_env {
        return Some(PromptBypassReason::BenchEnv);
    }
    for arg in args {
        let a = arg.trim();
        if a.eq_ignore_ascii_case("--bench")
            || a.as_bytes()
                .get(..8)
                .is_some_and(|p| p.eq_ignore_ascii_case(b"--bench="))
        {
            return Some(PromptBypassReason::BenchArg);
        }
    }
    if saw_ci_env {
        return Some(PromptBypassReason::CiOrTestEnv);
    }
    if !interactive_session {
        return Some(PromptBypassReason::NonInteractiveSession);
    }
    None
}

fn describe_current_mb(current_mb: Option<u32>) -> String {
    match current_mb {
        Some(mb) => format!("{mb} MiB"),
        None => "512 MiB (NVIDIA driver default)".to_owned(),
    }
}

/// Formats the loud stderr/log warning box for a missing 2048 MiB NVIDIA shader heap.
/// Deliberately avoids harness-fatal log prefixes (`ERROR:`, `panic`, etc.) while
/// remaining unmistakable to users.
pub fn format_low_heap_banner(
    exe_name: &str,
    current_mb: Option<u32>,
    manual_cmd: &str,
) -> String {
    let cur = describe_current_mb(current_mb);
    format!(
        "\
================================================================================
!!! REQUIRED NVIDIA SETUP MISSING -- BUILD WILL NOT WORK PROPERLY WITHOUT THIS !!!
NVIDIA Shader Heap is NOT set to {REQUIRED_HEAP_MB} MiB for {exe_name} (currently {cur}).
THIS BUILD WILL BE UNSTABLE (crashes, 0x887A0005 Device Lost, broken rendering,
or pipeline failures) WITHOUT `nv-profile --mb {REQUIRED_HEAP_MB}`.

Fix once in an Administrator PowerShell:
  {manual_cmd}
================================================================================"
    )
}

/// Formats the native Windows `MessageBoxW` prompt body for interactive launches.
pub fn format_low_heap_dialog(
    exe_name: &str,
    current_mb: Option<u32>,
    manual_cmd: &str,
    retry_note: Option<&str>,
) -> String {
    let cur = describe_current_mb(current_mb);
    let prefix = match retry_note {
        Some(note) if !note.is_empty() => format!("{note}\n\n"),
        _ => String::new(),
    };
    format!(
        "{prefix}REQUIRED NVIDIA SETUP MISSING:\n\
NVIDIA Shader Heap is NOT set to {REQUIRED_HEAP_MB} MiB for {exe_name} (currently {cur}).\n\n\
THIS BUILD WILL NOT WORK PROPERLY WITHOUT IT -- expect crashes (0x887A0005 Device Lost), broken rendering, or pipeline failures.\n\n\
Choose how to proceed:\n\n\
- YES (Recommended): Apply {REQUIRED_HEAP_MB} MiB NVIDIA Shader Heap now (1 Windows Admin prompt) and relaunch cleanly.\n\n\
- NO: Continue Anyway (Acknowledge Risk) -- launch knowing this build will be unstable (crashes / broken rendering / pipeline failures) without `nv-profile --mb {REQUIRED_HEAP_MB}`.\n\n\
- CANCEL: Exit now so you can run it manually in an Administrator PowerShell:\n\n\
{manual_cmd}"
    )
}

/// Formats the explicit warning logged when a user chooses to continue anyway.
pub fn format_continue_anyway_warning(
    exe_name: &str,
    current_mb: Option<u32>,
    manual_cmd: &str,
) -> String {
    let cur = describe_current_mb(current_mb);
    format!(
        "WARNING: Continuing without {REQUIRED_HEAP_MB} MiB NVIDIA Shader Heap for {exe_name} (currently {cur}) after explicit user risk acknowledgment. This build will be unstable (crashes, broken rendering, or pipeline failures) until applied: {manual_cmd}"
    )
}

/// Pure interaction state machine for the startup guard so all paths are unit-tested.
fn run_startup_guard_loop(
    mut current_mb: Option<u32>,
    mut prompt: impl FnMut(Option<u32>, Option<&str>) -> GuardChoice,
    mut apply: impl FnMut() -> bool,
    mut requery: impl FnMut() -> Option<Option<u32>>,
) -> StartupGuardOutcome {
    let mut retry_note: Option<&str> = None;
    loop {
        match prompt(current_mb, retry_note) {
            GuardChoice::ApplyNow => {
                let applied = apply();
                let updated = requery().flatten();
                if (applied || updated.is_some()) && updated.is_some_and(|mb| mb >= REQUIRED_HEAP_MB) {
                    return StartupGuardOutcome::Relaunch;
                }
                current_mb = updated.or(current_mb);
                retry_note = Some(
                    "Admin setup was cancelled or did not apply 2048 MiB. Click YES to retry, NO to acknowledge instability risk and continue anyway, or CANCEL to exit and run it manually.",
                );
            }
            GuardChoice::ContinueAnyway => return StartupGuardOutcome::Continue,
            GuardChoice::Cancel => return StartupGuardOutcome::Exit(0),
        }
    }
}

#[repr(C)]
struct UserObjectFlags {
    inherit: i32,
    reserved: i32,
    flags: u32,
}

// Keep Win32 UI/Shell bindings local so enabling extra `windows-sys` features
// does not perturb other crates' symbol hashes or release profiles.
#[repr(C)]
struct ShellExecuteInfo {
    size: u32,
    mask: u32,
    window: *mut c_void,
    verb: *const u16,
    file: *const u16,
    parameters: *const u16,
    directory: *const u16,
    show: i32,
    instance: *mut c_void,
    id_list: *mut c_void,
    class: *const u16,
    class_key: *mut c_void,
    hot_key: u32,
    icon_or_monitor: *mut c_void,
    process: *mut c_void,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<ShellExecuteInfo>() == 112);

#[link(name = "user32")]
unsafe extern "system" {
    fn GetProcessWindowStation() -> *mut c_void;
    fn GetUserObjectInformationW(
        obj: *mut c_void,
        index: i32,
        info: *mut c_void,
        len: u32,
        needed: *mut u32,
    ) -> i32;
    fn MessageBoxW(
        owner: *mut c_void,
        text: *const u16,
        caption: *const u16,
        flags: u32,
    ) -> i32;
}

#[link(name = "shell32")]
unsafe extern "system" {
    fn ShellExecuteExW(info: *mut ShellExecuteInfo) -> i32;
}

fn is_interactive_window_station() -> bool {
    const UOI_FLAGS: i32 = 1;
    const WSF_VISIBLE: u32 = 0x0001;
    // SAFETY: read-only query against the current process's window station.
    unsafe {
        let winsta = GetProcessWindowStation();
        if winsta.is_null() {
            return false;
        }
        let mut uof = UserObjectFlags {
            inherit: 0,
            reserved: 0,
            flags: 0,
        };
        let mut needed = 0u32;
        if GetUserObjectInformationW(
            winsta,
            UOI_FLAGS,
            (&mut uof as *mut UserObjectFlags).cast(),
            size_of::<UserObjectFlags>() as u32,
            &mut needed,
        ) == 0
        {
            return false;
        }
        (uof.flags & WSF_VISIBLE) != 0
    }
}

fn wide_nul(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

fn show_low_heap_dialog(
    exe_name: &str,
    current_mb: Option<u32>,
    manual_cmd: &str,
    retry_note: Option<&str>,
) -> GuardChoice {
    const MB_YESNOCANCEL: u32 = 0x0000_0003;
    const MB_ICONWARNING: u32 = 0x0000_0030;
    const MB_DEFBUTTON1: u32 = 0x0000_0000;
    const MB_SETFOREGROUND: u32 = 0x0001_0000;
    const MB_TOPMOST: u32 = 0x0004_0000;
    const IDYES: i32 = 6;
    const IDNO: i32 = 7;

    let title = wide_nul("REQUIRED NVIDIA SETUP MISSING -- 2048 MiB Shader Heap");
    let body = wide_nul(&format_low_heap_dialog(
        exe_name, current_mb, manual_cmd, retry_note,
    ));
    let flags = MB_YESNOCANCEL | MB_ICONWARNING | MB_DEFBUTTON1 | MB_SETFOREGROUND | MB_TOPMOST;
    // SAFETY: both UTF-16 buffers are NUL-terminated and live for the duration of the call.
    match unsafe { MessageBoxW(std::ptr::null_mut(), body.as_ptr(), title.as_ptr(), flags) } {
        IDYES => GuardChoice::ApplyNow,
        IDNO => GuardChoice::ContinueAnyway,
        _ => GuardChoice::Cancel,
    }
}

fn format_elevated_parameters(
    mb: u32,
    exes: &[String],
    settings: &[(u32, u32)],
    heap_only: bool,
) -> String {
    let mut params = format!("nv-profile --mb {mb} --elevated");
    if heap_only {
        params.push_str(" --heap-only");
    }
    for exe in exes {
        let clean = exe.replace(['"', '\0'], "");
        if !clean.is_empty() {
            params.push_str(&format!(" --exe \"{clean}\""));
        }
    }
    for &(id, value) in settings {
        params.push_str(&format!(" --set {id:#010x}={value:#010x}"));
    }
    params
}

/// Launches `running` elevated (`runas`) to run `nv-profile --mb <mb> --elevated ...`
/// and waits for the elevated helper to exit.
fn run_elevated_install(
    running: Option<&Path>,
    mb: u32,
    exes: &[String],
    settings: &[(u32, u32)],
    heap_only: bool,
) -> Result<u32> {
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use windows_sys::Win32::Foundation::WAIT_OBJECT_0;
    use windows_sys::Win32::System::Threading::{GetExitCodeProcess, INFINITE, WaitForSingleObject};

    const SW_SHOWNORMAL: i32 = 1;
    const SEE_MASK_NOCLOSEPROCESS: u32 = 0x40;
    const SEE_MASK_NOASYNC: u32 = 0x100;

    let exe_owned;
    let exe = match running {
        Some(path) => path,
        None => {
            exe_owned = std::env::current_exe().context("locating current executable")?;
            exe_owned.as_path()
        }
    };
    let file: Vec<u16> = exe.as_os_str().encode_wide().chain([0]).collect();
    let verb = wide_nul("runas");
    let params = wide_nul(&format_elevated_parameters(mb, exes, settings, heap_only));
    let mut shell = ShellExecuteInfo {
        size: size_of::<ShellExecuteInfo>() as u32,
        mask: SEE_MASK_NOCLOSEPROCESS | SEE_MASK_NOASYNC,
        verb: verb.as_ptr(),
        file: file.as_ptr(),
        parameters: params.as_ptr(),
        show: SW_SHOWNORMAL,
        // SAFETY: remaining optional pointers and integer fields are zero-initialized.
        ..unsafe { std::mem::zeroed() }
    };
    // SAFETY: `shell` and all UTF-16 string buffers outlive the `ShellExecuteExW` call.
    if unsafe { ShellExecuteExW(&mut shell) } == 0 || shell.process.is_null() {
        bail!("Windows elevation prompt was cancelled or could not start");
    }
    // SAFETY: `SEE_MASK_NOCLOSEPROCESS` transfers ownership of `shell.process`.
    let process = unsafe { OwnedHandle::from_raw_handle(shell.process) };
    let mut exit_code = 1u32;
    // SAFETY: `process` is a valid owned process handle.
    let completed = unsafe {
        WaitForSingleObject(process.as_raw_handle(), INFINITE) == WAIT_OBJECT_0
            && GetExitCodeProcess(process.as_raw_handle(), &mut exit_code) != 0
    };
    if !completed {
        bail!("could not read exit code from elevated nv-profile process");
    }
    Ok(exit_code)
}

fn current_env_pairs() -> Vec<(String, String)> {
    std::env::vars_os()
        .map(|(k, v)| (k.to_string_lossy().into_owned(), v.to_string_lossy().into_owned()))
        .collect()
}

fn should_offer_cli_self_elevation() -> bool {
    use std::io::IsTerminal;
    let env_pairs = current_env_pairs();
    let env_refs: Vec<(&str, &str)> = env_pairs
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let args: Vec<String> = std::env::args().collect();
    let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let interactive_console = std::io::stdin().is_terminal() || std::io::stdout().is_terminal();
    interactive_console
        && prompt_bypass_reason(env_refs, arg_refs, is_interactive_window_station()).is_none()
}

/// Runs `nv-profile --mb <MB>` from the CLI, automatically offering 1-click UAC
/// elevation in interactive terminals when run without Administrator rights and
/// printing the exact dynamic Administrator PowerShell command on failure.
pub fn install_cli(
    running: Option<&Path>,
    mb: u32,
    exes: &[String],
    settings: &[(u32, u32)],
    heap_only: bool,
    already_elevated: bool,
) -> Result<()> {
    if skip_drs_under_wine() {
        return Ok(());
    }
    match install(mb, exes, settings, heap_only) {
        Ok(()) => Ok(()),
        Err(err) if is_admin_required_error(&err) => {
            let manual_cmd = manual_powershell_command(running, mb, heap_only);
            if !already_elevated && should_offer_cli_self_elevation() {
                eprintln!(
                    "Administrator rights are required to set the NVIDIA {mb} MiB shader heap profile. Opening Windows UAC prompt..."
                );
                if let Ok(0) = run_elevated_install(running, mb, exes, settings, heap_only) {
                    let verified = !exes.is_empty()
                        && exes
                            .iter()
                            .all(|exe| query_heap_mb(exe).flatten().is_some_and(|now| now >= mb));
                    if verified {
                        let targets = exes.join(", ");
                        println!(
                            "SUCCESS: NVIDIA shader heap set to {mb} MiB for {targets}. Restart the game for it to apply."
                        );
                        return Ok(());
                    }
                }
            }
            eprintln!(
                "NVIDIA shader heap was NOT applied (Administrator rights required).\nRun this in an Administrator PowerShell:\n  {manual_cmd}"
            );
            Err(err)
        }
        Err(err) => Err(err),
    }
}

/// Startup runtime guard invoked on `larp run --execute` on Windows.
///
/// On NVIDIA GPUs whose active DRS shader heap for the running executable is
/// below 2048 MiB:
/// - Always emits an unmistakable `WARN` banner to logs/stderr.
/// - Automatically bypasses interactive dialogs in benchmark/headless/CI runs
///   (`LARP_BENCH_*`, `LARP_INPUT_SCRIPT`, `--bench`, `CI`,
///   `LARP_SKIP_NV_PROFILE_PROMPT=1`, `LARP_ALLOW_LOW_NV_HEAP=1`, or
///   non-interactive window stations).
/// - For normal interactive launches, shows a 3-choice Windows dialog:
///   YES = apply 2048 MiB via UAC and relaunch cleanly,
///   NO = explicit acknowledge-risk & continue anyway with a loud instability warning,
///   CANCEL = exit and print the exact dynamic Administrator PowerShell command.
pub fn guard_startup_shader_heap(
    running: Option<&Path>,
    startup_heap: Option<Option<u32>>,
    title_args: &[String],
) -> StartupGuardOutcome {
    guard_startup_shader_heap_on_platform(running, startup_heap, title_args, skip_drs_under_wine())
}

fn guard_startup_shader_heap_on_platform(
    running: Option<&Path>,
    startup_heap: Option<Option<u32>>,
    title_args: &[String],
    on_wine: bool,
) -> StartupGuardOutcome {
    if on_wine {
        return StartupGuardOutcome::Continue;
    }
    let Some(current_mb) = missing_required_heap(startup_heap) else {
        return StartupGuardOutcome::Continue;
    };

    let exe_name = running
        .and_then(Path::file_name)
        .and_then(|n| n.to_str())
        .unwrap_or("larp.exe")
        .to_owned();
    let manual_cmd = manual_powershell_command(running, REQUIRED_HEAP_MB, true);
    let banner = format_low_heap_banner(&exe_name, current_mb, &manual_cmd);
    tracing::warn!("{banner}");
    eprintln!("{banner}");

    let env_pairs = current_env_pairs();
    let env_refs: Vec<(&str, &str)> = env_pairs
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let process_args: Vec<String> = std::env::args().collect();
    let arg_refs: Vec<&str> = process_args
        .iter()
        .chain(title_args.iter())
        .map(String::as_str)
        .collect();

    if let Some(reason) = prompt_bypass_reason(env_refs, arg_refs, is_interactive_window_station()) {
        tracing::warn!(
            ?reason,
            exe = %exe_name,
            current_mb = ?current_mb,
            "NVIDIA shader heap is below 2048 MiB; skipping interactive prompt due to bypass condition"
        );
        return StartupGuardOutcome::Continue;
    }

    let targets = install_exe_names(running, &[]);
    let outcome = run_startup_guard_loop(
        current_mb,
        |cur, retry_note| show_low_heap_dialog(&exe_name, cur, &manual_cmd, retry_note),
        || {
            run_elevated_install(running, REQUIRED_HEAP_MB, &targets, &[], true)
                .is_ok_and(|rc| rc == 0)
        },
        || query_heap_mb(&exe_name),
    );

    match outcome {
        StartupGuardOutcome::Relaunch => {
            let msg = format!(
                "NVIDIA Shader Heap set to {REQUIRED_HEAP_MB} MiB for {}. Relaunching cleanly so the driver loads the new profile.",
                targets.join(", ")
            );
            tracing::info!("{msg}");
            eprintln!("{msg}");
        }
        StartupGuardOutcome::Continue => {
            let warn = format_continue_anyway_warning(&exe_name, current_mb, &manual_cmd);
            tracing::warn!("{warn}");
            eprintln!("{warn}");
        }
        StartupGuardOutcome::Exit(_) => {
            let msg = format!(
                "Launch cancelled because NVIDIA {REQUIRED_HEAP_MB} MiB Shader Heap is missing for {exe_name}.\nRun this in an Administrator PowerShell, then start the game again:\n  {manual_cmd}"
            );
            tracing::warn!("{msg}");
            eprintln!("{msg}");
            println!("{msg}");
        }
    }
    outcome
}

/// Relaunches `running` with the same arguments and waits for the child to exit
/// so launcher Job Objects (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) stay alive
/// for the full game session.
pub fn relaunch_and_wait(running: Option<&Path>) -> i32 {
    let exe_owned;
    let exe = match running {
        Some(path) => path,
        None => match std::env::current_exe() {
            Ok(p) => {
                exe_owned = p;
                exe_owned.as_path()
            }
            Err(_) => return 0,
        },
    };
    let mut cmd = std::process::Command::new(exe);
    cmd.args(std::env::args_os().skip(1));
    cmd.env("LARP_NV_PROFILE_RELAUNCHED", "1");
    larp_hle::settings::remove_menu_env_on(&mut cmd);
    match cmd.status() {
        Ok(status) => status.code().unwrap_or(1),
        Err(err) => {
            tracing::warn!("nv-profile relaunch could not start child ({err})");
            eprintln!(
                "NVIDIA 2048 MiB Shader Heap was applied, but automatic relaunch failed ({err}). Please launch the game again."
            );
            const MB_OK: u32 = 0x0000_0000;
            const MB_ICONINFORMATION: u32 = 0x0000_0040;
            const MB_TOPMOST: u32 = 0x0004_0000;
            let title = wide_nul("NVIDIA 2048 MiB Shader Heap Applied");
            let body = wide_nul(
                "NVIDIA 2048 MiB Shader Heap has been applied.\n\nPlease launch the game again now for the new NVIDIA driver profile to take effect.",
            );
            // SAFETY: NUL-terminated UTF-16 buffers live through the call.
            unsafe {
                MessageBoxW(
                    std::ptr::null_mut(),
                    body.as_ptr(),
                    title.as_ptr(),
                    MB_OK | MB_ICONINFORMATION | MB_TOPMOST,
                );
            }
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wine_bypasses_the_drs_prompt_even_with_an_unset_or_low_heap() {
        for heap in [None, Some(None), Some(Some(512)), Some(Some(REQUIRED_HEAP_MB))] {
            assert!(matches!(
                guard_startup_shader_heap_on_platform(None, heap, &[], true),
                StartupGuardOutcome::Continue
            ));
        }
    }

    #[test]
    fn driver_settings_accept_launcher_values_and_reject_other_ids() {
        assert_eq!(parse_driver_setting("0x00AC8497=0xFFFFFFFF").unwrap(), (0x00AC_8497, u32::MAX));
        assert_eq!(parse_driver_setting("0x0005F543=2").unwrap(), (0x0005_F543, 2));
        assert!(parse_driver_setting("0x0005F543=3").is_err());
        assert!(parse_driver_setting("0x001ABC0F=0").is_err());
        assert!(parse_driver_setting("0x00AC8497").is_err());
    }

    #[test]
    fn the_disk_cache_size_takes_four_gib_to_a_tib_or_unlimited() {
        for mb in [MIN_DXCACHE_MB, DEFAULT_DXCACHE_MB, 0x19000, MAX_DXCACHE_MB, SHADER_DISK_CACHE_UNLIMITED] {
            assert_eq!(parse_driver_setting(&format!("0x00AC8497={mb}")), Ok((SHADER_DISK_CACHE_MAX_SIZE_SETTING, mb)));
        }
        for mb in [0, 1, MIN_DXCACHE_MB - 1, MAX_DXCACHE_MB + 1, u32::MAX - 1] {
            assert!(parse_driver_setting(&format!("0x00AC8497={mb}")).is_err(), "{mb}");
        }
    }

    fn env<'a>(set: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<OsString> + 'a {
        move |name| set.iter().find(|(k, _)| *k == name).map(|(_, v)| OsString::from(v))
    }

    #[test]
    fn a_cache_folder_set_for_the_run_leaves_the_drivers_disk_cache_alone() {
        let local = [("LOCALAPPDATA", r"C:\fixture\AppData\Local")];
        assert_eq!(
            dxcache_dir(env(&local)),
            Some(PathBuf::from(r"C:\fixture\AppData\Local").join("larp-epoch3-frontier").join("cache-v06").join("dxcache"))
        );
        let bench = [("LOCALAPPDATA", r"C:\fixture\AppData\Local"), ("LARP_CACHE_DIR", r"D:\bench\cache")];
        assert_eq!(dxcache_dir(env(&bench)), None);
        assert_eq!(dxcache_dir(env(&[("LARP_CACHE_DIR", "")])), None);
        assert_eq!(dxcache_dir(env(&[])), None);
        assert_eq!(dxcache_dir(env(&[("LOCALAPPDATA", "")])), None);
    }

    #[test]
    fn heap_only_never_prepares_or_writes_disk_cache_settings() {
        let local = [("LOCALAPPDATA", r"C:\fixture\AppData\Local")];
        let settings = [
            (SHADER_DISK_CACHE_MAX_SIZE_SETTING, DEFAULT_DXCACHE_MB),
            (0x0005_F543, 2),
        ];
        let (path, dwords) = prepare_extra_settings(true, &settings, env(&local), |_| {
            panic!("heap-only must not prepare the DXCache directory");
        });
        assert_eq!(path, None);
        assert!(dwords.is_empty());
    }

    #[test]
    fn elevation_keeps_the_requested_profile_mode() {
        let exes = ["larp.exe".to_owned()];
        assert_eq!(
            format_elevated_parameters(2048, &exes, &[], true),
            "nv-profile --mb 2048 --elevated --heap-only --exe \"larp.exe\"",
        );
        assert_eq!(
            format_elevated_parameters(2048, &exes, &[(0x0005_F543, 2)], false),
            "nv-profile --mb 2048 --elevated --exe \"larp.exe\" --set 0x0005f543=0x00000002",
        );
    }

    #[test]
    fn removing_the_profile_under_a_preset_cache_needs_force() {
        let bench = [("LARP_CACHE_DIR", r"D:\bench\cache")];
        let refusal = remove_refusal(env(&bench), false).expect("a preset cache refuses removal");
        assert!(refusal.contains(r"D:\bench\cache") && refusal.contains("--force"), "{refusal}");
        assert_eq!(remove_refusal(env(&bench), true), None);
        assert_eq!(remove_refusal(env(&[("LARP_CACHE_DIR", "")]), false), None);
        assert_eq!(remove_refusal(env(&[("LOCALAPPDATA", r"C:\fixture\AppData\Local")]), false), None);
    }

    #[test]
    fn the_size_comes_with_the_folder_unless_one_is_asked_for() {
        assert_eq!(default_dxcache_cap(true, &[]), Some((SHADER_DISK_CACHE_MAX_SIZE_SETTING, DEFAULT_DXCACHE_MB)));
        assert_eq!(default_dxcache_cap(true, &[(0x0005_F543, 2)]), Some((SHADER_DISK_CACHE_MAX_SIZE_SETTING, 16384)));
        assert_eq!(default_dxcache_cap(true, &[(SHADER_DISK_CACHE_MAX_SIZE_SETTING, u32::MAX)]), None);
        assert_eq!(default_dxcache_cap(false, &[]), None);
    }

    #[test]
    fn a_cache_folder_set_for_the_run_drops_an_asked_for_size_and_keeps_the_rest() {
        let asked = [(0x0005_F543, 2), (SHADER_DISK_CACHE_MAX_SIZE_SETTING, u32::MAX)];
        assert_eq!(driver_dwords(true, false, &asked), [(0x0005_F543, 2)]);
        assert_eq!(driver_dwords(false, false, &asked), asked);
        assert_eq!(driver_dwords(false, true, &asked), asked);
        assert_eq!(
            driver_dwords(false, true, &[(0x0005_F543, 2)]),
            [(0x0005_F543, 2), (SHADER_DISK_CACHE_MAX_SIZE_SETTING, DEFAULT_DXCACHE_MB)]
        );
    }

    #[test]
    fn dxcache_folders_are_local_drive_paths_the_driver_can_take() {
        assert_eq!(normalize_dxcache_dir("c:/fixture/cache/dxcache").unwrap(), (r"C:\fixture\cache\dxcache".to_owned(), 'C'));
        assert_eq!(normalize_dxcache_dir(r"\\?\D:\larp\dxcache").unwrap(), (r"D:\larp\dxcache".to_owned(), 'D'));
        assert_eq!(normalize_dxcache_dir(r"E:\x\").unwrap().0, r"E:\x");
        for bad in [
            "",
            r"\\server\share\dxcache",
            r"\\?\UNC\server\share\dxcache",
            r"C:\",
            r"relative\dxcache",
            r"C:dxcache",
            r"%LOCALAPPDATA%\dxcache",
            r"C:\a\..\b",
            r"C:\a\.\b",
            "C:\\a\0b",
        ] {
            assert!(normalize_dxcache_dir(bad).is_err(), "{bad:?}");
        }
        let at_limit = format!(r"C:\{}", "a".repeat(MAX_DXCACHE_DIR_UTF16 - 3));
        assert_eq!(normalize_dxcache_dir(&at_limit).unwrap().0.encode_utf16().count(), MAX_DXCACHE_DIR_UTF16);
        assert!(normalize_dxcache_dir(&format!("{at_limit}a")).is_err());
    }

    #[test]
    fn a_dxcache_folder_is_written_as_a_nul_terminated_utf16_string() {
        let mut current = [0xAAu8; 4100];
        encode_wstring(r"C:\é", &mut current).unwrap();
        let units: Vec<u16> = r"C:\é".encode_utf16().collect();
        let want: Vec<u8> = units.iter().flat_map(|u| u.to_le_bytes()).collect();
        assert_eq!(&current[..want.len()], &want[..]);
        assert!(current[want.len()..].iter().all(|&b| b == 0));
        assert!(encode_wstring("a\0b", &mut current).is_err());
        assert!(encode_wstring(&"a".repeat(UNICODE_LEN), &mut current).is_err());
        assert!(encode_wstring(&"a".repeat(UNICODE_LEN - 1), &mut current).is_ok());
    }

    #[test]
    fn a_refused_write_asks_for_an_administrator_prompt() {
        let refused = write_failed("NvAPI_DRS_SetSetting", INVALID_USER_PRIVILEGE).to_string();
        assert!(refused.contains("administrator prompt"), "{refused}");
        assert!(refused.starts_with("NvAPI_DRS_SetSetting"), "{refused}");
        let other = write_failed("NvAPI_DRS_SetSetting", SETTING_NOT_FOUND).to_string();
        assert_eq!(other, "NvAPI_DRS_SetSetting failed (-160)");
    }

    #[test]
    fn larp_exe_at_2048_with_agility_is_quiet() {
        let (warn, line) = shader_heap_report("larp.exe", Some(Some(2048)), Some(Some(2048)), true);
        assert!(!warn, "{line}");
        assert!(line.contains("larp.exe: 2048 MiB"), "{line}");
    }

    #[test]
    fn missing_agility_or_default_heap_warns() {
        let (warn, line) = shader_heap_report("larp.exe", Some(Some(2048)), Some(Some(2048)), false);
        assert!(warn, "{line}");
        assert!(line.contains("D3D12Core.dll"), "{line}");
        let (warn2, line2) = shader_heap_report("larp.exe", Some(None), Some(None), true);
        assert!(warn2, "{line2}");
        assert!(line2.contains("512 MiB"), "{line2}");
    }

    #[test]
    fn exe_names_defaults_to_running_executable_first_and_deduplicates() {
        assert_eq!(
            exe_names(Some("larp-znver5.exe"), &[]),
            vec!["larp-znver5.exe", "larp.exe"]
        );
        assert_eq!(
            exe_names(Some("larp-alderlake.exe"), &["LARP-ZNVER5.EXE".to_owned()]),
            vec!["larp-alderlake.exe", "larp.exe", "LARP-ZNVER5.EXE"]
        );
        assert_eq!(
            exe_names(Some("larp.exe"), &["larp.exe".to_owned()]),
            vec!["larp.exe"]
        );
        assert_eq!(
            exe_names(Some("custom-larp"), &[]),
            vec!["custom-larp.exe", "larp.exe"]
        );
        assert_eq!(exe_names(None, &[]), vec!["larp.exe"]);
    }

    #[test]
    fn install_exe_names_picks_up_sibling_engine_binaries() {
        let dir = std::env::temp_dir().join(format!("larp-nvp-sib-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let larp = dir.join("larp.exe");
        let zn5 = dir.join("larp-znver5.exe");
        std::fs::write(&larp, b"").unwrap();
        std::fs::write(&zn5, b"").unwrap();

        let from_v3 = install_exe_names(Some(&larp), &[]);
        assert_eq!(from_v3, vec!["larp.exe", "larp-znver5.exe"]);

        let from_zn5 = install_exe_names(Some(&zn5), &[]);
        assert_eq!(from_zn5, vec!["larp-znver5.exe", "larp.exe"]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn manual_powershell_command_uses_actual_folder_and_exe_and_escapes_specials() {
        assert_eq!(
            manual_powershell_command_from_str(
                Some(r"\\?\D:\Games\Larp v0.7.2\bin\larp-znver5.exe"),
                2048,
                true,
            ),
            r#"Set-Location -LiteralPath "D:\Games\Larp v0.7.2\bin"; .\larp-znver5.exe nv-profile --mb 2048 --heap-only"#
        );
        assert_eq!(
            manual_powershell_command_from_str(
                Some(r"C:\My $Dir\bin\my larp.exe"),
                2048,
                false,
            ),
            r#"Set-Location -LiteralPath 'C:\My $Dir\bin'; & '.\my larp.exe' nv-profile --mb 2048"#
        );
        assert_eq!(
            manual_powershell_command_from_str(None, 2048, false),
            r#"Set-Location -LiteralPath "<your-extracted-folder>\bin"; .\larp.exe nv-profile --mb 2048"#
        );
    }

    #[test]
    fn prompt_bypass_protects_bench_ci_headless_and_explicit_opt_outs() {
        let none: [(&str, &str); 0] = [];
        let no_args: [&str; 0] = [];
        // Normal interactive launch MUST NOT bypass
        assert_eq!(prompt_bypass_reason(none, no_args, true), None);
        // Non-interactive Windows session bypasses
        assert_eq!(
            prompt_bypass_reason(none, no_args, false),
            Some(PromptBypassReason::NonInteractiveSession)
        );
        // Bench / play / QA env vars bypass
        assert_eq!(
            prompt_bypass_reason([("LARP_BENCH_PROFILE", "mixed")], no_args, true),
            Some(PromptBypassReason::BenchEnv)
        );
        assert_eq!(
            prompt_bypass_reason([("LARP_BENCH_EVENT_PATH", r"D:\run\frame.json")], no_args, true),
            Some(PromptBypassReason::BenchEnv)
        );
        assert_eq!(
            prompt_bypass_reason([("LARP_INPUT_SCRIPT", r"D:\run\neutral.txt")], no_args, true),
            Some(PromptBypassReason::BenchEnv)
        );
        // --bench CLI arg bypasses
        assert_eq!(
            prompt_bypass_reason(none, ["--bench"], true),
            Some(PromptBypassReason::BenchArg)
        );
        assert_eq!(
            prompt_bypass_reason(none, ["--bench=mixed"], true),
            Some(PromptBypassReason::BenchArg)
        );
        // Explicit opt-outs bypass
        assert_eq!(
            prompt_bypass_reason([("LARP_SKIP_NV_PROFILE_PROMPT", "1")], no_args, true),
            Some(PromptBypassReason::SkipEnv)
        );
        assert_eq!(
            prompt_bypass_reason([("LARP_ALLOW_LOW_NV_HEAP", "1")], no_args, true),
            Some(PromptBypassReason::AllowLowHeapEnv)
        );
        assert_eq!(
            prompt_bypass_reason([("LARP_NV_PROFILE_RELAUNCHED", "1")], no_args, true),
            Some(PromptBypassReason::AlreadyRelaunched)
        );
        // CI / test runner env bypasses
        assert_eq!(
            prompt_bypass_reason([("CI", "true")], no_args, true),
            Some(PromptBypassReason::CiOrTestEnv)
        );
        assert_eq!(
            prompt_bypass_reason([("RUST_TEST_THREADS", "4")], no_args, true),
            Some(PromptBypassReason::CiOrTestEnv)
        );
        // False/0 opt-out values do NOT bypass
        assert_eq!(
            prompt_bypass_reason(
                [("LARP_SKIP_NV_PROFILE_PROMPT", "0"), ("LARP_ALLOW_LOW_NV_HEAP", "0")],
                no_args,
                true
            ),
            None
        );
    }

    #[test]
    fn missing_required_heap_checks_strictly_below_2048_on_nvidia_only() {
        assert_eq!(missing_required_heap(None), None);
        assert_eq!(missing_required_heap(Some(Some(2048))), None);
        assert_eq!(missing_required_heap(Some(Some(4096))), None);
        assert_eq!(missing_required_heap(Some(Some(1024))), Some(Some(1024)));
        assert_eq!(missing_required_heap(Some(None)), Some(None));
    }

    #[test]
    fn warning_banner_and_dialog_are_clear_and_harness_log_safe() {
        let cmd = manual_powershell_command_from_str(
            Some(r"C:\Larp\bin\larp-znver5.exe"),
            REQUIRED_HEAP_MB,
            true,
        );
        let banner = format_low_heap_banner("larp-znver5.exe", None, &cmd);
        assert!(banner.contains("REQUIRED NVIDIA SETUP MISSING"), "{banner}");
        assert!(banner.contains("larp-znver5.exe"), "{banner}");
        assert!(banner.contains("2048 MiB"), "{banner}");
        assert!(banner.contains(&cmd), "{banner}");
        // Must never emit fatal harness log tokens on stderr
        assert!(!banner.contains("ERROR:"), "{banner}");
        assert!(!banner.to_ascii_lowercase().contains("device removed"), "{banner}");
        assert!(!banner.to_ascii_lowercase().contains("panic"), "{banner}");

        let dialog = format_low_heap_dialog("larp-znver5.exe", Some(1024), &cmd, None);
        assert!(dialog.contains("YES (Recommended)"), "{dialog}");
        assert!(dialog.contains("Continue Anyway (Acknowledge Risk)"), "{dialog}");
        assert!(dialog.contains("CANCEL"), "{dialog}");
        assert!(dialog.contains(&cmd), "{dialog}");
    }

    #[test]
    fn startup_guard_loop_handles_apply_retry_acknowledge_and_cancel() {
        // 1. Immediate YES + successful apply -> Relaunch
        let out = run_startup_guard_loop(
            None,
            |_, _| GuardChoice::ApplyNow,
            || true,
            || Some(Some(2048)),
        );
        assert_eq!(out, StartupGuardOutcome::Relaunch);

        // 2. First YES declined/failed -> loops with retry note -> second YES succeeds -> Relaunch
        let step = std::cell::Cell::new(0u32);
        let out = run_startup_guard_loop(
            Some(1024),
            |cur, note| {
                let n = step.get() + 1;
                step.set(n);
                if n == 1 {
                    assert_eq!(cur, Some(1024));
                    assert!(note.is_none());
                } else {
                    assert!(note.is_some());
                }
                GuardChoice::ApplyNow
            },
            || step.get() >= 2,
            || if step.get() >= 2 { Some(Some(2048)) } else { Some(Some(1024)) },
        );
        assert_eq!(out, StartupGuardOutcome::Relaunch);
        assert_eq!(step.get(), 2);

        // 3. Explicit NO (Continue Anyway / Acknowledge Risk) -> Continue without locking user out
        let out = run_startup_guard_loop(
            None,
            |_, _| GuardChoice::ContinueAnyway,
            || unreachable!(),
            || unreachable!(),
        );
        assert_eq!(out, StartupGuardOutcome::Continue);

        // 4. First YES declined -> user then chooses NO -> Continue
        let mut attempts = 0;
        let out = run_startup_guard_loop(
            None,
            |_, note| {
                attempts += 1;
                if attempts == 1 {
                    assert!(note.is_none());
                    GuardChoice::ApplyNow
                } else {
                    assert!(note.is_some());
                    GuardChoice::ContinueAnyway
                }
            },
            || false,
            || Some(None),
        );
        assert_eq!(out, StartupGuardOutcome::Continue);
        assert_eq!(attempts, 2);

        // 5. CANCEL -> clean Exit(0)
        let out = run_startup_guard_loop(
            None,
            |_, _| GuardChoice::Cancel,
            || unreachable!(),
            || unreachable!(),
        );
        assert_eq!(out, StartupGuardOutcome::Exit(0));
    }

    #[test]
    fn renamed_exe_report_names_mb_2048_in_fix_hint() {
        let (warn, line) = shader_heap_report("larp-znver5.exe", Some(None), Some(Some(2048)), true);
        assert!(warn, "{line}");
        assert!(line.contains("larp-znver5.exe nv-profile --mb 2048"), "{line}");
    }

    #[test]
    fn admin_privilege_error_is_typed_and_includes_manual_command() {
        let err = write_failed("NvAPI_DRS_SetSetting", INVALID_USER_PRIVILEGE);
        assert!(is_admin_required_error(&err));
        let msg = err.to_string();
        assert!(msg.contains("Set-Location -LiteralPath"), "{msg}");
        assert!(msg.contains("nv-profile --mb 2048"), "{msg}");
        let other = write_failed("NvAPI_DRS_SetSetting", SETTING_NOT_FOUND);
        assert!(!is_admin_required_error(&other));
    }
}

const DIRECT_DEFAULT_MB: u32 = 3072;

#[derive(Debug, Default, PartialEq, Eq)]
struct DirectOptions {
    set: Option<u32>,
    remove: bool,
    force: bool,
    status: bool,
}

const DIRECT_HELP: &str = "Configure the NVIDIA shader heap for this executable

Usage: larp.exe nv-profile [OPTIONS]

Options:
      --set <MB>  Set the shader heap in MiB (1024, 2048, or 3072). Defaults to 3072.
      --remove    Remove the shader heap profile used by this executable.
      --force     Remove the profile while LARP_CACHE_DIR names a preset cache.
      --status    Show the effective shader heap for this executable.
  -h, --help      Print help
";

#[derive(Debug, PartialEq, Eq)]
enum DirectParseError {
    Help,
    Usage(String),
}

fn parse_direct_options(args: &[OsString]) -> std::result::Result<DirectOptions, DirectParseError> {
    let mut options = DirectOptions::default();
    let mut i = 0;
    while i < args.len() {
        let Some(arg) = args[i].to_str() else {
            return Err(DirectParseError::Usage(format!(
                "invalid UTF-8 argument {:?}",
                args[i]
            )));
        };
        if arg == "-h" || arg == "--help" {
            return Err(DirectParseError::Help);
        } else if arg == "--set" {
            i += 1;
            let raw = args
                .get(i)
                .and_then(|v| v.to_str())
                .ok_or_else(|| DirectParseError::Usage("a value is required for '--set <MB>'".into()))?;
            let mb = raw.parse::<u32>().map_err(|_| {
                DirectParseError::Usage(format!("invalid value '{raw}' for '--set <MB>'"))
            })?;
            options.set = Some(mb);
        } else if let Some(raw) = arg.strip_prefix("--set=") {
            let mb = raw.parse::<u32>().map_err(|_| {
                DirectParseError::Usage(format!("invalid value '{raw}' for '--set <MB>'"))
            })?;
            options.set = Some(mb);
        } else if arg == "--remove" {
            options.remove = true;
        } else if arg == "--force" {
            options.force = true;
        } else if arg == "--status" {
            options.status = true;
        } else {
            return Err(DirectParseError::Usage(format!("unexpected argument '{arg}'")));
        }
        i += 1;
    }
    if options.set.is_some() && options.remove {
        return Err(DirectParseError::Usage(
            "the argument '--set <MB>' cannot be used with '--remove'".into(),
        ));
    }
    if options.set.is_some() && options.status {
        return Err(DirectParseError::Usage(
            "the argument '--set <MB>' cannot be used with '--status'".into(),
        ));
    }
    if options.remove && options.status {
        return Err(DirectParseError::Usage(
            "the argument '--remove' cannot be used with '--status'".into(),
        ));
    }
    if options.force && !options.remove {
        return Err(DirectParseError::Usage(
            "the argument '--force' requires '--remove'".into(),
        ));
    }
    Ok(options)
}

pub fn direct_command(exe: &Path, args: Vec<OsString>) -> u32 {
    use std::io::Write;

    let options = match parse_direct_options(&args) {
        Ok(options) => options,
        Err(DirectParseError::Help) => {
            let _ = write!(std::io::stdout(), "{DIRECT_HELP}");
            return 0;
        }
        Err(DirectParseError::Usage(msg)) => {
            let _ = writeln!(std::io::stderr(), "error: {msg}

{DIRECT_HELP}");
            return 2;
        }
    };
    match configure_direct(exe, options) {
        Ok(()) => 0,
        Err(error) => {
            use std::io::Write;
            let _ = writeln!(std::io::stderr(), "nv-profile: {error:#}");
            1
        }
    }
}

fn configure_direct(exe: &Path, options: DirectOptions) -> Result<()> {
    let exe = exe.file_name().context("missing executable name")?.to_string_lossy();
    if options.status {
        status(&[exe.clone().into_owned()])?;
        if let Some(bytes) = previous_install_heap(&Drs::open()?, &exe)? {
            println!("{PREVIOUS_INSTALL}: shader heap {}", describe(Some(bytes)));
        }
        return Ok(());
    }

    let mb = options.set.unwrap_or(DIRECT_DEFAULT_MB);
    if options.remove {
        if let Some(refusal) = remove_refusal_for(|key| std::env::var_os(key), options.force, &direct_profile_name(&exe)) {
            bail!(refusal);
        }
        println!("{}", remove_direct_heap(&Drs::open()?, &exe)?);
    } else {
        if ![1024, 2048, 3072].contains(&mb) { bail!("invalid shader heap size {mb} MiB"); }
        println!("{}", set_direct_heap(&Drs::open()?, &exe, mb)?);
    }
    Ok(())
}

const PREVIOUS_INSTALL: &str = "previous install";
const PREVIOUS_DIRECT_PROFILE: &str = "Native-VI.exe (shader heap)";

trait HeapProfiles {
    fn owner(&self, exe: &str) -> Result<Option<(Handle, String)>>;
    fn find(&self, profile: &str) -> Result<Option<Handle>>;
    fn create(&self, profile: &str) -> Result<Handle>;
    fn add(&self, profile: Handle, exe: &str) -> Result<()>;
    fn heap_bytes(&self, profile: Handle) -> Result<Option<u32>>;
    fn set_heap_bytes(&self, profile: Handle, bytes: u32) -> Result<()>;
    fn delete(&self, profile: Handle) -> Result<()>;
    fn commit(&self) -> Result<()>;
}

impl HeapProfiles for Drs {
    fn owner(&self, exe: &str) -> Result<Option<(Handle, String)>> {
        self.profile_for_exe(exe)
    }
    fn find(&self, profile: &str) -> Result<Option<Handle>> {
        self.find_profile(profile)
    }
    fn create(&self, profile: &str) -> Result<Handle> {
        self.create_profile(profile)
    }
    fn add(&self, profile: Handle, exe: &str) -> Result<()> {
        self.add_app(profile, exe)
    }
    fn heap_bytes(&self, profile: Handle) -> Result<Option<u32>> {
        self.heap(profile)
    }
    fn set_heap_bytes(&self, profile: Handle, bytes: u32) -> Result<()> {
        self.set_dword(profile, SHADER_HEAP_SETTING, bytes)
    }
    fn delete(&self, profile: Handle) -> Result<()> {
        self.delete_profile(profile)
    }
    fn commit(&self) -> Result<()> {
        self.save()
    }
}

fn is_shared_exe(exe: &str) -> bool {
    KNOWN_ENGINE_EXES.iter().any(|known| known.eq_ignore_ascii_case(exe))
}

fn direct_profile_name(exe: &str) -> String {
    if is_shared_exe(exe) { PROFILE.to_owned() } else { format!("{exe} (shader heap)") }
}

fn is_own_profile(exe: &str, profile: &str) -> bool {
    profile == direct_profile_name(exe) || profile == format!("{exe} (shader heap)")
}

fn previous_install_heap(profiles: &impl HeapProfiles, exe: &str) -> Result<Option<u32>> {
    if !is_shared_exe(exe) {
        return Ok(None);
    }
    match profiles.find(PREVIOUS_DIRECT_PROFILE)? {
        Some(handle) => profiles.heap_bytes(handle),
        None => Ok(None),
    }
}

fn set_direct_heap(profiles: &impl HeapProfiles, exe: &str, mb: u32) -> Result<String> {
    let handle = match profiles.owner(exe)? {
        Some((handle, name)) if is_own_profile(exe, &name) => handle,
        Some((_, name)) => {
            bail!("{exe} already belongs to NVIDIA profile \"{name}\". Remove its application entry there before setting an independent shader heap");
        }
        None => {
            let profile = direct_profile_name(exe);
            let handle = match profiles.find(&profile)? {
                Some(handle) => handle,
                None => profiles.create(&profile)?,
            };
            profiles.add(handle, exe)?;
            handle
        }
    };
    profiles.set_heap_bytes(handle, bytes_of(mb))?;
    profiles.commit()?;
    Ok(format!("{exe}: shader heap set to {mb} MiB"))
}

fn remove_direct_heap(profiles: &impl HeapProfiles, exe: &str) -> Result<String> {
    match profiles.owner(exe)? {
        Some((handle, name)) if is_own_profile(exe, &name) => {
            profiles.delete(handle)?;
            profiles.commit()?;
            Ok(format!("{exe}: removed \"{name}\""))
        }
        _ => Ok(format!("{exe}: no \"{}\" profile to remove", direct_profile_name(exe))),
    }
}

#[cfg(test)]
mod direct_options_tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    #[derive(Clone)]
    struct FakeProfile {
        name: String,
        apps: Vec<String>,
        heap: Option<u32>,
    }

    #[derive(Default)]
    struct FakeDriver {
        profiles: RefCell<Vec<Option<FakeProfile>>>,
        commits: Cell<usize>,
    }

    impl FakeDriver {
        fn with(profiles: &[(&str, &[&str], Option<u32>)]) -> Self {
            let profiles = profiles
                .iter()
                .map(|(name, apps, mb)| {
                    Some(FakeProfile {
                        name: (*name).to_owned(),
                        apps: apps.iter().map(|app| (*app).to_owned()).collect(),
                        heap: mb.map(bytes_of),
                    })
                })
                .collect();
            Self { profiles: RefCell::new(profiles), commits: Cell::new(0) }
        }

        fn state(&self) -> Vec<(String, Vec<String>, Option<u32>)> {
            self.profiles
                .borrow()
                .iter()
                .flatten()
                .map(|p| (p.name.clone(), p.apps.clone(), p.heap.map(|bytes| bytes >> 20)))
                .collect()
        }

        fn position(&self, matches: impl Fn(&FakeProfile) -> bool) -> Option<usize> {
            self.profiles.borrow().iter().position(|p| p.as_ref().is_some_and(&matches))
        }

        fn update<T>(&self, handle: Handle, change: impl FnOnce(&mut FakeProfile) -> T) -> T {
            change(self.profiles.borrow_mut()[handle as usize - 1].as_mut().expect("live profile"))
        }
    }

    fn handle(position: usize) -> Handle {
        std::ptr::without_provenance_mut(position + 1)
    }

    impl HeapProfiles for FakeDriver {
        fn owner(&self, exe: &str) -> Result<Option<(Handle, String)>> {
            let position = self.position(|p| p.apps.iter().any(|app| app.eq_ignore_ascii_case(exe)));
            Ok(position.map(|i| (handle(i), self.update(handle(i), |p| p.name.clone()))))
        }
        fn find(&self, profile: &str) -> Result<Option<Handle>> {
            Ok(self.position(|p| p.name == profile).map(handle))
        }
        fn create(&self, profile: &str) -> Result<Handle> {
            assert!(self.find(profile)?.is_none());
            let mut profiles = self.profiles.borrow_mut();
            profiles.push(Some(FakeProfile { name: profile.to_owned(), apps: Vec::new(), heap: None }));
            Ok(handle(profiles.len() - 1))
        }
        fn add(&self, profile: Handle, exe: &str) -> Result<()> {
            assert!(self.owner(exe)?.is_none());
            self.update(profile, |p| p.apps.push(exe.to_owned()));
            Ok(())
        }
        fn heap_bytes(&self, profile: Handle) -> Result<Option<u32>> {
            Ok(self.update(profile, |p| p.heap))
        }
        fn set_heap_bytes(&self, profile: Handle, bytes: u32) -> Result<()> {
            self.update(profile, |p| p.heap = Some(bytes));
            Ok(())
        }
        fn delete(&self, profile: Handle) -> Result<()> {
            self.profiles.borrow_mut()[profile as usize - 1] = None;
            Ok(())
        }
        fn commit(&self) -> Result<()> {
            self.commits.set(self.commits.get() + 1);
            Ok(())
        }
    }

    fn row(name: &str, apps: &[&str], mb: Option<u32>) -> (String, Vec<String>, Option<u32>) {
        (name.to_owned(), apps.iter().map(|app| (*app).to_owned()).collect(), mb)
    }

    #[test]
    fn an_upgraders_shared_larp_profile_is_reused_and_reaches_3072() {
        let driver = FakeDriver::with(&[(PROFILE, &["larp.exe", "larp-znver5.exe"], Some(2048))]);
        set_direct_heap(&driver, "larp.exe", DIRECT_DEFAULT_MB).unwrap();
        assert_eq!(driver.state(), [row(PROFILE, &["larp.exe", "larp-znver5.exe"], Some(3072))]);
        assert_eq!(driver.commits.get(), 1);
        set_direct_heap(&driver, "LARP.EXE", 1024).unwrap();
        assert_eq!(driver.state(), [row(PROFILE, &["larp.exe", "larp-znver5.exe"], Some(1024))]);
    }

    #[test]
    fn a_profile_named_after_larp_exe_is_reused_too() {
        let driver = FakeDriver::with(&[("larp.exe (shader heap)", &["larp.exe"], Some(1024))]);
        set_direct_heap(&driver, "larp.exe", 3072).unwrap();
        assert_eq!(driver.state(), [row("larp.exe (shader heap)", &["larp.exe"], Some(3072))]);
    }

    #[test]
    fn a_fresh_install_and_a_profile_without_the_app_both_end_up_in_the_larp_profile() {
        for existing in [&[][..], &[(PROFILE, &["larp-znver5.exe"][..], Some(1024))][..]] {
            let driver = FakeDriver::with(existing);
            set_direct_heap(&driver, "larp.exe", 3072).unwrap();
            let state = driver.state();
            assert_eq!(state.len(), 1);
            assert_eq!((state[0].0.as_str(), state[0].2), (PROFILE, Some(3072)));
            assert!(state[0].1.iter().any(|app| app == "larp.exe"));
        }
    }

    #[test]
    fn an_unrelated_profile_is_refused_and_left_alone() {
        let driver = FakeDriver::with(&[("Someone Else", &["larp.exe"], Some(512))]);
        let error = set_direct_heap(&driver, "larp.exe", 3072).unwrap_err().to_string();
        assert!(error.contains("already belongs to NVIDIA profile \"Someone Else\""), "{error}");
        assert!(remove_direct_heap(&driver, "larp.exe").unwrap().contains("no \"Larp (shader heap)\" profile"));
        assert_eq!(driver.state(), [row("Someone Else", &["larp.exe"], Some(512))]);
        assert_eq!(driver.commits.get(), 0);
    }

    #[test]
    fn an_old_install_keeps_its_own_profile_and_reports_its_heap_to_the_new_one() {
        let driver = FakeDriver::with(&[
            (PROFILE, &["larp.exe"], Some(2048)),
            (PREVIOUS_DIRECT_PROFILE, &["Native-VI.exe"], Some(3072)),
        ]);
        assert_eq!(previous_install_heap(&driver, "larp.exe").unwrap(), Some(bytes_of(3072)));
        assert_eq!(previous_install_heap(&driver, "Native-VI.exe").unwrap(), None);
        set_direct_heap(&driver, "Native-VI.exe", 1024).unwrap();
        assert_eq!(driver.state()[0], row(PROFILE, &["larp.exe"], Some(2048)));
        assert_eq!(driver.state()[1], row(PREVIOUS_DIRECT_PROFILE, &["Native-VI.exe"], Some(1024)));
        remove_direct_heap(&driver, "larp.exe").unwrap();
        assert_eq!(driver.state(), [row(PREVIOUS_DIRECT_PROFILE, &["Native-VI.exe"], Some(1024))]);
        assert_eq!(previous_install_heap(&FakeDriver::default(), "larp.exe").unwrap(), None);
    }

    fn os(args: &[&str]) -> Vec<OsString> {
        args.iter().map(OsString::from).collect()
    }

    #[test]
    fn parses_all_direct_flags_and_defaults() {
        assert_eq!(parse_direct_options(&os(&[])), Ok(DirectOptions::default()));
        assert_eq!(
            parse_direct_options(&os(&["--set", "2048"])),
            Ok(DirectOptions { set: Some(2048), ..Default::default() })
        );
        assert_eq!(
            parse_direct_options(&os(&["--set=3072"])),
            Ok(DirectOptions { set: Some(3072), ..Default::default() })
        );
        assert_eq!(
            parse_direct_options(&os(&["--remove", "--force"])),
            Ok(DirectOptions { remove: true, force: true, ..Default::default() })
        );
        assert_eq!(
            parse_direct_options(&os(&["--status"])),
            Ok(DirectOptions { status: true, ..Default::default() })
        );
        assert_eq!(parse_direct_options(&os(&["-h"])), Err(DirectParseError::Help));
        assert_eq!(parse_direct_options(&os(&["--help"])), Err(DirectParseError::Help));
    }

    #[test]
    fn rejects_conflicts_missing_requires_and_bad_values() {
        assert!(matches!(parse_direct_options(&os(&["--set", "2048", "--remove"])), Err(DirectParseError::Usage(_))));
        assert!(matches!(parse_direct_options(&os(&["--set=2048", "--status"])), Err(DirectParseError::Usage(_))));
        assert!(matches!(parse_direct_options(&os(&["--remove", "--status"])), Err(DirectParseError::Usage(_))));
        assert!(matches!(parse_direct_options(&os(&["--force"])), Err(DirectParseError::Usage(_))));
        assert!(matches!(parse_direct_options(&os(&["--set"])), Err(DirectParseError::Usage(_))));
        assert!(matches!(parse_direct_options(&os(&["--set", "nope"])), Err(DirectParseError::Usage(_))));
        assert!(matches!(parse_direct_options(&os(&["--unknown"])), Err(DirectParseError::Usage(_))));
    }
}
