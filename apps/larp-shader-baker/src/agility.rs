use std::ffi::{CString, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface, PCSTR};
use windows_sys::Win32::Foundation::HMODULE;
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW};

const RUNTIME_DIR: &str = "D3D12";
const RUNTIME_DLL: &str = "D3D12Core.dll";
const FIRST_AGILITY_SDK: u32 = 4;
const FIXED_FILE_INFO: [u8; 4] = 0xFEEF_04BD_u32.to_le_bytes();

type GetInterface = unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut c_void) -> HRESULT;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GameRuntime {
    pub dll: PathBuf,
    pub relative_dir: &'static str,
}

pub fn game_runtime(program_dir: &Path) -> Option<GameRuntime> {
    [(program_dir.parent(), "..\\D3D12\\"), (Some(program_dir), ".\\D3D12\\")].into_iter().find_map(|(dir, relative_dir)| {
        let dll = dir?.join(RUNTIME_DIR).join(RUNTIME_DLL);
        dll.is_file().then_some(GameRuntime { dll, relative_dir })
    })
}

fn u16_at(bytes: &[u8], at: usize) -> Option<u16> {
    bytes.get(at..)?.first_chunk().map(|half| u16::from_le_bytes(*half))
}

fn u32_at(bytes: &[u8], at: usize) -> Option<u32> {
    bytes.get(at..)?.first_chunk().map(|word| u32::from_le_bytes(*word))
}

pub fn agility_version(dll: &[u8]) -> Option<u32> {
    let info = memchr::memmem::find(dll, &FIXED_FILE_INFO)?;
    let version = u32_at(dll, info + 8)?;
    let (major, minor) = (version >> 16, version & 0xffff);
    (major == 1 && minor >= 600).then_some(minor)
}

fn exported_sdk_version(dll: &[u8]) -> Option<u32> {
    let pe = u32_at(dll, 0x3c)? as usize;
    (dll.get(pe..pe + 4)? == b"PE\0\0").then_some(())?;
    let sections = usize::from(u16_at(dll, pe + 6)?);
    let optional = pe + 24;
    let table = optional + usize::from(u16_at(dll, pe + 20)?);
    (u16_at(dll, optional)? == 0x20b).then_some(())?;
    let offset = |rva: u32| {
        (0..sections).find_map(|index| {
            let header = table + index * 40;
            let (size, start) = (u32_at(dll, header + 8)?, u32_at(dll, header + 12)?);
            let (raw_size, raw) = (u32_at(dll, header + 16)?, u32_at(dll, header + 20)?);
            (start..start.checked_add(size.max(raw_size))?).contains(&rva).then(|| (rva - start + raw) as usize)
        })
    };
    let exports = offset(u32_at(dll, optional + 112)?)?;
    let names = u32_at(dll, exports + 24)? as usize;
    let functions = offset(u32_at(dll, exports + 28)?)?;
    let name_table = offset(u32_at(dll, exports + 32)?)?;
    let ordinals = offset(u32_at(dll, exports + 36)?)?;
    (0..names).find_map(|index| {
        let name = offset(u32_at(dll, name_table + index * 4)?)?;
        dll.get(name..)?.starts_with(b"D3D12SDKVersion\0").then_some(())?;
        let ordinal = usize::from(u16_at(dll, ordinals + index * 2)?);
        u32_at(dll, offset(u32_at(dll, functions + ordinal * 4)?)?)
    })
}

fn windows_runtime_version() -> u32 {
    let windows = std::env::var_os("SystemRoot").map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from);
    std::fs::read(windows.join("System32").join(RUNTIME_DLL))
        .ok()
        .and_then(|dll| exported_sdk_version(&dll))
        .filter(|version| (FIRST_AGILITY_SDK..10_000).contains(version))
        .unwrap_or(FIRST_AGILITY_SDK)
}

fn d3d12_get_interface() -> Option<GetInterface> {
    static MODULE: OnceLock<usize> = OnceLock::new();
    unsafe {
        let module = *MODULE.get_or_init(|| {
            LoadLibraryExW(windows_sys::w!("d3d12.dll"), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) as usize
        }) as HMODULE;
        if module.is_null() {
            return None;
        }
        GetProcAddress(module, c"D3D12GetInterface".as_ptr().cast())
            .map(|found| std::mem::transmute::<unsafe extern "system" fn() -> isize, GetInterface>(found))
    }
}

fn sdk_configuration() -> Option<ID3D12SDKConfiguration1> {
    let get_interface = d3d12_get_interface()?;
    let mut raw = std::ptr::null_mut();
    unsafe {
        get_interface(&CLSID_D3D12SDKConfiguration, &ID3D12SDKConfiguration1::IID, &mut raw).ok().ok()?;
        (!raw.is_null()).then(|| ID3D12SDKConfiguration1::from_raw(raw))
    }
}

pub fn select_game_runtime(program_dir: &Path) -> Result<Option<u32>> {
    let Some(runtime) = game_runtime(program_dir) else { return Ok(None) };
    let dll = std::fs::read(&runtime.dll).with_context(|| format!("reading {}", runtime.dll.display()))?;
    let version = agility_version(&dll).with_context(|| format!("{} is not a Direct3D runtime", runtime.dll.display()))?;
    if version <= windows_runtime_version() {
        return Ok(None);
    }
    let Some(configuration) = sdk_configuration() else { return Ok(None) };
    let directory = CString::new(runtime.relative_dir)?;
    unsafe {
        let factory: ID3D12DeviceFactory = configuration
            .CreateDeviceFactory(version, PCSTR(directory.as_ptr().cast()))
            .context("loading the game's Direct3D runtime")?;
        factory.ApplyToGlobalState().context("selecting the game's Direct3D runtime")?;
    }
    Ok(Some(version))
}

fn feature<T: Default>(device: &ID3D12Device, kind: D3D12_FEATURE, mut data: T) -> T {
    let asked = unsafe { device.CheckFeatureSupport(kind, (&raw mut data).cast(), size_of::<T>() as u32) };
    asked.map_or_else(|_| T::default(), |()| data)
}

fn runs_the_game(device: &ID3D12Device) -> bool {
    let options = feature(device, D3D12_FEATURE_D3D12_OPTIONS12, D3D12_FEATURE_DATA_D3D12_OPTIONS12::default());
    options.EnhancedBarriersSupported.as_bool() && device.cast::<ID3D12Device10>().is_ok()
}

fn has_mesh_shaders(device: &ID3D12Device) -> bool {
    let options = feature(device, D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS7::default());
    let newest = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
    let model = feature(device, D3D12_FEATURE_SHADER_MODEL, newest);
    options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GameAdapter {
    pub name: String,
    pub mesh_shaders: bool,
}

fn adapter_name(adapter: &IDXGIAdapter1) -> Option<String> {
    let description = unsafe { adapter.GetDesc1() }.ok()?;
    let software = description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0;
    let name = description.Description.split(|&unit| unit == 0).next().map(String::from_utf16_lossy)?;
    (!software).then(|| name.trim().to_owned())
}

fn device_on(adapter: Option<&IDXGIAdapter1>) -> Option<ID3D12Device> {
    let mut device = None;
    let adapter: Option<IUnknown> = adapter.map(Interface::cast).transpose().ok()?;
    unsafe { D3D12CreateDevice(adapter.as_ref(), D3D_FEATURE_LEVEL_12_0, &mut device) }.ok()?;
    device.filter(runs_the_game)
}

pub fn game_adapter() -> Result<GameAdapter> {
    let factory: Option<IDXGIFactory6> = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }.ok();
    let hardware = factory.into_iter().flat_map(|factory| {
        (0..).map_while(move |index| unsafe {
            factory.EnumAdapterByGpuPreference::<IDXGIAdapter1>(index, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE).ok()
        })
    });
    let preferred = hardware
        .filter_map(|adapter| adapter_name(&adapter).map(|name| (name, adapter)))
        .find_map(|(name, adapter)| device_on(Some(&adapter)).map(|device| (name, device)));
    let (name, device) = preferred
        .or_else(|| device_on(None).map(|device| ("default adapter".to_owned(), device)))
        .context("no graphics card here runs the game's Direct3D 12 features")?;
    Ok(GameAdapter { name, mesh_shaders: has_mesh_shaders(&device) })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("shader-baker-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn the_runtime_beside_the_game_wins_over_one_beside_the_tool() {
        let root = scratch("runtime");
        let tools = root.join("tools");
        for dir in [&root, &tools] {
            std::fs::create_dir_all(dir.join(RUNTIME_DIR)).unwrap();
        }
        assert_eq!(game_runtime(&tools), None);
        std::fs::write(tools.join(RUNTIME_DIR).join(RUNTIME_DLL), b"tool").unwrap();
        assert_eq!(game_runtime(&tools).unwrap().relative_dir, ".\\D3D12\\");
        std::fs::write(root.join(RUNTIME_DIR).join(RUNTIME_DLL), b"game").unwrap();
        let chosen = game_runtime(&tools).unwrap();
        assert_eq!(chosen.relative_dir, "..\\D3D12\\");
        assert_eq!(std::fs::read(chosen.dll).unwrap(), b"game");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn only_an_agility_file_version_is_a_runtime_version() {
        let info = |version: u32| [&b"junk"[..], &FIXED_FILE_INFO, &[0; 4], &version.to_le_bytes()].concat();
        assert_eq!(agility_version(&info(1 << 16 | 621)), Some(621));
        assert_eq!(agility_version(&info(10 << 16 | 621)), None);
        assert_eq!(agility_version(&info(1 << 16 | 4)), None);
        assert_eq!(agility_version(b"nothing"), None);
        assert_eq!(exported_sdk_version(b"nothing"), None);
    }
}
