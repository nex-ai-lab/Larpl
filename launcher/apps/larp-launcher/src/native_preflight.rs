//! Native launch requirements and a probe independent of the launcher UI.

use std::path::Path;

use anyhow::Result;
use serde::{Deserialize, Serialize};

const GIB: u64 = 1 << 30;
const MIN_VIEWS: u32 = 1_000_000;
const MIN_SAMPLERS: u32 = 2_048;
const MIN_AGILITY_WIN10: WindowsBuild = WindowsBuild {
    build: 19045,
    revision: 3393,
};
const FIRST_WIN11_BUILD: u32 = 22000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CheckSeverity {
    Pass,
    Advisory,
    Warn,
    Block,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CapabilityCheck {
    pub id: &'static str,
    pub title: String,
    pub severity: CheckSeverity,
    pub detail: String,
    pub action: Option<&'static str>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct WindowsBuild {
    pub build: u32,
    pub revision: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FileSystem {
    Ntfs,
    ExFat,
    Fat32,
    Other,
    #[default]
    Unknown,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VolumeCapabilities {
    pub free_bytes: Option<u64>,
    pub file_system: FileSystem,
    pub nvme: Option<bool>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DllMetadata {
    pub bytes: u64,
    pub file_version: Option<[u32; 4]>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum D3d12Runtime {
    Agility { sdk_version: u32 },
    System { agility_error: Option<String> },
    Unavailable(String),
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuCapabilities {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub adapter_luid: u64,
    /// NVIDIA release version (e.g. 576.00) or four-part AMD/Intel Windows driver version.
    pub driver_version: Option<String>,
    pub shader_model: u32,
    pub resource_binding_tier: u32,
    pub enhanced_barriers: bool,
    pub direct_heap_indexing: bool,
    pub gpu_upload_heap: bool,
    pub shader_visible_views: u32,
    pub shader_visible_samplers: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuCapabilities {
    pub avx2: bool,
    pub fma: bool,
    pub bmi2: bool,
    pub other_missing_v3_features: Vec<String>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PackGpuMatch {
    #[default]
    Absent,
    Match,
    Mismatch,
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeCapabilities {
    pub windows: Option<WindowsBuild>,
    pub gpu: Option<GpuCapabilities>,
    pub d3d12: D3d12Runtime,
    pub cpu: CpuCapabilities,
    pub source: VolumeCapabilities,
    pub install: VolumeCapabilities,
    pub dstorage: Option<DllMetadata>,
    pub dstoragecore: Option<DllMetadata>,
    pub d3d12core: Option<DllMetadata>,
    pub pack_gpu_match: PackGpuMatch,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativePreflightPolicy {
    pub require_bindless: bool,
    pub require_rebar: bool,
    pub txp_bake_pending: bool,
    pub txp_budget_bytes: u64,
    /// Output bytes already baked and verified by setup.
    pub txp_baked_bytes: u64,
}

impl Default for NativePreflightPolicy {
    fn default() -> Self {
        Self {
            require_bindless: false,
            require_rebar: false,
            txp_bake_pending: false,
            txp_budget_bytes: 65 * GIB,
            txp_baked_bytes: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct NativePreflightReport {
    pub capabilities: NativeCapabilities,
    pub bindless_ready: bool,
    pub checks: Vec<CapabilityCheck>,
}

impl NativePreflightReport {
    pub fn has_blockers(&self) -> bool {
        self.checks
            .iter()
            .any(|check| check.severity == CheckSeverity::Block)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NativeProbeRequest<'a> {
    pub source_dir: &'a Path,
    /// The directory containing Native-VI.exe and its companion DLLs.
    pub install_dir: &'a Path,
    /// If absent, use the first high-performance hardware DXGI adapter.
    pub adapter_luid: Option<u64>,
}

pub trait CapabilityProbe {
    fn probe(&self, request: &NativeProbeRequest<'_>) -> Result<NativeCapabilities>;
}

pub struct SystemCapabilityProbe;

#[cfg(not(windows))]
impl CapabilityProbe for SystemCapabilityProbe {
    fn probe(&self, _request: &NativeProbeRequest<'_>) -> Result<NativeCapabilities> {
        anyhow::bail!("Native hardware probing requires Windows")
    }
}

/// A fixed observation for testing policy independently of the host's hardware.
pub struct FixtureCapabilityProbe(pub NativeCapabilities);

impl CapabilityProbe for FixtureCapabilityProbe {
    fn probe(&self, _request: &NativeProbeRequest<'_>) -> Result<NativeCapabilities> {
        Ok(self.0.clone())
    }
}

pub fn run_native_preflight(
    probe: &dyn CapabilityProbe,
    request: &NativeProbeRequest<'_>,
    policy: &NativePreflightPolicy,
) -> Result<NativePreflightReport> {
    Ok(policy.evaluate(probe.probe(request)?))
}

fn check(
    id: &'static str,
    title: impl Into<String>,
    severity: CheckSeverity,
    detail: impl Into<String>,
    action: Option<&'static str>,
) -> CapabilityCheck {
    CapabilityCheck {
        id,
        title: title.into(),
        severity,
        detail: detail.into(),
        action,
    }
}

impl NativePreflightPolicy {
    pub fn evaluate(&self, capabilities: NativeCapabilities) -> NativePreflightReport {
        use CheckSeverity::*;
        let c = &capabilities;
        let mut checks = vec![runtime_check(c)];
        let mut missing_cpu = c.cpu.other_missing_v3_features.clone();
        for (available, name) in [
            (c.cpu.avx2, "AVX2"),
            (c.cpu.fma, "FMA"),
            (c.cpu.bmi2, "BMI2"),
        ] {
            if !available {
                missing_cpu.push(name.into());
            }
        }
        checks.push(if missing_cpu.is_empty() {
            check("native.cpu", "CPU instruction support", Pass, "x86-64-v3 available.", None)
        } else {
            check("native.cpu", "CPU instruction support", Block,
                format!("This build requires x86-64-v3. Missing {}. Launching can fail with 0xC000001D.", missing_cpu.join(", ")),
                Some("Use a CPU and operating environment that expose the required instructions."))
        });

        let bindless_ready = c.gpu.as_ref().is_some_and(|gpu| {
            gpu.shader_model >= 0x66
                && gpu.resource_binding_tier >= 3
                && gpu.direct_heap_indexing
                && gpu.enhanced_barriers
                && gpu.shader_visible_views >= MIN_VIEWS
                && gpu.shader_visible_samplers >= MIN_SAMPLERS
        });
        let bindless_detail = c.gpu.as_ref().map_or_else(
            || "No hardware adapter was available to verify bindless support.".into(),
            |gpu| format!(
                "{} reports SM {}.{}, Binding Tier {}, direct heap indexing {}, enhanced barriers {}, {} view descriptors and {} samplers.",
                gpu.name, gpu.shader_model >> 4, gpu.shader_model & 0xf, gpu.resource_binding_tier,
                gpu.direct_heap_indexing, gpu.enhanced_barriers, gpu.shader_visible_views, gpu.shader_visible_samplers
            ),
        );
        checks.push(check("native.bindless", if bindless_ready { "Bindless Ready" } else { "Bindless Not Ready" },
            if bindless_ready { Pass } else if self.require_bindless { Block } else { Advisory },
            bindless_detail,
            (!bindless_ready).then_some("Install current Windows and GPU driver updates or select an adapter with SM 6.6, Tier 3, enhanced barriers, direct heap indexing, 1,000,000 views and 2,048 samplers.")));

        let rebar = c.gpu.as_ref().is_some_and(|gpu| gpu.gpu_upload_heap);
        checks.push(if rebar {
            check("native.rebar", "GPU upload heaps", Pass, "D3D12 OPTIONS16 reports GPU upload heap support.", None)
        } else {
            check("native.rebar", "GPU upload heaps",
                if self.require_rebar { Block } else { Advisory },
                "GPU upload heaps are unavailable. Uploads can be slower. Windows and GPU driver support also affect OPTIONS16.",
                Some("Enable Above 4G Decoding and Resizable BAR (or Smart Access Memory) in firmware and update Windows and the graphics driver."))
        });
        checks.push(driver_check(c.gpu.as_ref()));

        let remaining = if self.txp_bake_pending {
            self.txp_budget_bytes.saturating_sub(self.txp_baked_bytes)
        } else {
            0
        };
        checks.push(disk_check(
            "native.disk.source",
            "Source volume",
            &c.source,
            0,
        ));
        checks.push(disk_check(
            "native.disk.install",
            "Install volume",
            &c.install,
            remaining,
        ));
        checks.push(file_system_check(
            "native.fs.source",
            "Source filesystem",
            &c.source,
            false,
        ));
        checks.push(file_system_check(
            "native.fs.install",
            "Install filesystem",
            &c.install,
            true,
        ));

        for (id, name, dll) in [
            ("native.dstorage", "dstorage.dll", &c.dstorage),
            ("native.dstoragecore", "dstoragecore.dll", &c.dstoragecore),
        ] {
            let (severity, detail, action) = match dll {
                Some(meta) if meta.bytes > 0 => {
                    let version = meta
                        .file_version
                        .map(|v| format!("{}.{}.{}.{}", v[0], v[1], v[2], v[3]));
                    let old = meta.file_version.is_some_and(|v| v[0] == 1 && v[1] < 4);
                    let detail = format!(
                        "Found in the install folder ({} bytes, file version {}).",
                        meta.bytes,
                        version.as_deref().unwrap_or("unavailable")
                    );
                    (
                        if old { Warn } else { Pass },
                        detail,
                        old.then_some("Restore the bundled DirectStorage 1.4 DLL pair."),
                    )
                }
                _ => (
                    Block,
                    format!("{name} is missing or empty in the install folder."),
                    Some("Restore both DirectStorage 1.4 DLLs from the launcher package."),
                ),
            };
            checks.push(check(id, name, severity, detail, action));
        }

        let win11 = c
            .windows
            .is_some_and(|windows| windows.build >= FIRST_WIN11_BUILD);
        let bypass_candidate =
            win11 && c.install.file_system == FileSystem::Ntfs && c.install.nvme == Some(true);
        checks.push(if bypass_candidate {
            check("native.bypassio", "BypassIO", Pass, "Windows 11 and an NTFS NVMe install meet the platform prerequisites. Driver and filter support determines actual availability.", None)
        } else {
            check("native.bypassio", "BypassIO", Advisory,
                format!("The normal storage path is available. BypassIO needs Windows 11, NTFS and NVMe for the install (Windows 11 {win11}, filesystem {:?}, NVMe {}).",
                    c.install.file_system, c.install.nvme.map_or("unknown", |n| if n { "yes" } else { "no" })), None)
        });

        let pack = match c.pack_gpu_match {
            PackGpuMatch::Absent => None,
            PackGpuMatch::Match => Some((Pass, "The selected GPU matches pc-pack.json.")),
            PackGpuMatch::Mismatch => Some((
                Warn,
                "The selected GPU does not match the optional pc-pack.json profile.",
            )),
            PackGpuMatch::Unknown => Some((
                Advisory,
                "A matching GPU profile could not be verified in pc-pack.json.",
            )),
        };
        if let Some((severity, detail)) = pack {
            checks.push(check(
                "native.pack_gpu",
                "PC pack GPU profile",
                severity,
                detail,
                None,
            ));
        }
        NativePreflightReport {
            capabilities,
            bindless_ready,
            checks,
        }
    }
}

fn runtime_check(c: &NativeCapabilities) -> CapabilityCheck {
    use CheckSeverity::*;
    let build = c
        .windows
        .map(|w| format!("Windows {}.{}", w.build, w.revision))
        .unwrap_or_else(|| "Windows build unavailable".into());
    let (severity, detail, action) = match &c.d3d12 {
        D3d12Runtime::Agility { sdk_version } => (
            Pass,
            format!("App-local Agility SDK {sdk_version} is active on {build}."),
            None,
        ),
        D3d12Runtime::System { agility_error } => {
            let older = c.windows.is_some_and(|w| w < MIN_AGILITY_WIN10);
            match agility_error {
                Some(error) if older => (
                    Warn,
                    format!(
                        "{build} could not load D3D12/D3D12Core.dll through SDKConfiguration1 ({error}). Using Windows D3D12."
                    ),
                    Some("Install Windows 10 build 19045.3393 or later, or use Windows 11."),
                ),
                Some(error) => (
                    Warn,
                    format!(
                        "App-local Agility could not initialize on {build} ({error}). Using Windows D3D12."
                    ),
                    Some(
                        "Repair the bundled D3D12 directory and install current Windows and GPU driver updates.",
                    ),
                ),
                None => (
                    Advisory,
                    format!("Using Windows D3D12 on {build}. App-local Agility is absent."),
                    None,
                ),
            }
        }
        D3d12Runtime::Unavailable(error) => (
            Block,
            format!("Could not create a D3D12 device on {build}. {error}"),
            Some(
                "Select a D3D12-capable hardware adapter and update Windows (Windows 10 build 19045.3393 or later) and the GPU driver.",
            ),
        ),
    };
    check("native.d3d12", "D3D12 runtime", severity, detail, action)
}

fn version_parts<const N: usize>(value: &str) -> Option<[u32; N]> {
    let mut version = [0; N];
    let mut parts = value.trim().split('.');
    for part in &mut version {
        *part = parts.next()?.parse().ok()?;
    }
    parts.next().is_none().then_some(version)
}

fn driver_check(gpu: Option<&GpuCapabilities>) -> CapabilityCheck {
    use CheckSeverity::*;
    let (vendor, floor, meets, note) = match gpu {
        Some(GpuCapabilities {
            vendor_id: 0x10de,
            driver_version,
            ..
        }) => {
            let minimum = crate::preflight::MIN_NVIDIA_DRIVER;
            (
                "NVIDIA",
                format!("{}.{:02}", minimum.0, minimum.1),
                driver_version
                    .as_deref()
                    .and_then(crate::discover::parse_driver_version)
                    .map(|v| v >= minimum),
                " Update to this floor for Streamline and Reflex.",
            )
        }
        Some(GpuCapabilities {
            vendor_id: 0x1002,
            driver_version,
            ..
        }) => (
            "AMD",
            "Adrenalin 25.6.1 (Windows driver 32.0.21013.1000)".into(),
            driver_version
                .as_deref()
                .and_then(version_parts::<4>)
                .map(|v| v >= [32, 0, 21013, 1000]),
            "",
        ),
        Some(GpuCapabilities {
            vendor_id: 0x8086,
            driver_version,
            ..
        }) => (
            "Intel",
            "Arc 32.0.101.6877".into(),
            driver_version
                .as_deref()
                .and_then(version_parts::<4>)
                .map(|v| v >= [32, 0, 101, 6877]),
            "",
        ),
        _ => {
            return check(
                "native.driver",
                "Graphics driver",
                Advisory,
                "No vendor-specific driver floor could be checked.",
                None,
            );
        }
    };
    let version = gpu
        .and_then(|g| g.driver_version.as_deref())
        .unwrap_or("unknown");
    let (severity, detail, action) = match meets {
        Some(true) => (
            Pass,
            format!("{vendor} driver {version} meets {floor}.{note}"),
            None,
        ),
        Some(false) => (
            Warn,
            format!("{vendor} driver {version} is below {floor}.{note}"),
            Some("Install a current driver from the GPU or PC vendor."),
        ),
        None => (
            Advisory,
            format!("{vendor} driver version could not be verified against {floor}.{note}"),
            Some("Check the installed version in the GPU driver's control panel."),
        ),
    };
    check("native.driver", "Graphics driver", severity, detail, action)
}

fn gib(bytes: u64) -> String {
    format!("{:.3} GiB ({bytes} bytes)", bytes as f64 / GIB as f64)
}

fn disk_check(
    id: &'static str,
    title: &str,
    volume: &VolumeCapabilities,
    required: u64,
) -> CapabilityCheck {
    use CheckSeverity::*;
    let (severity, detail, action) = match volume.free_bytes {
        Some(free) if free < required => (
            Block,
            format!(
                "{} needed vs {} available for required texture packs.",
                gib(required),
                gib(free)
            ),
            Some("Free space before baking DirectStorage texture packs."),
        ),
        Some(free) if required > 0 => (
            Pass,
            format!(
                "{} needed vs {} available for required texture packs.",
                gib(required),
                gib(free)
            ),
            None,
        ),
        Some(free) => (Pass, format!("{} available.", gib(free)), None),
        None if required > 0 => (
            Block,
            format!(
                "{} needed for required texture packs. Available space is unknown.",
                gib(required)
            ),
            None,
        ),
        None => (
            Advisory,
            "Available space could not be measured.".into(),
            None,
        ),
    };
    check(id, title, severity, detail, action)
}

fn file_system_check(
    id: &'static str,
    title: &str,
    volume: &VolumeCapabilities,
    writable: bool,
) -> CapabilityCheck {
    use CheckSeverity::*;
    let (severity, detail, action) = match volume.file_system {
        FileSystem::Ntfs => (Pass, "NTFS supports large pack and cache files.", None),
        FileSystem::Fat32 => (
            if writable { Block } else { Warn },
            "FAT32 caps individual files below 4 GiB. Large archives, .txp packs or caches may exceed that limit.",
            Some("Use an NTFS volume for large files."),
        ),
        FileSystem::ExFat => (
            Advisory,
            "exFAT supports large files. DirectStorage uses its normal I/O path.",
            None,
        ),
        FileSystem::Other | FileSystem::Unknown => (
            Advisory,
            "NTFS and its BypassIO prerequisites could not be confirmed.",
            None,
        ),
    };
    check(id, title, severity, detail, action)
}

#[cfg(any(windows, test))]
fn pack_gpu_match(bytes: &[u8], gpu: Option<&GpuCapabilities>) -> PackGpuMatch {
    #[derive(Deserialize)]
    struct GpuProfile {
        vendor_id: u32,
        device_id: u32,
    }
    #[derive(Deserialize)]
    struct PackProfile {
        gpu_profile: Option<GpuProfile>,
        #[serde(default)]
        gpu_profiles: Vec<GpuProfile>,
    }
    let (Ok(pack), Some(gpu)) = (serde_json::from_slice::<PackProfile>(bytes), gpu) else {
        return PackGpuMatch::Unknown;
    };
    let mut profiles = pack
        .gpu_profile
        .into_iter()
        .chain(pack.gpu_profiles)
        .peekable();
    if profiles.peek().is_none() {
        PackGpuMatch::Unknown
    } else if profiles.any(|p| p.vendor_id == gpu.vendor_id && p.device_id == gpu.device_id) {
        PackGpuMatch::Match
    } else {
        PackGpuMatch::Mismatch
    }
}

#[cfg(windows)]
mod windows_probe {
    use super::*;
    use anyhow::{Context, ensure};
    use std::ffi::{CString, c_void};
    use std::fs;
    use std::mem::size_of;
    use std::os::windows::{ffi::OsStringExt, fs::OpenOptionsExt, io::AsRawHandle};
    use std::path::PathBuf;
    use windows::{
        Wdk::System::SystemServices::RtlGetVersion,
        Win32::{
            Foundation::{FreeLibrary, HMODULE, LUID},
            Graphics::{Direct3D::D3D_FEATURE_LEVEL_11_0, Direct3D12::*, Dxgi::*},
            Storage::FileSystem::*,
            System::{LibraryLoader::*, Registry::*, SystemInformation::OSVERSIONINFOW},
        },
        core::{GUID, HSTRING, Interface, PCSTR, PCWSTR, s, w},
    };

    impl CapabilityProbe for SystemCapabilityProbe {
        fn probe(&self, request: &NativeProbeRequest<'_>) -> Result<NativeCapabilities> {
            let windows = windows_build();
            use crate::native_setup::{AGILITY_DLL, DIRECT_STORAGE_DLLS};

            let d3d12core = dll_metadata(&request.install_dir.join(AGILITY_DLL));
            let (gpu, d3d12) = match select_adapter(request.adapter_luid) {
                Ok((adapter, mut gpu)) => {
                    let runtime =
                        probe_device(&adapter, &mut gpu, request.install_dir, d3d12core.is_some());
                    (Some(gpu), runtime)
                }
                Err(error) => (None, D3d12Runtime::Unavailable(error.to_string())),
            };
            let profile = request.install_dir.join("pc-pack.json");
            let pack_gpu_match = match crate::read(&profile, 1 << 20) {
                Ok(bytes) => pack_gpu_match(&bytes, gpu.as_ref()),
                Err(_) if !profile.exists() => PackGpuMatch::Absent,
                Err(_) => PackGpuMatch::Unknown,
            };
            Ok(NativeCapabilities {
                windows,
                gpu,
                d3d12,
                cpu: cpu_features(),
                source: volume(request.source_dir),
                install: volume(request.install_dir),
                dstorage: dll_metadata(&request.install_dir.join(DIRECT_STORAGE_DLLS[0])),
                dstoragecore: dll_metadata(&request.install_dir.join(DIRECT_STORAGE_DLLS[1])),
                d3d12core,
                pack_gpu_match,
            })
        }
    }

    fn windows_build() -> Option<WindowsBuild> {
        let mut info = OSVERSIONINFOW {
            dwOSVersionInfoSize: size_of::<OSVERSIONINFOW>() as u32,
            ..Default::default()
        };
        let mut revision = 0;
        let mut len = size_of::<u32>() as u32;
        unsafe {
            RtlGetVersion(&mut info).ok().ok()?;
            let _ = RegGetValueW(
                HKEY_LOCAL_MACHINE,
                w!("SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion"),
                w!("UBR"),
                RRF_RT_REG_DWORD | RRF_SUBKEY_WOW6464KEY,
                None,
                Some((&mut revision as *mut u32).cast()),
                Some(&mut len),
            );
        }
        Some(WindowsBuild {
            build: info.dwBuildNumber,
            revision,
        })
    }

    fn select_adapter(luid: Option<u64>) -> Result<(IDXGIAdapter1, GpuCapabilities)> {
        let factory = unsafe { CreateDXGIFactory1::<IDXGIFactory6>() }?;
        let adapter: IDXGIAdapter1 = unsafe {
            match luid {
                Some(luid) => factory.EnumAdapterByLuid(LUID {
                    LowPart: luid as u32,
                    HighPart: (luid >> 32) as i32,
                }),
                None => factory.EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE),
            }
        }
        .context("Select DXGI adapter")?;
        let desc = unsafe { adapter.GetDesc1() }?;
        ensure!(
            desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0,
            "The selected DXGI adapter is software-only"
        );
        let driver_version = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }
            .ok()
            .filter(|version| *version != 0 && *version != -1)
            .and_then(|version| {
                let v = split_version((version as u64 >> 32) as u32, version as u32);
                let wddm = format!("{}.{}.{}.{}", v[0], v[1], v[2], v[3]);
                match desc.VendorId {
                    0x10de => crate::discover::parse_wddm_nvidia_driver(&wddm),
                    _ => Some(wddm),
                }
            });
        Ok((
            adapter,
            GpuCapabilities {
                name: String::from_utf16_lossy(&desc.Description)
                    .trim_end_matches('\0')
                    .to_owned(),
                vendor_id: desc.VendorId,
                device_id: desc.DeviceId,
                adapter_luid: (u64::from(desc.AdapterLuid.HighPart as u32) << 32)
                    | u64::from(desc.AdapterLuid.LowPart),
                driver_version,
                ..Default::default()
            },
        ))
    }

    fn probe_device(
        adapter: &IDXGIAdapter1,
        gpu: &mut GpuCapabilities,
        install: &Path,
        has_agility: bool,
    ) -> D3d12Runtime {
        let mut agility_error = None;
        if has_agility {
            let probe = (|| {
                // D3D12 is delay-loaded by the launcher. Explicitly hold the
                // system module until the probed device and its factory drop.
                let system = Library(unsafe {
                    LoadLibraryExW(w!("d3d12.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32)
                }?);
                let (device, sdk_version) =
                    agility_device(adapter, &install.join("D3D12"), system.0)?;
                query_features(&device, gpu);
                Ok::<_, anyhow::Error>(sdk_version)
            })();
            match probe {
                Ok(sdk_version) => return D3d12Runtime::Agility { sdk_version },
                Err(error) => agility_error = Some(format!("{error:#}")),
            }
        }
        let mut device: Option<ID3D12Device> = None;
        let system = unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, &mut device) };
        match (system, device) {
            (Ok(()), Some(device)) => {
                query_features(&device, gpu);
                D3d12Runtime::System { agility_error }
            }
            (result, _) => {
                let system = result
                    .err()
                    .map_or_else(|| "no device returned".into(), |error| error.to_string());
                D3d12Runtime::Unavailable(match agility_error {
                    Some(error) => format!(
                        "App-local Agility failed ({error}). Windows D3D12 failed ({system})."
                    ),
                    None => format!("Windows D3D12 failed ({system})."),
                })
            }
        }
    }

    struct Library(HMODULE);

    impl Drop for Library {
        fn drop(&mut self) {
            let _ = unsafe { FreeLibrary(self.0) };
        }
    }

    fn agility_device(
        adapter: &IDXGIAdapter1,
        sdk_dir: &Path,
        system: HMODULE,
    ) -> Result<(ID3D12Device, u32)> {
        let sdk_dir = sdk_dir.canonicalize()?;
        let core = sdk_dir.join("D3D12Core.dll");
        crate::no_link(&core)?;
        let sdk_version = {
            // Map only to read the documented data export, then release it before
            // CreateDeviceFactory loads and initializes D3D12Core.
            let module = unsafe {
                LoadLibraryExW(
                    &HSTRING::from(core.as_path()),
                    None,
                    DONT_RESOLVE_DLL_REFERENCES,
                )
            }?;
            let version = unsafe { GetProcAddress(module, s!("D3D12SDKVersion")) }
                .map(|address| unsafe { (address as *const u32).read_unaligned() });
            unsafe { FreeLibrary(module) }?;
            version.context("D3D12Core.dll has no D3D12SDKVersion export")?
        };
        let sdk_dir = crate::launch_path(sdk_dir);
        let sdk_path = sdk_dir.to_str().context("Agility path is not Unicode")?;
        ensure!(
            !sdk_path.starts_with(r"\\?\"),
            "Agility SDK directory needs an ordinary Windows path"
        );
        let sdk_path = CString::new(format!("{sdk_path}\\"))?;
        // Resolve the export dynamically because older system d3d12.dll builds
        // can lack it entirely.
        let address = unsafe { GetProcAddress(system, s!("D3D12GetInterface")) }
            .context("D3D12GetInterface is unavailable")?;
        type GetInterface = unsafe extern "system" fn(
            *const GUID,
            *const GUID,
            *mut *mut c_void,
        ) -> windows::core::HRESULT;
        let get_interface: GetInterface = unsafe { std::mem::transmute(address) };
        let mut config = std::ptr::null_mut();
        unsafe {
            get_interface(
                &CLSID_D3D12SDKConfiguration,
                &ID3D12SDKConfiguration::IID,
                &mut config,
            )
        }
        .ok()?;
        ensure!(
            !config.is_null(),
            "ID3D12SDKConfiguration1 returned no interface"
        );
        let config = unsafe { ID3D12SDKConfiguration::from_raw(config) }
            .cast::<ID3D12SDKConfiguration1>()?;
        let factory: ID3D12DeviceFactory =
            unsafe { config.CreateDeviceFactory(sdk_version, PCSTR(sdk_path.as_ptr().cast())) }?;
        unsafe {
            factory.SetFlags(D3D12_DEVICE_FACTORY_FLAG_DISALLOW_STORING_NEW_DEVICE_AS_SINGLETON)
        }?;
        let mut device = None;
        unsafe { factory.CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, &mut device) }?;
        Ok((
            device.context("Agility SDK returned no device")?,
            sdk_version,
        ))
    }

    fn feature<T>(device: &ID3D12Device, feature: D3D12_FEATURE, data: &mut T) -> bool {
        unsafe {
            device.CheckFeatureSupport(feature, (data as *mut T).cast(), size_of::<T>() as u32)
        }
        .is_ok()
    }

    fn query_features(device: &ID3D12Device, gpu: &mut GpuCapabilities) {
        // An older runtime rejects unrecognized enum values. Negotiate down
        // rather than mistaking E_INVALIDARG for insufficient GPU support.
        for model in (0x60..=0x69).rev().chain([0x51]) {
            let mut data = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL(model),
            };
            if feature(device, D3D12_FEATURE_SHADER_MODEL, &mut data) {
                gpu.shader_model = data.HighestShaderModel.0 as u32;
                break;
            }
        }
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        if feature(device, D3D12_FEATURE_D3D12_OPTIONS, &mut options) {
            gpu.resource_binding_tier = options.ResourceBindingTier.0 as u32;
        }
        let mut options12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        gpu.enhanced_barriers = feature(device, D3D12_FEATURE_D3D12_OPTIONS12, &mut options12)
            && options12.EnhancedBarriersSupported.as_bool();
        // Direct descriptor-heap indexing is guaranteed by SM 6.6 plus Tier 3.
        gpu.direct_heap_indexing = gpu.shader_model >= 0x66 && gpu.resource_binding_tier >= 3;
        let mut options16 = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
        gpu.gpu_upload_heap = feature(device, D3D12_FEATURE_D3D12_OPTIONS16, &mut options16)
            && options16.GPUUploadHeapSupported.as_bool();

        let mut options19 = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
        if feature(device, D3D12_FEATURE_D3D12_OPTIONS19, &mut options19) {
            gpu.shader_visible_views = options19.MaxViewDescriptorHeapSize;
            gpu.shader_visible_samplers = options19.MaxSamplerDescriptorHeapSize;
        } else {
            gpu.shader_visible_views =
                heap_at_least(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, MIN_VIEWS);
            gpu.shader_visible_samplers =
                heap_at_least(device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, MIN_SAMPLERS);
        }
    }

    fn heap_at_least(device: &ID3D12Device, kind: D3D12_DESCRIPTOR_HEAP_TYPE, count: u32) -> u32 {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: count,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        unsafe { device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&desc) }.map_or(0, |_| count)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn has_lahf_sahf() -> bool {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::__cpuid;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::__cpuid;
        __cpuid(0x8000_0000).eax >= 0x8000_0001 && __cpuid(0x8000_0001).ecx & 1 != 0
    }

    fn cpu_features() -> CpuCapabilities {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let other_missing_v3_features = [
                ("AVX", is_x86_feature_detected!("avx")),
                ("BMI1", is_x86_feature_detected!("bmi1")),
                ("CMPXCHG16B", is_x86_feature_detected!("cmpxchg16b")),
                ("F16C", is_x86_feature_detected!("f16c")),
                ("LAHF/SAHF", has_lahf_sahf()),
                ("LZCNT", is_x86_feature_detected!("lzcnt")),
                ("MOVBE", is_x86_feature_detected!("movbe")),
                ("POPCNT", is_x86_feature_detected!("popcnt")),
                ("SSE3", is_x86_feature_detected!("sse3")),
                ("SSSE3", is_x86_feature_detected!("ssse3")),
                ("SSE4.1", is_x86_feature_detected!("sse4.1")),
                ("SSE4.2", is_x86_feature_detected!("sse4.2")),
            ]
            .into_iter()
            .filter(|(_, present)| !present)
            .map(|(name, _)| name.into())
            .collect();
            CpuCapabilities {
                avx2: is_x86_feature_detected!("avx2"),
                fma: is_x86_feature_detected!("fma"),
                bmi2: is_x86_feature_detected!("bmi2"),
                other_missing_v3_features,
            }
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        CpuCapabilities::default()
    }

    fn volume(path: &Path) -> VolumeCapabilities {
        // A new install folder may not exist until after preflight. Query its
        // nearest existing parent only when the missing component is confirmed.
        let dir = path.ancestors().filter(|path| !path.as_os_str().is_empty()).find(|path| {
            !matches!(path.metadata(), Err(e) if e.kind() == std::io::ErrorKind::NotFound)
        });
        let Some(dir) = dir else {
            return VolumeCapabilities::default();
        };
        let canonical = dir.canonicalize().ok();
        let dir = HSTRING::from(canonical.as_deref().unwrap_or(dir));
        let mut free = 0;
        let free_bytes = unsafe { GetDiskFreeSpaceExW(&dir, Some(&mut free), None, None) }
            .ok()
            .map(|_| free);
        let mut mount = vec![0; 32_768];
        if unsafe { GetVolumePathNameW(&dir, &mut mount) }.is_err() {
            return VolumeCapabilities {
                free_bytes,
                ..Default::default()
            };
        }
        let mount = PCWSTR(mount.as_ptr());
        let mut fs = [0; 32];
        let file_system =
            if unsafe { GetVolumeInformationW(mount, None, None, None, None, Some(&mut fs)) }
                .is_ok()
            {
                match String::from_utf16_lossy(&fs)
                    .trim_end_matches('\0')
                    .to_ascii_uppercase()
                    .as_str()
                {
                    "NTFS" => FileSystem::Ntfs,
                    "EXFAT" => FileSystem::ExFat,
                    "FAT32" | "FAT" => FileSystem::Fat32,
                    _ => FileSystem::Other,
                }
            } else {
                FileSystem::Unknown
            };
        VolumeCapabilities {
            free_bytes,
            file_system,
            nvme: volume_uses_nvme(mount),
        }
    }

    fn volume_uses_nvme(mount: PCWSTR) -> Option<bool> {
        const IOCTL_STORAGE_QUERY_PROPERTY: u32 = 0x002d_1400;
        const BUS_TYPE_NVME: u32 = 17;
        windows::core::link!("kernel32.dll" "system" fn DeviceIoControl(
            device: *mut c_void, code: u32, input: *const c_void, input_size: u32,
            output: *mut c_void, output_size: u32, returned: *mut u32,
            overlapped: *mut c_void,
        ) -> windows::core::BOOL);

        let mut name = [0; 64];
        unsafe { GetVolumeNameForVolumeMountPointW(mount, &mut name) }.ok()?;
        let len = name.iter().position(|c| *c == 0)?;
        let volume = PathBuf::from(std::ffi::OsString::from_wide(
            name[..len].strip_suffix(&[u16::from(b'\\')])?,
        ));
        let device = fs::OpenOptions::new().access_mode(0).open(volume).ok()?;
        // STORAGE_PROPERTY_QUERY: StorageDeviceProperty, PropertyStandardQuery.
        let query = [0_u32; 3];
        let mut descriptor = [0_u32; 256];
        let mut returned = 0;
        let queried = unsafe {
            DeviceIoControl(
                device.as_raw_handle(),
                IOCTL_STORAGE_QUERY_PROPERTY,
                query.as_ptr().cast(),
                size_of::<[u32; 3]>() as u32,
                descriptor.as_mut_ptr().cast(),
                size_of::<[u32; 256]>() as u32,
                &mut returned,
                std::ptr::null_mut(),
            )
        };
        // STORAGE_DEVICE_DESCRIPTOR::BusType is the eighth 32-bit word.
        (queried.as_bool() && returned >= 32 && descriptor[0] >= 32 && descriptor[7] != 0)
            .then_some(descriptor[7] == BUS_TYPE_NVME)
    }

    fn split_version(ms: u32, ls: u32) -> [u32; 4] {
        [ms >> 16, ms & 0xffff, ls >> 16, ls & 0xffff]
    }

    fn dll_metadata(path: &Path) -> Option<DllMetadata> {
        let metadata = fs::metadata(path).ok()?;
        metadata.is_file().then(|| DllMetadata {
            bytes: metadata.len(),
            file_version: dll_version(path),
        })
    }

    fn dll_version(path: &Path) -> Option<[u32; 4]> {
        let path = HSTRING::from(path);
        let len = unsafe { GetFileVersionInfoSizeW(&path, None) };
        if len == 0 || len > 1 << 20 {
            return None;
        }
        let mut buffer = vec![0_u8; len as usize];
        unsafe { GetFileVersionInfoW(&path, None, len, buffer.as_mut_ptr().cast()) }.ok()?;
        let mut info = std::ptr::null_mut();
        let mut len = 0;
        if !unsafe { VerQueryValueW(buffer.as_ptr().cast(), w!("\\"), &mut info, &mut len) }
            .as_bool()
            || info.is_null()
            || len < size_of::<VS_FIXEDFILEINFO>() as u32
        {
            return None;
        }
        let info = unsafe { info.cast::<VS_FIXEDFILEINFO>().read_unaligned() };
        (info.dwSignature == 0xfeef04bd)
            .then(|| split_version(info.dwFileVersionMS, info.dwFileVersionLS))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use CheckSeverity::*;

    fn volume(file_system: FileSystem, free_bytes: u64, nvme: bool) -> VolumeCapabilities {
        VolumeCapabilities {
            free_bytes: Some(free_bytes),
            file_system,
            nvme: Some(nvme),
        }
    }

    fn capable() -> NativeCapabilities {
        let dll = DllMetadata {
            bytes: 1_024,
            file_version: Some([1, 4, 0, 0]),
        };
        NativeCapabilities {
            windows: Some(WindowsBuild {
                build: 22000,
                revision: 1,
            }),
            gpu: Some(GpuCapabilities {
                name: "Fixture GPU".into(),
                vendor_id: 0x10de,
                device_id: 42,
                driver_version: Some("576.00".into()),
                shader_model: 0x66,
                resource_binding_tier: 3,
                gpu_upload_heap: true,
                enhanced_barriers: true,
                direct_heap_indexing: true,
                shader_visible_views: MIN_VIEWS,
                shader_visible_samplers: MIN_SAMPLERS,
                ..Default::default()
            }),
            d3d12: D3d12Runtime::Agility { sdk_version: 614 },
            cpu: CpuCapabilities {
                avx2: true,
                fma: true,
                bmi2: true,
                other_missing_v3_features: Vec::new(),
            },
            source: volume(FileSystem::Ntfs, GIB, true),
            install: volume(FileSystem::Ntfs, 65 * GIB, true),
            dstorage: Some(dll.clone()),
            dstoragecore: Some(dll.clone()),
            d3d12core: Some(dll),
            pack_gpu_match: PackGpuMatch::Absent,
        }
    }

    fn find<'a>(report: &'a NativePreflightReport, id: &str) -> &'a CapabilityCheck {
        report.checks.iter().find(|check| check.id == id).unwrap()
    }

    #[test]
    fn gpu_vendor_bindless_and_rebar_matrix() {
        for (vendor_id, driver) in [
            (0x10de, "576.00"),
            (0x1002, "32.0.21013.1000"),
            (0x8086, "32.0.101.6877"),
        ] {
            for mask in 0..(1 << 9) {
                let enabled = |bit| mask & (1 << bit) != 0;
                let mut caps = capable();
                let gpu = caps.gpu.as_mut().unwrap();
                gpu.vendor_id = vendor_id;
                gpu.driver_version = Some(driver.into());
                gpu.shader_model = if enabled(0) { 0x66 } else { 0x65 };
                gpu.resource_binding_tier = if enabled(1) { 3 } else { 2 };
                gpu.direct_heap_indexing = enabled(2);
                gpu.enhanced_barriers = enabled(3);
                gpu.shader_visible_views = if enabled(4) {
                    MIN_VIEWS + 1
                } else {
                    MIN_VIEWS - 1
                };
                gpu.shader_visible_samplers = if enabled(5) {
                    MIN_SAMPLERS + 1
                } else {
                    MIN_SAMPLERS - 1
                };
                gpu.gpu_upload_heap = enabled(6);
                let policy = NativePreflightPolicy {
                    require_bindless: enabled(7),
                    require_rebar: enabled(8),
                    ..Default::default()
                };
                let report = policy.evaluate(caps);
                let ready = mask & 0b11_1111 == 0b11_1111;
                assert_eq!(report.bindless_ready, ready, "{vendor_id:#x} {mask:#b}");
                assert_eq!(
                    find(&report, "native.bindless").severity,
                    if ready {
                        Pass
                    } else if enabled(7) {
                        Block
                    } else {
                        Advisory
                    },
                    "{vendor_id:#x} {mask:#b}"
                );
                assert_eq!(
                    find(&report, "native.rebar").severity,
                    if enabled(6) {
                        Pass
                    } else if enabled(8) {
                        Block
                    } else {
                        Advisory
                    },
                    "{vendor_id:#x} {mask:#b}"
                );
                assert_eq!(find(&report, "native.driver").severity, Pass);
                assert_eq!(
                    report.has_blockers(),
                    !ready && enabled(7) || !enabled(6) && enabled(8)
                );
            }
        }
    }

    #[test]
    fn driver_floor_uses_only_selected_vendors_version_scheme() {
        for (vendor, old, meets) in [
            (0x10de, "575.99", "32.0.15.7600"),
            (0x1002, "32.0.21013.999", "32.0.21013.1000"),
            (0x8086, "32.0.101.6876", "32.0.101.6877"),
        ] {
            for (driver, severity) in [
                (Some(old), Warn),
                (Some(meets), Pass),
                (Some("unsupported"), Advisory),
                (None, Advisory),
            ] {
                let mut caps = capable();
                let gpu = caps.gpu.as_mut().unwrap();
                gpu.vendor_id = vendor;
                gpu.driver_version = driver.map(str::to_owned);
                let report = NativePreflightPolicy::default().evaluate(caps);
                let check = find(&report, "native.driver");
                assert_eq!(check.severity, severity);
                assert_eq!(check.detail.contains("Streamline"), vendor == 0x10de);
            }
        }
    }

    #[test]
    fn storage_windows_cpu_and_dll_matrix() {
        for windows in [
            WindowsBuild {
                build: 19044,
                revision: 9999,
            },
            WindowsBuild {
                build: 19045,
                revision: 3392,
            },
            WindowsBuild {
                build: 19045,
                revision: 3393,
            },
            WindowsBuild {
                build: 22000,
                revision: 0,
            },
        ] {
            for source in [FileSystem::Fat32, FileSystem::ExFat, FileSystem::Ntfs] {
                for install in [FileSystem::Fat32, FileSystem::ExFat, FileSystem::Ntfs] {
                    for mask in 0..(1 << 8) {
                        let enabled = |bit| mask & (1 << bit) != 0;
                        let mut caps = capable();
                        caps.windows = Some(windows);
                        caps.cpu.avx2 = enabled(0);
                        caps.cpu.fma = enabled(1);
                        caps.cpu.bmi2 = enabled(2);
                        caps.dstorage = caps.dstorage.filter(|_| enabled(3));
                        caps.dstoragecore = caps.dstoragecore.filter(|_| enabled(4));
                        caps.source.free_bytes = Some(0);
                        caps.source.file_system = source;
                        caps.install = volume(
                            install,
                            if enabled(5) { 65 * GIB } else { 10 * GIB },
                            enabled(6),
                        );
                        let fast = windows >= MIN_AGILITY_WIN10;
                        if !fast {
                            caps.d3d12 = D3d12Runtime::System {
                                agility_error: Some("fixture".into()),
                            };
                        }
                        let policy = NativePreflightPolicy {
                            txp_bake_pending: true,
                            txp_baked_bytes: if enabled(7) { 55 * GIB } else { 0 },
                            ..Default::default()
                        };
                        let report = policy.evaluate(caps);
                        assert_eq!(
                            find(&report, "native.cpu").severity,
                            if mask & 7 == 7 { Pass } else { Block }
                        );
                        assert_eq!(
                            find(&report, "native.dstorage").severity,
                            if enabled(3) { Pass } else { Block }
                        );
                        assert_eq!(
                            find(&report, "native.dstoragecore").severity,
                            if enabled(4) { Pass } else { Block }
                        );
                        assert_eq!(find(&report, "native.disk.source").severity, Pass);
                        assert_eq!(
                            find(&report, "native.disk.install").severity,
                            if enabled(5) || enabled(7) {
                                Pass
                            } else {
                                Block
                            }
                        );
                        let source_severity = match source {
                            FileSystem::Fat32 => Warn,
                            FileSystem::Ntfs => Pass,
                            _ => Advisory,
                        };
                        let install_severity = match install {
                            FileSystem::Fat32 => Block,
                            FileSystem::Ntfs => Pass,
                            _ => Advisory,
                        };
                        assert_eq!(find(&report, "native.fs.source").severity, source_severity);
                        assert_eq!(
                            find(&report, "native.fs.install").severity,
                            install_severity
                        );
                        assert_eq!(
                            find(&report, "native.d3d12").severity,
                            if fast { Pass } else { Warn }
                        );
                        let bypassio = windows.build >= FIRST_WIN11_BUILD
                            && install == FileSystem::Ntfs
                            && enabled(6);
                        assert_eq!(
                            find(&report, "native.bypassio").severity,
                            if bypassio { Pass } else { Advisory }
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn disk_budget_uses_exact_bytes_and_verified_resume_progress() {
        let mut caps = capable();
        caps.install.free_bytes = Some(10 * GIB - 1);
        let mut policy = NativePreflightPolicy {
            txp_bake_pending: true,
            txp_baked_bytes: 55 * GIB,
            ..Default::default()
        };
        let report = policy.evaluate(caps.clone());
        let disk = find(&report, "native.disk.install");
        assert_eq!(disk.severity, Block);
        assert!(disk.detail.contains(
            "10.000 GiB (10737418240 bytes) needed vs 10.000 GiB (10737418239 bytes) available"
        ));
        caps.install.free_bytes = None;
        assert_eq!(
            find(&policy.evaluate(caps.clone()), "native.disk.install").severity,
            Block
        );
        policy.txp_baked_bytes = u64::MAX;
        assert_eq!(
            find(&policy.evaluate(caps.clone()), "native.disk.install").severity,
            Advisory
        );
        policy.txp_baked_bytes = 0;
        policy.txp_bake_pending = false;
        assert_eq!(
            find(&policy.evaluate(caps), "native.disk.install").severity,
            Advisory
        );
    }

    #[test]
    fn fixture_reports_fallback_and_health_integration() -> Result<()> {
        let mut caps = capable();
        caps.d3d12 = D3d12Runtime::System {
            agility_error: None,
        };
        caps.windows = Some(MIN_AGILITY_WIN10);
        caps.install.nvme = None;
        caps.dstorage.as_mut().unwrap().file_version = Some([1, 3, 0, 0]);
        caps.dstoragecore.as_mut().unwrap().bytes = 0;
        caps.pack_gpu_match = PackGpuMatch::Mismatch;
        let probe = FixtureCapabilityProbe(caps.clone());
        let request = NativeProbeRequest {
            source_dir: Path::new("source"),
            install_dir: Path::new("install"),
            adapter_luid: None,
        };
        let report = run_native_preflight(&probe, &request, &NativePreflightPolicy::default())?;
        assert!(report.bindless_ready); // Exactly 1,000,000 views and 2,048 samplers.
        assert_eq!(find(&report, "native.d3d12").severity, Advisory);
        assert_eq!(find(&report, "native.dstorage").severity, Warn);
        assert_eq!(find(&report, "native.dstoragecore").severity, Block);
        assert_eq!(find(&report, "native.pack_gpu").severity, Warn);
        assert_eq!(find(&report, "native.bypassio").severity, Advisory);
        let mut health = crate::preflight::HealthReport::default();
        health.append_native_preflight(&report);
        assert_eq!(health.issue_count(), 3);
        assert!(health.system_log.contains("dstoragecore.dll"));
        caps.d3d12 = D3d12Runtime::Unavailable("fixture failed".into());
        caps.gpu = None;
        let report = NativePreflightPolicy::default().evaluate(caps);
        assert_eq!(find(&report, "native.d3d12").severity, Block);
        assert_eq!(find(&report, "native.driver").severity, Advisory);
        Ok(())
    }

    #[test]
    fn pack_profile_checks_pci_ids_and_unknown_input() {
        let caps = capable();
        let gpu = caps.gpu.as_ref();
        for (bytes, expected) in [
            (br#"{"gpu_profile":{"vendor_id":4318,"device_id":42}}"#.as_slice(), PackGpuMatch::Match),
            (br#"{"gpu_profiles":[{"vendor_id":4098,"device_id":42}]}"#.as_slice(), PackGpuMatch::Mismatch),
            (br#"{"gpu_profiles":[{"vendor_id":4318,"device_id":99},{"vendor_id":4318,"device_id":42}]}"#.as_slice(), PackGpuMatch::Match),
            (br#"{}"#.as_slice(), PackGpuMatch::Unknown),
            (b"malformed".as_slice(), PackGpuMatch::Unknown),
        ] {
            assert_eq!(pack_gpu_match(bytes, gpu), expected);
            assert_eq!(pack_gpu_match(bytes, None), PackGpuMatch::Unknown);
        }
    }
}
