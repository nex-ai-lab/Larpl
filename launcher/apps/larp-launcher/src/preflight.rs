//! Windows runtime hygiene, preflight health checks (`logs/system.log`),
//! VRAM-aware profile recommendation, and post-crash decoder (`pipelines-in-flight.txt`).

use super::*;
use larp_settings::lmb_config::LmbConfig;
use serde::{Deserialize, Serialize};

pub const MIN_NVIDIA_DRIVER: (u32, u32) = (576, 0);
pub const MIN_NV_HEAP_MIB: u32 = 2048;
pub const MIN_PAGEFILE_MIB: u64 = 24_576; // 24 GB

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HealthSeverity {
    Ok,
    Tip,
    Warning,
    Critical,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthCheck {
    pub id: String,
    pub title: String,
    pub severity: HealthSeverity,
    pub detail: String,
    pub action: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthReport {
    pub checks: Vec<HealthCheck>,
    pub system_log: String,
}

impl HealthReport {
    /// Append Native-VI checks to the existing health UI and diagnostics.
    pub fn append_native_preflight(
        &mut self,
        report: &crate::native_preflight::NativePreflightReport,
    ) {
        use crate::native_preflight::CheckSeverity;
        for check in &report.checks {
            let severity = match check.severity {
                CheckSeverity::Pass => HealthSeverity::Ok,
                CheckSeverity::Advisory => HealthSeverity::Tip,
                CheckSeverity::Warn => HealthSeverity::Warning,
                CheckSeverity::Block => HealthSeverity::Critical,
            };
            self.checks.push(HealthCheck {
                id: check.id.into(),
                title: check.title.clone(),
                severity,
                detail: check.detail.clone(),
                action: check.action.map(str::to_owned),
            });
            use std::fmt::Write;
            let _ = writeln!(
                self.system_log,
                "[{severity:?}] {}: {}",
                check.title, check.detail
            );
        }
    }

    pub fn issue_count(&self) -> usize {
        self.checks
            .iter()
            .filter(|check| {
                matches!(
                    check.severity,
                    HealthSeverity::Critical | HealthSeverity::Warning
                )
            })
            .count()
    }
}

/// Recommend an initial quality profile based on GPU dedicated VRAM (MiB):
/// - `<= 6656` (6 GB) -> `"low-end"`
/// - `<= 8704` (8 GB) -> `"series-s"`
/// - `<= 12800` (12 GB) -> `"series-x"`
/// - `<= 18432` (16 GB) -> `"ps5-pro"`
/// - `> 18432` (20-24+ GB) -> `"high-end"`
pub fn recommended_profile_for_vram(vram_mib: Option<usize>) -> &'static str {
    match vram_mib {
        Some(v) if v > 0 && v <= 6656 => "low-end",
        Some(v) if v > 0 && v <= 8704 => "series-s",
        Some(v) if v > 0 && v <= 12800 => "series-x",
        Some(v) if v > 0 && v <= 18432 => "ps5-pro",
        Some(v) if v > 18432 => "high-end",
        _ => "series-x",
    }
}

/// Returns `true` if the NVIDIA driver string parses to a version strictly below `576.00`.
pub fn is_nvidia_driver_outdated(driver: &str) -> bool {
    discover::parse_driver_version(driver).is_some_and(|v| v < MIN_NVIDIA_DRIVER)
}

/// Write `HKCU\Software\Microsoft\DirectX\UserGpuPreferences` (`GpuPreference=2;`)
/// for `larp.exe`, `larp-znver5.exe`, and `larp-alderlake.exe` so hybrid laptops
/// always select the high-performance dGPU.
pub fn ensure_gpu_preference(exe_paths: &[PathBuf]) -> Result<usize> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows::{
            Win32::System::Registry::*,
            core::{HSTRING, w},
        };
        let mut hkey = HKEY::default();
        let status = unsafe {
            RegCreateKeyExW(
                HKEY_CURRENT_USER,
                w!("Software\\Microsoft\\DirectX\\UserGpuPreferences"),
                Some(0),
                None,
                REG_OPTION_NON_VOLATILE,
                KEY_SET_VALUE,
                None,
                &mut hkey,
                None,
            )
        };
        if status.is_err() {
            return Ok(0);
        }
        let val_w: Vec<u16> = "GpuPreference=2;\0".encode_utf16().collect();
        let val_bytes =
            unsafe { std::slice::from_raw_parts(val_w.as_ptr().cast::<u8>(), val_w.len() * 2) };
        let mut written = 0usize;
        for exe in exe_paths {
            if !exe.is_absolute() {
                continue;
            }
            let name_w: Vec<u16> = exe.as_os_str().encode_wide().chain(Some(0)).collect();
            let name = HSTRING::from_wide(&name_w[..name_w.len() - 1]);
            let r = unsafe { RegSetValueExW(hkey, &name, Some(0), REG_SZ, Some(val_bytes)) };
            if r.is_ok() {
                written += 1;
            }
        }
        unsafe {
            let _ = RegCloseKey(hkey);
        }
        Ok(written)
    }
    #[cfg(not(windows))]
    {
        let _ = exe_paths;
        Ok(0)
    }
}

/// Register `larp*.exe` in `HKCU\System\GameConfigStore\Children` so Windows Game Mode
/// and Ryzen 9 X3D dual-CCD core parking treat the game process properly.
pub fn ensure_game_bar_registration(exe_paths: &[PathBuf]) -> Result<usize> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows::{
            Win32::System::Registry::*,
            core::{HSTRING, w},
        };
        let mut registered = 0usize;
        for exe in exe_paths {
            let Some(leaf) = exe.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !exe.is_absolute() {
                continue;
            }
            let subkey = format!(
                "System\\GameConfigStore\\Children\\LmbLauncher-{}",
                leaf.replace('.', "_")
            );
            let mut hkey = HKEY::default();
            let st = unsafe {
                RegCreateKeyExW(
                    HKEY_CURRENT_USER,
                    &HSTRING::from(&subkey),
                    Some(0),
                    None,
                    REG_OPTION_NON_VOLATILE,
                    KEY_SET_VALUE,
                    None,
                    &mut hkey,
                    None,
                )
            };
            if st.is_err() {
                continue;
            }
            let exe_w: Vec<u16> = exe.as_os_str().encode_wide().chain(Some(0)).collect();
            let exe_bytes =
                unsafe { std::slice::from_raw_parts(exe_w.as_ptr().cast::<u8>(), exe_w.len() * 2) };
            let flags: u32 = 0x11;
            let flags_bytes = flags.to_le_bytes();
            let ok1 = unsafe {
                RegSetValueExW(
                    hkey,
                    w!("MatchedExeFullPath"),
                    Some(0),
                    REG_SZ,
                    Some(exe_bytes),
                )
            }
            .is_ok();
            let ok2 = unsafe {
                RegSetValueExW(hkey, w!("Flags"), Some(0), REG_DWORD, Some(&flags_bytes))
            }
            .is_ok();
            unsafe {
                let _ = RegCloseKey(hkey);
            }
            if ok1 && ok2 {
                registered += 1;
            }
        }
        Ok(registered)
    }
    #[cfg(not(windows))]
    {
        let _ = exe_paths;
        Ok(0)
    }
}

/// Collect installed runtime executable paths for registry registration.
pub fn runtime_exe_paths(root: &Path) -> Vec<PathBuf> {
    ["larp.exe", "larp-znver5.exe", "larp-alderlake.exe"]
        .into_iter()
        .map(|leaf| root.join("bin").join(leaf))
        .filter(|p| p.is_file())
        .chain(
            crate::native_setup::GENERATIONS
                .into_iter()
                .map(|names| root.join(names.exe))
                .filter(|exe| crate::native_setup::is_native_exe(exe)),
        )
        .collect()
}

#[test]
fn runtime_registration_includes_only_installed_native_and_hosted_images() -> Result<()> {
    use crate::native_setup::{LEGACY, MANIFEST_FILE, NATIVE_EXE};

    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::create_dir(root.join("bin"))?;
    fs::write(root.join("bin/larp.exe"), b"hosted")?;
    fs::write(root.join("bin/larp-launcher.exe"), b"launcher")?;
    assert_eq!(runtime_exe_paths(root), [root.join("bin/larp.exe")]);
    fs::write(root.join(LEGACY.exe), b"native")?;
    assert_eq!(
        runtime_exe_paths(root),
        [root.join("bin/larp.exe"), root.join(LEGACY.exe)]
    );
    fs::remove_file(root.join(LEGACY.exe))?;
    fs::write(root.join(NATIVE_EXE), b"native")?;
    assert_eq!(runtime_exe_paths(root), [root.join("bin/larp.exe")]);
    fs::write(root.join(MANIFEST_FILE), b"{}")?;
    assert_eq!(
        runtime_exe_paths(root),
        [root.join("bin/larp.exe"), root.join(NATIVE_EXE)]
    );
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RamSmbiosInfo {
    pub memory_type: u8,
    pub configured_mhz: u32,
}

impl RamSmbiosInfo {
    pub fn likely_missing_xmp(&self) -> bool {
        match self.memory_type {
            // DDR4 (0x1A): base JEDEC 2133 MT/s
            0x1A => self.configured_mhz > 0 && self.configured_mhz <= 2133,
            // DDR5 (0x22): base JEDEC 4800 MT/s
            0x22 => self.configured_mhz > 0 && self.configured_mhz <= 4800,
            _ => false,
        }
    }
}

/// Parse SMBIOS raw table data (`RSMB` payload, after 8-byte `RawSMBIOSData` header) for
/// Type 17 Memory Device entries to inspect configured DRAM speed.
pub fn parse_smbios_ram(smbios_table: &[u8]) -> Option<RamSmbiosInfo> {
    let mut i = 0usize;
    let mut best: Option<RamSmbiosInfo> = None;
    while i + 4 <= smbios_table.len() {
        let kind = smbios_table[i];
        let len = smbios_table[i + 1] as usize;
        if len < 4 || i + len > smbios_table.len() {
            break;
        }
        if kind == 17 && len >= 0x17 {
            let size_field = u16::from_le_bytes([smbios_table[i + 0x0C], smbios_table[i + 0x0D]]);
            if size_field > 0 && size_field != 0xFFFF {
                let mem_type = smbios_table[i + 0x12];
                let speed =
                    u16::from_le_bytes([smbios_table[i + 0x15], smbios_table[i + 0x16]]) as u32;
                let configured = if len >= 0x22 {
                    let c =
                        u16::from_le_bytes([smbios_table[i + 0x20], smbios_table[i + 0x21]]) as u32;
                    if c > 0 && c != 0xFFFF { c } else { speed }
                } else {
                    speed
                };
                if configured > 0 && configured != 0xFFFF {
                    let info = RamSmbiosInfo {
                        memory_type: mem_type,
                        configured_mhz: configured,
                    };
                    if best.is_none_or(|b| info.configured_mhz > b.configured_mhz) {
                        best = Some(info);
                    }
                }
            }
        }
        // Skip string-set terminator (double NUL)
        let mut next = i + len;
        while next + 1 < smbios_table.len() {
            if smbios_table[next] == 0 && smbios_table[next + 1] == 0 {
                next += 2;
                break;
            }
            next += 1;
        }
        if next <= i {
            break;
        }
        i = next;
    }
    best
}

#[cfg(windows)]
fn query_smbios_ram() -> Option<RamSmbiosInfo> {
    use windows::Win32::System::SystemInformation::*;
    const RSMB: FIRMWARE_TABLE_PROVIDER = FIRMWARE_TABLE_PROVIDER(0x52534D42); // 'RSMB'
    unsafe {
        let len = GetSystemFirmwareTable(RSMB, 0, None) as usize;
        if len <= 8 || len > (1 << 20) {
            return None;
        }
        let mut buf = vec![0u8; len];
        let got = GetSystemFirmwareTable(RSMB, 0, Some(&mut buf)) as usize;
        if got <= 8 {
            return None;
        }
        parse_smbios_ram(&buf[8..got])
    }
}

#[cfg(not(windows))]
fn query_smbios_ram() -> Option<RamSmbiosInfo> {
    None
}

/// Rates the Windows commit limit (RAM plus pagefile) against the 24 GB shader compilation needs.
/// A fixed pagefile already written for the system drive turns the warning into a reboot reminder.
pub fn pagefile_check(
    commit_mib: u64,
    ram_mib: u64,
    planned: Option<pagefile::Pagefile>,
) -> HealthCheck {
    let id = "system.pagefile".to_owned();
    let gb = |mib: u64| mib as f64 / 1024.0;
    if commit_mib >= MIN_PAGEFILE_MIB {
        return HealthCheck {
            id,
            title: format!("Commit limit {:.1} GB", gb(commit_mib)),
            severity: HealthSeverity::Ok,
            detail: format!("Total commit limit ({commit_mib} MiB) meets 24 GB recommendation."),
            action: None,
        };
    }
    if let Some(planned) =
        planned.filter(|planned| ram_mib + planned.size.initial_mib >= MIN_PAGEFILE_MIB)
    {
        return HealthCheck {
            id,
            title: planned.summary(),
            severity: HealthSeverity::Tip,
            detail: format!(
                "The commit limit is still {:.1} GB. After the restart it is at least {:.1} GB, enough for shader compilation.",
                gb(commit_mib),
                gb(ram_mib + planned.size.initial_mib)
            ),
            action: Some("Reboot Windows once".into()),
        };
    }
    HealthCheck {
        id,
        title: format!("Low commit limit ({:.1} GB)", gb(commit_mib)),
        severity: HealthSeverity::Warning,
        detail: format!(
            "Windows can hand out only RAM + pagefile ({commit_mib} MiB here, the commit limit). Compiling the game's shaders needs about 24 GB of it; below that the game can crash with out-of-memory. Fix pagefile (Admin) sets a 16-32 GB pagefile on the system drive and keeps 8 GB of disk free; reboot once afterwards. Manual opens the Windows performance options."
        ),
        action: Some("Increase Windows pagefile to >= 24 GB".into()),
    }
}

pub fn run_health_checks(
    root: &Path,
    cfg: &LmbConfig,
    hw: &discover::Hardware,
    nv_heap_mib: Option<u32>,
    game_dir: Option<&Path>,
) -> Result<HealthReport> {
    run_health_checks_with_wine(
        root,
        cfg,
        hw,
        nv_heap_mib,
        game_dir,
        crate::nv_heap::is_running_under_wine(),
    )
}

pub fn run_health_checks_with_wine(
    root: &Path,
    cfg: &LmbConfig,
    hw: &discover::Hardware,
    nv_heap_mib: Option<u32>,
    game_dir: Option<&Path>,
    under_wine: bool,
) -> Result<HealthReport> {
    let native = discover::launch_target(root) == discover::LaunchTarget::NativeDirect;
    let mut checks = if native {
        Vec::new()
    } else {
        game_dir.map(game_file_checks).unwrap_or_default()
    };
    let vendor = hw.vendor_name();
    let fg_on = matches!(
        cfg.graphics.frame_generation.as_str(),
        "2x" | "3x" | "4x" | "5x" | "6x"
    );

    // 1. NVIDIA driver check (< 576.00)
    if vendor == "nvidia" {
        match hw.driver_version.as_deref() {
            Some(ver) if is_nvidia_driver_outdated(ver) => {
                checks.push(HealthCheck {
                    id: "driver.nvidia".into(),
                    title: format!("Older NVIDIA driver ({ver})"),
                    severity: HealthSeverity::Warning,
                    detail: format!(
                        "NVIDIA driver {ver} is older than recommended (576.00+). Updating is recommended if you hit DXGI or DLSS issues."
                    ),
                    action: Some("Update NVIDIA driver to 576.00+".into()),
                });
            }
            Some(ver) => {
                checks.push(HealthCheck {
                    id: "driver.nvidia".into(),
                    title: format!("NVIDIA driver {ver}"),
                    severity: HealthSeverity::Ok,
                    detail: format!("Driver {ver} is supported."),
                    action: None,
                });
            }
            None => {}
        }

        if under_wine {
            checks.push(HealthCheck {
                id: "nvidia.shader_heap".into(),
                title: crate::nv_heap::WINE_SKIP_STATUS.into(),
                severity: HealthSeverity::Ok,
                detail: "Windows NVIDIA driver profile (DRS) checks are skipped under Wine/Proton."
                    .into(),
                action: None,
            });
        } else {
            match nv_heap_mib {
                Some(mb) if mb < MIN_NV_HEAP_MIB => {
                    checks.push(HealthCheck {
                        id: "nvidia.shader_heap".into(),
                        title: format!("NVIDIA shader heap too small ({mb} MiB)"),
                        severity: HealthSeverity::Warning,
                        detail: format!(
                            "Current NVIDIA shader heap is {mb} MiB (< {MIN_NV_HEAP_MIB} MiB). Increase it to prevent 0x887A0005 Device Removed crashes."
                        ),
                        action: Some("Fix NVIDIA shader heap".into()),
                    });
                }
                Some(mb) => {
                    checks.push(HealthCheck {
                        id: "nvidia.shader_heap".into(),
                        title: format!("NVIDIA shader heap {mb} MiB"),
                        severity: HealthSeverity::Ok,
                        detail: format!("Shader heap ({mb} MiB) is adequate."),
                        action: None,
                    });
                }
                None => {}
            }
        }
    }

    // 3. Windows pagefile / commit limit check (< 24 GB)
    if let Some(commit_mib) = hw.pagefile_mib {
        checks.push(pagefile_check(
            commit_mib,
            hw.ram_mib,
            pagefile::planned_on_system_drive(),
        ));
    }

    // 4. HAGS check when FG is enabled
    if fg_on && hw.hags_enabled == Some(false) {
        checks.push(HealthCheck {
            id: "windows.hags".into(),
            title: "Hardware-accelerated GPU scheduling (HAGS) is Off".into(),
            severity: HealthSeverity::Warning,
            detail: "Frame Generation requires Windows Hardware-accelerated GPU scheduling (HAGS) to be enabled.".into(),
            action: Some("Enable HAGS in Windows Graphics Settings".into()),
        });
    }

    // 5. Windows Developer Mode diagnostic perf tip (clank: avoids D3D background-caching CPU overhead)
    if hw.developer_mode == Some(false) {
        if fg_on {
            checks.push(HealthCheck {
                id: "windows.developer_mode".into(),
                title: "Windows Developer Mode is Off".into(),
                severity: HealthSeverity::Warning,
                detail: "Enable Windows Developer Mode for Frame Generation and to avoid D3D12 background-caching CPU overhead.".into(),
                action: Some("Open Windows Developer Settings".into()),
            });
        } else {
            checks.push(HealthCheck {
                id: "windows.developer_mode".into(),
                title: "Perf tip: Enable Windows Developer Mode".into(),
                severity: HealthSeverity::Tip,
                detail: "Enabling Windows Developer Mode avoids D3D12 background-caching CPU overhead (non-blocking).".into(),
                action: Some("Open Windows Developer Settings".into()),
            });
        }
    }

    // 6. RAM XMP / EXPO SMBIOS speed check
    let ram_info = query_smbios_ram();
    if let Some(ram) = ram_info
        && ram.likely_missing_xmp()
    {
        checks.push(HealthCheck {
            id: "system.ram_xmp".into(),
            title: format!("RAM running at base JEDEC speed ({} MT/s)", ram.configured_mhz),
            severity: HealthSeverity::Warning,
            detail: "Memory appears to be running at stock JEDEC speed without XMP/EXPO enabled, which reduces CPU frame times.".into(),
            action: Some("Enable XMP/EXPO in BIOS".into()),
        });
    }

    if root.join("lmb.toml").is_file() && root.join("env.ini").is_file() {
        checks.push(HealthCheck {
            id: "config.ignored_env_ini".into(),
            title: "env.ini is ignored once lmb.toml exists".into(),
            severity: HealthSeverity::Warning,
            detail: crate::migrate::IGNORED_ENV_INI_WARNING.into(),
            action: None,
        });
    }

    // 8. Windows Power Saver plan
    if hw.power_saver_active == Some(true) {
        checks.push(HealthCheck {
            id: "windows.power_plan".into(),
            title: "Windows Power Plan is set to Power Saver".into(),
            severity: HealthSeverity::Warning,
            detail: "Power Saver throttles CPU boost clocks and increases frame-time stutter. Switch to Balanced or High Performance.".into(),
            action: Some("Open Windows Power Settings".into()),
        });
    }

    // Build logs/system.log
    let on_off = |value: Option<bool>| value.map_or("unknown", |b| if b { "on" } else { "off" });
    let mut log = String::new();
    log.push_str(&format!(
        "gpu={}\nvendor={}\narch={}\nvram_mib={}\ndriver={}\nram_mib={}\npagefile_mib={}\nhags={}\ndev_mode={}\nrecommended_profile={}\nvbs={}\nhvci={}\npower_saver={}\n",
        hw.gpu.as_deref().unwrap_or("unknown"),
        vendor,
        hw.arch_name(),
        hw.dedicated_mib.unwrap_or(0),
        hw.driver_version.as_deref().unwrap_or("unknown"),
        hw.ram_mib,
        hw.pagefile_mib.unwrap_or(0),
        on_off(hw.hags_enabled),
        on_off(hw.developer_mode),
        recommended_profile_for_vram(hw.dedicated_mib),
        on_off(hw.vbs_enabled),
        on_off(hw.hvci_enabled),
        on_off(hw.power_saver_active),
    ));
    if let Some(ram) = ram_info {
        log.push_str(&format!(
            "smbios_ram_type=0x{:02X} configured_mhz={}\n",
            ram.memory_type, ram.configured_mhz
        ));
    }
    for m in &hw.monitors {
        log.push_str(&format!(
            "monitor[{}]={} {}x{}@{}Hz primary={} hdr={}\n",
            m.index,
            m.device,
            m.width,
            m.height,
            m.refresh,
            m.primary,
            m.hdr_capable
                .map_or("unknown", |hdr| if hdr { "true" } else { "false" }),
        ));
    }
    for c in &checks {
        log.push_str(&format!("check[{}] {:?}: {}\n", c.id, c.severity, c.title));
    }

    let mut report = HealthReport {
        checks,
        system_log: log,
    };
    if native {
        use crate::native_preflight::*;
        let recorded = crate::native_setup::recorded_source(root);
        let request = NativeProbeRequest {
            source_dir: recorded.as_deref().or(game_dir).unwrap_or(root),
            install_dir: root,
            adapter_luid: None,
        };
        if let Ok(native_report) = run_native_preflight(
            &SystemCapabilityProbe,
            &request,
            &NativePreflightPolicy::default(),
        ) {
            report.append_native_preflight(&native_report);
        }
    }
    let logs_dir = inside(root, Path::new("logs"))?;
    fs::create_dir_all(&logs_dir)?;
    atomic(&logs_dir.join("system.log"), report.system_log.as_bytes())?;
    Ok(report)
}

fn game_file_checks(dir: &Path) -> Vec<HealthCheck> {
    let files = discover::game_files(dir);
    let mut checks = Vec::new();
    if !files.missing.is_empty() {
        let names = files.missing.join(", ");
        checks.push(HealthCheck {
            id: "game.files".into(),
            title: format!("Game folder is missing {names}"),
            severity: HealthSeverity::Critical,
            detail: format!(
                "{} has no {names}. The game closes a few seconds after it starts without them.",
                dir.display()
            ),
            action: Some("Verify or reinstall the game files".into()),
        });
    }
    if files.ttpf_bytes != Some(discover::TTPF_BYTES) {
        let found = files
            .ttpf_bytes
            .map_or_else(|| "missing".to_string(), |bytes| format!("{bytes} bytes"));
        checks.push(HealthCheck {
            id: "game.build".into(),
            title: "Unsupported game build".into(),
            severity: HealthSeverity::Warning,
            detail: format!(
                "{} is {found}; the supported build has {} bytes.",
                discover::TTPF,
                discover::TTPF_BYTES
            ),
            action: Some("Install the supported game build".into()),
        });
    }
    if !files.appdata {
        checks.push(HealthCheck {
            id: "game.appdata".into(),
            title: format!("Game folder is missing {}", discover::APPDATA_RPF),
            severity: HealthSeverity::Warning,
            detail: format!("{} has no {}.", dir.display(), discover::APPDATA_RPF),
            action: Some("Verify or reinstall the game files".into()),
        });
    }
    if checks.is_empty() {
        checks.push(HealthCheck {
            id: "game.files".into(),
            title: "Game files present".into(),
            severity: HealthSeverity::Ok,
            detail: format!("{} holds every file the game needs.", dir.display()),
            action: None,
        });
    }
    checks
}

// ---------------------------------------------------------------------------
// Crash Decoder & 1-Click Remediation API
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CrashAction {
    CleanLaunchMods,
    SkipFaultingShaders(Vec<String>),
    SwitchToV3Cpu,
    FixNvidiaHeap,
    ClearShaderCache,
    CreateBugReport,
    RestoreLastSettings,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrashDiagnosis {
    pub exit_code: u32,
    pub code_hex: String,
    pub title: String,
    pub summary: String,
    pub faulting_pipelines: Vec<String>,
    #[serde(default)]
    pub mods_active: bool,
    #[serde(default)]
    pub launch_id: Option<String>,
    pub actions: Vec<CrashAction>,
}

/// Parse 16-hex shader pipeline hashes from `logs/pipelines-in-flight.txt`.
pub fn parse_pipelines_in_flight(text: &str) -> Vec<String> {
    static HEX16: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"(?i)\b(?:0x)?([0-9a-f]{16})\b").unwrap());
    let mut hashes = Vec::new();
    for cap in HEX16.captures_iter(text) {
        let h = cap[1].to_ascii_lowercase();
        if !hashes.contains(&h) {
            hashes.push(h);
        }
    }
    hashes
}

fn device_removed(vendor: &str) -> (String, Vec<CrashAction>) {
    if vendor == "nvidia" {
        return (
            format!(
                "The GPU driver reset or timed out. Check your NVIDIA shader heap (>= {MIN_NV_HEAP_MIB} MiB) and GPU driver (>= {}.{:02}), or clear the shader cache.",
                MIN_NVIDIA_DRIVER.0, MIN_NVIDIA_DRIVER.1
            ),
            vec![
                CrashAction::FixNvidiaHeap,
                CrashAction::ClearShaderCache,
                CrashAction::CreateBugReport,
            ],
        );
    }
    let driver = match vendor {
        "amd" => "AMD Software: Adrenalin Edition",
        "intel" => "the Intel graphics driver",
        _ => "your graphics driver",
    };
    (
        format!(
            "The GPU driver reset or timed out. Update {driver}, remove any GPU overclock or undervolt, lower texture and ray tracing quality if video memory is full, or clear the shader cache."
        ),
        vec![
            CrashAction::ClearShaderCache,
            CrashAction::RestoreLastSettings,
            CrashAction::CreateBugReport,
        ],
    )
}

/// Decode a non-zero game exit code and inspect `logs/pipelines-in-flight.txt`
/// to produce an actionable recovery card for Stage 2 UI.
pub fn decode_crash(exit_code: i32, root: &Path, gpu_vendor: &str) -> CrashDiagnosis {
    let code = exit_code as u32;
    let code_hex = format!("0x{code:08X}");

    let faulting_pipelines = inside(root, Path::new("logs/pipelines-in-flight.txt"))
        .ok()
        .and_then(|p| read(&p, 256 << 10).ok())
        .map(|b| parse_pipelines_in_flight(&String::from_utf8_lossy(&b)))
        .unwrap_or_default();

    let (title, summary, mut actions) = match code {
        0x887A0005 | 0x887A0006 => {
            let (summary, actions) = device_removed(gpu_vendor);
            (
                "GPU Device Removed / Hung (DXGI)".to_string(),
                summary,
                actions,
            )
        }
        0xC0000409 => (
            "Stack Buffer Overrun (0xC0000409)".to_string(),
            "The runtime exited with STATUS_STACK_BUFFER_OVERRUN. This is often caused by conflicting overlays, outdated drivers, or a corrupted shader cache.".to_string(),
            vec![
                CrashAction::ClearShaderCache,
                CrashAction::RestoreLastSettings,
                CrashAction::CreateBugReport,
            ],
        ),
        0xC000001D => {
            let (summary, actions) = match discover::launch_target(root) {
                discover::LaunchTarget::Hosted => (
                    "The runtime encountered an illegal CPU instruction. Switch to the universal x86-64-v3 binary (bin\\larp.exe) and try again.",
                    vec![CrashAction::SwitchToV3Cpu, CrashAction::CreateBugReport],
                ),
                discover::LaunchTarget::NativeDirect => (
                    "The native runtime encountered an illegal CPU instruction. Run Native Setup to verify the runtime for this PC. If the crash repeats, create a bug report.",
                    vec![CrashAction::CreateBugReport],
                ),
            };
            (
                "CPU Instruction Set Mismatch (0xC000001D)".to_owned(),
                summary.to_owned(),
                actions,
            )
        }
        0x4E4F4350 => (
            "Unsupported CPU (NOCP / Missing AVX2+FMA)".to_string(),
            "This CPU does not advertise required x86-64-v3 (AVX2/FMA) features needed by the runtime.".to_string(),
            vec![CrashAction::CreateBugReport],
        ),
        0xC0000005 => (
            "Access Violation (0xC0000005)".to_string(),
            "The game crashed with a memory access violation. Try clearing the shader cache or restoring your last working settings.".to_string(),
            vec![
                CrashAction::ClearShaderCache,
                CrashAction::RestoreLastSettings,
                CrashAction::CreateBugReport,
            ],
        ),
        _ => (
            format!("Game exited unexpectedly ({code_hex})"),
            "The game closed with a non-zero exit code. Review logs or create a problem report.".to_string(),
            vec![
                CrashAction::ClearShaderCache,
                CrashAction::RestoreLastSettings,
                CrashAction::CreateBugReport,
            ],
        ),
    };

    if !faulting_pipelines.is_empty() {
        actions.insert(
            0,
            CrashAction::SkipFaultingShaders(faulting_pipelines.clone()),
        );
    }

    let session_json = inside(root, Path::new("logs/session.json"))
        .ok()
        .and_then(|p| read(&p, 65536).ok())
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok());
    let mods_active = session_json.as_ref().is_some_and(|v| {
        v["mods_active"].as_bool().unwrap_or(false)
            && !v["clean_launch"].as_bool().unwrap_or(false)
    });
    let launch_id = session_json
        .as_ref()
        .and_then(|v| v["launch_id"].as_str())
        .map(str::trim)
        .filter(|id| {
            !id.is_empty()
                && id.len() <= 64
                && id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
        })
        .map(str::to_owned);

    let mut summary = summary;
    if mods_active {
        actions.insert(0, CrashAction::CleanLaunchMods);
        summary.push_str(
            " Mods or VISE were active during this session — try Relaunch Without Mods to rule out a mod crash.",
        );
    }

    CrashDiagnosis {
        exit_code: code,
        code_hex,
        title,
        summary,
        faulting_pipelines,
        mods_active,
        launch_id,
        actions,
    }
}

/// 1-click remediation: append faulting pipeline hashes into `lmb.toml` `[overrides]`
/// `LARP_SKIP_PIPELINES` without clobbering existing entries.
pub fn apply_skip_pipelines(root: &Path, hashes: &[String]) -> Result<Vec<String>> {
    let mut cfg = store::load_lmb(root)?;
    let mut merged: Vec<String> = cfg
        .overrides
        .get("LARP_SKIP_PIPELINES")
        .map(|s| {
            s.split(',')
                .map(|x| x.trim().to_ascii_lowercase())
                .filter(|x| !x.is_empty())
                .collect()
        })
        .unwrap_or_default();
    for h in hashes {
        let norm = h.trim().to_ascii_lowercase();
        if !norm.is_empty() && !merged.contains(&norm) {
            merged.push(norm);
        }
    }
    if !merged.is_empty() {
        cfg.overrides
            .insert("LARP_SKIP_PIPELINES".into(), merged.join(","));
        store::save_lmb(root, &cfg, "Skipped faulting shader pipeline(s)")?;
    }
    Ok(merged)
}

/// 1-click remediation: force universal `x86-64-v3` binary (`larp.exe`) in `lmb.toml` `[overrides]`.
pub fn apply_force_v3(root: &Path) -> Result<()> {
    ensure!(
        discover::launch_target(root) == discover::LaunchTarget::Hosted,
        "Switching CPU binaries requires a hosted installation"
    );
    let mut cfg = store::load_lmb(root)?;
    cfg.overrides
        .insert("LARP_CPU_VARIANT".into(), "x86-64-v3".into());
    store::save_lmb(root, &cfg, "Forced x86-64-v3 CPU binary")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_game_dir(root: &Path) -> Result<PathBuf> {
        let dir = root.join("Game");
        fs::create_dir_all(dir.join("data/ttdb/graphics"))?;
        for name in [
            "bink2scarlett.DLL",
            "libHttpClient.GDK.dll",
            "XboxBvhBuilder.dll",
            "amd_fidelityfx_loader_xbox.dll",
            "MicrosoftGame.config",
            "game.exe",
        ] {
            fs::write(dir.join(name), [])?;
        }
        fs::File::create(dir.join(discover::TTPF))?.set_len(discover::TTPF_BYTES)?;
        fs::write(dir.join(discover::APPDATA_RPF), [])?;
        Ok(dir)
    }

    fn game_checks(dir: &Path) -> Result<Vec<HealthCheck>> {
        let d = tempfile::tempdir()?;
        let hw = discover::Hardware::default();
        let report = run_health_checks(d.path(), &LmbConfig::default(), &hw, None, Some(dir))?;
        Ok(report
            .checks
            .into_iter()
            .filter(|c| c.id.starts_with("game."))
            .collect())
    }

    fn issues(checks: &[HealthCheck]) -> Vec<(&str, HealthSeverity)> {
        checks
            .iter()
            .filter(|c| c.severity != HealthSeverity::Ok)
            .map(|c| (c.id.as_str(), c.severity))
            .collect()
    }

    #[test]
    fn a_complete_game_folder_has_no_issues_whatever_the_name_case() -> Result<()> {
        let d = tempfile::tempdir()?;
        let checks = game_checks(&valid_game_dir(d.path())?)?;
        assert_eq!(issues(&checks), []);
        assert_eq!(checks.len(), 1);
        assert_eq!(
            (checks[0].id.as_str(), checks[0].severity),
            ("game.files", HealthSeverity::Ok)
        );
        Ok(())
    }

    #[test]
    fn missing_gdk_files_are_critical_and_named() -> Result<()> {
        let d = tempfile::tempdir()?;
        let dir = valid_game_dir(d.path())?;
        fs::remove_file(dir.join("XboxBvhBuilder.dll"))?;
        fs::remove_file(dir.join("MicrosoftGame.config"))?;
        fs::remove_file(dir.join("amd_fidelityfx_loader_xbox.dll"))?;
        fs::create_dir(dir.join("amd_fidelityfx_loader_xbox.dll"))?;
        let checks = game_checks(&dir)?;
        assert_eq!(issues(&checks), [("game.files", HealthSeverity::Critical)]);
        assert_eq!(
            checks[0].title,
            "Game folder is missing XboxBvhBuilder.dll, amd_fidelityfx_loader_xbox.dll, MicrosoftGame.Config"
        );
        for present in ["Bink2Scarlett.dll", "libHttpClient.GDK.dll"] {
            assert!(!checks[0].detail.contains(present), "{present}");
        }
        Ok(())
    }

    #[test]
    fn a_ttpf_of_another_size_or_none_warns_about_the_build() -> Result<()> {
        let d = tempfile::tempdir()?;
        let dir = valid_game_dir(d.path())?;
        let ttpf = dir.join(discover::TTPF);
        for len in [discover::TTPF_BYTES - 1, discover::TTPF_BYTES + 4096, 0] {
            fs::File::options().write(true).open(&ttpf)?.set_len(len)?;
            let checks = game_checks(&dir)?;
            assert_eq!(
                issues(&checks),
                [("game.build", HealthSeverity::Warning)],
                "{len}"
            );
            assert!(
                checks[0].detail.contains(&format!("is {len} bytes")),
                "{len}"
            );
        }
        fs::remove_file(&ttpf)?;
        let checks = game_checks(&dir)?;
        assert_eq!(issues(&checks), [("game.build", HealthSeverity::Warning)]);
        assert!(checks[0].detail.contains("is missing"));
        Ok(())
    }

    #[test]
    fn a_missing_appdata0_rpf_warns_without_blocking() -> Result<()> {
        let d = tempfile::tempdir()?;
        let dir = valid_game_dir(d.path())?;
        fs::remove_file(dir.join(discover::APPDATA_RPF))?;
        let checks = game_checks(&dir)?;
        assert_eq!(issues(&checks), [("game.appdata", HealthSeverity::Warning)]);
        assert_eq!(checks[0].title, "Game folder is missing appdata0.rpf");
        Ok(())
    }

    #[test]
    fn vram_auto_preset_thresholds() {
        assert_eq!(recommended_profile_for_vram(Some(6144)), "low-end");
        assert_eq!(recommended_profile_for_vram(Some(6656)), "low-end");
        assert_eq!(recommended_profile_for_vram(Some(8192)), "series-s");
        assert_eq!(recommended_profile_for_vram(Some(8704)), "series-s");
        assert_eq!(recommended_profile_for_vram(Some(12288)), "series-x");
        assert_eq!(recommended_profile_for_vram(Some(16384)), "ps5-pro");
        assert_eq!(recommended_profile_for_vram(Some(24576)), "high-end");
        assert_eq!(recommended_profile_for_vram(None), "series-x");
    }

    #[test]
    fn vbs_and_memory_integrity_stay_out_of_the_health_checklist_and_in_the_system_log()
    -> Result<()> {
        let d = tempfile::tempdir()?;
        let quiet = run_health_checks(
            d.path(),
            &LmbConfig::default(),
            &discover::Hardware::default(),
            None,
            None,
        )?;
        for (hvci, vbs, logged) in [
            (Some(true), Some(true), ["vbs=on", "hvci=on"]),
            (Some(true), None, ["vbs=unknown", "hvci=on"]),
            (Some(false), Some(true), ["vbs=on", "hvci=off"]),
            (Some(false), Some(false), ["vbs=off", "hvci=off"]),
        ] {
            let hw = discover::Hardware {
                hvci_enabled: hvci,
                vbs_enabled: vbs,
                ..Default::default()
            };
            let report = run_health_checks(d.path(), &LmbConfig::default(), &hw, None, None)?;
            assert_eq!(report.checks, quiet.checks, "hvci={hvci:?} vbs={vbs:?}");
            assert_eq!(report.issue_count(), quiet.issue_count());
            for check in &report.checks {
                let shown = format!(
                    "{} {} {} {}",
                    check.id,
                    check.title,
                    check.detail,
                    check.action.as_deref().unwrap_or_default()
                )
                .to_ascii_lowercase();
                for word in [
                    "vbs",
                    "hvci",
                    "memory integrity",
                    "virtualization",
                    "core isolation",
                ] {
                    assert!(!shown.contains(word), "{shown}");
                }
            }
            for line in logged {
                assert!(report.system_log.contains(line), "{}", report.system_log);
            }
        }
        Ok(())
    }

    #[test]
    fn optional_tips_do_not_count_as_health_issues() -> Result<()> {
        let d = tempfile::tempdir()?;
        let quiet = discover::Hardware::default();
        let baseline =
            run_health_checks(d.path(), &LmbConfig::default(), &quiet, None, None)?.issue_count();
        let saver = discover::Hardware {
            power_saver_active: Some(true),
            ..Default::default()
        };
        assert_eq!(
            run_health_checks(d.path(), &LmbConfig::default(), &saver, None, None)?.issue_count(),
            baseline + 1
        );
        let count = |check: HealthCheck| {
            HealthReport {
                checks: vec![check],
                system_log: String::new(),
            }
            .issue_count()
        };
        let planned = pagefile::plan('C', 16_384, 500_000).ok();
        assert_eq!(count(pagefile_check(16_384, 16_384, None)), 1);
        assert_eq!(count(pagefile_check(16_384, 16_384, planned)), 0);
        assert_eq!(count(pagefile_check(32_768, 16_384, None)), 0);
        Ok(())
    }

    #[test]
    fn pagefile_check_warns_explains_and_turns_into_a_reboot_reminder_once_fixed() {
        let low = pagefile_check(18_432, 16_384, None);
        assert_eq!(low.id, "system.pagefile");
        assert_eq!(low.severity, HealthSeverity::Warning);
        assert_eq!(low.title, "Low commit limit (18.0 GB)");
        for part in [
            "RAM + pagefile (18432 MiB here, the commit limit)",
            "shaders needs about 24 GB",
            "crash with out-of-memory",
            "Fix pagefile (Admin) sets a 16-32 GB pagefile on the system drive",
            "reboot once",
        ] {
            assert!(low.detail.contains(part), "{}", low.detail);
        }

        let planned = pagefile::plan('C', 16_384, 500_000).ok();
        let pending = pagefile_check(18_432, 16_384, planned);
        assert_eq!(pending.id, "system.pagefile");
        assert_eq!(pending.severity, HealthSeverity::Tip);
        assert_eq!(
            pending.title,
            "Pagefile set to 16-32 GB on C: — reboot Windows once to apply"
        );
        assert_eq!(
            pending.detail,
            "The commit limit is still 18.0 GB. After the restart it is at least 32.0 GB, enough for shader compilation."
        );

        let too_small = pagefile::configured(
            &["C:\\pagefile.sys 2048 4096".encode_utf16().collect()],
            'C',
        );
        assert!(too_small.is_some());
        assert_eq!(
            pagefile_check(18_432, 16_384, too_small).severity,
            HealthSeverity::Warning
        );
        assert_eq!(
            pagefile_check(18_432, 0, planned).severity,
            HealthSeverity::Warning
        );

        let fine = pagefile_check(24_576, 16_384, planned);
        assert_eq!(fine.severity, HealthSeverity::Ok);
        assert_eq!(fine.title, "Commit limit 24.0 GB");
    }

    #[test]
    fn health_checks_flag_every_real_problem_on_a_misconfigured_rig() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let mut cfg = LmbConfig::default();
        cfg.graphics.frame_generation = "2x".into();
        let hw = discover::Hardware {
            vendor: Some(0x10de),
            gpu: Some("NVIDIA GeForce RTX 4080".into()),
            dedicated_mib: Some(16384),
            driver_version: Some("572.42".into()),
            ram_mib: 32768,
            pagefile_mib: Some(16384),
            hags_enabled: Some(false),
            developer_mode: Some(false),
            ..Default::default()
        };
        let report = run_health_checks_with_wine(root, &cfg, &hw, Some(512), None, false)?;
        assert!(
            report
                .checks
                .iter()
                .any(|c| c.id == "driver.nvidia" && c.severity == HealthSeverity::Warning)
        );
        assert!(
            report
                .checks
                .iter()
                .any(|c| c.id == "nvidia.shader_heap" && c.severity == HealthSeverity::Warning)
        );
        assert!(
            report
                .checks
                .iter()
                .any(|c| c.id == "system.pagefile" && c.severity == HealthSeverity::Warning)
        );
        assert!(
            report
                .checks
                .iter()
                .any(|c| c.id == "windows.hags" && c.severity == HealthSeverity::Warning)
        );
        assert!(
            report
                .checks
                .iter()
                .any(|c| c.id == "windows.developer_mode"
                    && c.severity == HealthSeverity::Warning
                    && c.detail.contains("D3D12 background-caching"))
        );
        assert!(root.join("logs/system.log").is_file());

        // Without FG, Developer Mode off surfaces a non-blocking Tip explaining D3D caching overhead
        let mut cfg_no_fg = LmbConfig::default();
        cfg_no_fg.graphics.frame_generation = "off".into();
        let tip_report = run_health_checks(root, &cfg_no_fg, &hw, Some(2048), None)?;
        assert!(
            tip_report
                .checks
                .iter()
                .any(|c| c.id == "windows.developer_mode"
                    && c.severity == HealthSeverity::Tip
                    && c.detail.contains("D3D12 background-caching"))
        );
        let mut hw_dev_on = hw.clone();
        hw_dev_on.developer_mode = Some(true);
        let clean_report = run_health_checks(root, &cfg_no_fg, &hw_dev_on, Some(2048), None)?;
        assert!(
            !clean_report
                .checks
                .iter()
                .any(|c| c.id == "windows.developer_mode")
        );
        Ok(())
    }

    #[test]
    fn shader_heap_below_2048_mib_warns_and_2048_is_adequate() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let hw = discover::Hardware {
            vendor: Some(0x10de),
            dedicated_mib: Some(8192),
            ..Default::default()
        };
        assert_eq!(
            nv_heap::target(hw.vendor, hw.dedicated_mib),
            Some(MIN_NV_HEAP_MIB)
        );
        let heap_check = |mib: u32| -> Result<HealthCheck> {
            run_health_checks_with_wine(root, &LmbConfig::default(), &hw, Some(mib), None, false)?
                .checks
                .into_iter()
                .find(|c| c.id == "nvidia.shader_heap")
                .context("shader heap check")
        };
        for too_small in [512, 1024, 2047] {
            let check = heap_check(too_small)?;
            assert_eq!(check.severity, HealthSeverity::Warning, "{too_small}");
            assert!(check.detail.contains("(< 2048 MiB)"), "{}", check.detail);
            assert_eq!(check.action.as_deref(), Some("Fix NVIDIA shader heap"));
        }
        for adequate in [2048, 4096] {
            let check = heap_check(adequate)?;
            assert_eq!(check.severity, HealthSeverity::Ok, "{adequate}");
            assert_eq!(check.action, None, "{adequate}");
        }
        let dxgi = decode_crash(0x887A0005u32 as i32, root, hw.vendor_name());
        assert!(
            dxgi.summary.contains("shader heap (>= 2048 MiB)"),
            "{}",
            dxgi.summary
        );
        Ok(())
    }

    #[test]
    fn crash_decoder_handles_all_codes_and_pipelines_in_flight() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        fs::create_dir_all(root.join("logs"))?;
        fs::write(
            root.join("logs/pipelines-in-flight.txt"),
            "slot 0: 0x0ae87df57872cddb (PS)\nslot 1: A9F81CB27F8ACF70\n",
        )?;

        let dxgi = decode_crash(0x887A0005u32 as i32, root, "nvidia");
        assert_eq!(dxgi.code_hex, "0x887A0005");
        assert_eq!(
            dxgi.faulting_pipelines,
            vec!["0ae87df57872cddb", "a9f81cb27f8acf70"]
        );
        assert!(matches!(
            dxgi.actions[0],
            CrashAction::SkipFaultingShaders(_)
        ));
        assert!(dxgi.actions.contains(&CrashAction::FixNvidiaHeap));

        let stack = decode_crash(0xC0000409u32 as i32, root, "nvidia");
        assert!(stack.title.contains("Stack Buffer Overrun"));

        let isa = decode_crash(0xC000001Du32 as i32, root, "nvidia");
        assert!(isa.actions.contains(&CrashAction::SwitchToV3Cpu));

        // 1-click remediations persist cleanly into lmb.toml
        apply_skip_pipelines(root, &dxgi.faulting_pipelines)?;
        apply_force_v3(root)?;
        let saved = store::load_lmb(root)?;
        assert_eq!(
            saved.overrides["LARP_SKIP_PIPELINES"],
            "0ae87df57872cddb,a9f81cb27f8acf70"
        );
        assert_eq!(saved.overrides["LARP_CPU_VARIANT"], "x86-64-v3");
        Ok(())
    }

    #[test]
    fn smbios_type17_ram_speed_parsing() {
        // Minimal valid SMBIOS Type 17 record (len=0x22) for DDR5 @ 4800 MT/s
        let mut rec = vec![0u8; 0x24];
        rec[0] = 17;
        rec[1] = 0x22;
        rec[0x0C..0x0E].copy_from_slice(&16384u16.to_le_bytes()); // 16 GB stick
        rec[0x12] = 0x22; // DDR5
        rec[0x15..0x17].copy_from_slice(&4800u16.to_le_bytes());
        rec[0x20..0x22].copy_from_slice(&4800u16.to_le_bytes());
        // double NUL terminator already at 0x22, 0x23
        let info = parse_smbios_ram(&rec).unwrap();
        assert_eq!(info.configured_mhz, 4800);
        assert!(info.likely_missing_xmp());
    }

    #[test]
    fn crash_decoder_recommends_clean_launch_when_mods_active() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        fs::create_dir_all(root.join("logs"))?;
        fs::write(
            root.join("logs/session.json"),
            r#"{"mods_active":true,"clean_launch":false,"exit_code":-1073741819}"#,
        )?;
        let diag = decode_crash(0xC0000005u32 as i32, root, "nvidia");
        assert!(diag.mods_active);
        assert_eq!(diag.actions[0], CrashAction::CleanLaunchMods);
        assert!(diag.summary.contains("Relaunch Without Mods"));
        Ok(())
    }
    #[test]
    fn device_removed_advice_names_the_shader_heap_only_on_nvidia() {
        let dir = tempfile::tempdir().unwrap();
        for (vendor, gpu, driver) in [
            (Some(0x10de), "NVIDIA GeForce RTX 5090", None),
            (
                Some(0x1002),
                "AMD Radeon RX 9070 XT",
                Some("AMD Software: Adrenalin Edition"),
            ),
            (
                Some(0x8086),
                "Intel Arc B580",
                Some("the Intel graphics driver"),
            ),
            (None, "Unnamed adapter", Some("your graphics driver")),
        ] {
            let hw = discover::Hardware {
                vendor,
                gpu: Some(gpu.into()),
                ..Default::default()
            };
            for code in [0x887A0005_u32, 0x887A0006] {
                let diag = decode_crash(code as i32, dir.path(), hw.vendor_name());
                let nvidia = driver.is_none();
                let summary = &diag.summary;
                assert_eq!(summary.contains("NVIDIA"), nvidia, "{gpu}: {summary}");
                assert_eq!(summary.contains("shader heap"), nvidia, "{gpu}: {summary}");
                assert_eq!(
                    diag.actions.contains(&CrashAction::FixNvidiaHeap),
                    nvidia,
                    "{gpu}"
                );
                assert!(diag.actions.contains(&CrashAction::ClearShaderCache));
                if let Some(driver) = driver {
                    assert!(summary.contains(driver), "{gpu}: {summary}");
                    assert!(summary.contains("video memory"), "{gpu}: {summary}");
                }
            }
        }
    }
    #[test]
    fn device_removed_crash_hint_uses_min_nvidia_driver_floor() {
        let dir = tempfile::tempdir().unwrap();
        let diag = decode_crash(0x887A0005_u32 as i32, dir.path(), "nvidia");
        assert!(
            diag.summary.contains("576.00"),
            "expected MIN_NVIDIA_DRIVER (576.00) in summary: {}",
            diag.summary
        );
        assert!(
            !diag.summary.contains("621.01"),
            "stale 621.01 floor must not appear in summary: {}",
            diag.summary
        );
    }

    #[test]
    fn health_checks_skip_drs_under_wine_and_warn_on_ignored_env_ini() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        fs::write(root.join("lmb.toml"), "[graphics]\n")?;
        fs::write(root.join("env.ini"), "LARP_MOUSE_CAMERA=off\n")?;
        let hw = discover::Hardware {
            vendor: Some(0x10de),
            gpu: Some("NVIDIA GeForce RTX 4090".into()),
            dedicated_mib: Some(24 * 1024),
            driver_version: Some("621.47".into()),
            ..Default::default()
        };
        let cfg = LmbConfig::default();

        let wine_report = run_health_checks_with_wine(root, &cfg, &hw, Some(512), None, true)?;
        let heap_wine = wine_report
            .checks
            .iter()
            .find(|c| c.id == "nvidia.shader_heap")
            .unwrap();
        assert_eq!(heap_wine.severity, HealthSeverity::Ok);
        assert_eq!(heap_wine.title, crate::nv_heap::WINE_SKIP_STATUS);
        assert!(heap_wine.action.is_none());
        let env_check = wine_report
            .checks
            .iter()
            .find(|c| c.id == "config.ignored_env_ini")
            .unwrap();
        assert_eq!(env_check.severity, HealthSeverity::Warning);
        assert_eq!(env_check.detail, crate::migrate::IGNORED_ENV_INI_WARNING);

        let native_report = run_health_checks_with_wine(root, &cfg, &hw, Some(512), None, false)?;
        let heap_native = native_report
            .checks
            .iter()
            .find(|c| c.id == "nvidia.shader_heap")
            .unwrap();
        assert_eq!(heap_native.severity, HealthSeverity::Warning);
        assert!(heap_native.action.is_some());
        Ok(())
    }
}
