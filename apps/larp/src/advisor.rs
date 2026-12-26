//! Startup hardware & driver health advisor for `larp`.
//!
//! Checks (read-only, sub-millisecond, no admin required):
//! 1. Detected GPU name + NVIDIA driver version check (`< 621.01`, exposed to F9 specs strip).
//! 2. Whether an NVIDIA GPU still has the default 512 MiB shader heap (`0x001ABC0F`),
//!    which can cause `0x887A0005` Device Lost crashes.
//! 3. Whether desktop RAM is running below its SMBIOS rated speed (XMP/EXPO off).
//!
//! Set `LARP_NO_ADVISOR=1` to silence warnings (GPU specs are still recorded for F9 HUD).

use std::sync::OnceLock;

/// Minimum recommended NVIDIA driver version in hundredths (`621.01`).
pub const MIN_NVIDIA_DRIVER_VERSION: u32 = 62101;
const NVIDIA_VENDOR_ID: u32 = 0x10de;

static DETECTED_GPU: OnceLock<(String, Option<String>)> = OnceLock::new();

/// Returns the detected `(gpu_name, driver_version_string)` cached during startup preflight.
pub fn detected_gpu() -> Option<(String, Option<String>)> {
    DETECTED_GPU.get().cloned()
}

/// Converts a DXGI 64-bit UMD driver version (WDDM `a.b.c.d`) into NVIDIA hundredths
/// (e.g. `32.0.16.2101` -> `62101` = `621.01`).
pub fn nvidia_version_from_umd(umd: u64) -> u32 {
    let c = ((umd >> 16) & 0xffff) as u32;
    let d = (umd & 0xffff) as u32;
    (c % 10) * 10_000 + d
}

/// Parses either a WDDM 4-part string (`"32.0.16.2101"`) or NVIDIA branch string (`"621.01"`, `"572.83"`)
/// into hundredths (`62101`, `57283`).
pub fn parse_nvidia_driver_version(text: &str) -> Option<u32> {
    let s = text.trim();
    if s.is_empty() {
        return None;
    }
    let parts: Vec<&str> = s.split('.').collect();
    match parts.as_slice() {
        [_, _, c, d] => {
            let c: u32 = c.trim().parse().ok()?;
            let d: u32 = d.trim().parse().ok()?;
            if d > 9999 {
                return None;
            }
            Some((c % 10) * 10_000 + d)
        }
        [major, minor] => {
            let major: u32 = major.trim().parse().ok()?;
            let minor_str = minor.trim();
            if minor_str.is_empty() || minor_str.len() > 2 {
                return None;
            }
            let minor: u32 = minor_str.parse().ok()?;
            let scaled_minor = if minor_str.len() == 1 { minor * 10 } else { minor };
            Some(major * 100 + scaled_minor)
        }
        _ => None,
    }
}

/// Formats NVIDIA driver hundredths (`62101`) as `"621.01"`.
pub fn format_nvidia_driver_version(ver: u32) -> String {
    format!("{}.{:02}", ver / 100, ver % 100)
}

/// Returns `true` when an NVIDIA driver version (in hundredths) is below `621.01`.
pub fn is_nvidia_driver_outdated(ver: u32) -> bool {
    ver > 0 && ver < MIN_NVIDIA_DRIVER_VERSION
}

#[cfg(windows)]
pub fn check() {
    let silent = std::env::var("LARP_NO_ADVISOR").is_ok_and(|v| v.trim() == "1");

    // 1. GPU identity + NVIDIA driver version (< 621.01) preflight
    if let Some((gpu_name, vendor_id, umd)) = larp_gpu::probe_primary_gpu() {
        let driver_str = if vendor_id == NVIDIA_VENDOR_ID {
            umd.map(nvidia_version_from_umd).map(format_nvidia_driver_version)
        } else {
            umd.map(|v| {
                format!(
                    "{}.{}.{}.{}",
                    (v >> 48) & 0xffff,
                    (v >> 32) & 0xffff,
                    (v >> 16) & 0xffff,
                    v & 0xffff
                )
            })
        };
        let _ = DETECTED_GPU.set((gpu_name.clone(), driver_str.clone()));
        larp_gpu::overlay::ingame::set_detected_gpu_specs(gpu_name.clone(), driver_str.clone());

        if !silent && vendor_id == NVIDIA_VENDOR_ID {
            if let Some(ver) = umd.map(nvidia_version_from_umd) {
                if is_nvidia_driver_outdated(ver) {
                    let shown = format_nvidia_driver_version(ver);
                    let msg = format!(
                        "advisor        WARNING: NVIDIA driver {shown} on {gpu_name} is below 621.01. Update to 621.01 or newer to prevent crashes, DLSS/FG errors, and shader failures."
                    );
                    eprintln!("{msg}");
                    println!("{msg}");
                }
            }
        }
    }

    if silent {
        return;
    }

    // 2. NVIDIA shader heap check
    let own = std::env::current_exe()
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_else(|| "larp.exe".to_owned());
    if !crate::nvprofile::skip_drs_under_wine()
        && let Some(heap_mb) = crate::nvprofile::query_heap_mb(&own)
        && heap_mb.is_none_or(|mb| mb < crate::nvprofile::REQUIRED_HEAP_MB)
    {
        eprintln!("{}", larp_core::i18n::text("advisor.nv_heap_warn"));
        eprintln!("{}", nv_heap_fix(&own));
    }

    // 3. SMBIOS Type 17 RAM speed vs rated speed check (XMP/EXPO off detection)
    if let Some((configured, rated)) = check_ram_below_rated() {
        eprintln!("{}", larp_core::i18n::format("advisor.ram_below_rated", &[&configured, &rated]));
    }
}

#[cfg(not(windows))]
pub fn check() {}

/// The shader-heap remedy for the binary that is running. The NVIDIA driver
/// matches profiles by file name, and `nv-profile` without `--exe` covers
/// `larp.exe` plus the binary it was invoked as, so naming `larp.exe` here
/// would leave `larp-znver5.exe` (or any renamed copy) on the 512 MiB
/// default the warning just reported.
#[cfg(any(windows, test))]
fn nv_heap_fix(own: &str) -> String {
    larp_core::i18n::format("advisor.nv_heap_fix", &[&own])
}

/// Reads SMBIOS Type 17 (Memory Device) tables via `GetSystemFirmwareTable('RSMB', 0)`.
/// Returns `Some((configured_mts, rated_mts))` if any populated DIMM is running
/// meaningfully below its rated speed (e.g., 2133 vs 3200 MT/s).
#[cfg(windows)]
fn check_ram_below_rated() -> Option<(u16, u16)> {
    const RSMB: u32 = u32::from_be_bytes(*b"RSMB");
    unsafe extern "system" {
        fn GetSystemFirmwareTable(
            provider: u32,
            id: u32,
            buf: *mut u8,
            size: u32,
        ) -> u32;
    }
    let size = unsafe { GetSystemFirmwareTable(RSMB, 0, std::ptr::null_mut(), 0) };
    if !(16..=4 * 1024 * 1024).contains(&size) {
        return None;
    }
    let mut buf = vec![0u8; size as usize];
    let got = unsafe { GetSystemFirmwareTable(RSMB, 0, buf.as_mut_ptr(), size) };
    if got < 16 || got > size {
        return None;
    }
    // RawSMBIOSData header is 8 bytes; table data starts at offset 8.
    parse_smbios_ram_below_rated(&buf[8..got as usize])
}

/// Parses raw SMBIOS table bytes (after the 8-byte `RawSMBIOSData` header)
/// for Type 17 (Memory Device) entries running meaningfully below their rated
/// speed.
fn parse_smbios_ram_below_rated(data: &[u8]) -> Option<(u16, u16)> {
    let mut i = 0usize;
    let mut worst: Option<(u16, u16)> = None;
    while i + 4 <= data.len() {
        let kind = data[i];
        let len = data[i + 1] as usize;
        if len < 4 || i + len > data.len() {
            break;
        }
        // SMBIOS Type 17: Memory Device
        // Offset 0x0C: Size (u16; 0 = empty slot, 0xFFFF = unknown)
        // Offset 0x15: Speed (rated MT/s, u16)
        // Offset 0x20: Configured Memory Speed (MT/s, u16, SMBIOS 2.7+)
        if kind == 17 && len >= 0x22 {
            let mem_size = u16::from_le_bytes([data[i + 0x0C], data[i + 0x0D]]);
            let rated = u16::from_le_bytes([data[i + 0x15], data[i + 0x16]]);
            let configured = u16::from_le_bytes([data[i + 0x20], data[i + 0x21]]);
            if mem_size != 0
                && mem_size != 0xFFFF
                && (2400..20000).contains(&rated)
                && configured >= 1600
                && configured.saturating_add(200) < rated
            {
                worst = Some(match worst {
                    Some((c, r)) if c <= configured => (c, r),
                    _ => (configured, rated),
                });
            }
        }
        // Advance past formatted area + double-NUL string section.
        let mut j = i + len;
        let mut terminated = false;
        while j + 1 < data.len() {
            if data[j] == 0 && data[j + 1] == 0 {
                j += 2;
                terminated = true;
                break;
            }
            j += 1;
        }
        if !terminated {
            break;
        }
        i = j;
    }
    worst
}

#[cfg(test)]
mod tests {
    use super::{
        MIN_NVIDIA_DRIVER_VERSION, format_nvidia_driver_version, is_nvidia_driver_outdated,
        nvidia_version_from_umd, parse_nvidia_driver_version, nv_heap_fix, parse_smbios_ram_below_rated,
    };

    #[test]
    fn parses_nvidia_wddm_and_branch_driver_versions_and_flags_below_621_01() {
        assert_eq!(parse_nvidia_driver_version("32.0.16.2101"), Some(62101));
        assert_eq!(parse_nvidia_driver_version("32.0.16.2100"), Some(62100));
        assert_eq!(parse_nvidia_driver_version("32.0.16.2147"), Some(62147));
        assert_eq!(parse_nvidia_driver_version("32.0.15.7283"), Some(57283));
        assert_eq!(parse_nvidia_driver_version("621.01"), Some(62101));
        assert_eq!(parse_nvidia_driver_version("621.00"), Some(62100));
        assert_eq!(parse_nvidia_driver_version("572.83"), Some(57283));
        assert_eq!(parse_nvidia_driver_version(""), None);
        assert_eq!(parse_nvidia_driver_version("not-a-version"), None);

        // UMD 32.0.16.2101 packed into u64
        let umd_62101 = (32u64 << 48) | (16u64 << 16) | 2101u64;
        assert_eq!(nvidia_version_from_umd(umd_62101), MIN_NVIDIA_DRIVER_VERSION);
        assert_eq!(format_nvidia_driver_version(62101), "621.01");
        assert!(!is_nvidia_driver_outdated(62101));
        assert!(!is_nvidia_driver_outdated(62147));
        assert!(is_nvidia_driver_outdated(62100));
        assert!(is_nvidia_driver_outdated(57283));
        assert!(!is_nvidia_driver_outdated(0));
    }

    fn type17(mem_size: u16, rated: u16, configured: u16, strings: &[u8]) -> Vec<u8> {
        let mut t = vec![0u8; 0x28];
        t[0] = 17;
        t[1] = t.len() as u8;
        t[0x0C..0x0E].copy_from_slice(&mem_size.to_le_bytes());
        t[0x15..0x17].copy_from_slice(&rated.to_le_bytes());
        t[0x20..0x22].copy_from_slice(&configured.to_le_bytes());
        if strings.is_empty() {
            t.extend_from_slice(&[0, 0]);
        } else {
            t.extend_from_slice(strings);
            t.push(0);
        }
        t
    }

    #[test]
    fn detects_xmp_off_and_picks_slowest_populated_dimm() {
        let mut table = Vec::new();
        // Type 0 header with a string section before Type 17 entries.
        table.extend_from_slice(&[0, 8, 0, 0, 0, 0, 0, 0]);
        table.extend_from_slice(b"BIOS\0\0");
        // Populated DIMM at rated speed (3200/3200): no warning.
        table.extend_from_slice(&type17(16384, 3200, 3200, b"DIMM_A1\0"));
        assert_eq!(parse_smbios_ram_below_rated(&table), None);

        // Add two underclocked DIMMs: 2666/3600 and 2133/3200 -> reports slowest (2133, 3200).
        table.extend_from_slice(&type17(16384, 3600, 2666, b"DIMM_A2\0"));
        table.extend_from_slice(&type17(16384, 3200, 2133, b"DIMM_B2\0"));
        assert_eq!(parse_smbios_ram_below_rated(&table), Some((2133, 3200)));
    }

    #[test]
    fn ignores_empty_and_unknown_size_slots() {
        let mut table = Vec::new();
        table.extend_from_slice(&type17(0, 3200, 2133, &[]));
        table.extend_from_slice(&type17(0xFFFF, 3200, 2133, &[]));
        assert_eq!(parse_smbios_ram_below_rated(&table), None);
    }

    #[test]
    fn ignores_out_of_range_configured_speeds_without_overflowing() {
        for configured in [u16::MAX - 100, u16::MAX] {
            let table = type17(16384, 3200, configured, &[]);
            assert_eq!(parse_smbios_ram_below_rated(&table), None);
        }
    }

    #[test]
    fn handles_truncated_and_malformed_tables_without_panicking() {
        assert_eq!(parse_smbios_ram_below_rated(&[]), None);
        assert_eq!(parse_smbios_ram_below_rated(&[17, 2, 0, 0]), None);
        assert_eq!(parse_smbios_ram_below_rated(&[17, 0x28, 0, 0, 0, 0]), None);
        // Valid Type 17 header without double-NUL terminator terminates cleanly.
        let mut unterminated = type17(16384, 3200, 2133, &[]);
        unterminated.pop();
        assert_eq!(parse_smbios_ram_below_rated(&unterminated), Some((2133, 3200)));
    }

    #[test]
    fn nv_heap_remedy_names_the_running_binary() {
        for own in ["larp.exe", "larp-znver5.exe", "larp-alderlake.exe"] {
            let line = nv_heap_fix(own);
            assert!(
                line.contains(&format!("{own} nv-profile --mb 2048")),
                "{line}"
            );
        }
        let znver5 = nv_heap_fix("larp-znver5.exe");
        assert!(!znver5.contains(" larp.exe nv-profile"), "{znver5}");
        assert!(!znver5.contains("{0}"), "{znver5}");
    }
}
