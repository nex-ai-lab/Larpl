use super::*;
use larp_settings::lmb_config::LmbConfig;

fn find_in_dirs(root: &Path, dirs: &[&str], leaf: &str) -> Result<Option<PathBuf>> {
    for dir in dirs {
        let p = inside(root, &Path::new(dir).join(leaf))?;
        if p.is_file() {
            return Ok(Some(p));
        }
    }
    Ok(None)
}

fn fg_active(fg: &str) -> bool {
    matches!(
        fg.trim().to_ascii_lowercase().as_str(),
        "2x" | "3x" | "4x" | "5x" | "6x"
    )
}

const STREAMLINE_DLLS: &[&str] = &[
    "sl.interposer.dll",
    "sl.common.dll",
    "sl.dlss_g.dll",
    "sl.pcl.dll",
    "sl.reflex.dll",
];

const DLSSG_DLL: &str = "nvngx_dlssg.dll";
const DLSSNR_DLL: &str = "nvngx_dlssnr.dll";
const DLSSG_DIRS: &[&str] = &["bin/dlss", "bin/streamline", "bin"];

fn override_path(root: &Path, cfg: &LmbConfig, key: &str) -> Option<PathBuf> {
    cfg.overrides
        .iter()
        .find(|(name, _)| name.trim().eq_ignore_ascii_case(key))
        .map(|(_, value)| value.as_str())
        .filter(|value| !value.is_empty())
        .map(|value| root.join(value))
}

pub(crate) fn streamline_dir(root: &Path, cfg: &LmbConfig) -> Option<PathBuf> {
    override_path(root, cfg, "LARP_STREAMLINE_DIR").or_else(|| {
        [root.join("bin/streamline"), root.join("bin/dlss")]
            .into_iter()
            .chain(override_path(root, cfg, "LARP_DLSS_PATH"))
            .find(|dir| dir.join("sl.interposer.dll").is_file())
    })
}

pub(crate) fn find_dlssg(root: &Path, cfg: &LmbConfig) -> Result<Option<PathBuf>> {
    if let Some(path) = override_path(root, cfg, "LARP_DLSS_PATH").map(|dir| dir.join(DLSSG_DLL))
        && path.is_file()
    {
        return Ok(Some(path));
    }
    find_in_dirs(root, DLSSG_DIRS, DLSSG_DLL)
}

pub(crate) fn dlss_nr_override(root: &Path, cfg: &LmbConfig) -> Option<PathBuf> {
    let path = override_path(root, cfg, "LARP_DLSS_NR_PATH")
        .or_else(|| override_path(root, cfg, "LARP_DLSS_NR_DIR"))?;
    let dll = if path
        .file_name()
        .is_some_and(|name| name.eq_ignore_ascii_case(DLSSNR_DLL))
    {
        path.with_file_name(DLSSNR_DLL)
    } else {
        path.join(DLSSNR_DLL)
    };
    dll.is_file().then_some(dll)
}

pub(crate) fn find_dlss_nr(root: &Path, build: &str) -> Result<Option<PathBuf>> {
    let dirs: &[&str] = match build {
        "fp8" => &["bin/dlssnr/fp8"],
        "fp16" => &["bin/dlssnr/fp16", "bin/dlssnr/standard"],
        _ => return Ok(None),
    };
    find_in_dirs(root, dirs, DLSSNR_DLL)
}

/// Verify the binaries selected by the shared pipeline before the engine loads them.
pub fn check_v07(root: &Path, cfg: &LmbConfig, hw: &discover::Hardware) -> Result<()> {
    use larp_settings_core::pipeline::FgBackend;
    let active = frontier::effective_pipeline(root, cfg, hw);
    let dirs = ["bin/dlss", "bin/streamline"];
    if active.fg_backend == FgBackend::DlssStreamline {
        let dir = streamline_dir(root, cfg).context("Missing sl.interposer.dll")?;
        for leaf in STREAMLINE_DLLS {
            let path = dir.join(leaf);
            let path = match path.strip_prefix(root) {
                Ok(relative) => inside(root, relative)?,
                Err(_) => path,
            };
            verify(&path, false).with_context(|| format!("invalid {leaf}"))?;
        }
    }
    if matches!(
        active.fg_backend,
        FgBackend::DlssNgx | FgBackend::DlssStreamline
    ) {
        let dlssg = find_dlssg(root, cfg)?.context("Missing nvngx_dlssg.dll")?;
        verify(&dlssg, true).context("invalid nvngx_dlssg.dll")?;
    }
    if active.upscaler.effective == "dlss" {
        let dlss =
            find_in_dirs(root, &dirs, "nvngx_dlss.dll")?.context("Missing nvngx_dlss.dll")?;
        verify(&dlss, true).context("invalid nvngx_dlss.dll")?;
    }
    if active.ray_reconstruction.effective == "on" {
        let dlssd =
            find_in_dirs(root, &dirs, "nvngx_dlssd.dll")?.context("Missing nvngx_dlssd.dll")?;
        verify(&dlssd, true).context("invalid nvngx_dlssd.dll")?;
    }
    if matches!(active.dlss5_nr.effective.as_str(), "fp8" | "fp16") {
        let nr = match dlss_nr_override(root, cfg) {
            Some(path) => path,
            None => find_dlss_nr(root, &active.dlss5_nr.effective)?
                .context("Missing nvngx_dlssnr.dll")?,
        };
        verify(&nr, true).context("invalid nvngx_dlssnr.dll")?;
    }
    Ok(())
}

/// Legacy v0.6 verification path, now gated on NVIDIA FG / DLSS actually being enabled
/// and supporting deduplicated `bin/dlss` + `bin/streamline` lookups.
pub fn check(
    root: &Path,
    game: &Map<String>,
    env: &Map<String>,
    hw: &discover::Hardware,
) -> Result<()> {
    let is_nvidia = hw.vendor_name() == "nvidia" || hw.vendor.is_none();
    if !is_nvidia {
        return Ok(());
    }
    let gen_name = env
        .get("LARP_FRAME_GENERATOR")
        .or_else(|| game.get("frame_generator"))
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let fg_val = env
        .get("LARP_FRAME_GENERATION")
        .or_else(|| game.get("frame_generation"))
        .map(String::as_str)
        .unwrap_or("off");
    let streamline_needed = fg_active(fg_val)
        && env
            .get("LARP_FG_BACKEND")
            .is_some_and(|s| s == "streamline")
        && gen_name != "skodar";
    if streamline_needed {
        for leaf in [
            "sl.interposer.dll",
            "sl.common.dll",
            "sl.dlss_g.dll",
            "sl.pcl.dll",
            "sl.reflex.dll",
        ] {
            let path = inside(root, &Path::new("bin/streamline").join(leaf))?;
            ensure!(
                path.try_exists()?,
                "Missing bin/streamline/{leaf}. Re-extract the full LMB release archive (or place NVIDIA Streamline SDK DLLs in bin/streamline/), or switch Frame gen backend to Native (NGX) / Frame generator to XeSS or FSR."
            );
            verify(&path, false).with_context(|| format!("invalid {leaf}"))?;
        }
        let dlssg = find_in_dirs(root, &["bin/streamline", "bin/dlss"], "nvngx_dlssg.dll")?
            .context("Missing nvngx_dlssg.dll")?;
        verify(&dlssg, true).context("invalid nvngx_dlssg.dll")?;
    }
    let up = env
        .get("LARP_UPSCALER")
        .or_else(|| game.get("upscaler"))
        .map(|v| v.to_ascii_lowercase())
        .unwrap_or_default();
    if up.starts_with("dlss") {
        let dlss = find_in_dirs(root, &["bin/dlss", "bin/streamline"], "nvngx_dlss.dll")?
            .context("Missing nvngx_dlss.dll")?;
        verify(&dlss, true).context("invalid nvngx_dlss.dll")?;
    }
    if up == "dlss-rr" {
        let dlssd = find_in_dirs(root, &["bin/dlss", "bin/streamline"], "nvngx_dlssd.dll")?
            .context("Missing nvngx_dlssd.dll")?;
        verify(&dlssd, true).context("invalid nvngx_dlssd.dll")?;
    }
    Ok(())
}

fn verify(p: &Path, nvidia: bool) -> Result<()> {
    use std::io::{Seek, SeekFrom};
    let mut f = fs::File::open(p)?;
    let mut header = [0u8; 64];
    f.read_exact(&mut header)?;
    ensure!(&header[..2] == b"MZ");
    let offset = u32::from_le_bytes(header[60..64].try_into()?) as u64;
    ensure!(offset >= 64);
    f.seek(SeekFrom::Start(offset))?;
    let mut nt = [0u8; 176];
    f.read_exact(&mut nt)?;
    ensure!(&nt[..6] == b"PE\0\0\x64\x86" && nt[23] & 0x20 != 0 && nt[24..26] == [11, 2]);
    if nvidia {
        let offset = u32::from_le_bytes(nt[168..172].try_into()?) as u64;
        let size = u32::from_le_bytes(nt[172..176].try_into()?) as u64;
        ensure!(offset > 0 && size >= 8 && offset + size <= f.metadata()?.len());
        #[cfg(windows)]
        signer(p)?;
    }
    Ok(())
}
#[cfg(windows)]
fn signer(p: &Path) -> Result<()> {
    use windows::{
        Win32::{
            Foundation::HWND,
            Security::{Cryptography::*, WinTrust::*},
        },
        core::{HSTRING, PCWSTR},
    };
    let name = HSTRING::from(p);
    let mut file = WINTRUST_FILE_INFO {
        cbStruct: size_of::<WINTRUST_FILE_INFO>() as _,
        pcwszFilePath: PCWSTR(name.as_ptr()),
        ..Default::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    let mut data = WINTRUST_DATA {
        cbStruct: size_of::<WINTRUST_DATA>() as _,
        dwUIChoice: WTD_UI_NONE,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 { pFile: &mut file },
        dwStateAction: WTD_STATEACTION_VERIFY,
        dwProvFlags: WTD_CACHE_ONLY_URL_RETRIEVAL,
        ..Default::default()
    };
    unsafe {
        let ok = WinVerifyTrust(
            HWND::default(),
            &mut action,
            (&mut data as *mut WINTRUST_DATA).cast(),
        ) == 0;
        let result = (|| -> Result<()> {
            ensure!(ok, "Authenticode verification failed");
            let provider = WTHelperProvDataFromStateData(data.hWVTStateData);
            ensure!(!provider.is_null());
            let signer = WTHelperGetProvSignerFromChain(provider, 0, false, 0);
            ensure!(!signer.is_null());
            let cert = WTHelperGetProvCertFromChain(signer, 0)
                .as_ref()
                .context("signer certificate")?;
            let mut buf = [0u16; 256];
            let len = CertGetNameStringW(
                cert.pCert,
                CERT_NAME_SIMPLE_DISPLAY_TYPE,
                0,
                None,
                Some(&mut buf),
            ) as usize;
            ensure!(
                len > 1
                    && String::from_utf16(&buf[..len - 1])?
                        .eq_ignore_ascii_case("NVIDIA Corporation"),
                "expected NVIDIA Corporation"
            );
            Ok(())
        })();
        data.dwStateAction = WTD_STATEACTION_CLOSE;
        WinVerifyTrust(
            HWND::default(),
            &mut action,
            (&mut data as *mut WINTRUST_DATA).cast(),
        );
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsigned() {
        let d = tempfile::tempdir().unwrap();
        let f = d.path().join("nvngx_dlssg.dll");
        assert!(verify(&f, true).is_err());
        fs::write(&f, b"MZinvalid").unwrap();
        assert!(verify(&f, true).is_err())
    }

    #[test]
    fn pins_executables_only() {
        let l = larp_settings::legacy::load().unwrap();
        assert_eq!(l.index.files.len(), 2);
        assert!(l.index.files.keys().all(|p| p.ends_with(".exe")));
    }

    #[test]
    fn skips_streamline_check_on_amd_or_when_fg_off() -> Result<()> {
        let d = tempfile::tempdir()?;
        let mut cfg = LmbConfig::default();
        cfg.graphics.upscaler = "fsr".into();
        cfg.graphics.frame_generation = "off".into();
        // No bin/streamline or bin/dlss at all -> succeeds!
        let amd = discover::Hardware {
            vendor: Some(0x1002),
            gpu: Some("AMD Radeon RX 7900 XTX".into()),
            ..Default::default()
        };
        check_v07(d.path(), &cfg, &amd)?;
        let nv = discover::Hardware {
            vendor: Some(0x10de),
            gpu: Some("NVIDIA GeForce RTX 4090".into()),
            ..Default::default()
        };
        check_v07(d.path(), &cfg, &nv)?;

        // Native (NGX) backend ("off" or "ngx") skips Streamline DLL check even with DLSS FG on.
        cfg.graphics.frame_generation = "2x".into();
        cfg.graphics.frame_generator = "dlss".into();
        for mode in ["off", "ngx"] {
            cfg.graphics.streamline = mode.into();
            check_v07(d.path(), &cfg, &nv)?;
        }
        // A blocked Skodar request stays in the resolver receipt without loading a DLL.
        cfg.graphics.frame_generator = "skodar".into();
        cfg.graphics.streamline = "auto".into();
        check_v07(d.path(), &cfg, &nv)?;
        assert!(matches!(
            frontier::effective_pipeline(d.path(), &cfg, &nv)
                .frame_gen
                .status,
            larp_settings_core::pipeline::FeatureStatus::Blocked { .. }
        ));
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn different_publisher() {
        let os = std::env::var_os("SystemRoot").unwrap();
        let dll = PathBuf::from(os).join("System32/kernel32.dll");
        verify(&dll, false).unwrap();
        assert!(signer(&dll).is_err())
    }
}
