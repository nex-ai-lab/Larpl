use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

const MANIFEST_XML: &str = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0" xmlns:asmv3="urn:schemas-microsoft-com:asm.v3">
  <assemblyIdentity version="0.8.1.0" processorArchitecture="amd64" name="LarpMoreBetter.LmbLauncher" type="win32"/>
  <description>LMB Launcher</description>
  <trustInfo xmlns="urn:schemas-microsoft-com:asm.v3">
    <security>
      <requestedPrivileges>
        <requestedExecutionLevel level="asInvoker" uiAccess="false"/>
      </requestedPrivileges>
    </security>
  </trustInfo>
  <asmv3:application>
    <asmv3:windowsSettings>
      <dpiAware xmlns="http://schemas.microsoft.com/SMI/2005/WindowsSettings">true/pm</dpiAware>
      <dpiAwareness xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">PerMonitorV2, PerMonitor</dpiAwareness>
    </asmv3:windowsSettings>
  </asmv3:application>
</assembly>
"#;

const RC_SOURCE: &str = r#"1 24 "lmb-launcher.manifest"
1 ICON "lmb-launcher.ico"

1 VERSIONINFO
FILEVERSION 0,8,1,0
PRODUCTVERSION 0,8,1,0
FILEFLAGSMASK 0x3f
FILEFLAGS 0x0
FILEOS 0x40004
FILETYPE 0x1
FILESUBTYPE 0x0
BEGIN
  BLOCK "StringFileInfo"
  BEGIN
    BLOCK "040904B0"
    BEGIN
      VALUE "CompanyName", "Larp More Better\0"
      VALUE "FileDescription", "LMB Launcher\0"
      VALUE "FileVersion", "0.8.1.0\0"
      VALUE "InternalName", "larp-launcher\0"
      VALUE "OriginalFilename", "larp-launcher.exe\0"
      VALUE "ProductName", "Larp More Better\0"
      VALUE "ProductVersion", "0.8.1\0"
    END
  END
  BLOCK "VarFileInfo"
  BEGIN
    VALUE "Translation", 0x0409, 1200
  END
END
"#;

/// Generate a valid 32x32 32-bit BGRA Windows `.ico` with LMB dusk gradient branding.
fn generate_ico() -> Vec<u8> {
    const W: u32 = 32;
    const H: u32 = 32;
    let mut dib = Vec::with_capacity(40 + (W * H * 4) as usize + (H * 4) as usize);
    // BITMAPINFOHEADER (40 bytes)
    dib.extend_from_slice(&40u32.to_le_bytes()); // biSize
    dib.extend_from_slice(&(W as i32).to_le_bytes()); // biWidth
    dib.extend_from_slice(&((H * 2) as i32).to_le_bytes()); // biHeight (XOR + AND)
    dib.extend_from_slice(&1u16.to_le_bytes()); // biPlanes
    dib.extend_from_slice(&32u16.to_le_bytes()); // biBitCount
    dib.extend_from_slice(&0u32.to_le_bytes()); // biCompression (BI_RGB)
    dib.extend_from_slice(&(W * H * 4).to_le_bytes()); // biSizeImage
    dib.extend_from_slice(&0i32.to_le_bytes());
    dib.extend_from_slice(&0i32.to_le_bytes());
    dib.extend_from_slice(&0u32.to_le_bytes());
    dib.extend_from_slice(&0u32.to_le_bytes());

    // Bottom-up 32x32 BGRA pixels with rounded corners and cyan-to-magenta dusk gradient
    for row in (0..H).rev() {
        let ny = row as f32 / (H - 1) as f32;
        for col in 0..W {
            let nx = col as f32 / (W - 1) as f32;
            let dx = (nx - 0.5).abs();
            let dy = (ny - 0.5).abs();
            let rx = (dx - 0.34).max(0.0);
            let ry = (dy - 0.34).max(0.0);
            let dist = (rx * rx + ry * ry).sqrt();
            let alpha = if dist <= 0.14 {
                255u8
            } else if dist < 0.17 {
                ((0.17 - dist) / 0.03 * 255.0) as u8
            } else {
                0u8
            };
            let t = (nx * 0.65 + ny * 0.35).clamp(0.0, 1.0);
            let mut r = (245.0 * (1.0 - t) + 56.0 * t) as u8;
            let mut g = (78.0 * (1.0 - t) + 216.0 * t) as u8;
            let mut b = (162.0 * (1.0 - t) + 245.0 * t) as u8;
            // Subtle dark inner badge border & play chevron
            let in_play = nx >= 0.36 && nx <= 0.72 && (ny - 0.5).abs() <= (0.72 - nx) * 0.62;
            if in_play && alpha == 255 {
                r = 16;
                g = 14;
                b = 32;
            }
            dib.extend_from_slice(&[b, g, r, alpha]);
        }
    }
    // 1-bpp AND mask (32 bits = 4 bytes per row, 0 = use alpha channel)
    dib.extend(std::iter::repeat_n(0u8, (H * 4) as usize));

    let image_size = dib.len() as u32;
    let mut ico = Vec::with_capacity(6 + 16 + dib.len());
    // ICONDIR
    ico.extend_from_slice(&0u16.to_le_bytes()); // reserved
    ico.extend_from_slice(&1u16.to_le_bytes()); // type = 1 (icon)
    ico.extend_from_slice(&1u16.to_le_bytes()); // count = 1
    // ICONDIRENTRY
    ico.push(W as u8);
    ico.push(H as u8);
    ico.push(0); // colors
    ico.push(0); // reserved
    ico.extend_from_slice(&1u16.to_le_bytes()); // planes
    ico.extend_from_slice(&32u16.to_le_bytes()); // bpp
    ico.extend_from_slice(&image_size.to_le_bytes());
    ico.extend_from_slice(&(6u32 + 16u32).to_le_bytes()); // offset
    ico.extend_from_slice(&dib);
    ico
}

fn compile_rc(out_dir: &Path, rc_path: &Path, res_path: &Path) -> Option<PathBuf> {
    // Try llvm-rc (Linux cross-compile via xwin) or rc.exe (native Windows MSVC)
    for (tool, args) in [
        (
            "llvm-rc",
            vec![
                "/FO".to_string(),
                res_path.to_string_lossy().into_owned(),
                rc_path.to_string_lossy().into_owned(),
            ],
        ),
        (
            "rc.exe",
            vec![
                "/nologo".to_string(),
                "/fo".to_string(),
                res_path.to_string_lossy().into_owned(),
                rc_path.to_string_lossy().into_owned(),
            ],
        ),
    ] {
        let ok = Command::new(tool)
            .current_dir(out_dir)
            .args(&args)
            .status()
            .is_ok_and(|s| s.success());
        if ok && res_path.is_file() {
            return Some(res_path.to_path_buf());
        }
    }
    None
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // Nothing in the parked supervisor may eagerly import the GUI graphics stack.
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg=delayimp.lib");
        for name in ["dxgi", "d3d12", "xinput1_4"] {
            println!("cargo:rustc-link-arg=/DELAYLOAD:{name}.dll");
        }
        if let Ok(out_dir) = env::var("OUT_DIR").map(PathBuf::from) {
            let manifest_path = out_dir.join("lmb-launcher.manifest");
            let ico_path = out_dir.join("lmb-launcher.ico");
            let rc_path = out_dir.join("lmb-launcher.rc");
            let res_path = out_dir.join("lmb-launcher.res");
            let _ = fs::write(&manifest_path, MANIFEST_XML);
            let _ = fs::write(&ico_path, generate_ico());
            let _ = fs::write(&rc_path, RC_SOURCE);
            if let Some(res) = compile_rc(&out_dir, &rc_path, &res_path) {
                println!("cargo:rustc-link-arg={}", res.display());
            }
        }
    }
}
