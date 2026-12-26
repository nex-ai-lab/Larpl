//! Effective runtime truth builder for `state/runtime_truth.json`.
//!
//! Collects:
//! - Every `perf_flags.rs` switch with effective value + source (`default` | `env` | `lmb_toml`)
//! - Requested vs effective clamped F10/engine settings
//! - Live `dlss` / `dlssfg` / `skodar` / `slfg` / `xefg` / `reflex` status & counters
//! - `shader_replace` BLAKE3 identity + `loaded[]` / `refused[]` / `skipped[]` / `excluded_nvidia[]`
//! - Scrubbed loaded DLL/mod inventory (`name`, canonical bucket `<INSTALL>|<MODS>|<SYS32>|<DRIVER>|<EXTERNAL>`,
//!   `file_version`, `size`, `sha256`, `winmm_proxy` flag)
//! - NVIDIA driver version + `nv_heap` MB + HAGS / TDR registry keys

use std::collections::HashSet;
use std::fmt::Write;
use std::path::Path;

use larp_ingame_ui::settings::SettingId;

use crate::burst_diff::json_escape;

/// Host/app-supplied metadata registered at startup by `apps/larp`.
#[derive(Clone, Debug, Default)]
pub struct HostRuntimeMeta {
    pub winmm_proxy: bool,
    pub mfg_loaded: bool,
    pub gpu_name: Option<String>,
    pub driver_version: Option<String>,
    pub driver_outdated: bool,
    pub nv_heap_mb: Option<u32>,
}

/// One loaded process module with canonical scrubbed location tag (never raw user paths).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LoadedModule {
    pub(crate) name: String,
    pub(crate) bucket: &'static str,
    pub(crate) location: String,
    pub(crate) file_version: Option<String>,
    pub(crate) size: u64,
    pub(crate) sha256: Option<String>,
}

/// Classifies a raw module path into canonical privacy-safe buckets BEFORE serialization:
/// `<INSTALL>\...`, `<MODS>\...`, `<SYS32>\...`, `<DRIVER>\...`, or `<EXTERNAL>\<filename>`.
pub(crate) fn canonicalize_module_path(path: &Path, install_root: &Path) -> (&'static str, String) {
    let raw = path.to_string_lossy();
    let lower = raw.to_ascii_lowercase().replace('/', "\\");
    let root_norm = install_root
        .to_string_lossy()
        .to_ascii_lowercase()
        .replace('/', "\\");
    let root_trim = root_norm.trim_end_matches('\\');
    let fname = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "unknown.dll".to_owned());

    if !root_trim.is_empty() && lower.starts_with(root_trim) {
        let rest = raw[root_trim.len()..].trim_start_matches(['\\', '/']);
        let rest_lower = rest.to_ascii_lowercase();
        if rest_lower.starts_with("mods\\") || rest_lower.starts_with("mods/") || rest_lower.starts_with("bin\\mods\\") {
            return ("<MODS>", format!("<MODS>\\{}", rest.replace('/', "\\")));
        }
        return ("<INSTALL>", format!("<INSTALL>\\{}", rest.replace('/', "\\")));
    }
    if lower.contains("\\windows\\system32\\driverstore\\") || lower.contains("\\driverstore\\filerepository\\") {
        return ("<DRIVER>", format!("<DRIVER>\\{fname}"));
    }
    if lower.contains("\\windows\\system32\\") || lower.contains("\\windows\\syswow64\\") || lower.contains("\\windows\\winsxs\\") {
        return ("<SYS32>", format!("<SYS32>\\{fname}"));
    }
    ("<EXTERNAL>", format!("<EXTERNAL>\\{fname}"))
}

/// Enumerates loaded process modules on Windows via `EnumProcessModules` + `GetModuleFileNameExW`,
/// computing PE file version (`dlssfg::file_version`) and SHA-256 for non-system DLLs.
#[cfg(windows)]
pub(crate) fn enumerate_loaded_modules(install_root: &Path) -> Vec<LoadedModule> {
    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::ProcessStatus::{EnumProcessModules, GetModuleFileNameExW};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let mut handles: Vec<HMODULE> = vec![std::ptr::null_mut(); 512];
    let mut needed = 0u32;
    let process = unsafe { GetCurrentProcess() };
    let ok = unsafe {
        EnumProcessModules(
            process,
            handles.as_mut_ptr(),
            (handles.len() * std::mem::size_of::<HMODULE>()) as u32,
            &mut needed,
        )
    };
    if ok == 0 {
        return Vec::new();
    }
    let count = ((needed as usize) / std::mem::size_of::<HMODULE>()).min(handles.len());
    let mut out = Vec::with_capacity(count);
    let mut buf = vec![0u16; 1024];

    for &hmod in &handles[..count] {
        if hmod.is_null() {
            continue;
        }
        let len = unsafe { GetModuleFileNameExW(process, hmod, buf.as_mut_ptr(), buf.len() as u32) } as usize;
        if len == 0 || len >= buf.len() {
            continue;
        }
        let path_str = String::from_utf16_lossy(&buf[..len]);
        let path = Path::new(&path_str);
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let (bucket, location) = canonicalize_module_path(path, install_root);
        let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        // Hash and parse PE version for non-system DLLs (and Streamline/NV/DLSS/proxy DLLs up to 64 MiB).
        let is_interesting = bucket != "<SYS32>"
            || name.to_ascii_lowercase().contains("winmm")
            || name.to_ascii_lowercase().contains("nvngx")
            || name.to_ascii_lowercase().contains("sl.");
        let (file_version, sha256) = if is_interesting && size > 0 && size <= (64 << 20) {
            match std::fs::read(path) {
                Ok(bytes) => {
                    let ver = crate::dlssfg::file_version(&bytes)
                        .map(|[a, b, c, d]| format!("{a}.{b}.{c}.{d}"));
                    let hash = sha256_hex(&bytes);
                    (ver, Some(hash))
                }
                Err(_) => (None, None),
            }
        } else {
            (None, None)
        };
        out.push(LoadedModule {
            name,
            bucket,
            location,
            file_version,
            size,
            sha256,
        });
    }
    out.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()));
    out
}

#[cfg(not(windows))]
pub(crate) fn enumerate_loaded_modules(_install_root: &Path) -> Vec<LoadedModule> {
    Vec::new()
}

/// Pure-Rust FIPS 180-4 SHA-256 hex digest (zero external crates).
pub(crate) fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = String::with_capacity(64);
    for word in h {
        let _ = write!(out, "{word:08x}");
    }
    out
}

/// Builds the full `state/runtime_truth.json` payload (caller applies `Scrub::text()`).
pub(crate) fn build_json(
    install_root: &Path,
    lmb_vars: &HashSet<String>,
    host_meta: &HostRuntimeMeta,
    modules_override: Option<&[LoadedModule]>,
) -> String {
    let mut out = String::with_capacity(16 * 1024);
    let _ = writeln!(out, "{{");

    // 1. Perf flags with provenance (default | env | lmb_toml)
    let flags = crate::perf_flags::snapshot();
    let _ = writeln!(out, "  \"perf_flags\": [");
    for (i, f) in flags.iter().enumerate() {
        let source = if lmb_vars.contains(f.name) {
            "lmb_toml"
        } else if std::env::var_os(f.name).is_some() {
            "env"
        } else {
            "default"
        };
        let comma = if i + 1 < flags.len() { "," } else { "" };
        let _ = writeln!(
            out,
            "    {{\"name\": \"{}\", \"label\": \"{}\", \"value\": {}, \"default_on\": {}, \"source\": \"{source}\"}}{comma}",
            f.name, json_escape(f.label), f.value, f.default_on
        );
    }
    let _ = writeln!(out, "  ],");

    // 2. Requested vs effective F10/engine settings
    let _ = writeln!(out, "  \"settings\": {{");
    if let Some((snap, _display, _stats)) = crate::overlay::ingame::bundle_view() {
        let _ = writeln!(out, "    \"overlay_active\": true,");
        let _ = writeln!(out, "    \"items\": {{");
        for (i, id) in SettingId::ALL.iter().enumerate() {
            let comma = if i + 1 < SettingId::ALL.len() { "," } else { "" };
            let _ = writeln!(
                out,
                "      \"{}\": \"{}\"{comma}",
                json_escape(id.spec().label),
                json_escape(if *id == SettingId::Upscaler {
                    crate::dlss::active_upscaler_label()
                } else {
                    snap.label(*id)
                })
            );
        }
        let _ = writeln!(out, "    }}");
    } else {
        let _ = writeln!(out, "    \"overlay_active\": false,");
        let _ = writeln!(out, "    \"items\": {{}}");
    }
    let _ = writeln!(out, "  }},");

    // 3. Live upscaler / FG / Reflex status & counters
    let sl_counts = crate::slfg::driving_counts();
    let dlssfg_running = crate::dlssfg::running().map(|g| g.name());
    let xefg_status = crate::xefg::status();
    let _ = writeln!(out, "  \"upscaler_and_fg\": {{");
    let _ = writeln!(out, "    \"dlss\": {{\"wanted\": {}, \"live\": {}, \"effective_upscaler\": {}, \"requested_upscaler\": {}, \"rr_active\": {}, \"status\": \"{}\"}},",
        crate::dlss::wanted(),
        crate::dlss::live(),
        crate::dlss::upscaler_mode(),
        crate::dlss::requested_upscaler(),
        crate::dlss::rr_active(),
        json_escape(&crate::dlss::status()),
    );
    let _ = writeln!(out, "    \"dlssfg\": {{\"running\": {}, \"generated_each\": {}, \"skodar_asked\": {}, \"status\": \"{}\", \"counters\": {}}},",
        dlssfg_running.map_or_else(|| "null".to_owned(), |n| format!("\"{n}\"")),
        crate::dlssfg::generated_each(),
        false,
        json_escape(&crate::dlssfg::status()),
        crate::dlssfg::counters_json(),
    );
    let _ = writeln!(out, "    \"slfg\": {{\"live\": {}, \"ready\": {}, \"is_on\": {}, \"shown_per_frame\": {}, \"status\": {}, \"driving_counts\": [{}, {}, {}, {}, {}]}},",
        crate::slfg::live(),
        crate::slfg::ready(),
        crate::slfg::is_on(),
        crate::slfg::shown_per_frame(),
        crate::slfg::status().map_or_else(|| "null".to_owned(), |s| format!("\"{}\"", json_escape(&s))),
        sl_counts[0], sl_counts[1], sl_counts[2], sl_counts[3], sl_counts[4],
    );
    let _ = writeln!(out, "    \"xefg\": {{\"on\": {}, \"presents\": {}, \"shown_each\": {}, \"status\": {}}},",
        crate::xefg::on(),
        crate::xefg::presents(),
        crate::xefg::shown_each(),
        xefg_status.map_or_else(|| "null".to_owned(), |(s, c)| format!("{{\"label\": \"{}\", \"count\": {c}}}", json_escape(&s))),
    );
    let _ = writeln!(out, "    \"reflex\": {{\"status\": \"{}\", \"frame_warp_wanted\": {}}}",
        json_escape(&crate::reflex::status()),
        crate::framewarp::wanted(),
    );
    let _ = writeln!(out, "  }},");

    // 4. shader_replace manifest
    let sr = crate::shader_replace::snapshot();
    let _ = writeln!(out, "  \"shader_replace\": {{");
    let _ = writeln!(out, "    \"switched_off\": {},", sr.switched_off);
    let _ = writeln!(out, "    \"dir_exists\": {},", sr.dir_exists);
    let _ = writeln!(out, "    \"identity_blake3\": \"{}\",", sr.identity_hex);
    let _ = writeln!(out, "    \"counts\": {{\"loaded\": {}, \"replaced\": {}, \"refused\": {}, \"untranslated\": {}, \"without_translation\": {}, \"skipped\": {}, \"excluded_nvidia\": {}}},",
        sr.loaded.len(), sr.replaced_count, sr.refused_count, sr.untranslated_count, sr.without_translation_count, sr.skipped.len(), sr.excluded_nvidia.len()
    );
    write_json_str_list(&mut out, "    \"loaded\"", &sr.loaded, ",");
    write_json_str_list(&mut out, "    \"refused\"", &sr.refused, ",");
    write_json_str_list(&mut out, "    \"skipped\"", &sr.skipped, ",");
    write_json_str_list(&mut out, "    \"excluded_nvidia\"", &sr.excluded_nvidia, ",");
    write_json_str_list(&mut out, "    \"native_bound\"", &sr.native_bound, ",");
    write_json_str_list(&mut out, "    \"native_fallback\"", &sr.native_fallback, "");
    let _ = writeln!(out, "  }},");

    // 5. GPU driver, nv_heap, HAGS, TDR
    let hw_sch_mode = crate::tdr::dword("HwSchMode");
    let tdr_delay = crate::tdr::dword("TdrDelay");
    let tdr_level = crate::tdr::dword("TdrLevel");
    let _ = writeln!(out, "  \"driver_and_system\": {{");
    let _ = writeln!(out, "    \"gpu_name\": {},",
        host_meta.gpu_name.as_deref().map_or_else(|| "null".to_owned(), |s| format!("\"{}\"", json_escape(s)))
    );
    let _ = writeln!(out, "    \"nvidia_driver\": {},",
        host_meta.driver_version.as_deref().map_or_else(|| "null".to_owned(), |s| format!("\"{}\"", json_escape(s)))
    );
    let _ = writeln!(out, "    \"nvidia_driver_outdated\": {},", host_meta.driver_outdated);
    let _ = writeln!(out, "    \"nv_heap_mb\": {},",
        host_meta.nv_heap_mb.map_or_else(|| "null".to_owned(), |v| v.to_string())
    );
    let _ = writeln!(out, "    \"hw_sch_mode\": {},", opt_u32_json(hw_sch_mode));
    let _ = writeln!(out, "    \"tdr_delay\": {},", opt_u32_json(tdr_delay));
    let _ = writeln!(out, "    \"tdr_level\": {},", opt_u32_json(tdr_level));
    let _ = writeln!(out, "    \"winmm_proxy\": {},", host_meta.winmm_proxy);
    let _ = writeln!(out, "    \"mfg_loaded\": {}", host_meta.mfg_loaded);
    let _ = writeln!(out, "  }},");

    // 6. Loaded DLL / mod inventory (canonical bucketed paths only!)
    let owned_modules;
    let modules = match modules_override {
        Some(m) => m,
        None => {
            owned_modules = enumerate_loaded_modules(install_root);
            &owned_modules
        }
    };
    let _ = writeln!(out, "  \"loaded_modules\": [");
    for (i, m) in modules.iter().enumerate() {
        let comma = if i + 1 < modules.len() { "," } else { "" };
        let ver = m
            .file_version
            .as_deref()
            .map_or_else(|| "null".to_owned(), |v| format!("\"{}\"", json_escape(v)));
        let sha = m
            .sha256
            .as_deref()
            .map_or_else(|| "null".to_owned(), |v| format!("\"{v}\""));
        let _ = writeln!(
            out,
            "    {{\"name\": \"{}\", \"bucket\": \"{}\", \"location\": \"{}\", \"file_version\": {ver}, \"size\": {}, \"sha256\": {sha}}}{comma}",
            json_escape(&m.name),
            m.bucket,
            json_escape(&m.location),
            m.size,
        );
    }
    let _ = writeln!(out, "  ]");
    let _ = writeln!(out, "}}");
    out
}

fn opt_u32_json(v: Option<u32>) -> String {
    v.map_or_else(|| "null".to_owned(), |x| x.to_string())
}

fn write_json_str_list(out: &mut String, key: &str, items: &[String], trailing: &str) {
    let _ = write!(out, "{key}: [");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "\"{}\"", json_escape(item));
    }
    let _ = writeln!(out, "]{trailing}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_standard_fips_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn module_paths_are_bucketed_and_never_leak_user_dirs() {
        let root = Path::new(r"C:\Users\Player\Games\Title");
        assert_eq!(
            canonicalize_module_path(Path::new(r"C:\Users\Player\Games\Title\bin\larp.exe"), root),
            ("<INSTALL>", r"<INSTALL>\bin\larp.exe".to_owned())
        );
        assert_eq!(
            canonicalize_module_path(Path::new(r"C:\Users\Player\Games\Title\mods\winmm.dll"), root),
            ("<MODS>", r"<MODS>\mods\winmm.dll".to_owned())
        );
        assert_eq!(
            canonicalize_module_path(Path::new(r"C:\Windows\System32\d3d12.dll"), root),
            ("<SYS32>", r"<SYS32>\d3d12.dll".to_owned())
        );
        assert_eq!(
            canonicalize_module_path(Path::new(r"C:\Users\Quintessa\SecretTools\hook.dll"), root),
            ("<EXTERNAL>", r"<EXTERNAL>\hook.dll".to_owned())
        );
    }

    #[test]
    fn runtime_truth_json_emits_perf_flags_sources_and_modules() {
        let mut lmb = HashSet::new();
        lmb.insert("LARP_WDDM_BATCH".to_owned());
        let meta = HostRuntimeMeta {
            winmm_proxy: true,
            mfg_loaded: false,
            gpu_name: Some("NVIDIA GeForce RTX 5090".into()),
            driver_version: Some("621.01".into()),
            driver_outdated: false,
            nv_heap_mb: Some(1024),
        };
        let mods = vec![LoadedModule {
            name: "winmm.dll".into(),
            bucket: "<MODS>",
            location: r"<MODS>\mods\winmm.dll".into(),
            file_version: Some("1.0.0.0".into()),
            size: 12345,
            sha256: Some(sha256_hex(b"proxy")),
        }];
        let json = build_json(Path::new(r"C:\Games\Larp"), &lmb, &meta, Some(&mods));
        assert!(json.contains("\"LARP_WDDM_BATCH\""));
        assert!(json.contains("\"source\": \"lmb_toml\""));
        assert!(json.contains("\"winmm_proxy\": true"));
        assert!(json.contains("\"nv_heap_mb\": 1024"));
        assert!(json.contains("\"shader_replace\""));
        assert!(json.contains("\"loaded_modules\""));
        assert!(json.contains(r"<MODS>\\mods\\winmm.dll"));
    }
}
