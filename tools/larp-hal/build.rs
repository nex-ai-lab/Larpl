use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(nvi_extra)");
    println!("cargo:rustc-check-cfg=cfg(nvi_boot_cells)");
    println!("cargo:rerun-if-env-changed=NVI_EXTRA_PLAN");
    if let Some(path) = env::var_os("NVI_EXTRA_PLAN") {
        generate(path.into());
    }
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let has_detours = env::var_os("CARGO_FEATURE_DETOURS").is_some();
    let has_full_sga = env::var_os("CARGO_FEATURE_FULL_SGA157").is_some();

    let def_rel = if has_full_sga {
        "def/native_vi_hal_full.def"
    } else if has_detours {
        "def/native_vi_hal_legacy_detours.def"
    } else {
        "def/native_vi_hal_base.def"
    };
    let def_path = manifest_dir.join(def_rel);
    println!("cargo:rerun-if-changed={}", def_path.display());
    println!("cargo:rerun-if-changed=def/native_vi_hal_base.def");
    println!("cargo:rerun-if-changed=def/native_vi_hal_full.def");
    println!("cargo:rerun-if-changed=def/native_vi_hal_legacy_detours.def");

    if target_os == "windows" && target_env == "msvc" {
        println!("cargo:rustc-cdylib-link-arg=/DEF:{}", def_path.display());
        println!("cargo:rustc-link-arg=/ignore:4099");
        println!("cargo:rustc-cdylib-link-arg=/Brepro");
    }
}

// A single input ties generated export order and continuation RVAs to the PE.
// No input means no extra exports, including the extension control functions.
fn generate(path: PathBuf) {
    use std::{collections::BTreeSet, fmt::Write, fs};
    assert_eq!(env::var("CARGO_CFG_TARGET_ARCH").unwrap(), "x86_64");
    println!("cargo:rerun-if-changed={}", path.display());
    let plan: serde_json::Value =
        serde_json::from_slice(&fs::read(path).expect("read NVI_EXTRA_PLAN")).expect("parse plan");
    let rows = plan["extra_detours"]
        .as_array()
        .expect("missing extra_detours");
    assert!(!rows.is_empty());
    if rows.iter().any(|row| row["kind"] == "short_entry") {
        assert_eq!(
            rows.iter()
                .filter(|r| r["hal_export_name"]
                    .as_str()
                    .unwrap()
                    .starts_with("cut10c_"))
                .count(),
            93
        );
        assert_eq!(
            plan["input_sha256"],
            "e95020b2fa4a721db3df59fdecf75621730ac559d8835252f6c3b658d5a08993"
        );
        println!("cargo:rustc-cfg=nvi_boot_cells");
    }
    let mut seen = BTreeSet::new();
    let mut names = BTreeSet::new();
    let mut slots = Vec::new();
    let mut generated = String::new();
    for (i, row) in rows.iter().enumerate() {
        let rva = u32::try_from(row["rva"].as_u64().unwrap()).unwrap();
        let name = row["hal_export_name"].as_str().unwrap();
        assert_eq!(row["abi"], "win64");
        assert!(rva != 0 && seen.insert(rva) && names.insert(name));
        assert!(
            name.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
                && name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
                && !name.starts_with("nvi_hal_")
                && !name.starts_with("nvi_sga_")
                && !name.starts_with("nvi_bvh_")
                && name != "nvi_clwb_publish"
                && name != "nvi_on_clwb_range"
        );
        let continuation = u32::try_from(
            plan["extra_continuations"][rva.to_string()]
                .as_u64()
                .unwrap_or(0),
        )
        .unwrap();
        assert_eq!(row["needs_continuation"], continuation != 0);
        slots.push((rva, continuation));
        writeln!(generated, "trampoline!(extra_{i},{name:?},{i});").unwrap();
    }
    writeln!(
        generated,
        "const KEYS:[(u32,u32);{}]={slots:?};",
        slots.len()
    )
    .unwrap();
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    fs::write(out.join("extra.rs"), generated).unwrap();
    println!("cargo:rustc-cfg=nvi_extra");
}
