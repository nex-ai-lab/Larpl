use std::path::PathBuf;

fn main() {
    link_bitwuzla();
}

fn link_bitwuzla() {
    if std::env::var_os("CARGO_FEATURE_SMT_VERIFY").is_none()
        || std::env::var("CARGO_CFG_TARGET_FAMILY").as_deref() != Ok("unix")
    {
        return;
    }
    println!("cargo:rerun-if-env-changed=BITWUZLA_LIB_DIR");
    println!("cargo:rerun-if-env-changed=LARP_TOOLS");
    let lib_dir = std::env::var_os("BITWUZLA_LIB_DIR")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("LARP_TOOLS").map(|t| PathBuf::from(t).join("bitwuzla/lib")))
        .or_else(|| {
            std::env::var_os("HOME").map(|h| PathBuf::from(h).join("larp/tools/bitwuzla/lib"))
        })
        .expect("set BITWUZLA_LIB_DIR or LARP_TOOLS for --features smt-verify");
    assert!(
        lib_dir.join("libbitwuzla.a").exists(),
        "libbitwuzla.a not found in {} (set BITWUZLA_LIB_DIR)",
        lib_dir.display()
    );
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    for lib in [
        "bitwuzla",
        "bitwuzlals",
        "bitwuzlabv",
        "bitwuzlabb",
        "mpfr",
        "gmpxx",
        "gmp",
    ] {
        if lib_dir.join(format!("lib{lib}.a")).exists() {
            println!("cargo:rustc-link-lib=static:-bundle={lib}");
        }
    }
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-link-lib=dylib=c++");
    } else {
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
    println!("cargo:rustc-link-lib=dylib=m");
}
