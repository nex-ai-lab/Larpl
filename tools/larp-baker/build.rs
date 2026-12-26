fn main() {
    let dir = "vendor/libdeflate";
    println!("cargo:rerun-if-changed={dir}/lib");
    println!("cargo:rerun-if-changed=src/page.c");
    let mut build = cc::Build::new();
    build
        .flag_if_supported("-Wno-sign-compare")
        .flag_if_supported("-Wno-unused-parameter");
    build.include(dir).file("src/page.c");
    for src in [
        "deflate_compress",
        "gdeflate_compress",
        "gdeflate_decompress",
        "utils",
        "x86/cpu_features",
    ] {
        build.file(format!("{dir}/lib/{src}.c"));
    }
    build.compile("nv_gdeflate");
}
