//! Test title for tools/play-fixture.sh. Never included in the launcher.
fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert_eq!(args[0], "run");
    assert_eq!(args[2], "--execute");
    assert_eq!(std::env::var("LARP_FRAME_RATE").unwrap(), "144");
    assert_eq!(std::env::var("LARP_TEST_KEEP").unwrap(), "x=y");
    assert!(std::env::var_os("LARP_TEST_REMOVE").is_none());
    assert!(std::env::var_os("LARP_UNKNOWN_PARENT").is_none());
    let cwd = std::env::current_dir().unwrap();
    assert!(!cwd.to_string_lossy().starts_with(r"\\?\"));
    assert_eq!(std::env::var("LARP_SHADER_REPLACE").unwrap(), "off");
    let bias = std::env::var("LARP_TEXTURE_BIAS").unwrap();
    assert!(!cwd.join("bin/shader-replace").exists());
    let mut paths = format!("cwd={}\nbias={bias}\n", cwd.display());
    if let Ok(cores) = std::env::var("LARP_CORES") {
        paths.push_str(&format!("cores={cores}\n"));
    }
    for (key, relative) in [("LARP_DATA_DIR", "data"), ("LARP_CACHE_DIR", "cache")] {
        let value = std::env::var(key).unwrap();
        assert!(!value.starts_with(r"\\?\"), "{key}");
        assert_eq!(std::path::Path::new(&value), cwd.join(relative), "{key}");
        paths.push_str(&format!("{key}={value}\n"));
    }
    std::fs::write("logs/child-started", paths).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(5000));
    std::process::exit(37)
}
