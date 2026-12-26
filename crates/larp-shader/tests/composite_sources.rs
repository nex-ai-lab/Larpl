use larp_shader::emit::hdr_join::{BLITS, PROGRAMS};
use std::path::Path;

fn composite_variants() -> Vec<String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../larp-gpu/src/tonemap.rs");
    let text = std::fs::read_to_string(path).unwrap();
    let list = text
        .split("COMPOSITE_VARIANTS: &[&str] = &[")
        .nth(1)
        .expect("the composite list");
    let list = list.split("];").next().unwrap();
    let hashes: Vec<String> = list
        .split('"')
        .skip(1)
        .step_by(2)
        .map(str::to_owned)
        .collect();
    assert!(!hashes.is_empty(), "no composite variants listed");
    for hash in &hashes {
        assert!(
            hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()),
            "{hash}"
        );
    }
    hashes
}

fn includes(source: &str) -> Vec<&str> {
    source
        .lines()
        .filter_map(|line| line.trim().strip_prefix("#include \""))
        .filter_map(|rest| rest.split_once('"').map(|(name, _)| name))
        .collect()
}

fn check_includes(path: &Path, checked: &mut std::collections::HashSet<std::path::PathBuf>) {
    let path = path
        .canonicalize()
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    if checked.insert(path.clone()) {
        let source = std::fs::read_to_string(&path).unwrap();
        for name in includes(&source) {
            check_includes(&path.parent().unwrap().join(name), checked);
        }
    }
}

#[test]
fn runtime_hdr_covers_the_composites_and_output_blits() {
    let mut expected: Vec<_> = composite_variants()
        .iter()
        .map(|hash| u64::from_str_radix(hash, 16).unwrap())
        .collect();
    expected.sort_unstable();
    let mut actual = PROGRAMS.to_vec();
    actual.sort_unstable();
    assert_eq!(actual.len(), 12);
    assert_eq!(actual, expected);
    assert_eq!(BLITS, &[0x76cf21306691cd0c, 0x6c948c6e56430fb7]);

    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/hdr");
    check_includes(&dir.join("join_probe.hlsl"), &mut Default::default());
    let body = include_str!("../src/emit/join/hdr_join.ll");
    assert!(body.lines().next().unwrap().contains("-HV 2021 -O3 -Gis"));
    assert!(!body.contains(" fast "));
}
