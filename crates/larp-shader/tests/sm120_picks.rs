use std::path::PathBuf;

use larp_shader::emit::{
    rules_for, set_host_blackwell, set_host_max_wave, set_host_native_16bit, set_host_nvidia, set_host_nvidia_windows,
    translate,
};

const PICKED: [(&str, &str); 4] = [
    ("6d7fe7745ab9c6d8", r#"{"sink_lca": "Off"}"#),
    ("a1bf269d5b19f025", r#"{"sink_lca": "Off"}"#),
    ("c4183d3cbee28e8e", r#"{"licm_mode": "Off", "sink_lca": "Off"}"#),
    ("f0c91b4d2578f5bf", r#"{"sink_lca": "Off"}"#),
];
const STOCK: [&str; 2] = ["136986812880cead", "a1b20bc47e3c9597"];
const ROWS: usize = PICKED.len() + STOCK.len();
const CHILD: &str = "LARP_SM120_PICKS_TEST_CHILD";
const TEST: &str = "picked_shaders_take_their_measured_form_on_blackwell_alone";

fn corpus_dir() -> PathBuf {
    std::env::var_os("LARP_CORPUS_DXBC_DIR").map_or_else(|| PathBuf::from("fixtures/dxbc"), PathBuf::from)
}

fn hashes() -> impl Iterator<Item = &'static str> {
    PICKED.iter().map(|&(hash, _)| hash).chain(STOCK)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn translated(blackwell: bool) -> Vec<String> {
    set_host_nvidia(true);
    set_host_nvidia_windows(true);
    set_host_max_wave(32);
    set_host_native_16bit(true);
    set_host_blackwell(blackwell);
    hashes()
        .map(|hash| {
            let container = std::fs::read(corpus_dir().join(format!("{hash}.dxbc"))).unwrap();
            let shader = translate(&container).unwrap();
            format!("{hash}:{}:{}", hex(&shader.dxil), hex(&rules_for(&container)))
        })
        .collect()
}

fn tuned_like_the_picks() -> PathBuf {
    let rows: Vec<String> = PICKED.iter().map(|(hash, vector)| format!(r#""{hash}": {vector}"#)).collect();
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("sm120_picks_as_tune_rows.json");
    let table = format!(r#"{{"schema": "larp.shader_tune_table.v1", "version": 1, "shaders": {{{}}}}}"#, rows.join(", "));
    std::fs::write(&path, table).unwrap();
    path
}

fn child(switches: &[(&str, &str)]) -> Vec<String> {
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", TEST, "--nocapture"])
        .env(CHILD, "1")
        .env_remove("LARP_SM120_PICKS")
        .env_remove("LARP_SHADER_SINK_LCA")
        .env_remove("LARP_SHADER_TUNE_JSON")
        .envs(switches.iter().copied());
    let out = cmd.output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let rows: Vec<String> = stdout.lines().filter_map(|l| l.strip_prefix("ROW ")).map(str::to_owned).collect();
    assert_eq!(rows.len(), 2 * ROWS, "{} rows", rows.len());
    rows
}

fn dxil(row: &str) -> &str {
    row.rsplit_once(':').unwrap().0
}

fn key(row: &str) -> &str {
    row.rsplit_once(':').unwrap().1
}

#[test]
fn picked_shaders_take_their_measured_form_on_blackwell_alone() {
    if hashes().any(|hash| !corpus_dir().join(format!("{hash}.dxbc")).is_file()) {
        eprintln!("skipping {TEST}: corpus missing");
        return;
    }
    if std::env::var_os(CHILD).is_some() {
        for row in translated(true).into_iter().chain(translated(false)) {
            println!("ROW {row}");
        }
        return;
    }
    let tune_rows = tuned_like_the_picks();
    let picked = child(&[]);
    let switched_off = child(&[("LARP_SM120_PICKS", "0")]);
    let tuned = child(&[("LARP_SM120_PICKS", "0"), ("LARP_SHADER_TUNE_JSON", tune_rows.to_str().unwrap())]);
    let never_sunk = child(&[("LARP_SHADER_SINK_LCA", "0")]);
    let (on_blackwell, elsewhere) = picked.split_at(ROWS);
    for i in 0..PICKED.len() {
        assert_ne!(dxil(&on_blackwell[i]), dxil(&switched_off[i]), "the pick changes the shader");
        assert_ne!(key(&on_blackwell[i]), key(&switched_off[i]), "the pick changes the key");
        assert_eq!(dxil(&on_blackwell[i]), dxil(&tuned[i]), "the picked shader is the one its tune row makes");
        assert_ne!(key(&on_blackwell[i]), key(&tuned[i]), "the pick is keyed apart from a tune row");
        assert_eq!(elsewhere[i], switched_off[ROWS + i], "off Blackwell the switch changes nothing");
    }
    for i in PICKED.len()..ROWS {
        assert_eq!(elsewhere[i], switched_off[ROWS + i], "off Blackwell the switch changes nothing");
        assert_eq!(on_blackwell[i], switched_off[i], "the switch leaves a shader off the table alone");
        assert_eq!(on_blackwell[i], tuned[i], "the tune rows leave a shader off the table alone");
        assert_ne!(dxil(&on_blackwell[i]), dxil(&never_sunk[i]), "a shader off the table is still sunk");
    }
}
