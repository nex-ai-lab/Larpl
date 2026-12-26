use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use larp_shader::emit::{
    set_host_amd, set_host_max_wave, set_host_native_16bit, set_host_nvidia, set_host_nvidia_windows, translate,
};

fn corpus_dir() -> PathBuf {
    std::env::var_os("LARP_CORPUS_DXBC_DIR")
        .map_or_else(|| PathBuf::from("./fixtures/p0-flm3-diff/shader-db-backtest/corpus"), PathBuf::from)
}

const DXC: &str = "./fixtures/tools/dxc";

fn run(tool: &str, args: &[&str], dxil: &[u8], tag: &str) -> String {
    let tmp = std::env::temp_dir().join(format!("larp_quad_perm_{}_{tag}_{tool}.dxil", std::process::id()));
    std::fs::write(&tmp, dxil).unwrap();
    let out = Command::new(Path::new(DXC).join("bin").join(tool))
        .args(args)
        .arg(&tmp)
        .env("LD_LIBRARY_PATH", Path::new(DXC).join("lib"))
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&tmp);
    assert!(
        out.status.success(),
        "{tool} {tag}: {}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn tools_present() -> bool {
    let ready = corpus_dir().is_dir() && Path::new(DXC).join("bin").join("dxv").exists();
    if !ready {
        eprintln!("skipping corpus test: corpus or dxc missing");
    }
    ready
}

fn validated_text(hash: &str) -> String {
    set_host_nvidia(true);
    set_host_nvidia_windows(true);
    set_host_amd(false);
    set_host_max_wave(32);
    set_host_native_16bit(true);
    let bytes = std::fs::read(corpus_dir().join(format!("{hash}.dxbc"))).unwrap();
    let dxil = translate(&bytes).unwrap().dxil;
    run("dxv", &[], &dxil, hash);
    run("dxc", &["-dumpbin"], &dxil, hash)
}

#[derive(Debug, PartialEq, Eq)]
struct LaneSources {
    tables: usize,
    exchanges: Vec<u32>,
}

fn lane_sources(text: &str) -> LaneSources {
    let defs: HashMap<&str, &str> = text.lines().filter_map(|l| l.trim().split_once(" = ")).collect();
    let tables = defs
        .values()
        .filter(|rhs| ["177", "78", "27"].iter().any(|k| rhs.starts_with(&format!("lshr i32 {k}, %"))))
        .count();
    let mut exchanges: Vec<u32> = text
        .lines()
        .filter(|l| l.contains("@dx.op.waveReadLaneAt.i32(i32 117,"))
        .filter_map(|l| l.split(", i32 ").last()?.split(')').next())
        .filter_map(|index| defs.get(index.trim()))
        .filter_map(|rhs| rhs.strip_prefix("xor i32 %")?.split(", ").nth(1)?.parse().ok())
        .filter(|&k| k < 4)
        .collect();
    exchanges.sort_unstable();
    LaneSources { tables, exchanges }
}

#[test]
fn quad_permutations_read_across_by_exchange() {
    if !tools_present() {
        return;
    }
    let text = validated_text("5c6224a6bc3a4066");
    assert_eq!(lane_sources(&text), LaneSources { tables: 0, exchanges: vec![1, 2] });
}

#[test]
fn measured_regressors_keep_the_permutation_table() {
    if !tools_present() {
        return;
    }
    let text = validated_text("2da4beb386509b77");
    assert_eq!(lane_sources(&text), LaneSources { tables: 2, exchanges: vec![] });
}
