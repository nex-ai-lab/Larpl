use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;

use larp_shader::emit;

const DECAL_RESOLVE_VECTORIZED: &str = "c4183d3cbee28e8e";
const V063_DIGEST_PREFIX: &str = "d773f49f";

fn on_an_nvidia_windows_wave32_host() {
    emit::set_host_max_wave(32);
    emit::set_host_native_16bit(true);
    emit::sites::set_host_rt(true, false, false);
    emit::set_host_nvidia(true);
    emit::set_host_blackwell(false);
    emit::set_host_nvidia_windows(true);
    emit::set_host_amd(false);
    emit::set_view_heap_limit(999_999);
    emit::set_view_title_limit(1_000_000 - (2 + (1 << 17) + (1 << 18)));
}

fn translated(hash: &str) -> Vec<u8> {
    let dir = PathBuf::from(std::env::var_os("LARP_TEST_LDS_RACE_DIR").expect("LARP_TEST_LDS_RACE_DIR"));
    let bytes = std::fs::read(dir.join(format!("{hash}.dxbc"))).expect("read container");
    std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(move || {
            on_an_nvidia_windows_wave32_host();
            emit::translate(&bytes).expect("translate").dxil
        })
        .expect("spawn")
        .join()
        .expect("join")
}

fn run(tool: &str, dxil: &[u8], tag: &str) -> String {
    let path = std::env::temp_dir().join(format!("larp-decal-rcp-{tag}-{}.dxil", std::process::id()));
    std::fs::write(&path, dxil).expect("write emitted DXIL");
    let args: &[&str] = if tool == "dxc" { &["-dumpbin"] } else { &[] };
    let result = Command::new(tool).args(args).arg(&path).output();
    std::fs::remove_file(&path).expect("remove emitted DXIL");
    let output = result.unwrap_or_else(|e| panic!("run {tool} from PATH: {e}"));
    assert!(
        output.status.success(),
        "{tool}: {}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("utf-8 output")
}

fn definitions(text: &str) -> HashMap<&str, &str> {
    text.lines()
        .filter_map(|l| l.trim_start().split_once(" = "))
        .filter(|(name, _)| name.starts_with('%'))
        .map(|(name, rest)| (name, rest.split(" ; ").next().unwrap_or(rest).trim_end()))
        .collect()
}

fn reciprocals<'a>(defs: &HashMap<&'a str, &'a str>) -> Vec<(&'a str, &'a str)> {
    let mut out: Vec<(&str, &str)> = defs
        .iter()
        .filter_map(|(name, rest)| {
            let args = rest.strip_prefix("fdiv ")?;
            let denom = args.strip_prefix("arcp ").unwrap_or(args).strip_prefix("float 1.000000e+00, ")?;
            Some((*name, denom))
        })
        .collect();
    out.sort_unstable();
    out
}

fn guarded(defs: &HashMap<&str, &str>, quotient: &str, denom: &str) -> bool {
    let finite_of_denom = format!("call i1 @dx.op.isSpecialFloat.f32(i32 10, float {denom})");
    let nonzero_denom = format!("fcmp one float {denom}, 0.000000e+00");
    let keyed_on_denom = |cond: &str| {
        defs.get(cond).and_then(|c| c.strip_prefix("and i1 ")).is_some_and(|ops| {
            let ops: Vec<&str> = ops.split(", ").collect();
            ops.iter().any(|o| defs.get(o).is_some_and(|d| *d == finite_of_denom))
                && ops.iter().any(|o| defs.get(o).is_some_and(|d| *d == nonzero_denom))
        })
    };
    defs.values().any(|rest| {
        rest.strip_prefix("select i1 ").is_some_and(|args| {
            let parts: Vec<&str> = args.split(", ").collect();
            matches!(parts[..], [cond, picked, "float 0.000000e+00"]
                if picked == format!("float {quotient}") && keyed_on_denom(cond))
        })
    })
}

#[test]
#[ignore = "needs LARP_TEST_LDS_RACE_DIR with the title container and dxc/dxv on PATH"]
fn decal_resolve_vectorized_guards_only_the_three_nan_risk_reciprocals() {
    let dxil = translated(DECAL_RESOLVE_VECTORIZED);
    run("dxv", &dxil, "dxv");
    let listing = run("dxc", &dxil, "dump");
    let defs = definitions(&listing);
    let all = reciprocals(&defs);
    let safe: Vec<&str> = all.iter().filter(|(q, d)| guarded(&defs, q, d)).map(|(q, _)| *q).collect();
    assert_eq!(all.len(), 15, "v_rcp_f32 sites in the decal resolve: {all:?}");
    assert_eq!(safe.len(), 3, "guarded reciprocals: {safe:?}");
    assert_eq!(all.len() - safe.len(), 12, "the decal mask ramps must stay raw IEEE 1/x");
}

#[test]
fn translator_digest_moved_off_v063() {
    let hex: String = larp_shader::TRANSLATOR_DIGEST.iter().map(|b| format!("{b:02x}")).collect();
    assert!(!hex.starts_with(V063_DIGEST_PREFIX), "digest {hex} still matches v0.6.3");
}
