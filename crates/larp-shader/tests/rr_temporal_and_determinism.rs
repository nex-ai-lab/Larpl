//! Stage 2 regression tests for:
//! 1. `1aa247ed3653b616` deterministic wave32 NVIDIA translation (`20x` repeats -> identical BLAKE3 + bytes).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use larp_shader::emit::{HostShader, RrRtBlend};

fn corpus_dir() -> PathBuf {
    std::env::var_os("LARP_CORPUS_DXBC_DIR").map_or_else(|| PathBuf::from("fixtures/dxbc"), PathBuf::from)
}
const DET_HASH: &str = "1aa247ed3653b616";
const RESOLVE_OPAQUE: &str = "71883e40620a567a";
const RESOLVE_ALPHA: &str = "34992f2b65a789a5";
const SPATIAL_STD: &str = "63381c3250b287fa";
const SPATIAL_FULL: &str = "ff6fdf23ce0b9048";
const TARGETS: [&str; 4] = [RESOLVE_OPAQUE, RESOLVE_ALPHA, SPATIAL_STD, SPATIAL_FULL];
const VARIANTS: [(&str, RrRtBlend); 4] = [
    ("off", RrRtBlend::Off),
    ("strip0", RrRtBlend::Strip(0.0)),
    ("strip05", RrRtBlend::Strip(0.5)),
    ("raw", RrRtBlend::Raw),
];
const HOSTS: [&str; 2] = ["w32", "w64"];
const ENV_ARMS: [Option<&str>; 5] = [None, Some("off"), Some("0"), Some("0.5"), Some("raw")];

fn set_w32nv_host() {
    larp_shader::emit::set_host_native_16bit(true);
    larp_shader::emit::set_host_nvidia_windows(true);
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_host_nvidia(true);
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(1_000_000 - (2 + (1 << 17) + (1 << 18)));
}

#[test]
fn shader_1aa247ed3653b616_is_deterministic_20x_on_wave32_nvidia() {
    let path = corpus_dir().join(format!("{DET_HASH}.dxbc"));
    if !path.is_file() {
        eprintln!("skipping corpus determinism check: {} missing", path.display());
        return;
    }
    set_w32nv_host();
    let bytes = std::fs::read(&path).unwrap();
    let first = larp_shader::emit::translate(&bytes).unwrap();
    let first_hash = blake3::hash(&first.dxil).to_hex().to_string();
    for run in 1..20 {
        let next = larp_shader::emit::translate(&bytes).unwrap();
        let next_hash = blake3::hash(&next.dxil).to_hex().to_string();
        assert_eq!(
            next_hash, first_hash,
            "non-deterministic DXIL on {DET_HASH} at repeat {run}"
        );
        assert_eq!(next.dxil, first.dxil);
    }
}

fn same_root_abi(a: &HostShader, b: &HostShader) -> bool {
    a.stage == b.stage
        && a.user_data == b.user_data
        && a.samplers == b.samplers
        && a.static_samplers == b.static_samplers
        && a.global_sampler_regs == b.global_sampler_regs
        && a.root_cbvs == b.root_cbvs
        && a.root_srvs == b.root_srvs
        && a.root_uavs == b.root_uavs
        && a.flat_tables == b.flat_tables
        && a.promo_cbvs == b.promo_cbvs
        && a.root_indexed_views == b.root_indexed_views
        && a.half_views == b.half_views
        && a.slot_views == b.slot_views
}

fn hex(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

fn child(dump: &Path) {
    if std::env::var("LARP_RR_TEST_CHILD").as_deref() == Ok("w32") {
        set_w32nv_host();
    }
    for name in TARGETS {
        let bytes = std::fs::read(corpus_dir().join(format!("{name}.dxbc"))).unwrap();
        let stock = larp_shader::emit::translate(&bytes).unwrap();
        let rules = larp_shader::emit::rules_for(&bytes);
        std::fs::write(dump.join(format!("{name}.stock.dxil")), &stock.dxil).unwrap();
        println!("ROW {name} stock {} {} {} true", stock.dxil.len(), hex(&stock.dxil), hex(&rules));
        for (variant, blend) in VARIANTS {
            let stripped = larp_shader::emit::translate_rr_stripped(&bytes, blend).unwrap();
            let rules = larp_shader::emit::rules_for_rr_stripped(&bytes, blend);
            std::fs::write(dump.join(format!("{name}.{variant}.dxil")), &stripped.dxil).unwrap();
            println!(
                "ROW {name} {variant} {} {} {} {}",
                stripped.dxil.len(),
                hex(&stripped.dxil),
                hex(&rules),
                same_root_abi(&stock, &stripped)
            );
        }
        let again = larp_shader::emit::translate(&bytes).unwrap();
        assert_eq!(again.dxil, stock.dxil, "{name}: a stripped translation leaked into the stock one");
        assert_eq!(larp_shader::emit::rules_for(&bytes), rules, "{name}: stripped rules leaked into stock");
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Row {
    len: usize,
    dxil: String,
    rules: String,
    abi: bool,
}

type Rows = BTreeMap<(String, String), Row>;

fn run_arm(dump: &Path, host: &str, blend: Option<&str>) -> Rows {
    std::fs::create_dir_all(dump).unwrap();
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.arg("--exact")
        .arg("rr_stripped_siblings_behave_on_corpus_targets")
        .arg("--nocapture")
        .env("LARP_RR_TEST_CHILD", host)
        .env("LARP_RR_TEST_DUMP", dump)
        .env_remove("LARP_RR_RT_BLEND");
    if let Some(value) = blend {
        cmd.env("LARP_RR_RT_BLEND", value);
    }
    let out = cmd.output().unwrap();
    assert!(out.status.success(), "child {host} {blend:?} failed: {}", String::from_utf8_lossy(&out.stderr));
    let mut rows = Rows::new();
    for line in String::from_utf8(out.stdout).unwrap().lines() {
        let Some(rest) = line.strip_prefix("ROW ") else { continue };
        let parts: Vec<_> = rest.split_whitespace().collect();
        assert_eq!(parts.len(), 6, "{line}");
        rows.insert(
            (parts[0].to_owned(), parts[1].to_owned()),
            Row {
                len: parts[2].parse().unwrap(),
                dxil: parts[3].to_owned(),
                rules: parts[4].to_owned(),
                abi: parts[5] == "true",
            },
        );
    }
    assert_eq!(rows.len(), TARGETS.len() * (1 + VARIANTS.len()));
    rows
}

fn row<'a>(rows: &'a Rows, name: &str, variant: &str) -> &'a Row {
    &rows[&(name.to_owned(), variant.to_owned())]
}

fn assert_variants(host: &str, rows: &Rows) {
    for name in TARGETS {
        let stock = row(rows, name, "stock");
        assert_eq!(row(rows, name, "off"), stock, "{host} {name}: off must be stock");
        for (variant, _) in VARIANTS {
            assert!(row(rows, name, variant).abi, "{host} {name} {variant}: root ABI differs from stock");
        }
    }
    for variant in ["strip0", "strip05", "raw"] {
        assert_eq!(row(rows, RESOLVE_ALPHA, variant), row(rows, RESOLVE_ALPHA, "stock"), "{host}: {variant} touched {RESOLVE_ALPHA}");
    }

    let stock = row(rows, RESOLVE_OPAQUE, "stock");
    let strip0 = row(rows, RESOLVE_OPAQUE, "strip0");
    let strip05 = row(rows, RESOLVE_OPAQUE, "strip05");
    assert_eq!(row(rows, RESOLVE_OPAQUE, "raw"), strip0, "{host}: raw and the default strip share the cap-0 resolve");
    assert_ne!(strip0.dxil, stock.dxil, "{host}: cap 0 must change {RESOLVE_OPAQUE}");
    assert_ne!(strip05.dxil, stock.dxil, "{host}: cap 0.5 must change {RESOLVE_OPAQUE}");
    assert_ne!(strip05.dxil, strip0.dxil, "{host}: cap 0.5 and cap 0 must differ");
    assert!(strip0.len < stock.len, "{host}: cap 0 must drop the dead history of {RESOLVE_OPAQUE}");
    let digests = [&stock.rules, &strip0.rules, &strip05.rules];
    assert_ne!(digests[0], digests[1], "{host}: cache keys of stock and cap 0 collide");
    assert_ne!(digests[0], digests[2], "{host}: cache keys of stock and cap 0.5 collide");
    assert_ne!(digests[1], digests[2], "{host}: cache keys of cap 0 and cap 0.5 collide");

    for name in [SPATIAL_STD, SPATIAL_FULL] {
        let stock = row(rows, name, "stock");
        let spatial = row(rows, name, "strip0");
        assert_eq!(row(rows, name, "strip05"), spatial, "{host} {name}: the spatial strip does not depend on the cap");
        assert_eq!(row(rows, name, "raw"), spatial, "{host} {name}: the spatial strip does not depend on the cap");
        assert_ne!(spatial.dxil, stock.dxil, "{host} {name}: the spatial strip must change the filter");
        assert!(spatial.len < stock.len, "{host} {name}: the spatial strip must drop the filter loop");
        assert_ne!(spatial.rules, stock.rules, "{host} {name}: cache keys of stock and spatial strip collide");
        assert_ne!(spatial.rules, strip0.rules, "{host}: spatial and temporal strip cache keys collide");
    }
}

fn dump_ll(dxc: &str, path: &Path) -> String {
    let out = Command::new(dxc).arg("-dumpbin").arg(path).output().unwrap();
    assert!(out.status.success(), "dxc -dumpbin failed for {}", path.display());
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn store_shapes(ll: &str) -> Vec<String> {
    let mut shapes: Vec<String> = ll
        .lines()
        .filter(|l| l.contains("call void @dx.op.") && l.contains("Store"))
        .map(|l| {
            let callee = l.split("@dx.op.").nth(1).and_then(|r| r.split('(').next()).unwrap_or("");
            let mask = l.rsplit(", i8 ").next().and_then(|r| r.split(')').next()).unwrap_or("");
            format!("{callee}/{mask}")
        })
        .collect();
    shapes.sort();
    shapes
}

fn collect_fsub_rhs(ll: &str) -> std::collections::HashMap<String, String> {
    ll.lines()
        .filter(|l| l.contains("= fsub "))
        .filter_map(|l| {
            let (lhs, rhs) = l.split_once('=')?;
            let after_float = rhs.split_once(" float ")?.1;
            let (_hist, curr) = after_float.split_once(',')?;
            let curr_tok = curr.split(';').next()?.trim();
            Some((lhs.trim().to_owned(), curr_tok.to_owned()))
        })
        .collect()
}

fn parse_fmad_args(l: &str) -> Option<(String, String, String)> {
    let args = l.split("dx.op.tertiary.f32(i32 46,").nth(1)?;
    let args = args.split(')').next()?;
    let parts: Vec<&str> = args.split(',').collect();
    if parts.len() < 3 {
        return None;
    }
    let diff_tok = parts[0].trim().strip_prefix("float ")?.trim().to_owned();
    let weight_tok = parts[1].trim().strip_prefix("float ")?.trim().to_owned();
    let addend_tok = parts[2].trim().strip_prefix("float ")?.trim().to_owned();
    Some((diff_tok, weight_tok, addend_tok))
}

fn count_lerp_fmads(ll: &str) -> usize {
    let fsub_rhs = collect_fsub_rhs(ll);
    ll.lines()
        .filter_map(parse_fmad_args)
        .filter(|(diff, _w, addend)| fsub_rhs.get(diff).map(String::as_str) == Some(addend.as_str()))
        .count()
}

fn fmin_05_lines(ll: &str) -> Vec<String> {
    ll.lines()
        .filter(|l| l.contains("dx.op.binary.f32(i32 36,") && l.contains("float 5.000000e-01)"))
        .filter_map(|l| l.trim().split('=').next().map(|v| v.trim().to_owned()))
        .collect()
}

fn lerp_clamps(ll: &str) -> Vec<(String, usize)> {
    let fsub_rhs = collect_fsub_rhs(ll);
    fmin_05_lines(ll)
        .into_iter()
        .filter_map(|ssa| {
            let n = ll
                .lines()
                .filter_map(parse_fmad_args)
                .filter(|(diff, weight, addend)| weight == &ssa && fsub_rhs.get(diff).map(String::as_str) == Some(addend.as_str()))
                .count();
            (n > 0).then_some((ssa, n))
        })
        .collect()
}

fn assert_ir(host: &str, dxc: &str, dump: &Path) {
    let dxv = Path::new(dxc)
        .parent()
        .map(|p| p.join("dxv"))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from("dxv"));
    let ll = |name: &str, variant: &str| dump_ll(dxc, &dump.join(format!("{name}.{variant}.dxil")));
    for name in [RESOLVE_OPAQUE, SPATIAL_STD, SPATIAL_FULL] {
        let stock_ll = ll(name, "stock");
        let stock_stores = store_shapes(&stock_ll);
        assert!(!stock_stores.is_empty(), "{host} {name}: stock has no UAV stores");
        for variant in ["stock", "strip0", "strip05"] {
            let path = dump.join(format!("{name}.{variant}.dxil"));
            let out = Command::new(&dxv).arg(&path).output().unwrap_or_else(|e| panic!("failed to run dxv ({dxv:?}): {e}"));
            assert!(
                out.status.success() && String::from_utf8_lossy(&out.stdout).contains("Validation succeeded"),
                "{host} {name} {variant}: dxv failed: {}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            assert_eq!(store_shapes(&ll(name, variant)), stock_stores, "{host} {name} {variant}: UAV stores differ from stock");
        }
    }

    let stock = ll(RESOLVE_OPAQUE, "stock");
    let capped = ll(RESOLVE_OPAQUE, "strip05");
    let stripped = ll(RESOLVE_OPAQUE, "strip0");
    assert!(lerp_clamps(&stock).is_empty(), "{host}: stock {RESOLVE_OPAQUE} has an FMin(0.5) feeding lerp FMads");
    assert_eq!(fmin_05_lines(&capped).len(), fmin_05_lines(&stock).len() + 1, "{host}: cap 0.5 must insert exactly one shared FMin(weight, 0.5)");
    let clamps = lerp_clamps(&capped);
    assert_eq!(clamps.len(), 1, "{host}: cap 0.5 must have exactly one FMin(weight, 0.5) feeding lerp FMads: {clamps:?}");
    assert_eq!(clamps[0].1, 3, "{host}: the shared FMin(weight, 0.5) must feed all 3 RGB resolve FMads");
    let (lerps_stock, lerps_stripped) = (count_lerp_fmads(&stock), count_lerp_fmads(&stripped));
    assert!(
        lerps_stripped + 3 <= lerps_stock,
        "{host}: cap 0 must drop at least the 3 RGB lerp FMads (stock={lerps_stock}, cap0={lerps_stripped})"
    );
}

#[test]
fn rr_stripped_siblings_behave_on_corpus_targets() {
    if let Some(dump) = std::env::var_os("LARP_RR_TEST_DUMP")
        && std::env::var_os("LARP_RR_TEST_CHILD").is_some()
    {
        child(Path::new(&dump));
        return;
    }
    if !TARGETS.iter().all(|name| corpus_dir().join(format!("{name}.dxbc")).is_file()) {
        eprintln!("skipping corpus RR check: {} missing", corpus_dir().display());
        return;
    }

    let tmp_dir = std::env::temp_dir().join(format!("larp_rr_test_{}", std::process::id()));
    for host in HOSTS {
        let arms: Vec<(Option<&str>, Rows)> = ENV_ARMS
            .iter()
            .enumerate()
            .map(|(i, blend)| (*blend, run_arm(&tmp_dir.join(host).join(i.to_string()), host, *blend)))
            .collect();
        let (_, first) = &arms[0];
        for (blend, rows) in &arms[1..] {
            assert_eq!(rows, first, "{host}: LARP_RR_RT_BLEND={blend:?} changed a translation or its rules");
        }
        assert_variants(host, first);
        if let Ok(dxc) = std::env::var("DXC_6_10") {
            assert_ir(host, &dxc, &tmp_dir.join(host).join("0"));
        }
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
