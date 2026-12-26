//! Wave C Lane 1 verification & telemetry harness for `LARP_FAST_FP` (`strict_fp_insts`)
//! and `LARP_FLM3_FAST` (sound `FLM3` + depth-3 finite-taint with `CLASS_CONE_MUL`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_shader::emit::{
    FastFpMode, set_host_amd, set_host_max_wave, set_host_native_16bit, set_host_nvidia,
    set_host_nvidia_windows, translate, with_fast_fp, with_flm3_fast,
};

const WAVEC_TARGETS: &[&str] = &[
    "60aa3af5",
    "1cd9bc63",
    "a9a0b814",
    "48e74d16",
    "6318f669",
    "b3756505",
    "2af15279",
    "d4f7cbbb",
    "2dc364df",
    "34fb51b8",
    "940c2635",
    "f0c91b4d",
    "43e24028",
    "43fc2af1",
    "6697dff1",
    "191ecaed",
];

fn corpus_dir() -> PathBuf {
    std::env::var_os("LARP_CORPUS_DXBC_DIR").map(PathBuf::from).unwrap_or_default()
}

fn dxc_path() -> PathBuf {
    std::env::var_os("LARP_TEST_DXC_DIR")
        .map(|dir| PathBuf::from(dir).join(if cfg!(windows) { "dxc.exe" } else { "dxc" }))
        .or_else(|| std::env::var_os("DXC").map(PathBuf::from))
        .unwrap_or_default()
}

fn dxv_path() -> PathBuf {
    std::env::var_os("LARP_DXV")
        .map(PathBuf::from)
        .unwrap_or_else(|| dxc_path().with_file_name(if cfg!(windows) { "dxv.exe" } else { "dxv" }))
}

fn find_by_prefix(dir: &Path, prefix: &str) -> Option<(String, PathBuf)> {
    for entry in std::fs::read_dir(dir).ok()? {
        let path = entry.ok()?.path();
        let stem = path.file_stem()?.to_string_lossy().into_owned();
        if stem.starts_with(prefix) && path.extension().is_some_and(|e| e == "dxbc") {
            return Some((stem, path));
        }
    }
    None
}

fn init_nvidia_host() {
    set_host_nvidia(true);
    set_host_nvidia_windows(true);
    set_host_amd(false);
    set_host_max_wave(32);
    set_host_native_16bit(true);
}

fn dxv_validate(dxil: &[u8], tag: &str) -> Result<(), String> {
    let dxv = dxv_path();
    if !dxv.exists() {
        return Ok(());
    }
    let tmp = std::env::temp_dir().join(format!("larp_wc1_{}_{tag}.dxil", std::process::id()));
    std::fs::write(&tmp, dxil).map_err(|e| format!("write {tag}: {e}"))?;
    let out = Command::new(&dxv)
        .arg(&tmp)
        .output()
        .map_err(|e| format!("exec dxv {tag}: {e}"))?;
    let _ = std::fs::remove_file(&tmp);
    if !out.status.success() {
        return Err(format!(
            "dxv FAIL {tag}: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(())
}

#[derive(Default, Debug)]
struct IrMetrics {
    ir_insts: usize,
    fmul_fast: usize,
    fmul_total: usize,
    fadd_fast: usize,
    fadd_total: usize,
    fsub_fast: usize,
    fsub_total: usize,
    fmf_nsz_arcp: usize,
    fcmp_oeq0: usize,
    selects: usize,
}

fn dump_ir_metrics(dxil: &[u8], tag: &str) -> Result<(IrMetrics, String), String> {
    let dxc = dxc_path();
    let tmp = std::env::temp_dir().join(format!("larp_wc1_ir_{}_{tag}.dxil", std::process::id()));
    std::fs::write(&tmp, dxil).map_err(|e| format!("write {tag}: {e}"))?;
    let out = Command::new(&dxc)
        .args(["-dumpbin", tmp.to_str().unwrap()])
        .output()
        .map_err(|e| format!("exec dxc {tag}: {e}"))?;
    let _ = std::fs::remove_file(&tmp);
    if !out.status.success() {
        return Err(format!(
            "dxc -dumpbin FAIL {tag}: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let mut m = IrMetrics::default();
    let mut in_main = false;
    for line in text.lines() {
        let s = line.trim();
        if s.starts_with("define void @main()") {
            in_main = true;
            continue;
        }
        if in_main && s == "}" {
            in_main = false;
            continue;
        }
        if !in_main || s.is_empty() || s.starts_with(";") || s.ends_with(":") {
            continue;
        }
        m.ir_insts += 1;
        if s.contains(" = fmul ") {
            m.fmul_total += 1;
            if s.contains(" = fmul fast ") {
                m.fmul_fast += 1;
            }
            if s.contains(" nsz arcp ") {
                m.fmf_nsz_arcp += 1;
            }
        } else if s.contains(" = fadd ") {
            m.fadd_total += 1;
            if s.contains(" = fadd fast ") {
                m.fadd_fast += 1;
            }
            if s.contains(" nsz arcp ") {
                m.fmf_nsz_arcp += 1;
            }
        } else if s.contains(" = fsub ") {
            m.fsub_total += 1;
            if s.contains(" = fsub fast ") {
                m.fsub_fast += 1;
            }
            if s.contains(" nsz arcp ") {
                m.fmf_nsz_arcp += 1;
            }
        }
        if s.contains("fcmp oeq float") && s.contains(", 0.000000e+00") {
            m.fcmp_oeq0 += 1;
        }
        if s.contains(" = select ") {
            m.selects += 1;
        }
    }
    Ok((m, text))
}

#[test]
fn wavec_key_shaders_dramatic_oeq0_and_fast_fp_reduction() {
    let dir = corpus_dir();
    if !dir.exists() || !dxc_path().exists() {
        eprintln!("skipping corpus test: corpus or dxc missing");
        return;
    }
    init_nvidia_host();
    let fast_flm_targets = ["60aa3af5", "1cd9bc63", "a9a0b814", "48e74d16", "b3756505", "f0c91b4d", "191ecaed"];
    let sound_pinned = ["2dc364df", "34fb51b8", "940c2635"];
    for prefix in fast_flm_targets.iter().chain(sound_pinned.iter()) {
        let (stem, path) = find_by_prefix(&dir, prefix).expect(prefix);
        let bytes = std::fs::read(&path).unwrap();

        let off = with_fast_fp(FastFpMode::Off, || {
            with_flm3_fast(false, || translate(&bytes).unwrap())
        });
        let full = with_fast_fp(FastFpMode::Full, || {
            with_flm3_fast(true, || translate(&bytes).unwrap())
        });
        dxv_validate(&full.dxil, &format!("{prefix}_full")).unwrap();

        let (m_off, _) = dump_ir_metrics(&off.dxil, &format!("{prefix}_off")).unwrap();
        let (m_full, ir_full) = dump_ir_metrics(&full.dxil, &format!("{prefix}_full")).unwrap();
        eprintln!(
            "{stem}: insts {} -> {} | oeq0 {} -> {} | select {} -> {} | fmul_fast {} -> {}/{}",
            m_off.ir_insts, m_full.ir_insts,
            m_off.fcmp_oeq0, m_full.fcmp_oeq0,
            m_off.selects, m_full.selects,
            m_off.fmul_fast, m_full.fmul_fast, m_full.fmul_total
        );
        if sound_pinned.contains(prefix) {
            assert_eq!(
                m_full.fcmp_oeq0, m_off.fcmp_oeq0,
                "{prefix}: SOUND_LEGACY_MULS shader must keep exact sound oeq0 count"
            );
        } else if *prefix == "60aa3af5" {
            // Quad pruning removes four sites in both arms. Pin the new absolute count
            // and reduction ratio (426 → 108 guards, previously 554 → 131).
            let samples = ir_full
                .lines()
                .filter(|line| {
                    line.contains("call ")
                        && (line.contains("@dx.op.sample") || line.contains("@dx.op.textureGather"))
                })
                .count();
            assert!(samples <= 44, "{prefix}: expected at most 44 samples, got {samples}");
            assert!(
                m_full.fcmp_oeq0 <= 108 && m_full.fcmp_oeq0 * 426 <= m_off.fcmp_oeq0 * 108,
                "{prefix}: expected at least the 426 -> 108 reduction after quad pruning, got {} -> {}",
                m_off.fcmp_oeq0,
                m_full.fcmp_oeq0
            );
        } else {
            assert!(
                m_full.fcmp_oeq0 * 4 <= m_off.fcmp_oeq0,
                "{prefix}: expected >=75% oeq0 reduction, got {} -> {}",
                m_off.fcmp_oeq0,
                m_full.fcmp_oeq0
            );
        }
        assert!(
            m_full.fmul_fast > 0 && m_off.fmul_fast == 0,
            "{prefix}: expected fmul fast 0 -> >0, got {} -> {}",
            m_off.fmul_fast,
            m_full.fmul_fast
        );
    }
}

#[test]
#[ignore = "dumps 16 Wave C targets + IR metrics across all modes for gpu_host nv-sass-runner"]
fn wavec_dump_16_targets_for_gpu_host() {
    let dir = corpus_dir();
    assert!(dir.exists(), "corpus dir missing");
    init_nvidia_host();

    let out_root = PathBuf::from("/tmp/wc1-math-diag");
    let dxil_dir = out_root.join("dxil");
    let _ = std::fs::remove_dir_all(&out_root);
    std::fs::create_dir_all(&dxil_dir).unwrap();

    let modes: &[(&str, FastFpMode, bool)] = &[
        ("stock_sound", FastFpMode::Off, false),
        ("fast_safe_flm_off", FastFpMode::Safe, false),
        ("fast_full_flm_off", FastFpMode::Full, false),
        ("fast_off_flm_on", FastFpMode::Off, true),
        ("fast_safe_flm_on", FastFpMode::Safe, true),
        ("fast_full_flm_on", FastFpMode::Full, true),
    ];

    let mut batch_items = Vec::new();
    let mut summary = String::new();
    summary.push_str("hash\tvariant\tdxil_bytes\tir_insts\tfmul_fast\tfmul_tot\tfadd_fast\tfsub_fast\tnsz_arcp\toeq0\tselect\n");

    for &prefix in WAVEC_TARGETS {
        let (stem, path) = find_by_prefix(&dir, prefix)
            .unwrap_or_else(|| panic!("missing target {prefix}"));
        let bytes = std::fs::read(&path).unwrap();
        let mut variants = Vec::new();

        for &(vname, fp_mode, flm_fast) in modes {
            let hs = with_fast_fp(fp_mode, || {
                with_flm3_fast(flm_fast, || translate(&bytes).unwrap())
            });
            dxv_validate(&hs.dxil, &format!("{prefix}_{vname}")).unwrap();
            let (m, text) = dump_ir_metrics(&hs.dxil, &format!("{prefix}_{vname}")).unwrap();
            if prefix == "6318f669" && (vname == "fast_safe_flm_on" || vname == "fast_full_flm_on") {
                // Save sample IR lines for fast_safe vs fast_full inspection
                let sample: Vec<&str> = text
                    .lines()
                    .filter(|l| l.contains(" = fmul ") || l.contains(" = fadd "))
                    .take(10)
                    .collect();
                eprintln!("=== 6318f669 {vname} sample ===\n{}", sample.join("\n"));
            }
            let fname = format!("{stem}.{vname}.dxil");
            std::fs::write(dxil_dir.join(&fname), &hs.dxil).unwrap();
            variants.push(format!(
                "        {{\"name\": \"{vname}\", \"dxil\": \"C:/larp-ci/wc1-math-sass/dxil/{fname}\"}}"
            ));
            summary.push_str(&format!(
                "{prefix}\t{vname}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                hs.dxil.len(),
                m.ir_insts,
                m.fmul_fast,
                m.fmul_total,
                m.fadd_fast,
                m.fsub_fast,
                m.fmf_nsz_arcp,
                m.fcmp_oeq0,
                m.selects
            ));
        }

        batch_items.push(format!(
            "    {{\n      \"id\": \"{stem}\",\n      \"variants\": [\n{}\n      ]\n    }}",
            variants.join(",\n")
        ));
    }

    let batch_json = format!(
        "{{\n  \"baseline_variant\": \"stock_sound\",\n  \"items\": [\n{}\n  ]\n}}\n",
        batch_items.join(",\n")
    );
    std::fs::write(out_root.join("batch.json"), batch_json).unwrap();
    std::fs::write(out_root.join("ir_metrics.tsv"), &summary).unwrap();
    eprintln!("{summary}");
}

#[test]
#[ignore = "full 2,527-shader corpus + dxv gate across full and safe modes"]
fn wavec_full_2527_corpus_dxv_gate() {
    let dir = corpus_dir();
    assert!(dir.exists(), "corpus dir missing");
    assert!(dxv_path().exists(), "dxv binary missing");
    init_nvidia_host();

    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "dxbc"))
        .collect();
    files.sort();
    let total = files.len();
    assert_eq!(total, 2527, "expected full 2,527-shader corpus");

    let mode_str = std::env::var("WAVEC_CORPUS_MODE").unwrap_or_else(|_| "full".to_owned());
    let (fp_mode, flm_fast) = match mode_str.as_str() {
        "safe" => (FastFpMode::Safe, true),
        "sound" => (FastFpMode::Off, false),
        _ => (FastFpMode::Full, true),
    };

    let threads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(8);
    let idx = AtomicUsize::new(0);
    let ok = AtomicUsize::new(0);
    let preexisting = AtomicUsize::new(0);
    let errs: std::sync::Mutex<BTreeMap<String, String>> = std::sync::Mutex::new(BTreeMap::new());

    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = idx.fetch_add(1, Ordering::Relaxed);
                    if i >= total {
                        break;
                    }
                    let path = &files[i];
                    let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
                    let bytes = std::fs::read(path).unwrap();
                    let res = with_fast_fp(fp_mode, || {
                        with_flm3_fast(flm_fast, || translate(&bytes))
                    });
                    match res {
                        Ok(hs) => match dxv_validate(&hs.dxil, &format!("{mode_str}_{stem}")) {
                            Ok(()) => {
                                ok.fetch_add(1, Ordering::Relaxed);
                            }
                            Err(e) => {
                                let base = with_fast_fp(FastFpMode::Off, || {
                                    with_flm3_fast(false, || translate(&bytes))
                                });
                                if let Ok(bhs) = base
                                    && dxv_validate(&bhs.dxil, &format!("base_{stem}")).is_err()
                                {
                                    preexisting.fetch_add(1, Ordering::Relaxed);
                                    ok.fetch_add(1, Ordering::Relaxed);
                                } else {
                                    errs.lock().unwrap().insert(stem, format!("REGRESSION {e}"));
                                }
                            }
                        },
                        Err(e) => {
                            errs.lock().unwrap().insert(stem, format!("translate err: {e}"));
                        }
                    }
                }
            });
        }
    });

    let errs = errs.into_inner().unwrap();
    let ok_n = ok.load(Ordering::Relaxed);
    let pre_n = preexisting.load(Ordering::Relaxed);
    eprintln!(
        "WAVEC CORPUS DXV ({mode_str}): {ok_n}/{total} PASS (dxv_ok={}, preexisting_base_fail={pre_n}), {} REGRESSIONS",
        ok_n - pre_n,
        errs.len()
    );
    for (k, v) in errs.iter().take(20) {
        eprintln!("  FAIL {k}: {v}");
    }
    assert!(errs.is_empty(), "{} corpus shaders failed", errs.len());
}
