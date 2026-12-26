//! Wave C Lane 4 (Vodka Bucket D) verification, 2,527-corpus `dxv` gate,
//! and 16-target `gpu_host` (`sm_120`) SASS dump harness.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_shader::emit::{
    FastFpMode, set_host_amd, set_host_max_wave, set_host_native_16bit, set_host_nvidia,
    set_host_nvidia_windows, translate, with_fast_fp, with_flm3_fast, with_lighting_gates,
    with_loop_lighting_gates, with_wave_fast_skip, with_wavec_opt,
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
    PathBuf::from("./fixtures/p0-flm3-diff/shader-db-backtest/corpus")
}

fn dxc_path() -> PathBuf {
    PathBuf::from("./fixtures/tools/dxc/bin/dxc")
}

fn dxv_path() -> PathBuf {
    PathBuf::from("./fixtures/tools/dxc/bin/dxv")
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

fn translate_mode(bytes: &[u8], guarded: bool, opt_d: bool) -> Result<larp_shader::emit::HostShader, larp_shader::ShaderError> {
    with_fast_fp(FastFpMode::Full, || {
        with_flm3_fast(true, || {
            with_lighting_gates(guarded, || {
                with_wave_fast_skip(guarded, || {
                    with_loop_lighting_gates(guarded, || {
                        with_wavec_opt(opt_d, || translate(bytes))
                    })
                })
            })
        })
    })
}

fn dxv_validate(dxil: &[u8], tag: &str) -> Result<(), String> {
    let dxv = dxv_path();
    if !dxv.exists() {
        return Ok(());
    }
    let tmp = std::env::temp_dir().join(format!("larp_wc4_{}_{tag}.dxil", std::process::id()));
    std::fs::write(&tmp, dxil).map_err(|e| format!("write {tag}: {e}"))?;
    let out = Command::new(&dxv)
        .arg(&tmp)
        .env("LD_LIBRARY_PATH", "./fixtures/tools/dxc/lib")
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
    fmad: usize,
    fmul: usize,
    fadd: usize,
    selects: usize,
    discards: usize,
    wave_any_true: usize,
    raw_loads: usize,
    cbuf_loads: usize,
    branches: usize,
}

fn dump_ir_metrics(dxil: &[u8], tag: &str) -> Result<(IrMetrics, String), String> {
    let dxc = dxc_path();
    if !dxc.exists() {
        return Ok((IrMetrics::default(), String::new()));
    }
    let tmp = std::env::temp_dir().join(format!("larp_wc4_ir_{}_{tag}.dxil", std::process::id()));
    std::fs::write(&tmp, dxil).map_err(|e| format!("write {tag}: {e}"))?;
    let out = Command::new(&dxc)
        .args(["-dumpbin", tmp.to_str().unwrap()])
        .env("LD_LIBRARY_PATH", "./fixtures/tools/dxc/lib")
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
        let t = line.trim();
        if t.starts_with("define void @main") {
            in_main = true;
            continue;
        }
        if in_main && t == "}" {
            break;
        }
        if !in_main || t.is_empty() || t.starts_with(';') || t.ends_with(':') {
            continue;
        }
        m.ir_insts += 1;
        if t.contains("@dx.op.tertiary.f32(i32 46,") {
            m.fmad += 1;
        }
        if t.contains(" = fmul ") {
            m.fmul += 1;
        }
        if t.contains(" = fadd ") {
            m.fadd += 1;
        }
        if t.contains(" = select ") {
            m.selects += 1;
        }
        if t.contains("@dx.op.discard(") {
            m.discards += 1;
        }
        if t.contains("@dx.op.waveAnyTrue(") {
            m.wave_any_true += 1;
        }
        if t.contains("@dx.op.rawBufferLoad.") {
            m.raw_loads += 1;
        }
        if t.contains("@dx.op.cbufferLoadLegacy.") {
            m.cbuf_loads += 1;
        }
        if t.starts_with("br i1 ") {
            m.branches += 1;
        }
    }
    Ok((m, text))
}

#[test]
fn wavec_bucket_d_key_targets_and_dedup_discards() {
    let dir = corpus_dir();
    if !dir.exists() {
        return;
    }
    init_nvidia_host();

    let (_, p43) = find_by_prefix(&dir, "43fc2af1").expect("43fc2af1");
    let b43 = std::fs::read(&p43).unwrap();
    let wc1 = translate_mode(&b43, false, false).unwrap();
    let wc4 = translate_mode(&b43, true, true).unwrap();
    dxv_validate(&wc4.dxil, "43fc2af1_wc4").unwrap();
    let (m1, _) = dump_ir_metrics(&wc1.dxil, "43fc2af1_wc1").unwrap();
    let (m4, _) = dump_ir_metrics(&wc4.dxil, "43fc2af1_wc4").unwrap();
    eprintln!(
        "43fc2af1: insts {} -> {} | discards {} -> {} | fmad {} -> {} | cbuf {} -> {}",
        m1.ir_insts, m4.ir_insts, m1.discards, m4.discards, m1.fmad, m4.fmad, m1.cbuf_loads, m4.cbuf_loads
    );
    assert!(
        m4.discards <= m1.discards && m4.discards <= 2,
        "43fc2af1 dedup_discards expected reduction, got {} -> {}",
        m1.discards,
        m4.discards
    );

    // Verify contract_non_strict_fmad fires on 60aa3af5 and passes dxv.
    let (_, p60) = find_by_prefix(&dir, "60aa3af5").expect("60aa3af5");
    let b60 = std::fs::read(&p60).unwrap();
    let w1 = translate_mode(&b60, false, false).unwrap();
    let w4 = translate_mode(&b60, true, true).unwrap();
    dxv_validate(&w4.dxil, "60aa3af5_wc4").unwrap();
    let (n1, _) = dump_ir_metrics(&w1.dxil, "60aa3af5_wc1").unwrap();
    let (n4, _) = dump_ir_metrics(&w4.dxil, "60aa3af5_wc4").unwrap();
    eprintln!(
        "60aa3af5: insts {} -> {} | fmad {} -> {} | fmul {} -> {} | raw {} -> {} | cbuf {} -> {}",
        n1.ir_insts, n4.ir_insts, n1.fmad, n4.fmad, n1.fmul, n4.fmul, n1.raw_loads, n4.raw_loads, n1.cbuf_loads, n4.cbuf_loads
    );
    assert!(
        n4.fmad > n1.fmad,
        "expected contract_non_strict_fmad to increase FMad count on 60aa3af5: {} -> {}",
        n1.fmad,
        n4.fmad
    );
}

#[test]
#[ignore = "dumps 16 Wave C targets + IR metrics for gpu_host nv-sass-runner"]
fn wavec_bucket_d_dump_16_targets_for_gpu_host() {
    let dir = corpus_dir();
    assert!(dir.exists(), "corpus dir missing");
    init_nvidia_host();

    let out_root = PathBuf::from("/tmp/wc4-bucketD-diag");
    let dxil_dir = out_root.join("dxil");
    let _ = std::fs::remove_dir_all(&out_root);
    std::fs::create_dir_all(&dxil_dir).unwrap();

    let modes: &[(&str, bool, bool)] = &[
        ("wc1", false, false),
        ("wc1_guarded", true, false),
        ("wc1_opt", false, true),
        ("wc1_wc4", true, true),
    ];

    let mut batch_items = Vec::new();
    let mut summary = String::new();
    summary.push_str(
        "hash\tvariant\tdxil_bytes\tir_insts\tfmad\tfmul\tfadd\tselect\tdiscard\twaveAnyTrue\traw_load\tcbuf_load\tbr_i1\n",
    );

    for &prefix in WAVEC_TARGETS {
        let (stem, path) = find_by_prefix(&dir, prefix)
            .unwrap_or_else(|| panic!("missing target {prefix}"));
        let bytes = std::fs::read(&path).unwrap();
        let mut variants = Vec::new();

        for &(vname, guarded, opt_d) in modes {
            let hs = translate_mode(&bytes, guarded, opt_d).unwrap();
            dxv_validate(&hs.dxil, &format!("{prefix}_{vname}")).unwrap();
            let (m, _) = dump_ir_metrics(&hs.dxil, &format!("{prefix}_{vname}")).unwrap();
            let fname = format!("{stem}.{vname}.dxil");
            std::fs::write(dxil_dir.join(&fname), &hs.dxil).unwrap();
            variants.push(format!(
                "        {{\"name\": \"{vname}\", \"dxil\": \"C:/larp-ci/wc4-bucketD-sass/dxil/{fname}\"}}"
            ));
            summary.push_str(&format!(
                "{prefix}\t{vname}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                hs.dxil.len(),
                m.ir_insts,
                m.fmad,
                m.fmul,
                m.fadd,
                m.selects,
                m.discards,
                m.wave_any_true,
                m.raw_loads,
                m.cbuf_loads,
                m.branches,
            ));
        }

        batch_items.push(format!(
            "    {{\n      \"id\": \"{stem}\",\n      \"variants\": [\n{}\n      ]\n    }}",
            variants.join(",\n")
        ));
    }

    let batch_json = format!(
        "{{\n  \"baseline_variant\": \"wc1\",\n  \"items\": [\n{}\n  ]\n}}\n",
        batch_items.join(",\n")
    );
    std::fs::write(out_root.join("batch.json"), batch_json).unwrap();
    std::fs::write(out_root.join("ir_metrics.tsv"), &summary).unwrap();
    eprintln!("{summary}");
}

#[test]
#[ignore = "full 2,527-shader corpus + dxv gate with guarded.rs & Bucket D opt.rs hit counts"]
fn wavec_bucket_d_full_2527_corpus_dxv_gate() {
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

    let threads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(8);
    let idx = AtomicUsize::new(0);
    let ok = AtomicUsize::new(0);
    let preexisting = AtomicUsize::new(0);
    let guarded_hits = AtomicUsize::new(0);
    let opt_hits = AtomicUsize::new(0);
    let combined_hits = AtomicUsize::new(0);
    let guarded_list: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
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

                    let wc1 = match translate_mode(&bytes, false, false) {
                        Ok(h) => h,
                        Err(e) => {
                            errs.lock().unwrap().insert(stem, format!("wc1 translate err: {e}"));
                            continue;
                        }
                    };
                    let wc1_g = match translate_mode(&bytes, true, false) {
                        Ok(h) => h,
                        Err(e) => {
                            errs.lock().unwrap().insert(stem, format!("wc1_guarded translate err: {e}"));
                            continue;
                        }
                    };
                    let wc1_o = match translate_mode(&bytes, false, true) {
                        Ok(h) => h,
                        Err(e) => {
                            errs.lock().unwrap().insert(stem, format!("wc1_opt translate err: {e}"));
                            continue;
                        }
                    };
                    let wc4 = match translate_mode(&bytes, true, true) {
                        Ok(h) => h,
                        Err(e) => {
                            errs.lock().unwrap().insert(stem, format!("wc4 translate err: {e}"));
                            continue;
                        }
                    };

                    if wc1_g.dxil != wc1.dxil {
                        guarded_hits.fetch_add(1, Ordering::Relaxed);
                        guarded_list.lock().unwrap().push(format!("{stem} ({:?})", wc4.stage));
                    }
                    if wc1_o.dxil != wc1.dxil {
                        opt_hits.fetch_add(1, Ordering::Relaxed);
                    }
                    if wc4.dxil != wc1.dxil {
                        combined_hits.fetch_add(1, Ordering::Relaxed);
                    }

                    match dxv_validate(&wc4.dxil, &format!("wc4_{stem}")) {
                        Ok(()) => {
                            ok.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(e) => {
                            if dxv_validate(&wc1.dxil, &format!("wc1_{stem}")).is_err() {
                                preexisting.fetch_add(1, Ordering::Relaxed);
                                ok.fetch_add(1, Ordering::Relaxed);
                            } else {
                                errs.lock().unwrap().insert(stem, format!("REGRESSION {e}"));
                            }
                        }
                    }
                }
            });
        }
    });

    let errs = errs.into_inner().unwrap();
    let ok_n = ok.load(Ordering::Relaxed);
    let pre_n = preexisting.load(Ordering::Relaxed);
    let g_n = guarded_hits.load(Ordering::Relaxed);
    let o_n = opt_hits.load(Ordering::Relaxed);
    let c_n = combined_hits.load(Ordering::Relaxed);
    let mut g_list = guarded_list.into_inner().unwrap();
    g_list.sort();
    eprintln!(
        "WAVEC BUCKET D CORPUS DXV: {ok_n}/{total} PASS (dxv_ok={}, preexisting_base_fail={pre_n}), {} REGRESSIONS",
        ok_n - pre_n,
        errs.len()
    );
    eprintln!(
        "CORPUS HIT COUNTS: guarded.rs={g_n}/{total}, bucketD_opt.rs={o_n}/{total}, combined={c_n}/{total}"
    );
    eprintln!("GUARDED.RS SHADERS ({}): {:?}", g_list.len(), g_list);
    for (k, v) in errs.iter().take(20) {
        eprintln!("  FAIL {k}: {v}");
    }
    assert!(errs.is_empty(), "{} corpus shaders failed", errs.len());
}
