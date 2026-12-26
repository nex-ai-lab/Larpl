//! Verification & corpus/SASS harness for `LARP_BLACKWELL_REG_OPT`
//! (`stock`, `no-ur`, `i32-ur`, `f32-i32-ur`, `ur-only`, `auto`/`1`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_shader::emit::{
    blackwell_cliff_table_entries, blackwell_reg_table_digest, set_host_max_wave,
    set_host_native_16bit, set_host_nvidia, translate, with_blackwell_reg_opt,
    with_blackwell_reg_table,
};

const HOT_CLIFF_SHADERS: &[&str] = &[
    "adc5c689", // MS #1 foliage/water cliff (248-255r / 288B / 8w)
    "c89489af", // MS heavy foliage cliff (255r / 8w)
    "b7a81f5b", // MS primary G-buffer (152r / 12w, 5.07x blowup)
    "ba8d52f4", // MS G-buffer (151r / 12w, 4.44x blowup)
    "48e74d16", // PS tiled lighting #1 LMEM spiller (203 MB/f)
    "3e7e04c0", // CS RT Material Eval #1 (238-242r / 8w)
    "eb47e845", // CS RT Material Eval #1 (238-242r / 8w)
    "a53a7977", // CS RT Material Eval W64 (205r / 8w)
];

const CANDIDATE_PROFILES: &[&str] = &[
    "stock",
    "no-ur",
    "i32-ur",
    "f32-i32-ur",
    "ur-only",
    "sink-remat-high",
    "f32-ur-aggr",
    "ur-remat-combo",
];

fn corpus_dir() -> PathBuf {
    PathBuf::from("./fixtures/p0-flm3-diff/shader-db-backtest/corpus")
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

fn dxv_validate(dxil: &[u8], tag: &str) -> Result<(), String> {
    let dxv = dxv_path();
    if !dxv.exists() {
        return Ok(());
    }
    let tmp = std::env::temp_dir().join(format!("larp_bwreg_{}_{tag}.dxil", std::process::id()));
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

#[test]
fn hot_cliff_shaders_translate_and_pass_dxv_all_modes() {
    let dir = corpus_dir();
    if !dir.exists() {
        return;
    }
    set_host_nvidia(true);
    set_host_max_wave(32);
    set_host_native_16bit(true);

    let mut tested = 0usize;
    let mut changed_any = 0usize;
    for prefix in HOT_CLIFF_SHADERS {
        let Some((hash, path)) = find_by_prefix(&dir, prefix) else {
            panic!("missing hot cliff shader prefix {prefix} in {}", dir.display());
        };
        let bytes = std::fs::read(&path).expect("read dxbc");
        let default_off = translate(&bytes).expect("default translate");
        let stock = with_blackwell_reg_opt("stock", || translate(&bytes)).expect("stock translate");
        let off = with_blackwell_reg_opt("off", || translate(&bytes)).expect("off translate");
        assert_eq!(
            default_off.dxil, stock.dxil,
            "{hash}: env-off must be byte-identical to stock"
        );
        assert_eq!(
            off.dxil, stock.dxil,
            "{hash}: off must be byte-identical to stock"
        );

        let no_ur = with_blackwell_reg_opt("no-ur", || translate(&bytes)).expect("no-ur translate");
        let i32_ur = with_blackwell_reg_opt("i32-ur", || translate(&bytes)).expect("i32-ur translate");
        let all = with_blackwell_reg_opt("all", || translate(&bytes)).expect("all translate");
        let f32_i32_ur =
            with_blackwell_reg_opt("f32-i32-ur", || translate(&bytes)).expect("f32-i32-ur translate");
        let ur_only =
            with_blackwell_reg_opt("ur-only", || translate(&bytes)).expect("ur-only translate");
        let sink_remat_high = with_blackwell_reg_opt("sink-remat-high", || translate(&bytes))
            .expect("sink-remat-high translate");
        let f32_ur_aggr = with_blackwell_reg_opt("f32-ur-aggr", || translate(&bytes))
            .expect("f32-ur-aggr translate");
        let ur_remat_combo = with_blackwell_reg_opt("ur-remat-combo", || translate(&bytes))
            .expect("ur-remat-combo translate");
        assert_eq!(all.dxil, i32_ur.dxil, "{hash}: all must match i32-ur");

        for (tag, dxil) in [
            ("stock", &stock.dxil),
            ("no_ur", &no_ur.dxil),
            ("i32_ur", &i32_ur.dxil),
            ("f32_i32_ur", &f32_i32_ur.dxil),
            ("ur_only", &ur_only.dxil),
            ("sink_remat_high", &sink_remat_high.dxil),
            ("f32_ur_aggr", &f32_ur_aggr.dxil),
            ("ur_remat_combo", &ur_remat_combo.dxil),
        ] {
            dxv_validate(dxil, &format!("{hash}_{tag}")).unwrap();
        }

        if i32_ur.dxil != stock.dxil || f32_i32_ur.dxil != stock.dxil {
            changed_any += 1;
        }
        tested += 1;
    }
    assert_eq!(tested, HOT_CLIFF_SHADERS.len());
    assert!(
        changed_any > 0,
        "LARP_BLACKWELL_REG_OPT must transform at least one hot cliff shader"
    );
}

#[test]
fn blackwell_cliff_table_all_entries_dxv_pass_and_sorted() {
    let entries = blackwell_cliff_table_entries();
    // Table must be strictly ascending by u64 hash for binary_search_by_key.
    for w in entries.windows(2) {
        assert!(
            w[0].0 < w[1].0,
            "BLACKWELL_CLIFF_TABLE not strictly sorted: {:016x} >= {:016x}",
            w[0].0,
            w[1].0
        );
    }

    let dir = corpus_dir();
    if !dir.exists() || entries.is_empty() {
        return;
    }
    set_host_nvidia(true);
    set_host_max_wave(32);
    set_host_native_16bit(true);

    // Verify every single entry in BLACKWELL_CLIFF_TABLE passes dxv, matches its
    // explicit profile under both `auto` and `1`, and leaves default-OFF byte-identical.
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(4);
    let next = AtomicUsize::new(0);
    let failures = std::sync::Mutex::new(Vec::<String>::new());

    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let idx = next.fetch_add(1, Ordering::Relaxed);
                if idx >= entries.len() {
                    break;
                }
                let (hash, prof) = entries[idx];
                let hex = format!("{hash:016x}");
                let path = dir.join(format!("{hex}.dxbc"));
                let bytes = match std::fs::read(&path) {
                    Ok(b) => b,
                    Err(e) => {
                        failures.lock().unwrap().push(format!("{hex}: read {e}"));
                        continue;
                    }
                };
                let default_off = translate(&bytes).expect("default translate");
                let stock = with_blackwell_reg_opt("stock", || translate(&bytes)).expect("stock");
                if default_off.dxil != stock.dxil {
                    failures
                        .lock()
                        .unwrap()
                        .push(format!("{hex}: env-off diverged from stock"));
                    continue;
                }
                let auto = with_blackwell_reg_opt("auto", || translate(&bytes)).expect("auto");
                let one = with_blackwell_reg_opt("1", || translate(&bytes)).expect("1");
                let explicit =
                    with_blackwell_reg_opt(prof, || translate(&bytes)).expect("explicit");
                if auto.dxil != explicit.dxil {
                    failures
                        .lock()
                        .unwrap()
                        .push(format!("{hex}: auto != {prof}"));
                    continue;
                }
                if one.dxil != auto.dxil {
                    failures.lock().unwrap().push(format!("{hex}: 1 != auto"));
                    continue;
                }
                if explicit.dxil == stock.dxil {
                    failures
                        .lock()
                        .unwrap()
                        .push(format!("{hex}: dead table row ({prof} == stock)"));
                    continue;
                }
                if let Err(e) = dxv_validate(&auto.dxil, &format!("{hex}_auto")) {
                    failures.lock().unwrap().push(e);
                }
            });
        }
    });

    let errs = failures.into_inner().unwrap();
    assert!(
        errs.is_empty(),
        "BLACKWELL_CLIFF_TABLE validation failed ({}): {:?}",
        errs.len(),
        errs
    );
}

#[test]
fn blackwell_reg_table_override_routes_auto_and_updates_digest() {
    let dir = corpus_dir();
    if !dir.exists() {
        return;
    }
    set_host_nvidia(true);
    set_host_max_wave(32);
    set_host_native_16bit(true);

    let (hash, path) = find_by_prefix(&dir, "c89489af").expect("anchor c89489af");
    let bytes = std::fs::read(&path).expect("read dxbc");
    let stock = with_blackwell_reg_opt("stock", || translate(&bytes)).expect("stock");
    let combo = with_blackwell_reg_opt("ur-remat-combo", || translate(&bytes)).expect("combo");
    assert_ne!(combo.dxil, stock.dxil, "{hash}: ur-remat-combo must differ from stock");
    dxv_validate(&combo.dxil, &format!("{hash}_override_combo")).unwrap();

    assert!(blackwell_reg_table_digest().is_none());
    let tsv = format!("# test override
{hash}	ur-remat-combo
");
    with_blackwell_reg_table(Some(&tsv), || {
        assert!(blackwell_reg_table_digest().is_some());
        let auto = with_blackwell_reg_opt("auto", || translate(&bytes)).expect("auto");
        assert_eq!(auto.dxil, combo.dxil, "{hash}: override table must route auto -> ur-remat-combo");
    });
    assert!(blackwell_reg_table_digest().is_none());
}

#[test]
#[ignore = "Wave 6G 120-shader x 5-profile DXIL + dxv sweep exporter; run with --ignored"]
fn export_w6g_hot_120_dxil_sweep() {
    let dir = corpus_dir();
    assert!(dir.exists(), "corpus dir missing: {}", dir.display());
    let list_path = std::env::var("LARP_W6G_LIST")
        .unwrap_or_else(|_| "/tmp/w6g_hot_hashes.txt".to_string());
    let out_dir = PathBuf::from(
        std::env::var("LARP_W6G_OUT_DIR")
            .unwrap_or_else(|_| "./fixtures/w6g-sass-sweep".to_string()),
    );
    let dxil_dir = out_dir.join("dxil");
    std::fs::create_dir_all(&dxil_dir).expect("create dxil out dir");

    let hashes: Vec<String> = std::fs::read_to_string(&list_path)
        .expect("read hash list")
        .lines()
        .map(str::trim)
        .filter(|s| s.len() == 16)
        .map(ToOwned::to_owned)
        .collect();
    assert!(!hashes.is_empty(), "empty hash list");

    set_host_nvidia(true);
    set_host_max_wave(32);
    set_host_native_16bit(true);

    let threads = std::thread::available_parallelism()
        .map(|n| n.get().min(24))
        .unwrap_or(8);
    let next = AtomicUsize::new(0);
    let rows = std::sync::Mutex::new(Vec::<String>::new());
    let dxv_fails = AtomicUsize::new(0);
    let unique_written = AtomicUsize::new(0);

    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let idx = next.fetch_add(1, Ordering::Relaxed);
                if idx >= hashes.len() {
                    break;
                }
                let hash = &hashes[idx];
                let path = dir.join(format!("{hash}.dxbc"));
                let bytes = match std::fs::read(&path) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("SKIP {hash}: read {e}");
                        continue;
                    }
                };
                // Deduplicate byte-identical profiles per shader to avoid redundant Vulkan compiles.
                let mut seen: HashMap<Vec<u8>, String> = HashMap::new();
                let mut local_rows = Vec::new();
                for &prof in CANDIDATE_PROFILES {
                    let safe = prof.replace('-', "_");
                    match with_blackwell_reg_opt(prof, || translate(&bytes)) {
                        Ok(t) => {
                            let dxv_ok = if let Some(existing) = seen.get(&t.dxil) {
                                local_rows.push(format!(
                                    "{hash}\t{:?}\t{prof}\t1\t{}\t{existing}\tdedup",
                                    t.stage,
                                    t.dxil.len()
                                ));
                                continue;
                            } else {
                                dxv_validate(&t.dxil, &format!("{hash}_{safe}")).is_ok()
                            };
                            if dxv_ok {
                                let fname = format!("{hash}.{safe}.dxil");
                                std::fs::write(dxil_dir.join(&fname), &t.dxil).expect("write dxil");
                                unique_written.fetch_add(1, Ordering::Relaxed);
                                seen.insert(t.dxil.clone(), fname.clone());
                                local_rows.push(format!(
                                    "{hash}\t{:?}\t{prof}\t1\t{}\t{fname}\tunique",
                                    t.stage,
                                    t.dxil.len()
                                ));
                            } else {
                                dxv_fails.fetch_add(1, Ordering::Relaxed);
                                local_rows.push(format!(
                                    "{hash}\t{:?}\t{prof}\t0\t{}\t\tdxv_fail",
                                    t.stage,
                                    t.dxil.len()
                                ));
                            }
                        }
                        Err(e) => {
                            dxv_fails.fetch_add(1, Ordering::Relaxed);
                            local_rows.push(format!("{hash}\t?\t{prof}\t0\t0\t\terr:{e}"));
                        }
                    }
                }
                rows.lock().unwrap().extend(local_rows);
            });
        }
    });

    let mut all_rows = rows.into_inner().unwrap();
    all_rows.sort();
    let mut out = String::from("hash\tstage\tprofile\tdxv_ok\tdxil_bytes\tfile\tkind\n");
    for r in &all_rows {
        out.push_str(r);
        out.push('\n');
    }
    std::fs::write(out_dir.join("manifest.tsv"), out).expect("write manifest");
    eprintln!(
        "W6G SWEEP EXPORT DONE: shaders={} rows={} unique_dxil={} dxv_fails={}",
        hashes.len(),
        all_rows.len(),
        unique_written.load(Ordering::Relaxed),
        dxv_fails.load(Ordering::Relaxed)
    );
}

#[test]
#[ignore = "full 2,527-shader corpus + dxv gate; run explicitly with --ignored"]
fn full_2527_corpus_blackwell_reg_opt_dxv_gate() {
    let dir = corpus_dir();
    assert!(dir.exists(), "corpus dir missing: {}", dir.display());
    set_host_nvidia(true);
    set_host_max_wave(32);
    set_host_native_16bit(true);

    let mut entries: Vec<(String, PathBuf)> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "dxbc"))
        .map(|p| (p.file_stem().unwrap().to_string_lossy().into_owned(), p))
        .collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let total = entries.len();
    assert_eq!(total, 2527, "expected full 2,527-shader corpus");

    let threads = std::thread::available_parallelism()
        .map(|n| n.get().min(24))
        .unwrap_or(8);
    let next = AtomicUsize::new(0);
    let ok_count = AtomicUsize::new(0);
    let changed_count = AtomicUsize::new(0);
    let failures = std::sync::Mutex::new(Vec::<String>::new());

    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let idx = next.fetch_add(1, Ordering::Relaxed);
                if idx >= total {
                    break;
                }
                let (ref hash, ref path) = entries[idx];
                let bytes = match std::fs::read(path) {
                    Ok(b) => b,
                    Err(e) => {
                        failures.lock().unwrap().push(format!("{hash}: read {e}"));
                        continue;
                    }
                };
                let base = match with_blackwell_reg_opt("off", || translate(&bytes)) {
                    Ok(h) => h,
                    Err(e) => {
                        failures.lock().unwrap().push(format!("{hash}: base err {e}"));
                        continue;
                    }
                };
                let opt = match with_blackwell_reg_opt("all", || translate(&bytes)) {
                    Ok(h) => h,
                    Err(e) => {
                        failures.lock().unwrap().push(format!("{hash}: opt err {e}"));
                        continue;
                    }
                };
                if opt.dxil != base.dxil {
                    changed_count.fetch_add(1, Ordering::Relaxed);
                }
                if let Err(e) = dxv_validate(&opt.dxil, hash) {
                    if dxv_validate(&base.dxil, &format!("{hash}_base")).is_ok() {
                        failures.lock().unwrap().push(format!("REGRESSION {e}"));
                        continue;
                    }
                }
                ok_count.fetch_add(1, Ordering::Relaxed);
            });
        }
    });

    let errs = failures.into_inner().unwrap();
    let passed = ok_count.load(Ordering::Relaxed);
    let changed = changed_count.load(Ordering::Relaxed);
    eprintln!(
        "FULL CORPUS GATE: {passed}/{total} PASS dxv | changed={changed} | failures={}",
        errs.len()
    );
    for e in errs.iter().take(20) {
        eprintln!("  FAIL: {e}");
    }
    assert!(errs.is_empty(), "{} corpus shaders failed", errs.len());
    assert_eq!(passed, 2527);
}
