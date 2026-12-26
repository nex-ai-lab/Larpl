//! Integration test proving `LARP_SHADER_TUNE_JSON` + `ShaderTuneVec` satisfies
//! strict `Cache: PARTIAL` per-hash isolation in `larp_shader::emit::rules_for`.

use std::path::PathBuf;

fn corpus_dir() -> PathBuf {
    std::env::var_os("LARP_CORPUS_DXBC_DIR").map_or_else(|| PathBuf::from("fixtures/dxbc"), PathBuf::from)
}

#[test]
fn tune_json_changes_only_target_hash_cache_key() {
    let corpus = corpus_dir();
    let target_p = corpus.join("4a399c417a239bc8.dxbc");
    let other_p = corpus.join("59b1ba494f18c894.dxbc");
    if !target_p.is_file() || !other_p.is_file() {
        eprintln!("skipping tune_json_changes_only_target_hash_cache_key: corpus missing");
        return;
    }
    let target_bytes = std::fs::read(&target_p).unwrap();
    let other_bytes = std::fs::read(&other_p).unwrap();

    // Baseline check when LARP_SHADER_TUNE_JSON is unset vs set in child process.
    let k_target = larp_shader::emit::rules_for(&target_bytes);
    let k_other = larp_shader::emit::rules_for(&other_bytes);

    if std::env::var("LARP_SHADER_TUNE_JSON").is_ok() {
        println!(
            "TUNED target={} other={}",
            hex(&k_target),
            hex(&k_other)
        );
    } else {
        let tmp = std::env::temp_dir().join("larp_tune_partial_cache_test.json");
        std::fs::write(
            &tmp,
            r#"{"shaders": {"4a399c417a239bc8": {"native_f16": "Off", "sink_lca": "CbvOnly"}}}"#,
        )
        .unwrap();
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new(exe)
            .arg("tune_json_changes_only_target_hash_cache_key")
            .arg("--nocapture")
            .env("LARP_SHADER_TUNE_JSON", &tmp)
            .output()
            .unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(out.status.success(), "child test failed: {}", String::from_utf8_lossy(&out.stderr));
        let stdout = String::from_utf8_lossy(&out.stdout);
        let line = stdout
            .lines()
            .find(|l| l.starts_with("TUNED "))
            .expect("missing TUNED line");
        let parts: Vec<&str> = line.split_whitespace().collect();
        let tuned_target = parts[1].strip_prefix("target=").unwrap();
        let tuned_other = parts[2].strip_prefix("other=").unwrap();
        assert_ne!(tuned_target, hex(&k_target), "target hash rules_for MUST change when tuned");
        assert_eq!(tuned_other, hex(&k_other), "untuned hash rules_for MUST remain bit-identical (Cache: PARTIAL)");
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[test]
fn pressure_hoist_override_is_partial_cache_isolated() {
    let corpus = corpus_dir();
    let target_p = corpus.join("4a399c417a239bc8.dxbc");
    let other_p = corpus.join("59b1ba494f18c894.dxbc");
    if !target_p.is_file() || !other_p.is_file() {
        eprintln!("skipping pressure_hoist_override_is_partial_cache_isolated: corpus missing");
        return;
    }
    let target_bytes = std::fs::read(&target_p).unwrap();
    let other_bytes = std::fs::read(&other_p).unwrap();

    if std::env::var("LARP_PH_TEST_CHILD").is_ok() {
        let k_target = larp_shader::emit::rules_for(&target_bytes);
        let k_other = larp_shader::emit::rules_for(&other_bytes);
        println!("PH_TUNED target={} other={}", hex(&k_target), hex(&k_other));
        return;
    }

    let run_child = |json: Option<&str>| -> (String, String) {
        let tmp = std::env::temp_dir().join(format!(
            "larp_ph_partial_cache_{}.json",
            std::process::id()
        ));
        let exe = std::env::current_exe().unwrap();
        let mut cmd = std::process::Command::new(exe);
        cmd.arg("--exact")
            .arg("pressure_hoist_override_is_partial_cache_isolated")
            .arg("--nocapture")
            .env("LARP_PH_TEST_CHILD", "1")
            .env_remove("LARP_SHADER_TUNE_JSON");
        if let Some(j) = json {
            std::fs::write(&tmp, j).unwrap();
            cmd.env("LARP_SHADER_TUNE_JSON", &tmp);
        }
        let out = cmd.output().unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(out.status.success(), "child failed: {}", String::from_utf8_lossy(&out.stderr));
        let stdout = String::from_utf8_lossy(&out.stdout);
        let line = stdout.lines().find(|l| l.starts_with("PH_TUNED ")).expect("missing PH_TUNED");
        let parts: Vec<&str> = line.split_whitespace().collect();
        (
            parts[1].strip_prefix("target=").unwrap().to_owned(),
            parts[2].strip_prefix("other=").unwrap().to_owned(),
        )
    };

    let (t_base, o_base) = run_child(None);
    let (t_true, o_true) = run_child(Some(r#"{"shaders": {"4a399c417a239bc8": {"pressure_hoist": true}}}"#));
    let (t_false, o_false) = run_child(Some(r#"{"shaders": {"4a399c417a239bc8": {"pressure_hoist": false}}}"#));
    let (t_empty, o_empty) = run_child(Some(r#"{"shaders": {"4a399c417a239bc8": {}}}"#));

    assert_ne!(t_true, t_base, "pressure_hoist=true must change target rules_for");
    assert_ne!(t_false, t_base, "pressure_hoist=false must change target rules_for");
    assert_ne!(t_true, t_false, "pressure_hoist true vs false must yield distinct digests");
    assert_eq!(t_empty, t_base, "absent pressure_hoist override must keep baseline digest");
    assert_eq!(o_true, o_base, "untuned hash must remain bit-identical under pressure_hoist=true");
    assert_eq!(o_false, o_base, "untuned hash must remain bit-identical under pressure_hoist=false");
    assert_eq!(o_empty, o_base, "untuned hash must remain bit-identical under empty entry");
}
