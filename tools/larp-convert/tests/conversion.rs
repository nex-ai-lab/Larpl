#![cfg(unix)]

mod common;

use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Command, Output},
};

use common::{pe_fixture, sga_hal_fixture, sga_title_fixture, subrender_title_fixture};
use serde_json::Value;
use sha2::{Digest, Sha256};
use tempfile::TempDir;

const GUT: &str = r#"#!/bin/sh
set -eu
here=$(dirname "$0")
case "$1" in
    --version)
        echo 'scarlett-gut 0.1.0'
        ;;
    patch)
        test "$4" = --tls-mode && test "$5" = bake-thunks && test "$6" = --plan-out
        count=0
        if test "$#" = 9; then
            test "$8" = --detours && test -f "$9"
            count=1
        else
            test "$#" = 7
        fi
        cp "$here/exe.fixture" "$3"
        input=$(sha256sum "$2" | cut -d ' ' -f 1)
        output=$(sha256sum "$3" | cut -d ' ' -f 1)
        printf '{"input_sha256":"%s","output_sha256":"%s","tls_mode":"bake-thunks","tls_index0_patched":1,"detours_baked":%s}\n' "$input" "$output" "$count" > "$7"
        ;;
    verify)
        test "$#" = 5 && test "$4" = --plan && test -s "$5"
        echo '{"passed":true}'
        ;;
    *) exit 23 ;;
esac
"#;

const SUBRENDER_GUT: &str = r#"#!/bin/sh
set -eu
here=$(dirname "$0")
case "$1" in
    --version)
        echo 'scarlett-gut 0.1.0'
        ;;
    patch)
        test "$#" = 8 || exit 27
        test "$6" = --plan-out
        test "$8" = --bake-subrender-arrays
        cp "$here/exe.fixture" "$3"
        input=$(sha256sum "$2" | cut -d ' ' -f 1)
        output=$(sha256sum "$3" | cut -d ' ' -f 1)
        printf '{"input_sha256":"%s","output_sha256":"%s","tls_mode":"bake-thunks","tls_index0_patched":1,"subrender":%s}\n' \
            "$input" "$output" "$(cat "$here/plan.subrender")" > "$7"
        ;;
    verify)
        test "$#" = 5 && test "$4" = --plan && test -s "$5"
        printf '{"passed":true,"subrender":%s}\n' "$(cat "$here/report.subrender")"
        ;;
    *) exit 23 ;;
esac
"#;

const SUBRENDER: &str =
    r#"{"rva":8192,"capacity":8,"arrays":[{"name":"a"},{"name":"b"}],"displacements":5}"#;

const SHADER: &str = r#"#!/bin/sh
set -eu
here=$(dirname "$0")
digest=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
alias=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
case "$1" in
    --version)
        echo 'larp-shader-baker 0.1.0'
        ;;
    bake)
        test "$2" = --rpf && test -f "$3" && test "$4" = --out
        test "$6" = --profile && test "$7" = amd-rdna3 && test "$8" = --exe
        test -f "$9" && test "${10}" = --tune-table && test -f "${11}"
        test "${12}" = --catalog && test -f "${13}" && test "${14}" = --summary-out
        test "$#" = 15
        cp "$here/data.fixture" "$5/shaders.data"
        cp "$here/index.fixture" "$5/shaders.index"
        printf '{"profile_name":"amd-rdna3","build_digest":"%s","host_profile_digest":"%s","alias_build":"%s",
                 "alias_records_written":1,"skipped_learned":0,"quad_mask_helpers_written":1,"rect_list_helpers_written":2,
                 "variants_attempted":1,"variants_baked":1,"variants_failed":0,"variants_panicked":0,"pack_entries":5,"dropped_puts":0}\n' \
            "$digest" "$digest" "$alias" | tee "${15}"
        ;;
    verify)
        test "$2" = --pack && test -f "$3/shaders.index" && test "$4" = --sample-rpf
        test -f "$5" && test "$6" = --profile && test "$7" = amd-rdna3 && test "$8" = --exe
        test -f "$9" && test "${10}" = --tune-table && test -f "${11}"
        test "${12}" = --pipelines-bin && test -f "${13}" && test "${14}" = --compiler-free
        test "$#" = 14
        checked=1
        alias_hits=1
        helper_misses=0
        helper_inputs_missing=0
        compiler_free=true
        if test -f "$here/fault"; then
            case "$(cat "$here/fault")" in
                empty-coverage) checked=0 ;;
                wrong-alias-build) alias=$digest ;;
                missing-alias) alias_hits=0 ;;
                missing-helper) helper_misses=1 ;;
                missing-helper-input) helper_inputs_missing=1 ;;
                compiler-free-disabled) compiler_free=false ;;
                *) exit 26 ;;
            esac
        fi
        printf '{"profile_name":"amd-rdna3","build_digest":"%s","host_profile_digest":"%s","alias_build":"%s",
                 "pack_entries":5,"checked_variants":%s,"hits":%s,"misses":0,"refused_conversions":0,
                 "pack_corrupt_reads":0,"corrupt_records":0,"bad_sampler_numbering":0,"passed":true,"compiler_free":%s,
                 "aliases":{"checked":1,"hits":%s,"skipped_learned":0},
                 "helpers":{"expected":3,"hits":3,"quad_mask_hits":1,"rect_list_hits":2,"misses":%s,"differ":0,
                            "quad_mask_refused":0,"rect_list_refused":0,"inputs_missing":%s}}\n' \
            "$digest" "$digest" "$alias" "$checked" "$checked" "$compiler_free" "$alias_hits" "$helper_misses" "$helper_inputs_missing"
        ;;
    *) exit 24 ;;
esac
"#;

const ASSET: &str = r#"#!/bin/sh
set -eu
case "$1" in
    --version) echo 'larp-baker 0.1.0' ;;
    store-bake)
        test "$#" = 7 && test "$2" = --request-log && test -f "$3"
        test "$4" = --out && test "$5" != "" && test "$6" = --compress && test "$7" = none
        cp "$(dirname "$0")/texture.fixture" "$5"
        ;;
    *) exit 25 ;;
esac
"#;

struct Test {
    root: TempDir,
    game: PathBuf,
    tools: PathBuf,
    out: PathBuf,
}

impl Test {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let game = root.path().join("user's game");
        let tools = root.path().join("local tools");
        let out = root.path().join("converted files");
        fs::create_dir(&game).unwrap();
        fs::create_dir(&tools).unwrap();
        fs::write(game.join("scarlett.exe"), b"synthetic input").unwrap();
        fs::write(tools.join("larp_hal.dll"), pe_fixture(&[], true)).unwrap();
        fs::write(
            tools.join("exe.fixture"),
            pe_fixture(&["larp_hal.dll"], false),
        )
        .unwrap();
        script(&tools.join("scarlett-gut"), GUT);
        Self {
            root,
            game,
            tools,
            out,
        }
    }

    fn companions(&self) {
        fs::write(self.game.join("shaders.rpf"), b"synthetic corpus").unwrap();
        fs::write(self.tools.join("larp.exe"), pe_fixture(&[], false)).unwrap();
        script(&self.tools.join("alternate-shader"), SHADER);
        script(&self.tools.join("alternate-asset"), ASSET);
        let (data, index) = shader_files();
        fs::write(self.tools.join("data.fixture"), data).unwrap();
        fs::write(self.tools.join("index.fixture"), index).unwrap();
        fs::write(self.tools.join("texture.fixture"), texture_file()).unwrap();
        for name in ["req.jsonl", "pipeline.bin", "tune.json"] {
            fs::write(self.root.path().join(name), "{}").unwrap();
        }
    }

    fn convert(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_larp-convert"));
        cmd.arg("convert")
            .arg("--game-dir")
            .arg(&self.game)
            .arg("--tools-dir")
            .arg(&self.tools)
            .arg("--out-dir")
            .arg(&self.out);
        cmd
    }

    fn full_convert(&self) -> Output {
        self.convert()
            .args(["--gpu-profile", "amd-rdna3"])
            .arg("--shader-baker")
            .arg(self.tools.join("alternate-shader"))
            .arg("--asset-baker")
            .arg(self.tools.join("alternate-asset"))
            .arg("--nvtex-req")
            .arg(self.root.path().join("req.jsonl"))
            .arg("--tune-table")
            .arg(self.root.path().join("tune.json"))
            .arg("--pipelines-bin")
            .arg(self.root.path().join("pipeline.bin"))
            .output()
            .unwrap()
    }

    fn verify(&self) -> Output {
        Command::new(env!("CARGO_BIN_EXE_larp-convert"))
            .arg("verify")
            .arg("--out-dir")
            .arg(&self.out)
            .output()
            .unwrap()
    }
}

fn script(path: &Path, text: &str) {
    fs::write(path, text).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
}

fn shader_files() -> (Vec<u8>, Vec<u8>) {
    let mut data = vec![0_u8; 52];
    data[..16].copy_from_slice(b"larp packdata\0\0\0");
    data[16] = 1;

    let mut index = vec![0_u8; 52];
    index[..16].copy_from_slice(b"larp packidx\0\0\0\0");
    index[16] = 1;

    // One translation, one alias, and three helpers.
    for key in 0..5 {
        let mut record = [0_u8; 49];
        record[..4].copy_from_slice(b"LPKR");
        record[4] = key;
        record[36..40].copy_from_slice(&1_u32.to_le_bytes());
        let payload_crc = crc32fast::hash(&[0]);
        record[40..44].copy_from_slice(&payload_crc.to_le_bytes());
        let header_crc = crc32fast::hash(&record[..44]);
        record[44..48].copy_from_slice(&header_crc.to_le_bytes());

        let mut row = [0_u8; 52];
        row[..32].copy_from_slice(&record[4..36]);
        row[32..40].copy_from_slice(&(data.len() as u64).to_le_bytes());
        row[40..48].copy_from_slice(&record[36..44]);
        let row_crc = crc32fast::hash(&row[..48]);
        row[48..52].copy_from_slice(&row_crc.to_le_bytes());

        data.extend_from_slice(&record);
        index.extend_from_slice(&row);
    }
    (data, index)
}

fn texture_file() -> Vec<u8> {
    let mut bytes = vec![0; 64 + 12 + 160];
    bytes[..8].copy_from_slice(b"NVTEX1\0\0");
    bytes[8] = 1;
    bytes[16] = 1;
    bytes[24] = 64;
    bytes[32] = 172;
    bytes[64..68].copy_from_slice(b"NVIX");
    bytes[68] = 1;
    bytes
}

fn assert_ok(output: Output) {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn assert_error(output: Output, message: &str) {
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains(message), "{stderr}");
}

#[test]
fn full_conversion_verification_and_tamper_detection() {
    let t = Test::new();
    t.companions();
    fs::create_dir(&t.out).unwrap(); // published into an existing empty destination
    assert_ok(t.full_convert());
    assert_ok(t.verify());
    let title = t.out.join("larp.exe");
    let manifest_path = t.out.join("larp-manifest.json");
    let pristine = fs::read(&manifest_path).unwrap();
    let manifest: Value = serde_json::from_slice(&pristine).unwrap();
    assert_eq!(manifest["output_sha256"].as_object().unwrap().len(), 9);
    assert_eq!(manifest["pe_import_audit"]["hal_imports"], 1);
    let stats = &manifest["shaders"];
    assert_eq!(stats["hits"], 1);
    assert_eq!(stats["alias_build"], "b".repeat(64));
    assert_eq!(stats["alias_records_written"], 1);
    assert_eq!(stats["skipped_learned"], 0);
    assert_eq!(stats["quad_mask_helpers_written"], 1);
    assert_eq!(stats["rect_list_helpers_written"], 2);
    let launcher = fs::read_to_string(t.out.join("launch-larp.ps1")).unwrap();
    assert!(launcher.contains("Remove-Item Env:LARP_PC_DSTORAGE -ErrorAction SilentlyContinue"));
    assert!(!launcher.contains("$env:LARP_PC_DSTORAGE = '1'"));
    assert!(launcher.contains("user''s game"));
    assert!(launcher.contains("LARP_SHADER_PACK_ONLY = '1'"));
    assert!(launcher.contains("LARP_NVTEX_STORE = $env:LARP_NVTEX_PACK"));

    let original = fs::read(&title).unwrap();
    let mut tampered = original.clone();
    tampered[0x11ff] ^= 1;
    fs::write(&title, tampered).unwrap();
    assert_error(t.verify(), "larp.exe SHA-256 mismatch");
    fs::write(&title, original).unwrap();

    let mut tampered = pristine.clone();
    tampered.push(b' '); // valid JSON with one changed byte
    fs::write(&manifest_path, tampered).unwrap();
    assert_error(t.verify(), "larp-manifest.json SHA-256 mismatch");
    fs::write(&manifest_path, pristine).unwrap();

    for name in ["shaders.data", "shaders.index"] {
        let rel = format!("cache/shaders/{name}");
        let path = t.out.join(&rel);
        let original = fs::read(&path).unwrap();
        assert_eq!(
            manifest["output_sha256"][&rel],
            format!("{:x}", Sha256::digest(&original))
        );
        let mut tampered = original.clone();
        *tampered.last_mut().unwrap() ^= 1;
        fs::write(&path, tampered).unwrap();
        assert_error(t.verify(), &format!("{name} SHA-256 mismatch"));
        fs::write(path, original).unwrap();
    }
}

fn rename_to_legacy_install(out: &Path) {
    let mut manifest: Value = serde_json::from_slice(&fs::read(out.join("larp-manifest.json")).unwrap()).unwrap();
    let hashes = manifest["output_sha256"].as_object_mut().unwrap();
    for (current, legacy) in [
        ("larp.exe", "Native-VI.exe"),
        ("bin/larp.exe", "larp.exe"),
        ("larp_hal.dll", "native_vi_hal.dll"),
        ("launch-larp.ps1", "launch-native-vi.ps1"),
        ("Launch-Larp.cmd", "Launch-Native-VI.cmd"),
    ] {
        let hash = hashes.remove(current).unwrap();
        hashes.insert(legacy.to_owned(), hash);
        fs::rename(out.join(current), out.join(legacy)).unwrap();
    }
    let title = pe_fixture(&["native_vi_hal.dll"], false);
    hashes.insert("Native-VI.exe".to_owned(), format!("{:x}", Sha256::digest(&title)).into());
    fs::write(out.join("Native-VI.exe"), title).unwrap();
    let bytes = serde_json::to_vec_pretty(&manifest).unwrap();
    fs::write(out.join("native-vi-manifest.sha256"), format!("{:x}\n", Sha256::digest(&bytes))).unwrap();
    fs::write(out.join("native-vi-manifest.json"), bytes).unwrap();
    for name in ["larp-manifest.json", "larp-manifest.sha256"] {
        fs::remove_file(out.join(name)).unwrap();
    }
}

#[test]
fn a_hosted_runtime_sits_under_bin_and_never_replaces_the_converted_title() {
    let t = Test::new();
    t.companions();
    assert_ok(t.full_convert());
    let hosted = fs::read(t.tools.join("larp.exe")).unwrap();
    assert_eq!(fs::read(t.out.join("bin/larp.exe")).unwrap(), hosted);
    assert_ne!(fs::read(t.out.join("larp.exe")).unwrap(), hosted);
    let launcher = fs::read_to_string(t.out.join("launch-larp.ps1")).unwrap();
    assert!(launcher.contains(r"Join-Path $PSScriptRoot 'bin\larp.exe'"));
    fs::remove_file(t.out.join("bin/larp.exe")).unwrap();
    assert!(!t.verify().status.success());
}

#[test]
fn an_install_converted_under_the_old_names_still_verifies() {
    let t = Test::new();
    t.companions();
    assert_ok(t.full_convert());
    rename_to_legacy_install(&t.out);
    assert_ok(t.verify());
    fs::write(t.out.join("Native-VI.exe"), pe_fixture(&["larp_hal.dll"], false)).unwrap();
    assert_error(t.verify(), "Native-VI.exe SHA-256 mismatch");
}

#[test]
fn verify_requires_a_nonempty_alias_build_even_with_a_valid_manifest_checksum() {
    let t = Test::new();
    t.companions();
    assert_ok(t.full_convert());
    let path = t.out.join("larp-manifest.json");
    let mut manifest: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    manifest["shaders"]["alias_build"] = Value::String(" ".to_owned());
    let changed = serde_json::to_vec(&manifest).unwrap();
    fs::write(path, &changed).unwrap();
    fs::write(
        t.out.join("larp-manifest.sha256"),
        format!("{:x}\n", Sha256::digest(&changed)),
    )
    .unwrap();
    assert_error(t.verify(), "shader alias_build is empty");
}

#[test]
fn skip_shaders_runs_without_the_shader_inputs_or_tool() {
    let t = Test::new();
    assert_ok(
        t.convert()
            .arg("--skip-shaders")
            .arg("--skip-textures")
            .arg("--nvtex-req")
            .arg("does-not-exist")
            .output()
            .unwrap(),
    );
    assert_ok(t.verify());
    assert!(!t.out.join("cache").exists());
    let launcher = fs::read_to_string(t.out.join("launch-larp.ps1")).unwrap();
    assert!(launcher.contains("LARP_SHADER_PACK_ONLY = '0'"));
}

#[test]
fn sga_bake_requires_matching_hal_exports_and_records_the_count() {
    let test = Test::new();
    let detours = test.root.path().join("detours.json");
    fs::write(
        &detours,
        r#"[{"rva":"0xa1","expected_prologue_hex":"0000000000","hal_export_name":"nvi_sga_a1"}]"#,
    )
    .unwrap();
    fs::write(test.tools.join("exe.fixture"), sga_title_fixture()).unwrap();
    let hal = test.tools.join("larp_hal.dll");
    fs::write(&hal, sga_hal_fixture("wrong_export")).unwrap();
    let invoke = || {
        test.convert()
            .arg("--skip-shaders")
            .arg("--sga-detours")
            .arg(&detours)
            .output()
            .unwrap()
    };
    assert_error(invoke(), "missing export Name(\"nvi_sga_a1\")");
    assert!(!test.out.exists());
    fs::write(&hal, sga_hal_fixture("nvi_sga_a1")).unwrap();
    assert_ok(invoke());
    assert_ok(test.verify());
    let data = fs::read(test.out.join("larp-manifest.json")).unwrap();
    let manifest: Value = serde_json::from_slice(&data).unwrap();
    assert_eq!(manifest["sga_detours_baked"], 1);
}

fn subrender_test(plan: &str, report: &str, title: Vec<u8>) -> Test {
    let test = Test::new();
    script(&test.tools.join("scarlett-gut"), SUBRENDER_GUT);
    fs::write(test.tools.join("plan.subrender"), plan).unwrap();
    fs::write(test.tools.join("report.subrender"), report).unwrap();
    fs::write(test.tools.join("exe.fixture"), title).unwrap();
    test
}

fn bake_subrender(test: &Test) -> Output {
    test.convert()
        .args(["--skip-shaders", "--bake-subrender-arrays"])
        .output()
        .unwrap()
}

#[test]
fn subrender_bake_is_forwarded_only_on_request_and_recorded() {
    let test = subrender_test(SUBRENDER, SUBRENDER, subrender_title_fixture(0xc000_0040, 2));
    assert_error(
        test.convert().arg("--skip-shaders").output().unwrap(),
        "failed (exit status: 27)",
    );
    assert!(!test.out.exists());
    assert_ok(bake_subrender(&test));
    let verified = test.verify();
    assert!(
        String::from_utf8_lossy(&verified.stdout)
            .contains("Verified 2 relocated recording-thread arrays in .nvsr")
    );
    assert_ok(verified);
    let path = test.out.join("larp-manifest.json");
    let mut manifest: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(manifest["subrender_arrays_baked"], 2);

    manifest
        .as_object_mut()
        .unwrap()
        .remove("subrender_arrays_baked");
    let changed = serde_json::to_vec(&manifest).unwrap();
    fs::write(path, &changed).unwrap();
    fs::write(
        test.out.join("larp-manifest.sha256"),
        format!("{:x}\n", Sha256::digest(&changed)),
    )
    .unwrap();
    assert_error(test.verify(), ".nvsr section differs from the manifest");
}

#[test]
fn subrender_bake_is_off_by_default_and_leaves_the_manifest_without_its_key() {
    let test = Test::new();
    assert_ok(test.convert().arg("--skip-shaders").output().unwrap());
    let verified = test.verify();
    assert!(!String::from_utf8_lossy(&verified.stdout).contains(".nvsr"));
    assert_ok(verified);
    let manifest = fs::read_to_string(test.out.join("larp-manifest.json")).unwrap();
    assert!(!manifest.contains("subrender"));
}

#[test]
fn subrender_bake_rejects_a_plan_report_or_section_that_disagrees() {
    let three = r#"{"rva":8192,"capacity":8,"arrays":[{"name":"a"},{"name":"b"},{"name":"c"}],"displacements":5}"#;
    let moved = SUBRENDER.replace("8192", "8256");
    let wide = SUBRENDER.replace(r#""capacity":8"#, r#""capacity":16"#);
    let unaimed = SUBRENDER.replace(r#""displacements":5"#, r#""displacements":1"#);
    let title = || subrender_title_fixture(0xc000_0040, 2);
    for (plan, report, title, error) in [
        ("null", "null", title(), "does not match --bake-subrender-arrays"),
        (three, three, title(), "differs from the scarlett-gut plan"),
        (moved.as_str(), moved.as_str(), title(), "differs from the scarlett-gut plan"),
        (wide.as_str(), wide.as_str(), title(), "incomplete subrender bake"),
        (unaimed.as_str(), unaimed.as_str(), title(), "incomplete subrender bake"),
        (SUBRENDER, "null", title(), "verify subrender map differs from the plan"),
        (SUBRENDER, three, title(), "verify subrender map differs from the plan"),
        (SUBRENDER, SUBRENDER, subrender_title_fixture(0x6000_0020, 2), "invalid .nvsr data section"),
        (SUBRENDER, SUBRENDER, subrender_title_fixture(0x4000_0040, 2), "invalid .nvsr data section"),
        (SUBRENDER, SUBRENDER, pe_fixture(&["larp_hal.dll"], false), "differs from the scarlett-gut plan"),
    ] {
        let test = subrender_test(plan, report, title);
        assert_error(bake_subrender(&test), error);
        assert!(!test.out.exists(), "{error}");
    }
}

#[test]
fn an_unrequested_nvsr_section_is_refused() {
    let test = Test::new();
    fs::write(
        test.tools.join("exe.fixture"),
        subrender_title_fixture(0xc000_0040, 2),
    )
    .unwrap();
    assert_error(
        test.convert().arg("--skip-shaders").output().unwrap(),
        "has an unrequested .nvsr section",
    );
    assert!(!test.out.exists());
}

#[test]
fn verify_rejects_xbox_import_in_a_transitive_app_local_dll() {
    let test = Test::new();
    fs::write(
        test.tools.join("exe.fixture"),
        pe_fixture(&["larp_hal.dll", "First.dll"], false),
    ).unwrap();
    assert_ok(test.convert().arg("--skip-shaders").output().unwrap());
    fs::write(test.out.join("first.DLL"), pe_fixture(&["SECOND.dll"], true)).unwrap();
    fs::write(test.out.join("second.dll"), pe_fixture(&["kernel32.dll"], true)).unwrap();
    assert_ok(test.verify());
    fs::write(test.out.join("second.dll"), pe_fixture(&["XG.DLL"], true)).unwrap();
    assert_error(test.verify(), "second.dll imports Xbox platform DLL XG.DLL");
}

#[test]
fn direct_boot_rejects_partial_detours_before_publication() {
    let test = Test::new();
    fs::write(
        test.tools.join("sga_157_detours.json"),
        br#"[{"hal_export_name":"nvi_sga_a1"}]"#,
    ).unwrap();
    assert_error(
        test.convert().args(["--direct-boot", "--skip-shaders"]).output().unwrap(),
        "--direct-boot requires the full 157-slot SGA detour manifest",
    );
    assert!(!test.out.exists());
}

#[test]
fn dry_run_hashes_inputs_without_invoking_tools_or_writing_output() {
    let t = Test::new();
    script(&t.tools.join("scarlett-gut"), "#!/bin/sh\nexit 19\n");
    let output = t
        .convert()
        .args(["--skip-shaders", "--dry-run"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("title_exe SHA-256"));
    assert!(stdout.contains("DRY RUN"));
    assert!(!t.out.exists());

    let output = t.convert().arg("--dry-run").output().unwrap();
    assert_error(output, "larp-shader-baker");
    assert!(!t.out.exists());
}

#[test]
fn rejects_success_exit_without_complete_compiler_free_coverage_and_cleans_stage() {
    let t = Test::new();
    t.companions();
    for (fault, error) in [
        (
            "empty-coverage",
            "compiler-free shader aliases are incomplete",
        ),
        (
            "wrong-alias-build",
            "shader alias_build is empty or differs",
        ),
        (
            "missing-alias",
            "compiler-free shader aliases are incomplete",
        ),
        (
            "missing-helper",
            "compiler-free shader helpers are incomplete",
        ),
        (
            "missing-helper-input",
            "compiler-free shader helpers are incomplete",
        ),
        (
            "compiler-free-disabled",
            "did not run in compiler-free mode",
        ),
    ] {
        fs::write(t.tools.join("fault"), fault).unwrap();
        assert_error(t.full_convert(), error);
        assert!(!t.out.exists());
        assert!(fs::read_dir(t.root.path()).unwrap().all(|entry| {
            !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".larp-convert-")
        }));
    }
}

#[test]
fn refuses_nonempty_output_and_output_inside_git() {
    let t = Test::new();
    fs::create_dir(&t.out).unwrap();
    fs::write(t.out.join("keep.txt"), "keep").unwrap();
    assert_error(
        t.convert().arg("--skip-shaders").output().unwrap(),
        "must be absent or empty",
    );
    assert_eq!(fs::read_to_string(t.out.join("keep.txt")).unwrap(), "keep");

    fs::remove_file(t.out.join("keep.txt")).unwrap();
    fs::create_dir(t.root.path().join(".git")).unwrap();
    assert_error(
        t.convert().arg("--skip-shaders").output().unwrap(),
        "outside Git worktrees",
    );
}

#[test]
#[ignore = "set LARP_BAKER to the M5 companion binary"]
fn real_baker_directstorage_conversion_and_tamper_detection() {
    let t = Test::new();
    t.companions();
    let dir = t.root.path();
    let baker = std::env::var_os("LARP_BAKER").unwrap();
    fs::write(dir.join("synthetic"), vec![3u8; 65536]).unwrap();
    fs::write(dir.join("req.jsonl"),
        r#"{"file_path":"synthetic","raw_size":65536,"format":"BC7","width":128,"height":128,"mips":1,"swizzle_mode":"SW_64KB_S"}"#).unwrap();
    let mut key = Vec::new();
    for n in [1u64, 65536, 0, 0] { key.extend(n.to_le_bytes()); }
    for n in [65536u32, 0, 65536, 0] { key.extend(n.to_le_bytes()); }
    let hex: String = key.iter().map(|b| format!("{b:02x}")).collect();
    fs::write(dir.join("log.tsv"), format!("{hex}\tsynthetic\n")).unwrap();
    assert_ok(t.convert().args(["--skip-shaders", "--asset-baker"]).arg(baker)
        .args(["--nvtex2", "--nvtex-req"]).arg(dir.join("req.jsonl"))
        .arg("--nvds-req").arg(dir.join("log.tsv")).output().unwrap());
    assert_ok(t.verify());
    let launcher = fs::read_to_string(t.out.join("launch-larp.ps1")).unwrap();
    assert!(launcher.contains("$env:LARP_PC_DSTORAGE = '1'"));
    assert!(!launcher.contains("Remove-Item Env:LARP_PC_DSTORAGE"));
    assert!(launcher.contains("$env:LARP_NVDS_PACK = Join-Path"));
    assert!(launcher.contains("$env:LARP_NVTEX_STORE ="));
    for name in ["cache/nvtex/pack.nvtex", "assets/nvds.pack", "assets/nvds.index"] {
        let path = t.out.join(name);
        let original = fs::read(&path).unwrap();
        fs::write(&path, &original[..original.len()-1]).unwrap();
        assert_error(t.verify(), &format!("{name} SHA-256 mismatch"));
        fs::write(&path, &original).unwrap();
    }
}

#[test]
fn hosted_mode_rejects_keep_index0_and_verify_blocks_tampered_manifest() {
    let test = Test::new();
    // Hosted mode with explicit --tls-mode keep-index0 must fail closed.
    assert_error(
        test.convert()
            .args(["--tls-mode", "keep-index0", "--skip-shaders", "--dry-run"])
            .output()
            .unwrap(),
        "--tls-mode keep-index0 requires --direct-boot",
    );

    // Hosted mode dry-run defaults to --tls-mode bake-thunks.
    let hosted_dry = test
        .convert()
        .args(["--skip-shaders", "--dry-run"])
        .output()
        .unwrap();
    assert!(hosted_dry.status.success(), "{hosted_dry:?}");
    assert!(
        String::from_utf8_lossy(&hosted_dry.stdout).contains("--tls-mode bake-thunks"),
        "hosted dry-run must use bake-thunks"
    );

    // Tampered manifest with direct_boot=false and tls_mode=keep-index0 must be refused by verify.
    assert_ok(test.convert().args(["--skip-shaders"]).output().unwrap());
    let manifest_path = test.out.join("larp-manifest.json");
    let mut doc: Value = serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    doc["flags"]["tls_mode"] = Value::String("keep-index0".to_owned());
    let raw = serde_json::to_vec_pretty(&doc).unwrap();
    let hash = format!("{:x}", Sha256::digest(&raw));
    fs::write(&manifest_path, &raw).unwrap();
    fs::write(test.out.join("larp-manifest.sha256"), format!("{hash}\n")).unwrap();
    assert_error(
        test.verify(),
        "manifest TLS mode \"keep-index0\" is invalid for direct_boot=false",
    );
}
