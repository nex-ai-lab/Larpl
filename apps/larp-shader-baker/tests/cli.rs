#![cfg(windows)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use larp_gpu::shader_cache::pc::PC_SHADER_MAGIC;
use larp_shader_abi::pc::pc_exact_raw_dword_bounds;
use serde_json::Value;

const RTX_5090_POLICY: &str = "0x1fa366";
const DATA_HEADER: usize = 52;
const RECORD_HEADER: usize = 48;
const RECORD_TAG: usize = 32;

fn baker() -> Command {
    let program = std::env::var_os("SHADER_BAKER_EXE").unwrap_or_else(|| env!("CARGO_BIN_EXE_larp-shader-baker").into());
    let mut command = Command::new(program);
    command.env_remove("LARP_SHADER_D2");
    command
}

fn json(output: &Output) -> Value {
    serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|why| panic!("{why}: {}", String::from_utf8_lossy(&output.stderr)))
}

fn keys(command: &mut Command) -> Value {
    let output = command.output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    json(&output)
}

fn windows_pc() -> bool {
    pc_exact_raw_dword_bounds()
}

#[test]
fn an_offline_profile_keys_like_windows_or_is_refused() {
    let output = baker().args(["dump-profile", "--profile", "rtx5090"]).output().unwrap();
    assert_eq!(output.status.success(), windows_pc());
    if !windows_pc() {
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8_lossy(&output.stderr).contains("--profile auto"));
        return;
    }
    let keys = json(&output);
    assert_eq!(keys["feature_policy"], RTX_5090_POLICY);
    assert_eq!(keys["raw_check"], "LoopG1G2");
    assert_eq!((&keys["exact_raw_dword_bounds"], &keys["static_views"]), (&true.into(), &true.into()));
    assert_eq!(keys["record_format"].as_str().map(str::as_bytes), Some(&PC_SHADER_MAGIC[..]));
}

#[test]
fn settings_that_change_shaders_change_the_keys_and_inherited_ones_do_not() {
    let plain = keys(baker().arg("dump-profile"));
    let build = |keys: &Value| keys["build_digest"].clone();
    let host = |keys: &Value| keys["host_profile_digest"].clone();
    assert_eq!(plain["profile_name"], "auto");
    assert!(plain["adapter"].as_str().is_some_and(|name| !name.is_empty() && !name.contains('\0')));

    let inherited = keys(baker().arg("dump-profile").env("LARP_SHADER_D2", "0"));
    assert_eq!(inherited, plain);
    let kept = keys(baker().args(["dump-profile", "--inherit-env"]).env("LARP_SHADER_D2", "0"));
    assert_ne!(build(&kept), build(&plain));
    let named = keys(baker().args(["dump-profile", "--switch", "LARP_SHADER_D2=0", "--switch", "LARP_LOG_FILE=a.log"]));
    assert_eq!((build(&named), host(&named)), (build(&kept), host(&kept)));
    assert_eq!(named["switches"], serde_json::json!({"LARP_SHADER_D2": "0"}));
    assert!(!baker().args(["dump-profile", "--switch", "LARP_SHADER_D2"]).status().unwrap().success());

    let filtered = keys(baker().args(["dump-profile", "--no-aniso16"]));
    assert_ne!(build(&filtered), build(&plain));
    let hdr = keys(baker().args(["dump-profile", "--hdr"]));
    assert_eq!(hdr["hdr"], true);
    assert_eq!(build(&hdr), build(&plain));
    assert_ne!(host(&hdr), host(&plain));
}

#[test]
fn a_profile_file_describes_another_pc() {
    if !windows_pc() {
        return;
    }
    let path = std::env::temp_dir().join(format!("shader-baker-profile-{}.json", std::process::id()));
    let profile = serde_json::json!({
        "name": "desk", "max_wave": 64, "host_nvidia": false, "host_blackwell": false, "host_nvidia_windows": false,
        "host_amd": true, "host_native_16bit": true, "ray_queries": true, "triangle_positions": "pool",
        "mesh_shaders": false, "switches": {"LARP_SHADER_D2": "0"},
    });
    std::fs::write(&path, profile.to_string()).unwrap();
    let desk = keys(baker().args(["dump-profile", "--profile"]).arg(&path));
    let amd = keys(baker().args(["dump-profile", "--profile", "amd-rdna3"]));
    std::fs::remove_file(path).unwrap();
    assert_eq!(desk["profile_name"], "desk");
    assert_eq!((&desk["feature_policy"], &amd["feature_policy"]), (&"0xb0366".into(), &"0xba366".into()));
    assert_ne!(desk["build_digest"], amd["build_digest"]);
}

struct Game {
    dir: PathBuf,
    rpf: PathBuf,
    exe: PathBuf,
    profile: &'static str,
}

impl Game {
    fn pack(&self) -> PathBuf {
        self.dir.join("pack")
    }

    fn run(&self, action: &str, rpf_flag: &str, pack_flag: &str) -> Output {
        baker()
            .args([action, "--profile", self.profile, rpf_flag])
            .arg(&self.rpf)
            .arg("--exe")
            .arg(&self.exe)
            .arg("--manifest")
            .arg(self.dir.join("passes.txt"))
            .arg(pack_flag)
            .arg(self.pack())
            .output()
            .unwrap()
    }

    fn verify(&self) -> Output {
        self.run("verify", "--sample-rpf", "--pack")
    }

    fn damaged(&self, name: &str, damage: impl FnOnce(&mut Vec<u8>)) -> Output {
        let path = self.pack().join(name);
        let whole = std::fs::read(&path).unwrap();
        let mut bytes = whole.clone();
        damage(&mut bytes);
        std::fs::write(&path, bytes).unwrap();
        let output = self.verify();
        std::fs::write(&path, whole).unwrap();
        output
    }
}

fn first_stage_lines(manifest: &str) -> String {
    let mut lines: Vec<&str> = manifest.lines().step_by(40).collect();
    lines.extend(manifest.lines().filter(|line| line.contains("rectangles")).take(2));
    lines.join("\n")
}

#[test]
#[ignore = "needs SHADER_BAKER_RPF and SHADER_BAKER_TITLE_EXE"]
fn a_baked_pack_reads_back_and_a_damaged_one_does_not() {
    let input = |name: &str| PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name} is not set")));
    let dir = std::env::temp_dir().join(format!("shader-baker-pack-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("passes.txt"), first_stage_lines(include_str!("../src/passes.txt"))).unwrap();
    let game = Game {
        rpf: input("SHADER_BAKER_RPF"),
        exe: input("SHADER_BAKER_TITLE_EXE"),
        profile: if windows_pc() { "rtx5090" } else { "auto" },
        dir,
    };

    let baked = game.run("bake", "--rpf", "--out");
    let summary = json(&baked);
    assert!(baked.status.success(), "{summary}");
    assert_eq!(summary["variants_baked"], summary["variants_attempted"]);
    assert_eq!(summary["records"]["legacy"], 0);
    assert!(!game.run("bake", "--rpf", "--out").status.success());

    let read = game.verify();
    let report = json(&read);
    assert!(read.status.success(), "{report}");
    assert_eq!((&report["passed"], &report["misses"]), (&true.into(), &0.into()));
    for key in ["build_digest", "host_profile_digest", "alias_build", "pack_entries"] {
        assert_eq!(report[key], summary[key], "{key}");
    }
    assert_eq!(report["hits"], summary["variants_baked"]);

    let first_record = DATA_HEADER + RECORD_HEADER + RECORD_TAG;
    let legacy = game.damaged("shaders.data", |bytes| bytes[first_record..first_record + 4].copy_from_slice(b"VSH4"));
    assert!(!legacy.status.success());
    let flipped = game.damaged("shaders.data", |bytes| bytes[first_record + 200] ^= 1);
    assert!(!flipped.status.success());
    let shorter = game.damaged("shaders.index", |bytes| bytes.truncate(bytes.len() - DATA_HEADER));
    assert!(!shorter.status.success());
    assert!(game.verify().status.success());

    std::fs::remove_dir_all(Path::new(&game.dir)).unwrap();
}
