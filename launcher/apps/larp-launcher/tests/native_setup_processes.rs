#![cfg(unix)]

use larp_launcher::{
    launch,
    native_setup::{
        CONVERTER, HAL_DLL, PACKS_DIR, PE_TOOL, ProcessRunner, RUNTIME_DLL, SOURCE_EXE,
        SetupCancelled, SetupRequest, SetupStatus, TEXTURE_BAKER, TOOLS_DIR, Tool, ToolCommand,
        ToolRunner, ToolStream, run_setup, setup_status,
    },
};
use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::Path,
    sync::{
        Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

const CONVERTER_SCRIPT: &str = r#"#!/bin/sh
set -e
action=$1
while [ $# -gt 0 ]; do
  case $1 in
    --game-dir) game=$2 ;;
    --tools-dir) tools=$2 ;;
    --out-dir) out=$2 ;;
    --runtime-dll) runtime=$2 ;;
  esac
  shift
done
hash() { sha256sum "$1" | cut -d ' ' -f 1; }
case $action in
  --version) echo "larp-convert 0.1.0" ;;
  verify) test "$(cat "$out/larp-manifest.sha256")" = "$(hash "$out/larp-manifest.json")" ;;
  convert)
    mkdir -p "$out"
    test -z "$(ls -A "$out")"
    cp -p "$game/scarlett.exe" "$out/larp.exe"
    cp "$tools/larp_hal.dll" "$runtime" "$out/"
    echo "$game" > "$out/larp-game-dir.txt"
    cat > "$out/larp-manifest.json" <<END
{"schema_version":1,
"input_sha256":{"title_exe":"$(hash "$game/scarlett.exe")"},
"output_sha256":{"larp.exe":"$(hash "$out/larp.exe")",
"larp_hal.dll":"$(hash "$out/larp_hal.dll")",
"larp_runtime.dll":"$(hash "$out/larp_runtime.dll")"},
"flags":{"direct_boot":true,"skip_shaders":true}}
END
    hash "$out/larp-manifest.json" > "$out/larp-manifest.sha256"
    echo "[5/5] done" ;;
esac
"#;

const TEXTURE_SCRIPT: &str = r#"#!/bin/sh
set -e
case $1 in
  --version) echo "larp-baker 0.1.0" ;;
  ttpf-bake)
    mkdir -p "$5/deep folder"
    echo pack > "$5/deep folder/a.txp"
    echo "baked deep folder/a.ttpf textures=1 units=1 linear_bytes=1 packed_bytes=1" ;;
  verify-pack) grep -q pack "$3" ;;
esac
"#;

const GAME_SCRIPT: &str = "#!/bin/sh\necho \"count=$#\"\necho \"cwd=$(pwd -P)\"\nenv\nexit 9\n";

fn alone() -> MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner)
}

fn put(path: &Path, bytes: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, bytes).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

fn script(dir: &Path, body: &str) -> ToolCommand {
    let program = dir.join("a tool.sh");
    put(&program, &format!("#!/bin/sh\n{body}\n"));
    ToolCommand {
        tool: Tool::Converter,
        program,
        args: vec!["two words".into(), "it's".into()],
        working_dir: dir.to_path_buf(),
    }
}

#[test]
fn setup_and_play_work_through_real_processes() {
    let _alone = alone();
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().canonicalize().unwrap();
    let root = base.join("Direct Launch Install");
    let source = base.join("Source Drive").join("Target Title Files");
    for (name, bytes) in [
        (CONVERTER, CONVERTER_SCRIPT),
        (TEXTURE_BAKER, TEXTURE_SCRIPT),
        (PE_TOOL, "tool"),
        (HAL_DLL, "hal"),
        (RUNTIME_DLL, "runtime"),
    ] {
        put(&root.join(TOOLS_DIR).join(name), bytes);
    }
    for (name, bytes) in [
        (SOURCE_EXE, GAME_SCRIPT),
        ("MicrosoftGame.config", "<Game/>"),
        ("shaders.rpf", "shaders"),
        ("common.rpf", "content"),
        ("deep folder/a.ttpf", "textures"),
    ] {
        put(&source.join(name), bytes);
    }

    let report = run_setup(
        &SetupRequest::new(&root, &source),
        &ProcessRunner,
        &AtomicBool::new(false),
        &mut |_| {},
    )
    .unwrap();
    assert!(report.converted);
    assert_eq!((report.textures_baked, report.texture_packs), (1, 1));
    assert_eq!(setup_status(&root), SetupStatus::Ready);

    assert_eq!(launch::play(&root, None).unwrap(), 9);
    let log = fs::read_dir(root.join("logs"))
        .unwrap()
        .map(|entry| fs::read_to_string(entry.unwrap().path()).unwrap_or_default())
        .find(|log| log.contains("count="))
        .unwrap();
    let lines: Vec<_> = log.lines().collect();
    for line in [
        "count=0".to_owned(),
        format!("cwd={}", root.display()),
        format!("LARP_GAME_DIR={}", source.display()),
        format!("LARP_TTPF_PACKS={}", root.join(PACKS_DIR).display()),
        "LARP_SHADER_PACK_ONLY=0".into(),
    ] {
        assert!(lines.contains(&line.as_str()), "{line}\n{log}");
    }
}

#[test]
fn output_arguments_and_exit_codes_reach_the_caller() {
    let _alone = alone();
    let dir = tempfile::tempdir().unwrap();
    let command = script(
        dir.path(),
        "echo \"$#:$1:$2\"; echo problem >&2; printf unterminated; exit 7",
    );
    let mut lines = Vec::new();
    let exit = ProcessRunner
        .run(&command, &AtomicBool::new(false), &mut |stream, line| {
            lines.push((stream, line.to_owned()))
        })
        .unwrap();
    assert_eq!(exit.code, Some(7));
    lines.sort_by_key(|(stream, _)| *stream == ToolStream::Stderr);
    assert_eq!(
        lines,
        [
            (ToolStream::Stdout, "2:two words:it's".to_owned()),
            (ToolStream::Stdout, "unterminated".to_owned()),
            (ToolStream::Stderr, "problem".to_owned()),
        ]
    );
}

#[test]
fn cancelling_stops_the_process() {
    let _alone = alone();
    let dir = tempfile::tempdir().unwrap();
    let command = script(dir.path(), "echo $$; exec sleep 60");
    let cancel = AtomicBool::new(false);
    let started = Instant::now();
    let mut pid = String::new();
    let error = ProcessRunner
        .run(&command, &cancel, &mut |_, line| {
            pid = line.to_owned();
            cancel.store(true, Ordering::Relaxed)
        })
        .unwrap_err();
    assert!(error.is::<SetupCancelled>());
    assert!(started.elapsed() < Duration::from_secs(20));
    let alive = std::process::Command::new("kill")
        .args(["-0", &pid])
        .output()
        .unwrap();
    assert!(!alive.status.success(), "{pid} is still running");
}

#[test]
fn a_tool_that_cannot_start_is_named() {
    let _alone = alone();
    let dir = tempfile::tempdir().unwrap();
    let command = ToolCommand {
        program: dir.path().join(CONVERTER),
        ..script(dir.path(), "")
    };
    let error = ProcessRunner
        .run(&command, &AtomicBool::new(false), &mut |_, _| {})
        .unwrap_err();
    assert!(format!("{error:#}").contains(CONVERTER), "{error:#}");
}
