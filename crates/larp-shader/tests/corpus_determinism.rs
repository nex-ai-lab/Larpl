use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

const TEST_NAME: &str = "corpus_translation_is_byte_identical_across_processes";
const CHILD_OUT: &str = "LARP_DETERMINISM_CHILD_OUT";
const CHILD_THREADS: &str = "LARP_DETERMINISM_CHILD_THREADS";
const CHILD_REVERSE: &str = "LARP_DETERMINISM_CHILD_REVERSE";

fn set_host(name: &str) {
    match name {
        "w32nv" => {
            larp_shader::emit::set_host_native_16bit(true);
            larp_shader::emit::set_host_nvidia_windows(true);
            larp_shader::emit::set_host_max_wave(32);
            larp_shader::emit::set_host_nvidia(true);
            larp_shader::emit::set_view_heap_limit(999_999);
            larp_shader::emit::set_view_title_limit(1_000_000 - (2 + (1 << 17) + (1 << 18)));
        }
        "w64" => {
            larp_shader::emit::set_host_native_16bit(true);
            larp_shader::emit::set_host_max_wave(64);
            larp_shader::emit::set_host_nvidia(false);
        }
        "default" => {}
        other => panic!("LARP_DETERMINISM_HOST={other}"),
    }
}

fn corpus(dir: &Path) -> Vec<PathBuf> {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("dxbc"))
        .collect();
    entries.sort();
    entries
}

fn translate_all(entries: &[PathBuf], threads: usize) -> Vec<String> {
    let next = AtomicUsize::new(0);
    let lines = Mutex::new(Vec::with_capacity(entries.len()));
    std::thread::scope(|s| {
        for _ in 0..threads {
            std::thread::Builder::new()
                .stack_size(256 << 20)
                .spawn_scoped(s, || {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(path) = entries.get(i) else { break };
                        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
                        let line = match larp_shader::emit::translate(&std::fs::read(path).unwrap()) {
                            Ok(out) => format!("{stem}\tOK\t{}\t{}", out.dxil.len(), blake3::hash(&out.dxil).to_hex()),
                            Err(e) => format!("{stem}\tERR\t0\t{e}"),
                        };
                        lines.lock().unwrap().push(line);
                    }
                })
                .unwrap();
        }
    });
    let mut lines = lines.into_inner().unwrap();
    lines.sort();
    lines
}

fn run_child(out: &Path, threads: usize, reverse: bool) -> std::process::Child {
    Command::new(std::env::current_exe().unwrap())
        .args([TEST_NAME, "--exact", "--nocapture", "--test-threads=1"])
        .env(CHILD_OUT, out)
        .env(CHILD_THREADS, threads.to_string())
        .env(CHILD_REVERSE, if reverse { "1" } else { "0" })
        .spawn()
        .expect("spawn determinism child")
}

#[test]
fn corpus_translation_is_byte_identical_across_processes() {
    let Some(dir) = std::env::var_os("LARP_DETERMINISM_CORPUS").map(PathBuf::from) else {
        eprintln!("skipping cross-process determinism: LARP_DETERMINISM_CORPUS unset");
        return;
    };
    set_host(std::env::var("LARP_DETERMINISM_HOST").as_deref().unwrap_or("default"));
    let mut entries = corpus(&dir);
    if let Some(out) = std::env::var_os(CHILD_OUT) {
        if std::env::var(CHILD_REVERSE).as_deref() == Ok("1") {
            entries.reverse();
        }
        let threads = std::env::var(CHILD_THREADS).ok().and_then(|s| s.parse().ok()).unwrap_or(1);
        std::fs::write(out, translate_all(&entries, threads).join("\n") + "\n").unwrap();
        return;
    }
    assert!(!entries.is_empty(), "no .dxbc files in {}", dir.display());
    let scratch = std::env::temp_dir().join(format!("larp-determinism-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).unwrap();
    let outs = [scratch.join("a.tsv"), scratch.join("b.tsv")];
    let mut children = [run_child(&outs[0], 12, false), run_child(&outs[1], 5, true)];
    for child in &mut children {
        assert!(child.wait().unwrap().success(), "determinism child failed");
    }
    let [a, b] = outs.map(|p| std::fs::read_to_string(p).unwrap());
    let (a, b): (Vec<&str>, Vec<&str>) = (a.lines().collect(), b.lines().collect());
    assert_eq!(a.len(), entries.len(), "first process skipped shaders");
    assert_eq!(b.len(), entries.len(), "second process skipped shaders");
    let differing: Vec<String> = a
        .iter()
        .zip(&b)
        .filter(|(x, y)| x != y)
        .map(|(x, y)| format!("{x}\n  vs {y}"))
        .collect();
    std::fs::remove_dir_all(&scratch).ok();
    assert!(differing.is_empty(), "{} of {} shaders differ across processes:\n{}", differing.len(), a.len(), differing.join("\n"));
    eprintln!("cross-process determinism: {} shaders byte-identical", a.len());
}
