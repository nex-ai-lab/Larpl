use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_shader::emit;

static LISTINGS: AtomicUsize = AtomicUsize::new(0);

const MEETING: &str = "call void @dx.op.barrier(i32 80, i32 9)";

const FIXED: [(&str, usize); 7] = [
    ("002e93a6cc2aa355", 1),
    ("0e64f14fae060d04", 5),
    ("559d9f0184e15fe3", 4),
    ("96ccb14ef981fd85", 5),
    ("d3c330847c597f3c", 1),
    ("dbdbf36298727135", 1),
    ("ecbdc68c0c21db6f", 1),
];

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

fn corpus() -> PathBuf {
    PathBuf::from(std::env::var_os("LARP_TEST_LDS_RACE_DIR").expect("LARP_TEST_LDS_RACE_DIR"))
}

fn translated(container: &Path) -> Vec<u8> {
    let bytes = std::fs::read(container).expect("read container");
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

fn listing(hash: &str) -> String {
    let dxil = translated(&corpus().join(format!("{hash}.dxbc")));
    let unique = LISTINGS.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("larp-lds-race-{hash}-{}-{unique}.dxil", std::process::id()));
    std::fs::write(&path, dxil).expect("write emitted DXIL");
    let result = Command::new("dxc").arg("-dumpbin").arg(&path).output();
    std::fs::remove_file(&path).expect("remove emitted DXIL");
    let output = result.expect("run dxc from PATH");
    assert!(output.status.success(), "dxc -dumpbin: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8(output.stdout).expect("DXIL listing")
}

fn lds_access(line: &str) -> bool {
    line.contains("addrspace(3)") && !line.contains("getelementptr")
}

fn lds_write(line: &str) -> bool {
    lds_access(line) && (line.trim_start().starts_with("store ") || line.contains("atomicrmw ") || line.contains("cmpxchg "))
}

fn lds_read(line: &str) -> bool {
    lds_access(line) && (line.contains(" = load ") || line.contains(" = atomicrmw ") || line.contains(" = cmpxchg "))
}

fn meetings(lines: &[&str]) -> Vec<usize> {
    lines.iter().enumerate().filter(|(_, l)| l.contains(MEETING)).map(|(i, _)| i).collect()
}

fn next_lds_access_in_block<'a>(lines: &[&'a str], from: usize) -> Option<&'a str> {
    lines[from + 1..].iter().take_while(|l| !l.trim().is_empty()).find(|l| lds_access(l)).copied()
}

fn pointer_of(access: &str) -> &str {
    access.rsplit("addrspace(3)* ").next().and_then(|p| p.split(',').next()).expect("LDS pointer")
}

fn address_of<'a>(lines: &[&'a str], pointer: &str) -> Option<&'a str> {
    let definition = format!("  {pointer} = getelementptr ");
    lines.iter().find(|l| l.starts_with(&definition)).and_then(|l| l.split_once(" = ")).map(|(_, address)| address)
}

const MERGE_READS: [&str; 5] = [
    "002e93a6cc2aa355",
    "0e64f14fae060d04",
    "559d9f0184e15fe3",
    "96ccb14ef981fd85",
    "dbdbf36298727135",
];

const SLOT_512: [&str; 2] = ["002e93a6cc2aa355", "dbdbf36298727135"];

#[test]
#[ignore = "requires LARP_TEST_LDS_RACE_DIR with the title's containers and dxc on PATH"]
fn every_one_wave_lds_race_meets_between_its_write_and_its_read() {
    for (hash, expected) in FIXED {
        let text = listing(hash);
        let lines: Vec<&str> = text.lines().collect();
        let at = meetings(&lines);
        assert_eq!(at.len(), expected, "{hash}: {at:?}");
        for b in at {
            assert!(lines[..b].iter().any(|l| lds_write(l)), "{hash}: no LDS write before the meeting on line {b}");
            assert!(lines[b..].iter().any(|l| lds_read(l)), "{hash}: no LDS read after the meeting on line {b}");
        }
    }
}

#[test]
#[ignore = "requires LARP_TEST_LDS_RACE_DIR with the title's containers and dxc on PATH"]
fn the_shadow_checkerboard_meets_at_the_merge_before_reading_its_lane_zero_slot() {
    let text = listing("559d9f0184e15fe3");
    let lines: Vec<&str> = text.lines().collect();
    let merge = meetings(&lines)
        .into_iter()
        .find(|&b| {
            lines[b + 1].contains("addrspace(3)* @lds, i32 0, i32 0")
                && lines[b + 2].contains(" = load i32, i32 addrspace(3)* ")
        })
        .expect("a meeting right before the read of LDS dword 0");
    let label = lines[merge - 1];
    assert!(label.starts_with("; <label>:"), "{label}");
    let preds = label.split_once("preds = ").expect("merge predecessors").1;
    assert!(preds.split(", ").count() > 1, "{label}");
}

#[test]
#[ignore = "requires LARP_TEST_LDS_RACE_DIR with the title's containers and dxc on PATH"]
fn merge_meetings_come_right_before_the_lds_read_in_their_block() {
    for hash in MERGE_READS {
        let text = listing(hash);
        let lines: Vec<&str> = text.lines().collect();
        let reads: Vec<&str> = meetings(&lines).into_iter().filter_map(|b| next_lds_access_in_block(&lines, b)).collect();
        assert!(reads.iter().any(|l| lds_read(l)), "{hash}: no meeting directly ahead of an LDS read: {reads:?}");
        assert!(reads.iter().all(|l| lds_read(l)), "{hash}: a meeting directly ahead of an LDS write: {reads:?}");
        if SLOT_512.contains(&hash) {
            let read = reads.iter().find(|l| lds_read(l)).expect("read");
            let address = address_of(&lines, pointer_of(read)).expect("read address");
            assert!(address.ends_with("@lds, i32 0, i32 512"), "{hash}: {address}");
            let written = lines.iter().any(|l| lds_write(l) && l.trim_start().starts_with("store ") && address_of(&lines, pointer_of(l)) == Some(address));
            assert!(written, "{hash}: no store to the slot the merge reads");
        }
    }
}
