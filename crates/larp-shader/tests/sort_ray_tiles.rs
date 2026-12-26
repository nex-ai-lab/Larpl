use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_shader::emit;

static LISTINGS: AtomicUsize = AtomicUsize::new(0);

const SORTS: [(&str, u32, u32, u32); 2] = [("a1bf269d5b19f025", 640, 681, 937), ("b1317a69b11072be", 640, 640, 896)];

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

fn translated(container: &Path, fast_scan: bool) -> Vec<u8> {
    let bytes = std::fs::read(container).expect("read container");
    std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(move || {
            on_an_nvidia_windows_wave32_host();
            emit::with_f1_fast_scan(fast_scan, || emit::translate(&bytes).expect("translate").dxil)
        })
        .expect("spawn")
        .join()
        .expect("join")
}

fn listing(hash: &str) -> String {
    listing_with(hash, true)
}

fn listing_with(hash: &str, fast_scan: bool) -> String {
    disassembled(hash, translated(&corpus().join(format!("{hash}.dxbc")), fast_scan))
}

fn disassembled(hash: &str, dxil: Vec<u8>) -> String {
    let unique = LISTINGS.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("larp-sort-ray-tiles-{hash}-{}-{unique}.dxil", std::process::id()));
    std::fs::write(&path, dxil).expect("write emitted DXIL");
    let result = Command::new("dxc").arg("-dumpbin").arg(&path).output();
    std::fs::remove_file(&path).expect("remove emitted DXIL");
    let output = result.expect("run dxc from PATH");
    assert!(output.status.success(), "dxc -dumpbin: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8(output.stdout).expect("DXIL listing")
}

fn definitions(text: &str) -> HashMap<&str, &str> {
    text.lines()
        .filter_map(|l| l.trim_start().split_once(" = "))
        .filter(|(name, _)| name.starts_with('%'))
        .map(|(name, rest)| (name, rest.split(" ; ").next().unwrap_or(rest)))
        .collect()
}

fn operands(rest: &str) -> Vec<&str> {
    rest.split(|c: char| !(c.is_ascii_alphanumeric() || c == '%' || c == '_' || c == '.'))
        .filter(|t| t.starts_with('%') && t.len() > 1)
        .collect()
}

fn clamped<'a>(defs: &HashMap<&'a str, &'a str>, rest: &str, title: u32) -> bool {
    let Some(args) = rest.strip_prefix("select i1 ") else { return false };
    let parts: Vec<&str> = args.split(", ").collect();
    let [cond, index, zero] = parts[..] else { return false };
    let (Some(index), true) = (index.strip_prefix("i32 "), zero == "i32 0") else { return false };
    defs.get(cond).is_some_and(|c| *c == format!("icmp ult i32 {index}, {title}"))
}

fn carried(rest: &str) -> Vec<&str> {
    match rest.strip_prefix("select i1 ") {
        Some(args) => args.split(", ").skip(1).filter_map(|a| a.strip_prefix("i32 ")).filter(|a| a.starts_with('%')).collect(),
        None => operands(rest),
    }
}

fn group_derived<'a>(defs: &HashMap<&'a str, &'a str>, title: u32) -> HashSet<&'a str> {
    let mut found: HashSet<&str> =
        defs.iter().filter(|(_, rest)| rest.contains("@dx.op.groupId")).map(|(name, _)| *name).collect();
    assert!(!found.is_empty(), "no group id");
    let mut before = 0;
    while found.len() != before {
        before = found.len();
        for (&name, &rest) in defs {
            let made = ["load ", "call ", "phi "].iter().all(|p| !rest.starts_with(p)) && !clamped(defs, rest, title);
            if made && carried(rest).iter().any(|o| found.contains(o)) {
                found.insert(name);
            }
        }
    }
    found
}

fn lds_index(rest: &str) -> Option<&str> {
    (rest.starts_with("getelementptr ") && rest.contains("@lds, i32 0, i32 %"))
        .then(|| rest.rsplit(", i32 ").next())
        .flatten()
}

fn uses<'a>(text: &'a str, name: &str) -> Vec<&'a str> {
    text.lines()
        .map(str::trim_start)
        .filter(|l| operands(l.split_once(" = ").map_or(*l, |(_, r)| r)).contains(&name))
        .collect()
}

#[test]
#[ignore = "requires LARP_TEST_LDS_RACE_DIR with the title's containers and dxc on PATH"]
fn the_sorts_scan_their_histograms_with_host_wave_operations_behind_a_meeting() {
    for (hash, _, dwords, _) in SORTS {
        let text = listing(hash);
        let (scans, unmet) = host_scans(&text);
        assert!(scans > 0, "{hash}: no host scan");
        assert_eq!(unmet, 0, "{hash}: a scan no meeting stands before");
        assert!(text.contains(&format!("@lds = external addrspace(3) global [{dwords} x i32]")), "{hash}: LDS size");
    }
}

fn host_scans(text: &str) -> (usize, usize) {
    let mut met = false;
    let (mut scans, mut unmet) = (0, 0);
    for line in text.lines() {
        if line.starts_with("; <label>:") {
            met = false;
        } else if line.contains("call void @dx.op.barrier(i32 80, i32 ") {
            met = true;
        } else if line.contains("call ")
            && ["@dx.op.wavePrefixOp", "@dx.op.waveActiveOp", "@dx.op.waveActiveBit"].iter().any(|op| line.contains(op))
        {
            scans += 1;
            unmet += usize::from(!met);
        }
    }
    (scans, unmet)
}

#[test]
#[ignore = "requires LARP_TEST_LDS_RACE_DIR with the title's containers and dxc on PATH"]
fn a_host_scan_after_a_lane_loop_stands_behind_a_meeting_of_its_own_block() {
    for hash in ["1f1fbd86759b3da2", "0f9382de73901605", "926c46bab3b86bd6"] {
        let (through_lds, elsewhere) = host_scans(&listing_with(hash, false));
        let (scans, unmet) = host_scans(&listing(hash));
        assert!(scans > through_lds, "{hash}: no scan left LDS");
        assert_eq!(unmet, elsewhere, "{hash}: a scan after a lane loop without a meeting before it");
    }
}

#[test]
#[ignore = "requires LARP_TEST_LDS_RACE_DIR with the title's containers and dxc on PATH"]
fn the_stand_in_triangle_is_made_only_off_the_path_that_reads_the_copied_one() {
    let text = listing("6d7fe7745ab9c6d8");
    let (mut stand_ins, mut with_the_hit) = (0, 0);
    for block in text.split("; <label>:") {
        let directions = block.matches("@dx.op.rayQuery_StateVector.f32(i32 212,").count();
        stand_ins += directions;
        if directions > 0 && block.contains("@dx.op.rayQuery_StateScalar.i32(i32 184,") {
            with_the_hit += 1;
        }
    }
    assert!(stand_ins > 0, "no stand-in triangle");
    assert_eq!(with_the_hit, 0, "a stand-in triangle made before the hit is known");
    assert!(text.matches("@dx.op.rayQuery_StateScalar.i32(i32 209,").count() <= 7, "a geometry read twice in a query");
}

#[test]
#[ignore = "requires LARP_TEST_LDS_RACE_DIR with the title's containers and dxc on PATH"]
fn the_first_thread_fills_the_classification_table_in_a_few_blocks() {
    let hash = "b8f3f7979d6bbc50";
    let dxil = |fixed: bool| {
        let bytes = std::fs::read(corpus().join(format!("{hash}.dxbc"))).expect("read container");
        std::thread::Builder::new()
            .stack_size(256 << 20)
            .spawn(move || {
                on_an_nvidia_windows_wave32_host();
                emit::with_fixed_lds_stores(fixed, || emit::translate(&bytes).expect("translate").dxil)
            })
            .expect("spawn")
            .join()
            .expect("translate thread")
    };
    let (gathered, apart) = (disassembled(hash, dxil(true)), disassembled(hash, dxil(false)));
    let (blocks, stores) = (|t: &str| t.matches("; <label>:").count(), |t: &str| t.matches("store i32 ").count());
    assert_eq!(stores(&gathered), stores(&apart), "{hash}: a store lost or made");
    assert!(blocks(&apart) > 1500, "{hash}: its stores were not one branch each");
    assert!(blocks(&gathered) < 60, "{hash}: {} blocks", blocks(&gathered));
}

#[test]
#[ignore = "requires LARP_TEST_LDS_RACE_DIR with the title's containers and dxc on PATH"]
fn a_scan_past_a_loop_whose_limit_is_folded_leaves_lds() {
    let hash = "7168dd781ca7efb9";
    let (fast, through_lds) = (listing(hash), listing_with(hash, false));
    assert!(fast.contains("@lds = external addrspace(3) global [161 x i32]"), "{hash}: LDS size");
    assert!(through_lds.contains("@lds = external addrspace(3) global [225 x i32]"), "{hash}: LDS size through LDS");
    assert!(fast.contains("call i32 @dx.op.waveActiveOp"), "{hash}: no host wave scan");
    assert!(!through_lds.contains("@dx.op.waveActiveOp"), "{hash}: wave scan through LDS");
}

#[test]
#[ignore = "requires LARP_TEST_LDS_RACE_DIR with the title's containers and dxc on PATH"]
fn the_sorts_scan_their_histograms_through_lds_when_asked() {
    for (hash, _, _, dwords) in SORTS {
        let text = listing_with(hash, false);
        let calls: Vec<&str> = text
            .lines()
            .filter(|l| l.contains("call ") && (l.contains("@dx.op.wavePrefixOp") || l.contains("@dx.op.waveActiveOp")))
            .collect();
        assert!(calls.is_empty(), "{hash}: {calls:?}");
        assert!(text.contains(&format!("@lds = external addrspace(3) global [{dwords} x i32]")), "{hash}: LDS size");
        assert!(text.contains("call void @dx.op.barrier(i32 80, i32 9)"), "{hash}: no meeting");
    }
}

#[test]
#[ignore = "requires LARP_TEST_LDS_RACE_DIR with the title's containers and dxc on PATH"]
fn the_sorts_loop_limits_leave_through_the_loops_exits() {
    for (hash, _, _, _) in SORTS {
        let text = listing(hash);
        let defs = definitions(&text);
        let limits: Vec<&str> = defs
            .iter()
            .filter(|(_, rest)| {
                rest.starts_with("icmp ") && (rest.ends_with(", 4096") || rest.ends_with(", 4095")) && rest.contains(" i32 %")
            })
            .map(|(name, _)| *name)
            .collect();
        assert!(!limits.is_empty(), "{hash}: no loop limit");
        for limit in limits {
            let branches: Vec<&str> = uses(&text, limit).into_iter().filter(|l| l.starts_with("br ")).collect();
            assert!(branches.is_empty(), "{hash}: {limit} branches on its own: {branches:?}");
        }
    }
}

#[test]
#[ignore = "requires LARP_TEST_LDS_RACE_DIR with the title's containers and dxc on PATH"]
fn the_sorts_group_indexed_lds_stays_inside_the_titles_dwords() {
    for (hash, title, _, _) in SORTS {
        let text = listing(hash);
        let defs = definitions(&text);
        let derived = group_derived(&defs, title);
        let outside: Vec<&str> = defs
            .values()
            .filter_map(|rest| lds_index(rest))
            .filter(|index| derived.contains(index))
            .collect();
        assert!(outside.is_empty(), "{hash}: {outside:?}");
        let guarded = defs.values().filter_map(|rest| lds_index(rest)).filter(|i| defs.get(i).is_some_and(|r| clamped(&defs, r, title))).count();
        assert!(guarded > 0, "{hash}: no clamped title index");
    }
}
