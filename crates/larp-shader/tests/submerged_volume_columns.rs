//! Regression coverage for submerged transmission XY column ownership (IR rule for
//! `0x926c46bab3b86bd6`, replacing the former HLSL replacement).

use std::path::Path;

fn boundary(group: u32, pixels: u32, columns: u32) -> u32 {
    let group_uv = (1.0f32 / pixels as f32) * 8.0;
    let uv = (group as f32 * group_uv).clamp(0.0, 1.0);
    (uv * columns as f32 + 0.5).floor() as u32
}

fn ownership(pixels: u32, columns: u32) -> Vec<u32> {
    let mut owners = vec![0; columns as usize];
    // One extra group checks that all groups wholly beyond the edge are empty.
    for group in 0..=pixels.div_ceil(8) {
        for column in boundary(group, pixels, columns)..boundary(group + 1, pixels, columns) {
            owners[column as usize] += 1;
        }
    }
    owners
}

#[test]
fn a_matching_eight_pixel_grid_owns_one_column_per_group() {
    for group in 0..160 {
        assert_eq!(boundary(group, 1280, 160), group);
        assert_eq!(boundary(group + 1, 1280, 160), group + 1);
    }
}

#[test]
fn independently_scaled_axes_cover_each_column_once() {
    for (pixels, columns) in [
        (1279, 240), // Multiple columns in some groups, including the partial edge.
        (719, 48),   // Empty groups interleaved with nonempty groups.
        (1080, 135),
        (4095, 513),
        (1, 3),
    ] {
        assert!(ownership(pixels, columns).iter().all(|&count| count == 1));
    }
    assert_eq!((boundary(0, 16, 4), boundary(1, 16, 4)), (0, 2));
    assert_eq!((boundary(1, 16, 4), boundary(2, 16, 4)), (2, 4));
    assert_eq!(boundary(160, 1279, 240), 240);
    assert_eq!(boundary(161, 1279, 240), 240);
}

#[test]
fn submerged_volume_hash_uses_wave_wide_made_and_ir_column_partition() {
    let target = larp_shader::emit::submerged_volume_columns_hash();
    assert_eq!(target, 0x926c_46ba_b3b8_6bd6);
    let whole = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/emit/by_hash/whole.rs"),
    )
    .unwrap();
    let norm = whole.replace('_', "").to_ascii_lowercase();
    assert!(
        norm.contains("(0x926c46bab3b86bd6, rule::wavewidemade)"),
        "926c46bab3b86bd6 must be registered under Rule::WaveWideMade in whole.rs"
    );
}


#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LdsReads {
    sent_to_slot_zero: usize,
    bounded_by_title: usize,
    unclamped: usize,
}

const fn reads(sent_to_slot_zero: usize, bounded_by_title: usize, unclamped: usize) -> LdsReads {
    LdsReads { sent_to_slot_zero, bounded_by_title, unclamped }
}

const WATER_TRANSMISSION: [(&str, LdsReads); 3] = [
    ("6871d6e4b3ac9a10", reads(1, 2, 274)),
    ("a10179ab7eda0dc3", reads(1, 2, 272)),
    ("926c46bab3b86bd6", reads(0, 3, 462)),
];

#[test]
fn water_transmission_passes_keep_their_wave_wide_rules() {
    let whole = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/emit/by_hash/whole.rs"))
        .unwrap()
        .replace('_', "")
        .to_ascii_lowercase();
    for hash in ["0x6871d6e4b3ac9a10", "0xa10179ab7eda0dc3"] {
        assert!(
            whole.contains(&format!("({hash}, rule::wavewide)")),
            "{hash} must be registered under Rule::WaveWide in whole.rs"
        );
    }
    assert!(
        whole.contains("(0x926c46bab3b86bd6, rule::wavewidemade)"),
        "0x926c46bab3b86bd6 must stay under Rule::WaveWideMade in whole.rs"
    );
}

fn water_corpus() -> std::path::PathBuf {
    std::env::var_os("LARP_CORPUS_DXBC_DIR")
        .or_else(|| std::env::var_os("LARP_TEST_LDS_RACE_DIR"))
        .map(std::path::PathBuf::from)
        .expect("LARP_CORPUS_DXBC_DIR or LARP_TEST_LDS_RACE_DIR")
}

fn water_dxil(hash: &str) -> Vec<u8> {
    use larp_shader::emit;
    let bytes = std::fs::read(water_corpus().join(format!("{hash}.dxbc"))).expect("read container");
    std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(move || {
            emit::set_host_max_wave(32);
            emit::set_host_native_16bit(true);
            emit::sites::set_host_rt(true, false, false);
            emit::set_host_nvidia(true);
            emit::set_host_blackwell(false);
            emit::set_host_nvidia_windows(true);
            emit::set_host_amd(false);
            emit::set_view_heap_limit(999_999);
            emit::set_view_title_limit(1_000_000 - (2 + (1 << 17) + (1 << 18)));
            emit::translate(&bytes).expect("translate").dxil
        })
        .expect("spawn")
        .join()
        .expect("join")
}

fn run_on_dxil(tool: &str, args: &[&str], hash: &str, dxil: &[u8]) -> std::process::Output {
    let path = std::env::temp_dir().join(format!("larp-water-tx-{hash}-{tool}-{}.dxil", std::process::id()));
    std::fs::write(&path, dxil).expect("write dxil");
    let output = std::process::Command::new(tool).args(args).arg(&path).output();
    std::fs::remove_file(&path).expect("remove dxil");
    output.unwrap_or_else(|e| panic!("run {tool} from PATH: {e}"))
}

fn defined_by<'a>(lines: &[&'a str], name: &str) -> Option<&'a str> {
    let head = format!("{name} = ");
    lines.iter().map(|l| l.trim_start()).find(|l| l.starts_with(&head))
}

fn lds_reads(listing: &str) -> LdsReads {
    let lines: Vec<&str> = listing.lines().collect();
    let mut counts = reads(0, 0, 0);
    for line in &lines {
        let Some((_, pointer)) = line.split_once(" = load ").and_then(|(_, rest)| rest.split_once("addrspace(3)* ")) else {
            continue;
        };
        let pointer = pointer.split([',', ' ']).next().unwrap_or_default();
        let Some(gep) = defined_by(&lines, pointer).filter(|d| d.contains("getelementptr") && d.contains("@lds")) else {
            continue;
        };
        let index = gep.rsplit("i32 ").next().unwrap_or_default().trim_end_matches(')');
        if !index.starts_with('%') {
            continue;
        }
        let Some(choice) = defined_by(&lines, index).filter(|d| d.contains("select i1 ") && d.ends_with("i32 0")) else {
            counts.unclamped += 1;
            continue;
        };
        let condition = choice.split("select i1 ").nth(1).and_then(|c| c.split(',').next()).unwrap_or_default();
        let range_check = format!("icmp ult i32 {}, ", choice.split(", ").nth(1).unwrap_or_default().trim_start_matches("i32 "));
        if defined_by(&lines, condition).is_some_and(|d| d.contains(&range_check)) {
            counts.bounded_by_title += 1;
        } else {
            counts.sent_to_slot_zero += 1;
        }
    }
    counts
}

#[test]
#[ignore = "needs LARP_CORPUS_DXBC_DIR (or LARP_TEST_LDS_RACE_DIR) with title containers and dxc/dxv on PATH"]
fn water_transmission_passes_send_idle_lane_lds_reads_to_slot_zero_on_nvidia_wave32() {
    let mut found = Vec::new();
    for (hash, _) in WATER_TRANSMISSION {
        let dxil = water_dxil(hash);
        let dxv = run_on_dxil("dxv", &[], hash, &dxil);
        assert!(
            dxv.status.success(),
            "dxv failed on {hash}: {}{}",
            String::from_utf8_lossy(&dxv.stdout),
            String::from_utf8_lossy(&dxv.stderr),
        );
        let dump = run_on_dxil("dxc", &["-dumpbin"], hash, &dxil);
        assert!(dump.status.success(), "dxc -dumpbin {hash}: {}", String::from_utf8_lossy(&dump.stderr));
        found.push((hash, lds_reads(&String::from_utf8(dump.stdout).unwrap())));
    }
    assert_eq!(found, WATER_TRANSMISSION);
}
