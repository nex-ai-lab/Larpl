use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use larp_shader::emit;

const PITCH: u32 = 3840;
const HEIGHT: u32 = 2160;
const FIRST_OVERLAPPING_ROW: u32 = 1456;
const S_ENDPGM: u32 = 0xBF81_0000;

struct VBufferProgram {
    hash: &'static str,
    len: usize,
    fnv: &'static str,
    from: usize,
    fmac: u32,
    title: [u32; 3],
    index: u16,
    pitch: u16,
    row: u16,
    scaled: u16,
    base: u16,
}

const WRITER_V0: [u32; 3] = [0x0E00_0EFF, 0x4040_0000, 0x7E00_0F00];
const WRITER_V6: [u32; 3] = [0x0E0C_0EFF, 0x4040_0000, 0x7E0C_0F06];

const PROGRAMS: [VBufferProgram; 7] = [
    VBufferProgram {
        hash: "08e50a381bf0a55d",
        len: 34048,
        fnv: "0x1e7759296a0c3ea4",
        from: 0x6bc8,
        fmac: 0x560E_1500,
        title: WRITER_V0,
        index: 7,
        pitch: 0,
        row: 10,
        scaled: 0,
        base: 0,
    },
    VBufferProgram {
        hash: "0fa0a1fcb90a8d21",
        len: 34240,
        fnv: "0xb45b79d06f097bca",
        from: 0x6ca8,
        fmac: 0x560E_1106,
        title: WRITER_V6,
        index: 7,
        pitch: 6,
        row: 8,
        scaled: 6,
        base: 6,
    },
    VBufferProgram {
        hash: "381ef16494cc782d",
        len: 65472,
        fnv: "0xb1ff1c277dc854c6",
        from: 0xd468,
        fmac: 0x560E_1106,
        title: WRITER_V6,
        index: 7,
        pitch: 6,
        row: 8,
        scaled: 6,
        base: 6,
    },
    VBufferProgram {
        hash: "41d9434155880e8a",
        len: 30464,
        fnv: "0xc46ae4d2728f03c6",
        from: 0x5de0,
        fmac: 0x560E_1500,
        title: WRITER_V0,
        index: 7,
        pitch: 0,
        row: 10,
        scaled: 0,
        base: 0,
    },
    VBufferProgram {
        hash: "6d7fe7745ab9c6d8",
        len: 57152,
        fnv: "0x819b5549368af520",
        from: 0xb3f8,
        fmac: 0x560E_1500,
        title: WRITER_V0,
        index: 7,
        pitch: 0,
        row: 10,
        scaled: 0,
        base: 0,
    },
    VBufferProgram {
        hash: "8e5d070d8d4793ea",
        len: 65216,
        fnv: "0x4c0445eed7734714",
        from: 0xd370,
        fmac: 0x560E_1500,
        title: WRITER_V0,
        index: 7,
        pitch: 0,
        row: 10,
        scaled: 0,
        base: 0,
    },
    VBufferProgram {
        hash: "130d3d04172e5456",
        len: 14976,
        fnv: "0xaaea44c8ba0b0c9e",
        from: 0x4ac,
        fmac: 0x561E_2111,
        title: [0x0E1E_1EFF, 0x4040_0000, 0x7E22_0F0F],
        index: 15,
        pitch: 17,
        row: 16,
        scaled: 15,
        base: 17,
    },
];

struct Rule {
    len: usize,
    from: usize,
    to: usize,
    every_host: bool,
    words: Vec<u32>,
}

fn hex(field: &str) -> usize {
    usize::from_str_radix(&field.trim().trim_start_matches("0x").replace('_', ""), 16).unwrap()
}

fn field<'a>(rule: &'a str, name: &str) -> &'a str {
    rule.split(&format!("{name}: ")).nth(1).unwrap().split(',').next().unwrap().trim()
}

fn rules_of(fnv: &str) -> Vec<Rule> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/emit/by_hash/code.rs");
    let text = std::fs::read_to_string(path).unwrap();
    text.split("Code {")
        .skip(1)
        .filter(|rule| rule.contains(&format!("fnv: {fnv},")))
        .map(|rule| {
            let list = rule.split("words: &[").nth(1).unwrap().split(']').next().unwrap();
            Rule {
                len: field(rule, "len").parse().unwrap(),
                from: hex(field(rule, "from")),
                to: hex(field(rule, "to")),
                every_host: field(rule, "every_host") == "true",
                words: list.split(',').map(str::trim).filter(|w| !w.is_empty()).map(|w| hex(w) as u32).collect(),
            }
        })
        .collect()
}

fn the_rule(p: &VBufferProgram) -> Rule {
    let mut rules = rules_of(p.fnv);
    assert_eq!(rules.len(), 1, "{}: one rule replaces its stride", p.hash);
    rules.pop().unwrap()
}

fn texts(words: &[u32]) -> Vec<String> {
    let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    bytes.extend(S_ENDPGM.to_le_bytes());
    let insts = larp_shader::gfx10::decode(&bytes).unwrap();
    insts[..insts.len() - 1].iter().map(|i| i.text(false)).collect()
}

#[derive(Clone, Copy)]
enum Operand {
    Reg(usize),
    Const(u32),
}

#[derive(Clone, Copy)]
enum Op {
    Fmac(usize, Operand, Operand),
    MulLegacy(usize, Operand, Operand),
    CvtU32F32(usize, Operand),
    LshlAdd(usize, Operand, Operand, Operand),
}

fn operand(text: &str) -> Operand {
    if let Some(reg) = text.strip_prefix('v') {
        return Operand::Reg(reg.parse().unwrap());
    }
    if let Some(lit) = text.strip_prefix("lit(").and_then(|t| t.strip_suffix(')')) {
        return Operand::Const(hex(lit) as u32);
    }
    Operand::Const(text.parse().unwrap())
}

fn program(words: &[u32]) -> Vec<Op> {
    texts(words)
        .iter()
        .map(|text| {
            let (name, rest) = text.split_once(' ').unwrap();
            let args: Vec<Operand> = rest.split(", ").map(operand).collect();
            let Operand::Reg(dst) = args[0] else { panic!("{text}") };
            match name {
                "v_fmac_f32" => Op::Fmac(dst, args[1], args[2]),
                "v_mul_legacy_f32" => Op::MulLegacy(dst, args[1], args[2]),
                "v_cvt_u32_f32" => Op::CvtU32F32(dst, args[1]),
                "v_lshl_add_u32" => Op::LshlAdd(dst, args[1], args[2], args[3]),
                _ => panic!("{text}"),
            }
        })
        .collect()
}

fn run(ops: &[Op], regs: &mut [u32; 256]) {
    let get = |regs: &[u32; 256], o: Operand| match o {
        Operand::Reg(r) => regs[r],
        Operand::Const(c) => c,
    };
    let f = f32::from_bits;
    for &op in ops {
        match op {
            Op::Fmac(d, a, b) => regs[d] = f(get(regs, a)).mul_add(f(get(regs, b)), f(regs[d])).to_bits(),
            Op::MulLegacy(d, a, b) => {
                let (a, b) = (f(get(regs, a)), f(get(regs, b)));
                regs[d] = if a == 0.0 || b == 0.0 { 0 } else { (a * b).to_bits() };
            }
            Op::CvtU32F32(d, a) => regs[d] = f(get(regs, a)) as u32,
            Op::LshlAdd(d, a, b, c) => regs[d] = (get(regs, a) << get(regs, b)).wrapping_add(get(regs, c)),
        }
    }
}

fn first_word(p: &VBufferProgram, ops: &[Op], x: u32, y: u32) -> u32 {
    let mut regs = [0u32; 256];
    regs[usize::from(p.index)] = (x as f32).to_bits();
    regs[usize::from(p.row)] = (y as f32).to_bits();
    regs[usize::from(p.pitch)] = (PITCH as f32).to_bits();
    run(ops, &mut regs);
    regs[usize::from(p.base)]
}

fn title_ops(p: &VBufferProgram) -> Vec<Op> {
    program(&[&[p.fmac][..], &p.title[..]].concat())
}

fn patched_ops(p: &VBufferProgram) -> Vec<Op> {
    program(&[&[p.fmac][..], &the_rule(p).words[..]].concat())
}

#[test]
fn every_v_buffer_program_replaces_its_float_stride_with_integer_words() {
    for p in &PROGRAMS {
        let rule = the_rule(p);
        assert_eq!((rule.len, rule.from, rule.to, rule.every_host), (p.len, p.from, p.from + 12, true), "{}", p.hash);
        assert_eq!(
            texts(&[p.fmac]),
            [format!("v_fmac_f32 v{}, v{}, v{}", p.index, p.pitch, p.row)],
            "{}",
            p.hash
        );
        assert_eq!(
            texts(&p.title),
            [
                format!("v_mul_legacy_f32 v{}, lit(0x40400000), v{}", p.scaled, p.index),
                format!("v_cvt_u32_f32 v{}, v{}", p.base, p.scaled),
            ],
            "{}",
            p.hash
        );
        assert_eq!(
            texts(&rule.words),
            [
                format!("v_cvt_u32_f32 v{}, v{}", p.base, p.index),
                format!("v_lshl_add_u32 v{0}, v{0}, 1, v{0}", p.base),
            ],
            "{}",
            p.hash
        );
    }
}

#[test]
fn the_title_stride_overlaps_records_from_row_1456_at_4k() {
    for p in &PROGRAMS {
        let ops = title_ops(p);
        let left = first_word(p, &ops, 1366, FIRST_OVERLAPPING_ROW);
        let right = first_word(p, &ops, 1367, FIRST_OVERLAPPING_ROW);
        assert_eq!((left + 2, right), (right, 16_777_220), "{}", p.hash);
    }
}

#[test]
fn the_patched_stride_gives_every_4k_texel_its_own_three_words() {
    for p in &PROGRAMS {
        let ops = patched_ops(p);
        let mut next = 3 * FIRST_OVERLAPPING_ROW * PITCH;
        for y in FIRST_OVERLAPPING_ROW..HEIGHT {
            for x in 0..PITCH {
                let first = first_word(p, &ops, x, y);
                assert_eq!(first, 3 * (y * PITCH + x), "{} texel ({x}, {y})", p.hash);
                assert_eq!(first, next, "{} texel ({x}, {y}) follows its neighbour", p.hash);
                next += 3;
            }
        }
        assert_eq!(next, 3 * PITCH * HEIGHT, "{}", p.hash);
        for (x, y) in [(0, 0), (1, 0), (PITCH - 1, 0), (0, 1)] {
            assert_eq!(first_word(p, &ops, x, y), 3 * (y * PITCH + x), "{} texel ({x}, {y})", p.hash);
        }
    }
}

fn corpus() -> PathBuf {
    PathBuf::from(std::env::var_os("LARP_TEST_LDS_RACE_DIR").expect("LARP_TEST_LDS_RACE_DIR"))
}

fn fnv(code: &[u8]) -> String {
    let h = code.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3));
    format!("{h:#018x}")
}

fn title_code(hash: &str) -> Vec<u8> {
    let bytes = std::fs::read(corpus().join(format!("{hash}.dxbc"))).expect("read container");
    let container = larp_shader::Container::parse(&bytes).unwrap();
    let programs = larp_shader::native_programs(container.part(larp_shader::FourCC::DXIL).unwrap().data).unwrap();
    assert_eq!(programs.len(), 1, "{hash}");
    programs[0].code.clone()
}

fn translated(hash: &str) -> Vec<u8> {
    let bytes = std::fs::read(corpus().join(format!("{hash}.dxbc"))).expect("read container");
    std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(move || {
            emit::set_host_max_wave(32);
            emit::set_host_native_16bit(true);
            emit::sites::set_host_rt(true, false, false);
            emit::set_host_nvidia(true);
            emit::set_host_blackwell(true);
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

fn tool(name: &str, hash: &str, dxil: &[u8]) -> String {
    let path = std::env::temp_dir().join(format!("larp-reflection-records-{hash}-{}.dxil", std::process::id()));
    std::fs::write(&path, dxil).expect("write emitted DXIL");
    let args: &[&str] = if name == "dxc" { &["-dumpbin"] } else { &[] };
    let result = Command::new(name).args(args).arg(&path).output();
    std::fs::remove_file(&path).expect("remove emitted DXIL");
    let output = result.unwrap_or_else(|e| panic!("run {name} from PATH: {e}"));
    assert!(
        output.status.success(),
        "{name} {hash}: {}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("utf-8 output")
}

fn definitions(text: &str) -> HashMap<&str, &str> {
    text.lines()
        .filter_map(|l| l.trim_start().split_once(" = "))
        .filter(|(name, _)| name.starts_with('%'))
        .map(|(name, rest)| (name, rest.split(" ; ").next().unwrap_or(rest).trim_end()))
        .collect()
}

fn texel_index(defs: &HashMap<&str, &str>, name: &str) -> bool {
    defs.get(name).is_some_and(|d| d.starts_with("call float @dx.op.tertiary.f32(i32 46, float"))
}

fn float_strides(defs: &HashMap<&str, &str>) -> usize {
    defs.values()
        .filter_map(|rest| rest.strip_prefix("fmul fast float 3.000000e+00, "))
        .filter(|scaled| texel_index(defs, scaled))
        .count()
}

fn integer_strides(defs: &HashMap<&str, &str>) -> usize {
    defs.iter()
        .filter_map(|(name, rest)| Some((*name, rest.strip_prefix("fptoui float ")?.strip_suffix(" to i32")?)))
        .filter(|(_, index)| texel_index(defs, index))
        .filter(|(index, _)| {
            defs.iter().any(|(doubled, rest)| {
                *rest == format!("shl i32 {index}, 1") && defs.values().any(|sum| *sum == format!("add i32 {doubled}, {index}"))
            })
        })
        .count()
}

#[test]
#[ignore = "needs LARP_TEST_LDS_RACE_DIR with the title containers and dxc/dxv on PATH"]
fn the_title_programs_carry_the_replaced_words_and_translate_to_an_integer_stride() {
    for p in &PROGRAMS {
        let code = title_code(p.hash);
        assert_eq!((code.len(), fnv(&code)), (p.len, p.fnv.to_string()), "{}", p.hash);
        let word = |at: usize| u32::from_le_bytes(code[at..at + 4].try_into().unwrap());
        assert_eq!(word(p.from - 4), p.fmac, "{}", p.hash);
        assert_eq!([word(p.from), word(p.from + 4), word(p.from + 8)], p.title, "{}", p.hash);
        let dxil = translated(p.hash);
        tool("dxv", p.hash, &dxil);
        let defs_text = tool("dxc", p.hash, &dxil);
        let defs = definitions(&defs_text);
        assert_eq!(float_strides(&defs), 0, "{}: the texel index is not tripled in floats", p.hash);
        assert!(integer_strides(&defs) >= 1, "{}: the texel index is tripled in integers", p.hash);
    }
}
