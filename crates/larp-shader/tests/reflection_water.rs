//! CS_TemporalResolve2_Water (`9a33a94e28209a2f`, fnv `0x50dd_1599_dd20_8467`)
//! full-resolution patches (adapted from upstream community shader-translator
//! contributors, GPL-3.0-or-later).
//!
//! Reads the data file `src/emit/by_hash/code.rs` directly, matching
//! `tests/reflection_cache.rs` and `tests/reflection_filter.rs`.

use std::collections::{HashMap, HashSet};
use std::path::Path;

const WATER: &str = "0x50dd_1599_dd20_8467"; // 9a33a94e28209a2f
const WATER_LEN: usize = 78528;

struct ParsedRule {
    len: usize,
    from: usize,
    to: usize,
    every_host: bool,
    words: Vec<u32>,
}

fn water_rules() -> Vec<ParsedRule> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/emit/by_hash/code.rs");
    let text = std::fs::read_to_string(path).unwrap();
    let mut rules = Vec::new();
    for rule in text.split("Code {").skip(1) {
        if !rule.contains(&format!("fnv: {WATER},")) {
            continue;
        }
        let len: usize = rule
            .split("len:")
            .nth(1)
            .unwrap()
            .split(',')
            .next()
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let from = usize::from_str_radix(
            rule.split("from: 0x").nth(1).unwrap().split(',').next().unwrap().trim(),
            16,
        )
        .unwrap();
        let to = usize::from_str_radix(
            rule.split("to: 0x").nth(1).unwrap().split(',').next().unwrap().trim(),
            16,
        )
        .unwrap();
        let every_host = rule
            .split("every_host:")
            .nth(1)
            .unwrap()
            .split(',')
            .next()
            .unwrap()
            .trim()
            == "true";
        let mut words = Vec::new();
        let list = rule.split("words: &[").nth(1).unwrap();
        for line in list.lines().map(|l| l.split("//").next().unwrap().trim()) {
            let (line, end) = match line.split_once(']') {
                Some((line, _)) => (line, true),
                None => (line, false),
            };
            for word in line.split(',').map(str::trim).filter(|w| !w.is_empty()) {
                let hex = word.trim_start_matches("0x").replace('_', "");
                words.push(u32::from_str_radix(&hex, 16).unwrap());
            }
            if end {
                break;
            }
        }
        rules.push(ParsedRule {
            len,
            from,
            to,
            every_host,
            words,
        });
    }
    rules
}

fn water_rule(from: usize) -> ParsedRule {
    water_rules().into_iter().find(|r| r.from == from).unwrap()
}

fn text(words: &[u32]) -> Vec<String> {
    text_at(0, words)
}

fn text_at(at: usize, words: &[u32]) -> Vec<String> {
    const S_NOP: u32 = 0xBF80_0000;
    let own = |w: u32| matches!(w >> 16, 0xBF81 | 0xBF82 | 0xBF84 | 0xBF85 | 0xBF87);
    let plain: Vec<u32> = words
        .iter()
        .map(|&w| if own(w) { S_NOP } else { w })
        .collect();
    let mut bytes: Vec<u8> = plain.iter().flat_map(|w| w.to_le_bytes()).collect();
    bytes.extend(0xBF81_0000u32.to_le_bytes());
    let insts = larp_shader::gfx10::decode(&bytes).unwrap();
    let mut out: Vec<String> = insts[..insts.len() - 1]
        .iter()
        .map(|i| i.text(true))
        .collect();
    if words.iter().any(|&w| own(w)) {
        assert_eq!(out.len(), words.len());
        for (k, &w) in words.iter().enumerate().filter(|(_, w)| own(**w)) {
            let to = (at + 4 * k + 4).wrapping_add_signed(4 * isize::from(w as u16 as i16));
            out[k] = match w >> 16 {
                0xBF81 => "s_endpgm".to_owned(),
                0xBF82 => format!("s_branch {to:#x}"),
                0xBF84 => format!("s_cbranch_scc0 {to:#x}"),
                0xBF85 => format!("s_cbranch_scc1 {to:#x}"),
                _ => format!("s_cbranch_vccnz {to:#x}"),
            };
        }
    }
    out
}

#[derive(Default)]
struct Lane {
    r: HashMap<String, u32>,
    scc: bool,
}

impl Lane {
    fn get(&self, op: &str) -> u32 {
        match op.parse::<i64>() {
            Ok(n) => n as u32,
            Err(_) => *self
                .r
                .get(op)
                .unwrap_or_else(|| panic!("{op} read before it is written")),
        }
    }

    fn run(&mut self, text: &str) {
        let (name, ops) = text.split_once(' ').unwrap();
        let ops: Vec<&str> = ops.split(", ").collect();
        let (a, b) = (
            ops.get(1).map(|o| self.get(o)),
            ops.get(2).map(|o| self.get(o)),
        );
        let value = match name {
            "v_cvt_u32_f32" => f32::from_bits(a.unwrap()) as u32,
            "s_add_i32" | "v_add_nc_u32" => a.unwrap().wrapping_add(b.unwrap()),
            "s_sub_i32" => a.unwrap().wrapping_sub(b.unwrap()),
            "s_lshr_b32" => a.unwrap() >> b.unwrap(),
            "s_lshl_b32" => a.unwrap() << b.unwrap(),
            "s_and_b32" | "v_and_b32" => a.unwrap() & b.unwrap(),
            "v_lshlrev_b32" => b.unwrap() << a.unwrap(),
            "v_lshrrev_b32" => b.unwrap() >> a.unwrap(),
            "s_cmp_eq_u32" => {
                self.scc = self.get(ops[0]) == a.unwrap();
                return;
            }
            _ => panic!("unexpected instruction {text}"),
        };
        self.r.insert(ops[0].to_owned(), value);
    }
}

#[test]
fn water_rules_are_every_host_and_non_overlapping() {
    let rules = water_rules();
    assert_eq!(rules.len(), 5);
    let mut occupied = vec![false; WATER_LEN];
    for r in &rules {
        assert_eq!(r.len, WATER_LEN);
        assert!(r.every_host);
        assert_eq!((r.from % 4, r.to % 4), (0, 0));
        let padding = match r.from {
            0x88 => 16,
            0x11e8c => 1,
            _ => 0,
        };
        assert_eq!(r.to, r.from + 4 * (r.words.len() + padding));
        assert!(!occupied[r.from..r.to].contains(&true));
        occupied[r.from..r.to].fill(true);
    }
}

#[test]
fn water_history_halves_only_the_half_resolution_candidates() {
    let rule = water_rule(0x11e8c);
    assert_eq!(rule.to, 0x11ea8);
    let insts = text_at(rule.from, &rule.words);
    assert_eq!(
        insts,
        [
            "s_and_b64 vcc, exec, s[6:7]",
            "v_cvt_u32_f32 v14, v14",
            "v_cvt_u32_f32 v15, v15",
            "s_cbranch_vccnz 0x11f48",
            "v_lshrrev_b32 v14, 1, v14",
            "v_lshrrev_b32 v15, 1, v15",
        ]
    );
    for (cx, cy) in [(1u32, 1u32), (1280, 719), (3838, 2158), (16382, 16382)] {
        for x in cx - 1..=cx + 1 {
            for y in cy - 1..=cy + 1 {
                let mut lane = Lane::default();
                lane.r.insert("v14".to_owned(), (x as f32).to_bits());
                lane.r.insert("v15".to_owned(), (y as f32).to_bits());
                for inst in &insts[1..3] {
                    lane.run(inst);
                }
                assert_eq!((lane.get("v14"), lane.get("v15")), (x, y));
                for inst in &insts[4..] {
                    lane.run(inst);
                }
                let old = |p: u32| (0.5 * p as f32) as u32;
                assert_eq!((lane.get("v14"), lane.get("v15")), (old(x), old(y)));
            }
        }
    }
}

#[test]
fn water_writes_each_pixel_once_at_both_resolutions() {
    let head = text(&water_rule(0x88).words);
    let shifts = text(&water_rule(0x1d0).words);
    let cmp_rule = water_rule(0x12f98);
    assert_eq!((cmp_rule.from, cmp_rule.to), (0x12f98, 0x12f9c));
    let compare = text(&cmp_rule.words);
    assert_eq!(compare, ["s_cmp_eq_u32 s96, 0"]);
    let branch_rule = water_rule(0x13048);
    assert_eq!((branch_rule.from, branch_rule.to), (0x13048, 0x1304c));
    assert_eq!(
        text_at(branch_rule.from, &branch_rule.words),
        ["s_cbranch_scc1 0x131d4"]
    );

    for scale in [1u32, 2] {
        let groups = scale * scale;
        let mut pixels = HashSet::new();
        for group in 0..groups * 2 {
            for thread in 0..64 {
                let mut lane = Lane::default();
                for (name, value) in [("s75", scale), ("s16", groups), ("s10", group)] {
                    lane.r.insert(name.to_owned(), value);
                }
                for inst in &head {
                    lane.run(inst);
                }
                let tile = lane.get("s6");
                let quarter = lane.get("s17");
                assert_eq!((tile, quarter), (group / groups, group % groups));
                let x = tile * scale * 8 + quarter % scale * 8 + thread % 8;
                let y = quarter / scale * 8 + thread / 8;
                lane.r.insert("v10".to_owned(), x);
                lane.r.insert("v11".to_owned(), y);
                for inst in &shifts {
                    lane.run(inst);
                }
                assert_eq!((lane.get("v10"), lane.get("v11")), (x, y));
                let base = (lane.get("v0"), lane.get("v1"));
                assert_eq!(base, (x * 2 / scale, y * 2 / scale));
                lane.run(&compare[0]);
                let side = if lane.scc { 1 } else { 2 };
                assert_eq!(side, 2 / scale);
                for dy in 0..side {
                    for dx in 0..side {
                        let pixel = (base.0 + dx, base.1 + dy);
                        assert!(
                            pixel.0 < 32 && pixel.1 < 16 && pixels.insert(pixel),
                            "{pixel:?}"
                        );
                    }
                }
            }
        }
        assert_eq!(pixels.len(), 32 * 16);
    }
}
