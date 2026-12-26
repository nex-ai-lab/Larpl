//! Verification that all nine local shadow-atlas shaders stay layout-consistent on
//! `value << 2 | class` (two via `by_hash/code.rs`, seven via the `shadow_atlas` IR rule).

use std::path::Path;

fn rule_words(fnv: &str) -> Vec<u32> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/emit/by_hash/code.rs");
    let text = std::fs::read_to_string(path).unwrap();
    let mut words = Vec::new();
    for rule in text.split("Code {").skip(1) {
        if !rule.contains(&format!("fnv: {fnv},")) {
            continue;
        }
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
    }
    assert!(!words.is_empty(), "no rule with fnv {fnv}");
    words
}

fn text(words: &[u32]) -> Vec<String> {
    let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    bytes.extend(0xBF81_0000u32.to_le_bytes());
    let insts = larp_shader::gfx10::decode(&bytes).unwrap();
    insts[..insts.len() - 1]
        .iter()
        .map(|i| i.text(false))
        .collect()
}

#[test]
fn translated_writers_keep_the_visibility_in_the_high_bits() {
    assert_eq!(
        text(&rule_words("0x342a_9848_c7dc_1377")),
        [
            "s_and_b32 s39, s80, exec_lo",
            "s_mov_b32 s36, exec_lo",
            "v_fma_f32 v9, lit(0x427c0000), v9, 0.5",
            "v_cvt_u32_f32 v5, v9",
            "v_lshlrev_b32 v5, 2, v5",
            "v_lshl_or_b32 v6, v6, 2, v7",
        ]
    );
    assert_eq!(
        text(&[0x8700_7E50, 0xBEA4_037E, 0x8727_007E]),
        [
            "s_and_b32 s0, s80, exec_lo",
            "s_mov_b32 s36, exec_lo",
            "s_and_b32 s39, exec_lo, s0",
        ]
    );
    assert_eq!(
        text(&rule_words("0x40c3_10aa_bce1_82f4")),
        [
            "s_mov_b64 s[36:37], exec",
            "v_fma_f32 v5, lit(0x427c0000), v5, 0.5",
            "v_cvt_u32_f32 v5, v5",
            "v_lshlrev_b32 v5, 2, v5",
            "s_mov_b64 exec, s[36:37]",
        ]
    );
}

#[test]
fn all_nine_shadow_atlas_shaders_are_covered_in_ir_or_code_rules() {
    let ir_hashes = larp_shader::emit::shadow_atlas_layout_hashes();
    let expected_ir: [u64; 7] = [
        0x002e_93a6_cc2a_a355,
        0x07c9_3bfb_77fe_cebb,
        0x0e64_f14f_ae06_0d04,
        0x96cc_b14e_f981_fd85,
        0xdbdb_f362_9872_7135,
        0xb1eb_5db3_61c1_0621,
        0xc078_2359_1d4c_66c0,
    ];
    assert_eq!(ir_hashes.len(), expected_ir.len());
    for h in expected_ir {
        assert!(
            ir_hashes.contains(&h),
            "shadow-atlas shader {h:#018x} missing from IR layout rule"
        );
    }
    // Together with the two code.rs translated writers (0xeb9a057a81d18c42, 0xe6ac855a4cddb16d),
    // all nine shadow-atlas shaders stay on `value << 2 | class`.
    assert!(!rule_words("0x342a_9848_c7dc_1377").is_empty());
    assert!(!rule_words("0x40c3_10aa_bce1_82f4").is_empty());
}

#[test]
#[ignore = "requires LARP_DETERMINISM_CORPUS with the seven shadow-atlas .dxbc containers"]
fn corpus_shadow_atlas_shaders_match_anchored_writer_and_reader_counts() {
    let dir = Path::new(
        std::env::var_os("LARP_DETERMINISM_CORPUS")
            .expect("LARP_DETERMINISM_CORPUS must be set")
            .as_os_str(),
    )
    .to_path_buf();
    let expected: &[(u64, usize, usize)] = &[
        (0x002e_93a6_cc2a_a355, 2, 2),
        (0x07c9_3bfb_77fe_cebb, 1, 1),
        (0x0e64_f14f_ae06_0d04, 4, 4),
        (0x96cc_b14e_f981_fd85, 4, 8),
        (0xdbdb_f362_9872_7135, 2, 2),
        (0xb1eb_5db3_61c1_0621, 2, 9),
        (0xc078_2359_1d4c_66c0, 2, 9),
    ];
    larp_shader::emit::set_host_max_wave(32);
    for &(hash, exp_writers, exp_readers) in expected {
        let raw = std::fs::read(dir.join(format!("{hash:016x}.dxbc"))).unwrap();
        let c = larp_shader::Container::parse(&raw).unwrap();
        let dxil_part = c.part(larp_shader::FourCC::DXIL).unwrap().data;
        let native = larp_shader::native::native_programs(dxil_part)
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        let insts = larp_shader::gfx10::decode(&native.code).unwrap();
        let mut writers = 0usize;
        let mut readers = 0usize;
        for (i, inst) in insts.iter().enumerate() {
            let t = inst.text(false);
            if t.starts_with("v_lshl_or_b32") && t.contains(", 6,") {
                writers += 1;
            }
            if t.starts_with("v_and_b32") && t.contains(", 63,") {
                if let Some(nxt) = insts.get(i + 1) {
                    let nt = nxt.text(false);
                    if nt.starts_with("v_bfe_u32") && nt.contains(", 6, 2") {
                        readers += 1;
                    }
                }
            }
        }
        assert_eq!(writers, exp_writers, "writer pack count mismatch for {hash:016x}");
        assert_eq!(readers, exp_readers, "reader unpack count mismatch for {hash:016x}");
        let translated = larp_shader::emit::translate(&raw)
            .unwrap_or_else(|e| panic!("shadow-atlas shader {hash:016x} failed to translate: {e}"));
        assert!(!translated.dxil.is_empty());
    }
}

#[test]
fn local_shadow_denoisers_average_the_nine_samples() {
    for fnv in ["0xb4e6_f7a4_f66f_a67a", "0xc068_29c0_7137_5be2"] {
        let words = rule_words(fnv);
        assert_eq!(words.len(), 23, "{fnv}: exact 92-byte patch range");
        let insts = text(&words);
        assert_eq!(
            insts[insts.len() - 2..],
            [
                "v_add_f32 v5, v11, v0",
                "v_mul_f32 v5, lit(0x3de38e39), v5",
            ],
            "{fnv}: must average the 9-tap sum by 1/9 before the join"
        );
    }
}
