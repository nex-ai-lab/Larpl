mod native_5k {
    use super::super::CODE;
    use crate::gfx10::{Fields, Operand};

    fn value(op: &Operand, regs: &[u32; 128]) -> u32 {
        match *op {
            Operand::Scalar { code, dwords: 1 } => regs[code as usize],
            Operand::Const(code @ 128..=192) => u32::from(code - 128),
            Operand::Literal(v) => v,
            _ => panic!("unexpected reader operand {op:?}"),
        }
    }

    #[test]
    fn shadow_readers_reconstruct_native_5k_columns_on_wave32_and_wave64() {
        let readers: Vec<_> = CODE
            .iter()
            .filter(|r| r.words.get(1) == Some(&0x0008_0000) && r.words.get(3) == Some(&0xbf84_0001))
            .collect();
        assert_eq!(
            readers.len(),
            17,
            "all tiled-shadow reader variants must keep the ninth X bit"
        );

        for r in readers {
            assert!(
                r.every_host,
                "coordinate correctness must apply on both wave widths"
            );
            // Decode the actual BFE / BITCMP / conditional branch / BITSET prefix, followed by
            // a synthetic endpgm instead of the rule's jump back into the surrounding program.
            let mut bytes: Vec<u8> = r.words[..5].iter().flat_map(|w| w.to_le_bytes()).collect();
            bytes.extend(0xbf81_0000u32.to_le_bytes());
            let instructions = crate::gfx10::decode(&bytes).unwrap();
            assert_eq!(instructions.len(), 5);

            for wave64 in [false, true] {
                let Fields::Sop {
                    dst: Some(Operand::Scalar { code: out, .. }),
                    src,
                    ..
                } = instructions[0].fields(wave64)
                else {
                    panic!("expected scalar extraction")
                };
                let Operand::Scalar { code: input, .. } = src[0] else {
                    panic!("expected packed word")
                };
                assert_ne!(input, out);
                for y in [0u32, 1, 134, 135, 255] {
                    for flags in [0u32, 1, 0x1234, 0x3fff] {
                        for x in 0..320u32 {
                            let packed = (x & 255) | (y << 8) | (flags << 16) | ((x & 256) << 22);
                            let mut regs = [0u32; 128];
                            regs[input as usize] = packed;
                            let mut scc = false;
                            let mut pc = 0;
                            while pc < instructions.len() {
                                let inst = &instructions[pc];
                                match (inst.name().unwrap(), inst.fields(wave64)) {
                                    (
                                        "s_bfe_u32",
                                        Fields::Sop {
                                            dst: Some(Operand::Scalar { code, .. }),
                                            src,
                                            ..
                                        },
                                    ) => {
                                        let control = value(&src[1], &regs);
                                        let offset = control & 31;
                                        let width = (control >> 16) & 127;
                                        assert_eq!(width, 8);
                                        regs[code as usize] =
                                            (value(&src[0], &regs) >> offset) & ((1 << width) - 1);
                                    }
                                    ("s_bitcmp1_b32", Fields::Sop { src, .. }) => {
                                        scc = value(&src[0], &regs)
                                            & (1 << (value(&src[1], &regs) & 31))
                                            != 0;
                                    }
                                    ("s_cbranch_scc0", Fields::Sopp { imm }) if !scc => {
                                        let target = inst.offset + 4 + usize::from(imm) * 4;
                                        pc = instructions
                                            .iter()
                                            .position(|i| i.offset == target)
                                            .unwrap();
                                        continue;
                                    }
                                    ("s_cbranch_scc0", _) => {}
                                    (
                                        "s_bitset1_b32",
                                        Fields::Sop {
                                            dst: Some(Operand::Scalar { code, .. }),
                                            src,
                                            ..
                                        },
                                    ) => {
                                        regs[code as usize] |= 1 << (value(&src[0], &regs) & 31);
                                    }
                                    ("s_endpgm", _) => break,
                                    (name, fields) => panic!("unexpected {name}: {fields:?}"),
                                }
                                pc += 1;
                            }
                            assert_eq!(
                                regs[out as usize], x,
                                "wave64={wave64}, key={:x}, x={x}, y={y}",
                                r.fnv
                            );
                            assert_eq!(
                                regs[input as usize], packed,
                                "reader must preserve Y and material flags"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn wide_tile_rules_preserve_existing_classification_patches() {
    let mut rules: Vec<_> = super::CODE.iter().filter(|r| r.len == 4544 && r.fnv == 0x4fdbe2f0c8d3ea21).collect();
    rules.sort_by_key(|r| r.from);
    assert_eq!(rules.len(), 5, "retain all three existing classification fixes plus the two wide-tile edits");
    for r in &rules {
        assert!(r.from < r.to && r.to <= r.len);
        assert_eq!((r.from | r.to) & 3, 0);
        assert!(r.words.len() * 4 <= r.to - r.from);
        assert!(r.every_host);
    }
    for pair in rules.windows(2) { assert!(pair[0].to <= pair[1].from, "wide tile patch must not overwrite an existing fix"); }
}
