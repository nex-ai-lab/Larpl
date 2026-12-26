//! Soundness, default-OFF invariance, and IEEE-754 bit-exact parity tests for
//! `W6-MESH-F16-INTRINSIC-SRAM`.

use larp_shader::{Container, FourCC, emit};

fn ref_f16_bits(bits: u32, rtz: bool) -> u16 {
    let sign = (bits >> 16) & 0x8000;
    let mag = bits & 0x7fff_ffff;
    let val = if mag == 0x7f80_0000 {
        0x7c00
    } else if mag > 0x7f80_0000 {
        0x7e00 | ((mag >> 13) & 0x3ff)
    } else if mag >= 0x3880_0000 {
        let rebased = mag - 0x3800_0000;
        if rtz {
            (rebased >> 13).min(0x7bff)
        } else {
            let tie = (rebased >> 13) & 1;
            ((rebased + 0xfff + tie) >> 13).min(0x7c00)
        }
    } else {
        let exp = mag >> 23;
        let shift = (126 - exp).min(31);
        let mant = if exp == 0 { 0 } else { (mag & 0x7f_ffff) | 0x80_0000 };
        let q = mant >> shift;
        if rtz {
            q
        } else {
            let halfway = 1u32 << (shift - 1);
            let rem = mant & ((1u32 << shift) - 1);
            q + u32::from(rem > halfway || (rem == halfway && (q & 1) != 0))
        }
    };
    (sign | val) as u16
}

fn ieee_fpext_f16(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x3ff);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7f80_0000
        } else {
            sign | 0x7fc0_0000 | (mant << 13)
        }
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn hw_rtz_from_rne(bits: u32) -> u16 {
    let h_rne = ref_f16_bits(bits, false);
    let f = f32::from_bits(bits);
    let back = ieee_fpext_f16(h_rne);
    let over = back.abs() > f.abs();
    h_rne.wrapping_sub(u16::from(over))
}

#[test]
fn f32_to_f16_edge_cases_and_fuzz_bit_exact() {
    let edge_values: &[u32] = &[
        0x0000_0000,
        0x8000_0000,
        0x0000_0001,
        0x8000_0001,
        0x007f_ffff,
        0x807f_ffff,
        0x0080_0000,
        0x32ff_ffff,
        0x3300_0000,
        0x3300_0001,
        0x3380_0000,
        0x33c0_0000,
        0x387f_e000,
        0x387f_efff,
        0x387f_f000,
        0x3880_0000,
        0x3c00_0000,
        0x3f80_0000,
        0x3f80_1000,
        0x3f80_1001,
        0x3f80_2000,
        0x3f80_3000,
        0x477f_e000,
        0x477f_efff,
        0x477f_f000,
        0x4780_0000,
        0x7f7f_ffff,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0000,
        0xffc0_0000,
        0x7f80_0001,
        0x7fa0_0000,
        0xffff_ffff,
    ];

    for &bits in edge_values {
        for flip in [0u32, 0x8000_0000] {
            let b = bits ^ flip;
            let mag = b & 0x7fff_ffff;
            if mag > 0x7f80_0000 {
                let h_rne = ref_f16_bits(b, false);
                let h_rtz = hw_rtz_from_rne(b);
                assert!((h_rne & 0x7fff) > 0x7c00, "RNE NaN {b:08x} -> {h_rne:04x}");
                assert!((h_rtz & 0x7fff) > 0x7c00, "RTZ NaN {b:08x} -> {h_rtz:04x}");
                continue;
            }
            assert_eq!(hw_rtz_from_rne(b), ref_f16_bits(b, true), "RTZ parity mismatch at {b:08x}");
            let h = ref_f16_bits(b, false);
            let wide = ieee_fpext_f16(h);
            assert_eq!(ref_f16_bits(wide.to_bits(), false), h, "RNE idempotence at {b:08x}");
            assert_eq!(hw_rtz_from_rne(wide.to_bits()), h, "RTZ idempotence at {b:08x}");
        }
    }

    let mut state = 0x1234_5678u32;
    for _ in 0..500_000 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let mag = state & 0x7fff_ffff;
        if mag > 0x7f80_0000 {
            assert!((hw_rtz_from_rne(state) & 0x7fff) > 0x7c00);
            continue;
        }
        assert_eq!(hw_rtz_from_rne(state), ref_f16_bits(state, true), "fuzz RTZ mismatch at {state:08x}");
    }

    for h in 0u16..=u16::MAX {
        let wide = ieee_fpext_f16(h);
        if (h & 0x7fff) > 0x7c00 {
            assert!(wide.is_nan());
            continue;
        }
        assert_eq!(ref_f16_bits(wide.to_bits(), false), h, "f16 RNE roundtrip {h:04x}");
        assert_eq!(hw_rtz_from_rne(wide.to_bits()), h, "f16 RTZ roundtrip {h:04x}");
    }
}

#[test]
fn translated_f16_pack_rne_and_rtz_guests_translate_and_change_under_on() {
    assert!(emit::mesh_f16_intrinsic_sram_enabled());
    for (name, guest) in [
        ("f16_pack_rne", &include_bytes!("w6-f16-pack/f16_pack_rne.bin")[..]),
        ("f16_pack_rtz", &include_bytes!("w6-f16-pack/f16_pack_rtz.bin")[..]),
    ] {
        let off = emit::with_mesh_f16_intrinsic_sram(false, || emit::translate(guest).unwrap());
        let on = emit::with_mesh_f16_intrinsic_sram(true, || emit::translate(guest).unwrap());
        let def = emit::translate(guest).unwrap();
        assert_eq!(def.dxil, on.dxil, "{name} default must equal ON");
        assert_ne!(off.dxil, on.dxil, "{name} must change under W6-MESH-F16-INTRINSIC-SRAM=1");
        let c = Container::parse(&on.dxil).unwrap();
        assert_eq!(&on.dxil[4..20], &emit::container_digest(&on.dxil));
        let sfi0 = u64::from_le_bytes(c.part(FourCC::SFI0).unwrap().data[0..8].try_into().unwrap());
        assert_ne!(sfi0 & 0x4_0000, 0, "{name} ON must set Native16BitOps");
    }
}

#[test]
fn default_on_is_byte_identical_and_preserves_interstage_linkage() {
    assert!(emit::mesh_f16_intrinsic_sram_enabled());

    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/mesh-fp16-io");
    let cases = [
        "ms-fp16-pack2.bin",
        "ms-flat-mixed16.bin",
        "vs-fp16-pack2.bin",
        "ps-fp16-pack2.bin",
        "ps-flat-mixed16.bin",
        "ps-unread-fp16.bin",
    ];
    for name in cases {
        let guest = std::fs::read(format!("{dir}/{name}")).expect("read fixture");
        let default_shader = emit::translate(&guest).expect("translate default");
        let on_shader =
            emit::with_mesh_f16_intrinsic_sram(true, || emit::translate(&guest).expect("translate on"));
        assert_eq!(default_shader.dxil, on_shader.dxil, "{name}: default != ON");
        let off_shader =
            emit::with_mesh_f16_intrinsic_sram(false, || emit::translate(&guest).expect("translate off"));
        assert!(!off_shader.dxil.is_empty(), "{name}: OFF dxil non-empty");
    }

    let ms = emit::with_mesh_f16_intrinsic_sram(true, || {
        emit::translate(&std::fs::read(format!("{dir}/ms-fp16-pack2.bin")).unwrap()).unwrap()
    });
    let ps = emit::with_mesh_f16_intrinsic_sram(true, || {
        emit::translate(&std::fs::read(format!("{dir}/ps-fp16-pack2.bin")).unwrap()).unwrap()
    });
    for (label, dxil) in [("ms", &ms.dxil), ("ps", &ps.dxil)] {
        let c = Container::parse(dxil).expect(label);
        assert_eq!(&dxil[4..20], &emit::container_digest(dxil), "{label} digest");
        let sfi0 = u64::from_le_bytes(c.part(FourCC::SFI0).expect("SFI0").data[0..8].try_into().unwrap());
        assert_ne!(sfi0 & 0x4_0000, 0, "{label} SFI0 must set Native16BitOps");
    }
    let sig_comps = |dxil: &[u8], fourcc: FourCC| -> Vec<(u32, u32)> {
        let c = Container::parse(dxil).unwrap();
        let d = c.part(fourcc).unwrap().data;
        let u32_at = |at: usize| u32::from_le_bytes(d[at..at + 4].try_into().unwrap());
        let count = u32_at(0) as usize;
        let base = u32_at(4) as usize;
        (0..count)
            .filter_map(|i| {
                let at = base + 32 * i;
                (u32_at(at + 12) == 0).then_some((u32_at(at + 20), u32_at(at + 16)))
            })
            .collect()
    };
    let ms_out = sig_comps(&ms.dxil, FourCC::OSG1);
    let ps_in = sig_comps(&ps.dxil, FourCC::ISG1);
    assert!(!ms_out.is_empty());
    assert_eq!(ms_out, ps_in, "MS OSG1 and PS ISG1 must agree on 16-bit component types");
}

#[test]
fn off_and_on_produce_distinct_rules_for_keys() {
    let guest = include_bytes!("mesh-fp16-io/ms-fp16-pack2.bin");
    let k_off = emit::with_mesh_f16_intrinsic_sram(false, || emit::rules_for(guest));
    let k_on = emit::with_mesh_f16_intrinsic_sram(true, || emit::rules_for(guest));
    assert_ne!(k_off, k_on, "rules_for must separate W6=0 and W6=1 for fp16 mesh shaders");
}
