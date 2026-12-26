use super::super::sites::sun_shadows::{self, RR_ON, USER_SUN_RR, USER_SUN_SEED, WordOp, Words};
use super::{Bin, Fields, Inst, Lower, Operand, Reg, RootType, V, Value, pred};

const FOUR: u8 = 246;
const ONE: u8 = 242;
const SEVEN: u8 = 135;
const WIDTH_SCALE: u32 = 0x3caa_aaab;
const NOISE_X: u32 = 0x7f;
const NOISE_Y: u32 = 0x3f80;

#[derive(Clone, Copy)]
enum Raw {
    Cap,
    Width,
    Noise(Value, Value),
}

#[cfg(test)]
thread_local! {
    static FOUND: std::cell::RefCell<[std::collections::BTreeSet<usize>; 3]> = std::cell::RefCell::default();
}

struct Emit<'l, 'a>(&'l mut Lower<'a>);

impl Words for Emit<'_, '_> {
    type W = V;

    fn word(&mut self, k: u32) -> V {
        self.0.s.m.i32(k)
    }

    fn op(&mut self, op: WordOp, a: V, b: V) -> V {
        let op = match op {
            WordOp::Add => Bin::Add,
            WordOp::Mul => Bin::Mul,
            WordOp::Shl => Bin::Shl,
            WordOp::LShr => Bin::LShr,
            WordOp::Or => Bin::Or,
            WordOp::Xor => Bin::Xor,
            WordOp::And => Bin::And,
        };
        let c = self.0.cur;
        self.0.s.m.bin(c, op, a, b)
    }
}

impl<'a> Lower<'a> {
    pub(super) fn sun_rr_write(&mut self, inst: &Inst, reg: Reg, x: V) -> V {
        if !matches!(reg, Reg::V(_)) {
            return x;
        }
        let Some(raw) = self.sun_raw_site(inst) else { return x };
        let noise = match raw {
            Raw::Noise(px, py) => match (self.i32_of(px), self.i32_of(py)) {
                (Ok(px), Ok(py)) => Some((px, py)),
                _ => return x,
            },
            Raw::Cap | Raw::Width => None,
        };
        #[cfg(test)]
        FOUND.with(|n| {
            let kind = match raw {
                Raw::Cap => 0,
                Raw::Width => 1,
                Raw::Noise(..) => 2,
            };
            n.borrow_mut()[kind].insert(inst.machine.offset);
        });
        let float = self.s.m.type_of(x) == self.s.t.f32;
        let taken = match (raw, noise) {
            (_, Some((px, py))) => {
                let seed = self.host_word(RootType::Other(USER_SUN_SEED), 0, 0);
                let index = if float { self.as_int(x) } else { x };
                let drawn = sun_shadows::raw_noise(&mut Emit(self), px, py, seed, index);
                if float { self.as_float(drawn) } else { drawn }
            }
            (Raw::Cap, _) if float => self.s.m.f32(1.0f32.to_bits()),
            (Raw::Cap, _) => self.s.m.i32(1.0f32.to_bits()),
            (_, _) if float => self.s.m.f32(0),
            (_, _) => self.s.m.i32(0),
        };
        let word = self.host_word(RootType::Other(USER_SUN_RR), 0, 0);
        let on = self.s.m.i32(RR_ON);
        let c = self.cur;
        let on = self.s.m.cmp(c, pred::EQ, word, on);
        self.s.m.select(c, on, taken, x)
    }

    fn sun_raw_site(&self, inst: &Inst) -> Option<Raw> {
        let Fields::Valu(v) = &inst.fields else { return None };
        match inst.name() {
            "v_cndmask_b32" if v.src.starts_with(&[Operand::Const(FOUR), Operand::Const(ONE)]) => Some(Raw::Cap),
            "v_mul_legacy_f32" if v.src.contains(&Operand::Literal(WIDTH_SCALE)) => Some(Raw::Width),
            "v_or3_b32" => self.sun_noise(inst, v.dst, &v.src),
            _ => None,
        }
    }

    fn sun_noise(&self, inst: &Inst, dst: Option<Operand>, src: &[Operand]) -> Option<Raw> {
        let Some(Operand::Vector { reg, .. }) = dst else { return None };
        let out = inst.write(Reg::V(reg))?;
        if !self.readers(out).any(|r| r.name() == "buffer_load_format_x") {
            return None;
        }
        let (mut x, mut y) = (None, None);
        for s in src {
            let &Operand::Vector { reg, .. } = s else { continue };
            let def = self.writer(reg, inst.read(Reg::V(reg))?)?;
            if let Some(px) = masked(def, NOISE_X) {
                x = Some(def.read(Reg::V(px))?);
            } else if let Some(shifted) = masked(def, NOISE_Y) {
                let shift = self.writer(shifted, def.read(Reg::V(shifted))?)?;
                let Fields::Valu(l) = &shift.fields else { return None };
                let [Operand::Const(SEVEN), Operand::Vector { reg: py, .. }] = l.src[..] else { return None };
                if shift.name() != "v_lshlrev_b32" {
                    return None;
                }
                y = Some(shift.read(Reg::V(py))?);
            }
        }
        Some(Raw::Noise(x?, y?))
    }

    fn writer(&self, reg: u8, value: Value) -> Option<&'a Inst> {
        let p: &'a crate::ir::Program = self.x.p;
        p.blocks.iter().flat_map(|b| &b.insts).find(|i| i.write(Reg::V(reg)) == Some(value))
    }
}

fn masked(def: &Inst, mask: u32) -> Option<u8> {
    let Fields::Valu(v) = &def.fields else { return None };
    match (def.name(), &v.src[..]) {
        ("v_and_b32", [Operand::Literal(m), Operand::Vector { reg, .. }]) if *m == mask => Some(*reg),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::sites::sun_shadows::{self, Settings};
    use super::FOUND;
    use crate::native::RootType;

    #[test]
    fn every_full_rate_sun_program_takes_its_cap_width_and_noise_raw() {
        let Some(dir) = std::env::var_os("LARP_CORPUS_DXBC_DIR").map(std::path::PathBuf::from) else {
            eprintln!("NOTICE: skipping every_full_rate_sun_program_takes_its_cap_width_and_noise_raw (no corpus; set LARP_CORPUS_DXBC_DIR to enforce)");
            return;
        };
        let expected: [(u64, [u32; 3]); 8] = [
            (0x1250_dc06_56b3_c091, [3, 3, 6]),
            (0x43ce_3255_529b_200a, [2, 2, 4]),
            (0x534b_3645_dd34_4ab2, [0, 3, 6]),
            (0x8137_8347_8ebb_80e6, [3, 3, 6]),
            (0x8816_46f6_29ed_5b13, [0, 2, 4]),
            (0xb1e1_f8b5_8b12_a8bb, [2, 2, 4]),
            (0xe9c3_9e7e_fe3c_508d, [0, 2, 4]),
            (0xfb51_5ca9_5d69_4c18, [0, 3, 6]),
        ];
        assert_eq!(expected.map(|e| e.0), sun_shadows::RR_PROGRAMS);
        let host = |s: &crate::emit::HostShader| {
            s.user_data
                .iter()
                .filter(|u| matches!(u.root, RootType::Other(k) if k == sun_shadows::USER_SUN_RR || k == sun_shadows::USER_SUN_SEED))
                .count()
        };
        for (h, counts) in expected {
            let bytes = std::fs::read(dir.join(format!("{h:016x}.dxbc"))).unwrap();
            for rr in [true, false] {
                FOUND.with(|n| n.take());
                let s = sun_shadows::with_settings(Settings { leaf_alpha: false, rr, ..Settings::DEFAULT }, || crate::emit::translate(&bytes).unwrap());
                let found = FOUND.with(|n| n.borrow().each_ref().map(|k| k.len() as u32));
                assert_eq!(found, if rr { counts } else { [0; 3] }, "{h:016x} {rr}");
                assert_eq!(host(&s), if rr { 2 } else { 0 }, "{h:016x} {rr}");
            }
        }
    }
}
