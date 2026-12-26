#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Register {
    Leaf1Ecx,
    Leaf1Edx,
    Leaf7Ebx,
    Leaf7Ecx,
    Leaf7Edx,
    Leaf7Sub1Eax,
    XsaveEax,
    ExtendedEcx,
}

const REGISTERS: usize = Register::ExtendedEcx as usize + 1;
const OSXSAVE: u32 = 1 << 27;
const AVX512_STATE: u64 = 0xe6;

const ZNVER5_FEATURES: [(&str, Register, u32); 45] = [
    ("sse3", Register::Leaf1Ecx, 0),
    ("pclmulqdq", Register::Leaf1Ecx, 1),
    ("ssse3", Register::Leaf1Ecx, 9),
    ("fma", Register::Leaf1Ecx, 12),
    ("cmpxchg16b", Register::Leaf1Ecx, 13),
    ("sse4.1", Register::Leaf1Ecx, 19),
    ("sse4.2", Register::Leaf1Ecx, 20),
    ("movbe", Register::Leaf1Ecx, 22),
    ("popcnt", Register::Leaf1Ecx, 23),
    ("aes", Register::Leaf1Ecx, 25),
    ("xsave", Register::Leaf1Ecx, 26),
    ("avx", Register::Leaf1Ecx, 28),
    ("f16c", Register::Leaf1Ecx, 29),
    ("rdrand", Register::Leaf1Ecx, 30),
    ("fxsr", Register::Leaf1Edx, 24),
    ("sse", Register::Leaf1Edx, 25),
    ("sse2", Register::Leaf1Edx, 26),
    ("bmi1", Register::Leaf7Ebx, 3),
    ("avx2", Register::Leaf7Ebx, 5),
    ("bmi2", Register::Leaf7Ebx, 8),
    ("avx512f", Register::Leaf7Ebx, 16),
    ("avx512dq", Register::Leaf7Ebx, 17),
    ("rdseed", Register::Leaf7Ebx, 18),
    ("adx", Register::Leaf7Ebx, 19),
    ("avx512ifma", Register::Leaf7Ebx, 21),
    ("avx512cd", Register::Leaf7Ebx, 28),
    ("sha", Register::Leaf7Ebx, 29),
    ("avx512bw", Register::Leaf7Ebx, 30),
    ("avx512vl", Register::Leaf7Ebx, 31),
    ("avx512vbmi", Register::Leaf7Ecx, 1),
    ("avx512vbmi2", Register::Leaf7Ecx, 6),
    ("gfni", Register::Leaf7Ecx, 8),
    ("vaes", Register::Leaf7Ecx, 9),
    ("vpclmulqdq", Register::Leaf7Ecx, 10),
    ("avx512vnni", Register::Leaf7Ecx, 11),
    ("avx512bitalg", Register::Leaf7Ecx, 12),
    ("avx512vpopcntdq", Register::Leaf7Ecx, 14),
    ("avx512vp2intersect", Register::Leaf7Edx, 8),
    ("avxvnni", Register::Leaf7Sub1Eax, 4),
    ("avx512bf16", Register::Leaf7Sub1Eax, 5),
    ("xsaveopt", Register::XsaveEax, 0),
    ("xsavec", Register::XsaveEax, 1),
    ("xsaves", Register::XsaveEax, 3),
    ("lzcnt", Register::ExtendedEcx, 5),
    ("sse4a", Register::ExtendedEcx, 6),
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CpuFeatures {
    vendor: [u8; 12],
    signature: u32,
    registers: [u32; REGISTERS],
    xcr0: u64,
}

impl CpuFeatures {
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn detect() -> Self {
        use core::arch::x86_64::{__cpuid, __cpuid_count, _xgetbv};
        let leaf0 = __cpuid(0);
        let mut vendor = [0; 12];
        vendor[..4].copy_from_slice(&leaf0.ebx.to_le_bytes());
        vendor[4..8].copy_from_slice(&leaf0.edx.to_le_bytes());
        vendor[8..].copy_from_slice(&leaf0.ecx.to_le_bytes());
        let leaf1 = __cpuid(1);
        let mut cpu = Self {
            vendor,
            signature: leaf1.eax,
            ..Self::default()
        };
        cpu.set(Register::Leaf1Ecx, leaf1.ecx);
        cpu.set(Register::Leaf1Edx, leaf1.edx);
        if leaf0.eax >= 7 {
            let leaf7 = __cpuid_count(7, 0);
            cpu.set(Register::Leaf7Ebx, leaf7.ebx);
            cpu.set(Register::Leaf7Ecx, leaf7.ecx);
            cpu.set(Register::Leaf7Edx, leaf7.edx);
            if leaf7.eax >= 1 {
                cpu.set(Register::Leaf7Sub1Eax, __cpuid_count(7, 1).eax);
            }
        }
        if leaf0.eax >= 0xd {
            cpu.set(Register::XsaveEax, __cpuid_count(0xd, 1).eax);
        }
        if __cpuid(0x8000_0000).eax >= 0x8000_0001 {
            cpu.set(Register::ExtendedEcx, __cpuid(0x8000_0001).ecx);
        }
        if leaf1.ecx & OSXSAVE != 0 {
            cpu.xcr0 = unsafe { _xgetbv(0) };
        }
        cpu
    }

    #[cfg(target_arch = "x86_64")]
    fn set(&mut self, register: Register, value: u32) {
        self.registers[register as usize] = value;
    }

    pub(crate) fn amd_family(&self) -> Option<u32> {
        crate::discover::amd_display_family(&self.vendor, self.signature)
    }

    pub(crate) fn runs_znver5_code(&self) -> bool {
        self.registers[Register::Leaf1Ecx as usize] & OSXSAVE != 0
            && self.xcr0 & AVX512_STATE == AVX512_STATE
            && ZNVER5_FEATURES
                .iter()
                .all(|(_, register, bit)| self.registers[*register as usize] & (1 << bit) != 0)
    }

    pub(crate) fn is_zen5(&self) -> bool {
        self.amd_family() == Some(0x1a) && self.runs_znver5_code()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ZEN5_SIGNATURE: u32 = 0x00b4_0f40;
    const RUSTC_ZNVER5_FEATURES: &str = "adx aes avx avx2 avx512bf16 avx512bitalg avx512bw \
        avx512cd avx512dq avx512f avx512ifma avx512vbmi avx512vbmi2 avx512vl avx512vnni \
        avx512vp2intersect avx512vpopcntdq avxvnni bmi1 bmi2 cmpxchg16b f16c fma fxsr gfni \
        lzcnt movbe pclmulqdq popcnt rdrand rdseed sha sse sse2 sse3 sse4.1 sse4.2 sse4a ssse3 \
        vaes vpclmulqdq xsave xsavec xsaveopt xsaves";

    fn zen5() -> CpuFeatures {
        let mut registers = [0; REGISTERS];
        registers[Register::Leaf1Ecx as usize] = OSXSAVE;
        for (_, register, bit) in ZNVER5_FEATURES {
            registers[register as usize] |= 1 << bit;
        }
        CpuFeatures {
            vendor: *b"AuthenticAMD",
            signature: ZEN5_SIGNATURE,
            registers,
            xcr0: 0xe7,
        }
    }

    #[test]
    fn contract_covers_every_feature_the_compiler_enables_for_znver5() {
        let mut required: Vec<_> = ZNVER5_FEATURES.iter().map(|(name, ..)| *name).collect();
        required.sort_unstable();
        let mut enabled: Vec<_> = RUSTC_ZNVER5_FEATURES.split_whitespace().collect();
        enabled.sort_unstable();
        assert_eq!(required, enabled);
        let distinct: std::collections::BTreeSet<_> = ZNVER5_FEATURES
            .iter()
            .map(|(_, register, bit)| (*register as usize, *bit))
            .collect();
        assert_eq!(distinct.len(), ZNVER5_FEATURES.len());
    }

    #[test]
    fn hiding_any_single_feature_keeps_the_generic_runtime() {
        assert!(zen5().is_zen5());
        for (name, register, bit) in ZNVER5_FEATURES {
            let mut guest = zen5();
            guest.registers[register as usize] &= !(1 << bit);
            assert!(!guest.is_zen5(), "{name}");
        }
    }

    #[test]
    fn vbmi_and_ifma_use_their_architectural_bits() {
        for (register, mask) in [(Register::Leaf7Ecx, 1 << 1), (Register::Leaf7Ebx, 1 << 21)] {
            let mut guest = zen5();
            guest.registers[register as usize] &= !mask;
            assert!(!guest.is_zen5(), "{register:?}");
        }
    }

    #[test]
    fn os_must_save_every_avx512_register_region() {
        for bit in [1, 2, 5, 6, 7] {
            let mut guest = zen5();
            guest.xcr0 &= !(1 << bit);
            assert!(!guest.is_zen5(), "XCR0 bit {bit}");
        }
        let mut guest = zen5();
        guest.registers[Register::Leaf1Ecx as usize] &= !OSXSAVE;
        assert!(!guest.is_zen5());
    }

    #[test]
    fn only_authentic_amd_family_1ah_is_zen5() {
        for (vendor, signature) in [
            (*b"GenuineIntel", ZEN5_SIGNATURE),
            (*b"HygonGenuine", ZEN5_SIGNATURE),
            (*b"AuthenticAMD", 0x00a6_0f12),
        ] {
            let other = CpuFeatures {
                vendor,
                signature,
                ..zen5()
            };
            assert!(!other.is_zen5());
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn detection_agrees_with_the_standard_library() {
        let cpu = CpuFeatures::detect();
        let has = |name: &str| {
            let (_, register, bit) = ZNVER5_FEATURES
                .into_iter()
                .find(|(feature, ..)| *feature == name)
                .unwrap();
            cpu.registers[register as usize] & (1 << bit) != 0
        };
        assert_eq!(has("sse4.2"), std::is_x86_feature_detected!("sse4.2"));
        assert_eq!(has("lzcnt"), std::is_x86_feature_detected!("lzcnt"));
        assert_eq!(has("sha"), std::is_x86_feature_detected!("sha"));
        assert_eq!(has("xsavec"), std::is_x86_feature_detected!("xsavec"));
        assert_eq!(has("rdseed"), std::is_x86_feature_detected!("rdseed"));
        if cpu.xcr0 & AVX512_STATE == AVX512_STATE {
            assert_eq!(has("gfni"), std::is_x86_feature_detected!("gfni"));
            assert_eq!(
                has("avx512ifma"),
                std::is_x86_feature_detected!("avx512ifma")
            );
            assert_eq!(
                has("avx512vbmi"),
                std::is_x86_feature_detected!("avx512vbmi")
            );
        }
    }
}
