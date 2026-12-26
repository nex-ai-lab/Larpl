//! Offline SysDep candidate for the retail/keep-index0 instruction layout.
//! Only the entry may be redirected. The original body must remain mapped.
use crate::xbox_rip::{IMAGE_BASE, ReturnAbi, RipEntry};

core::arch::global_asm!(
    include_str!("w2b_sysdep.s"),
    base = sym IMAGE_BASE,
    windows = const cfg!(target_os = "windows") as usize,
);

unsafe extern "win64" {
    fn larp_w2b_sysdep(this: usize, entity: usize, stamp: u32, arg: u64);
}

pub(super) fn entries() -> Vec<RipEntry> {
    if !is_x86_feature_detected!("avx2")
        || !is_x86_feature_detected!("f16c")
        || !is_x86_feature_detected!("bmi1")
        || !is_x86_feature_detected!("bmi2")
        || !is_x86_feature_detected!("fma")
    {
        return vec![];
    }
    vec![RipEntry {
        rva: 0x8eee0,
        func_key: "GAME+0x8eee0",
        group: "wave_w2b",
        name: "sysdep_entity",
        func_ptr: larp_w2b_sysdep as *const () as usize,
        return_abi: ReturnAbi::U64,
        needs_image_base: true,
        live_verified_winner: false,
    }]
}

#[cfg(test)]
mod tests {
    #[test]
    fn sysdep_is_offline_only() {
        for entry in crate::xbox_rip::all_entries()
            .into_iter()
            .filter(|e| e.rva == 0x8eee0)
        {
            assert!(entry.needs_image_base);
            assert!(!entry.live_verified_winner);
            assert_eq!(entry.return_abi, super::ReturnAbi::U64);
        }
    }
}
