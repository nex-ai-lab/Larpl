//! Startup for the SGA entries already redirected by scarlett-gut.

use crate::{sga_record, sga_step3, sga_step4, sga_step4b, sga_step5, sga_step5_b2,
    sga_step5_b3, sga_step5_b4, sga_step5_b5, sga_step5_b6};

pub const SLOT_COUNT: usize = 157;
const HOST_OWNED_RESOURCE: usize = 0x6dc20;
pub const FLUSH_RVA: u32 = sga_record::title_rva::FLUSH_GFX_STATE as u32;
pub const CONTINUATION_MAGIC: &[u8; 8] = b"NVISGA01";

#[derive(Clone, Copy)]
pub struct Entry {
    pub rva: u32,
    pub export: &'static str,
    pub address: usize,
}

/// The full HAL ABI uses ascending title RVAs, independent of IAT name order.
pub fn entries() -> Result<[Entry; SLOT_COUNT], &'static str> {
    let mut entries = Vec::with_capacity(SLOT_COUNT);
    let mut add = |baked: &sga_record::Baked, address: Option<usize>| {
        let address = address.filter(|&address| address != 0).ok_or("missing SGA native entry")?;
        let rva = u32::try_from(baked.rva).map_err(|_| "invalid SGA entry RVA")?;
        entries.push(Entry { rva, export: baked.export, address });
        Ok::<_, &'static str>(())
    };
    for target in sga_record::STEP2_TARGETS.iter()
        .filter(|target| target.owner == sga_record::Owner::SgaRecord) {
        add(&target.baked, sga_record::native_entry(target.baked.rva))?;
    }
    macro_rules! add_targets {
        ($($module:ident),* $(,)?) => {$(
            for target in &$module::NATIVE_TARGETS {
                if target.baked.rva != HOST_OWNED_RESOURCE {
                    add(&target.baked, $module::native_entry(target.baked.rva))?;
                }
            }
        )*};
    }
    add_targets!(sga_step3, sga_step4, sga_step4b, sga_step5, sga_step5_b2,
        sga_step5_b3, sga_step5_b4, sga_step5_b5, sga_step5_b6);
    entries.sort_unstable_by_key(|entry| entry.rva);
    let names: std::collections::BTreeSet<_> = entries.iter().map(|entry| entry.export).collect();
    if entries.windows(2).any(|pair| pair[0].rva == pair[1].rva) || names.len() != entries.len() {
        return Err("duplicate SGA native entry RVA or name");
    }
    entries.try_into().map_err(|_| "incorrect SGA native entry count")
}

/// Validates the two instructions emitted by scarlett-gut: title E9 to .nvi,
/// followed by a RIP-relative indirect jump through the matched HAL IAT slot.
pub fn detour_iat(
    rva: u32,
    jump: [u8; 5],
    read_stub: impl FnOnce(u32) -> Option<[u8; 6]>,
) -> Option<u32> {
    if jump[0] != 0xe9 {
        return None;
    }
    let stub = rel32_target(rva, 5, jump[1..].try_into().ok()?)?;
    let instruction = read_stub(stub)?;
    if instruction[..2] != [0xff, 0x25] {
        return None;
    }
    rel32_target(stub, 6, instruction[2..].try_into().ok()?)
}

fn rel32_target(rva: u32, length: u32, displacement: [u8; 4]) -> Option<u32> {
    u32::try_from(i64::from(rva) + i64::from(length) + i64::from(i32::from_le_bytes(displacement))).ok()
}

pub fn valid_flush_continuation(rva: u32, code: [u8; 11]) -> bool {
    let prefix = sga_record::step2_target(FLUSH_RVA as usize).unwrap().baked.prologue;
    code[..6] == prefix[..6] && code[6] == 0xe9 &&
        rel32_target(rva, 11, code[7..].try_into().unwrap()) == Some(FLUSH_RVA + 6)
}

#[cfg(windows)]
pub struct Bridges {
    pub record: sga_record::Bridge,
    pub step3: sga_step3::Step3Bridge,
    pub step4: sga_step4::Step4Bridge,
    pub step4b: sga_step4b::Step4bBridge,
    pub step5: sga_step5::Step5Bridge,
}

#[cfg(any(windows, test))]
pub(crate) fn publish_image_base(base: usize) -> Result<(), &'static str> {
    if base == 0 {
        return Err("missing SGA image base");
    }
    crate::tables::set_image_base(base);
    Ok(())
}

/// # Safety
/// The caller validated the baked entry points against the supported image.
/// The image and continuation must remain mapped and no title thread can
/// have run. Startup must stop if any initializer fails.
#[cfg(windows)]
pub unsafe fn init_state(
    base: usize, size: usize, continuation: usize, bridges: Bridges,
) -> Result<(), &'static str> {
    publish_image_base(base)?;
    unsafe {
        sga_record::init_baked_state(base, bridges.record, continuation)?;
        sga_step3::init_baked_state(base, bridges.step3)?;
        sga_step4::init_baked_state(base, bridges.step4)?;
        sga_step4b::init_state(base, bridges.step4b)?;
        sga_step5::init_baked_state(base, size, bridges.step5)?;
        let mut pool = crate::DetourPool::new(base).ok_or("native upload detours have no near stub memory")?;
        crate::ring::install_baked(base, size, &mut pool)?;
        sga_step4b::install_graphics_upload(base, size, &mut pool)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sga_baked_entries_match_the_manifest_and_exclude_host_owned_rvas() {
        let excluded: Vec<_> = sga_record::STEP1_TARGETS.iter()
            .map(|target| target.baked.rva as u32)
            .chain([HOST_OWNED_RESOURCE as u32])
            .collect();
        let manifest = include_str!("../testdata/sga_step1_to_step5_detours.json");
        let mut expected = Vec::new();
        let mut rva = None;
        for line in manifest.lines() {
            if let Some(value) = line.trim().strip_prefix("\"rva\": \"0x") {
                rva = Some(u32::from_str_radix(value.trim_end_matches("\","), 16).unwrap());
            }
            if let Some(export) = line.trim().strip_prefix("\"hal_export_name\": \"") {
                let rva = rva.take().unwrap();
                if !excluded.contains(&rva) {
                    expected.push((rva, export.trim_end_matches('"')));
                }
            }
        }
        expected.sort_unstable();
        let entries = entries().unwrap();
        assert_eq!(entries.map(|entry| (entry.rva, entry.export)).as_slice(), expected);
        assert!(entries.iter().all(|entry| entry.address != 0));
    }

    #[test]
    fn sga_baked_detour_requires_a_direct_to_indirect_jump_chain() {
        let jump = [0xe9, 0xfb, 0x0f, 0, 0];
        let stub = [0xff, 0x25, 0xfa, 0x0f, 0, 0];
        assert_eq!(detour_iat(0x1000, jump, |target| (target == 0x2000).then_some(stub)), Some(0x3000));
        assert_eq!(detour_iat(0x1000, jump, |_| Some([0xcc; 6])), None);
        assert_eq!(detour_iat(0x1000, [0; 5], |_| Some(stub)), None);
    }
}
